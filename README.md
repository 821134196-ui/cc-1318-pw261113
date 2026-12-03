# retire-tool · 本地推理版本下线工具

一个**纯 Python 标准库**实现的本地推理服务版本下线（decommission）工具。它把"每个实例自己积累的冷启动成本、按输入类型实测的吞吐"作为一等数据，在**剩余实例必须接住原始请求分布**的硬向量约束下给出下线次序；并通过一个确定性离散事件演练，覆盖下线过程中真实会发生的三类扰动：

- 下线中的实例仍在完成**慢请求**（结果晚于排空确认到达）；
- 一部分进程**断联/网络分区**（上报通道中断，消息进 outbox，恢复后补 flush）；
- 一部分**迟到上报**（结果 / drain ack / 统计指标延迟数秒到达）。

当结果缺失时，对应下线步骤停在**可逆检查点（held checkpoint）**而不是强行提交；若保留锚点断联导致容量约束被打破，编排器按 LIFO 顺序用**实测冷启动成本**为价执行补偿回滚。最后用 append-only 事件日志做**回放**，输出计划 vs 实际的次序、负载、份额、容量轨迹与异常台账差异，并给出 `PASS / SAFE_DEVIATION / BREACH` 结论和中文 Markdown 报告。

> 运行环境：Python 3.9+（开发与验证环境为 Python 3.11.2），**无任何第三方依赖**，无需 pytest/numpy。

---

## 1. 需求与实现对照

| 原始诉求 | 实现位置 | 说明 |
| --- | --- | --- |
| 每个实例有自己积累的冷启动成本 | `retire_tool/model.py` `ColdStartStats`、`retire_tool/stats.py` | 记录 `count / total_seconds / last_seconds`，提供累计成本与均值；`calibrate` 会用捆绑真实小模型实测一次冷启动并**追加**进历史，不覆盖运维积累 |
| 不同输入类型的吞吐测量 | `ThroughputStat`（每类型 `rps / samples / mean / p95 / confidence`）、`stats.py` | 吞吐来自**真实执行**：`TinyModel` 是带 blake2b 特征哈希 + tanh 小 MLP + softmax 的确定性模型，用 `time.perf_counter()` 计时；`collect` 可把任意执行记录 JSONL 聚合成统计 |
| 根据实际小模型执行统计给出下线次序 | `retire_tool/planner.py` | 容量按 `rps × confidence` 折算；在逐类型向量约束下求**可退役集合**（n≤18 精确分支限界，否则贪心），再用成本感知评分排序（松弛度 / 冷启动负担 / 机龄 / 回滚代价） |
| 约束剩余实例能接住原始请求分布 | `planner.coverage_check` | 对每种输入类型 `Σ_幸存者 cap[i,t] ≥ demand[t] / target_utilization`；`verify` 对计划的**每一个前缀**逐类型校验 |
| 正在下线时还能收到慢请求结果 | `retire_tool/runtime.py` | 每类型串行 lane 的离散事件仿真；慢请求按倍率（如 3–20×）真实占用 worker；完成事件带 `report_lag_s / late / slow` 标记 |
| 让一部分进程断联 | `runtime.py` 断联/重连故障 | `DISCONNECT` 后实例 `connected=False`，新请求不再路由给它，上报消息进入 per-instance outbox；`RECONNECT` 时按 seq 顺序 flush 并触发安全巡检与滞留步骤解析 |
| 一部分迟到上报 | `runtime.py` `late_reports` 故障 | 可对 `result / drain_ack / stats` 注入传输延迟；回放时用 `late_threshold_s` 区分"迟到上报"与"真正慢请求" |
| 结果缺失时保留可逆步骤 | `runtime.py` `STEP_HELD` | drain 超时后若缺 drain 确认 / 仍有在途结果 / 连通性缺失，步骤置 `held_checkpoint`（`reversible=true`），列明缺失项；事件日志与状态机都允许后续提交或回滚 |
| 用回放核对计划和实际负载差异 | `retire_tool/replay.py`、`retire_tool/journal.py` | 纯函数 fold 回放 JSONL；产出次序偏差、分类型速率/混合比差异、逐实例份额、容量轨迹、异常台账、verdict 与中文报告 |

---

## 2. 快速开始

在仓库根目录 `/workspace` 下：

```bash
# 一键端到端：真实模型校准(默认每类型32样本) → 实测统计上规划 →  canonical 故障演练 → 回放报告
python3 main.py demo

# 或使用包模块方式（等价）
python3 -m retire_tool demo
```

产物全部写入 `retire_output/demo/`（该目录已在 `.gitignore` 中）：

```
retire_output/demo/
├── calibration.json            # 6 个实例经真实 TinyModel 校准后的统计（含合并后的冷启动历史）
├── plan-calibrated.json        # 在实测吞吐上生成的可行下线计划
└── drill/
    ├── scenario.json           # 本次演练使用的场景
    ├── plan.json               # 基于 examples/fleet.json 的计划
    ├── events.jsonl           # append-only 事件日志（约 4600 个请求事件 + 状态/故障事件）
    ├── reconciliation.json      # 完整结构化核对结果
    └── reconciliation.md        # 中文 Markdown 核对报告
```

标准输出打印核对摘要行与 Markdown 报告的前四节（第 5 节"建议"单独逐条输出），完整报告在 `drill/reconciliation.md`。默认演练结论为 **`SAFE_DEVIATION`**（计划次序与实际不同、发生过回滚，但容量约束全程安全、0 拒绝、0 未完成）。

也可以分步执行每条命令：

```bash
# 1) 基于示例舰队生成计划
python3 -m retire_tool plan --fleet examples/fleet.json --out /tmp/plan.json

# 2) 逐前缀校验计划是否满足向量容量约束
python3 -m retire_tool verify --fleet examples/fleet.json --plan /tmp/plan.json
#    退出码 0 = 全部前缀可行；不可行时退出码 3

# 3) 把真实执行记录 JSONL 聚合为实例统计
python3 -m retire_tool collect --executions examples/executions.sample.jsonl --out /tmp/stats.json

# 4) 运行捆绑的真实小模型做校准（每类型 N 个样本 + 1 次冷启动实测）
python3 -m retire_tool calibrate --fleet examples/fleet.json --samples 8 --out /tmp/cal.json

# 5) 运行声明式故障演练（不指定 --scenario 时使用内置 canonical 场景）
python3 -m retire_tool simulate \
    --fleet examples/fleet.json \
    --scenario examples/scenario.json \
    --out-dir /tmp/drill

# 6) 仅从事件日志 + 计划回放核对（不重新仿真）
python3 -m retire_tool replay \
    --journal /tmp/drill/events.jsonl \
    --plan /tmp/drill/plan.json \
    --out /tmp/reconciliation.json \
    --markdown /tmp/reconciliation.md
```

安装为控制台命令（可选，仍然零依赖）：

```bash
pip install -e .
retire-tool demo            # 安装后可直接使用 retire-tool 命令
```

运行测试：

```bash
python3 -m unittest discover -s tests -v
# 53 个测试，约 1 秒完成，覆盖规划约束/评分、统计与真实模型、
# 运行时故障语义、回放台账、CLI 端到端与确定性重放。
```

---

## 3. 规划算法

### 3.1 容量约束（硬约束）

流量来自 `traffic.counts`（观察窗口 `window_seconds` 内各类型请求数）或 `traffic.rates`（直接给 rps）：

```
demand[t]   = counts[t] / window_seconds          # 或 rates[t]
required[t] = demand[t] / target_utilization      # 默认 0.75
cap[i,t]    = throughput[i,t].rps × confidence    # 小样本置信度打折
```

对任意候选幸存者集合 `S`，要求对**每一种输入类型 t** 都成立：

```
Σ_{i ∈ S} cap[i,t]  ≥  required[t]
```

注意这是**向量**约束：视觉 specialist（`inst-gamma-vision`，vision 30 rps）和长文本 specialist（`inst-delta-long`，long_text 22 rps）即使总 rps 不高也必须保留，因为其他实例补不上对应维度。测试 `test_multi_type_specialist_constraint` 锁定了这一点。

### 3.2 可退役集合与次序

1. **精确集合求解**（实例数 ≤ 18）：以贪心可行解为上界，分支限界搜索"能退役的最大基数集合"，保证退役实例数最多、幸存者容量最紧但可行；
2. **贪心兜底**：更大舰队时按"移除后最小余量"从优到劣逐个剔除，只要移除后仍覆盖全部维度；
3. **步骤排序**（`--ordering`）：
   - `ops`（默认）：综合评分 `w_slack·归一化移除后松弛 + w_cold_burden·归一化冷启动负担 + w_age·归一化机龄 − w_undo·归一化回滚代价(均值冷启动)`，分数高者先下线；
   - `safe_first`：优先移除对幸存容量影响最小的实例；
   - `cold_burden`：优先移除积累冷启动成本最高的旧实例；
   - `cold_asc / cold_desc`：按平均冷启动耗时升/降序；
   - `id`：按实例 ID 字典序（用于可复现的对照演练）。

`plan.json` 中包含 `demand_rps / required_rps / capacity_matrix / cold_start_accumulated_s / steps[].score.components` 等完整依据；`verify` 对计划的每个前缀重新计算逐类型 `TypeCheck`（available / required / utilization / headroom / feasible）。

示例舰队（`examples/fleet.json`，6 实例、60s 内 short 3600 / long 480 / vision 420，`tu=0.75`）的规划结果固定为：

```
计划下线次序: inst-beta-old → inst-gamma-vision → inst-echo-c → inst-delta-long
保留:         inst-alpha-a, inst-alpha-b
```

评分（ops）约为 `beta 0.600 > gamma 0.389 > echo 0.356 > delta 0.058`；beta 的冷启动历史为 200 次累计 96.0s（均值 0.48s），是典型的"旧版本 + 高冷启动负担 + 但 short 吞吐不低"的首选下线对象。

---

## 4. 故障演练与可逆 Saga

`runtime.Orchestrator` 是一个种子确定的离散事件仿真器（heap 事件队列 + `random.Random(seed)`，逻辑秒）：

- 流量按泊松过程到达，按实例 `cap(t)` 权重在**当前 active 且 connected** 的实例间路由；每个实例每种输入类型一条**串行 lane**（队列 + 单个 running 请求），与规划器的 per-type 向量容量语义一一对应；
- 请求服务时长 = `1 / rps` 基线 × 抖动 `[0.7,1.3]`；按 `slow_fraction` 抽取慢请求并乘 `slow_multiplier`；场景还可用 `pin_slow` 精确钉住若干慢请求（用于确定性复现）；
- 每个实例每 `stats_interval_s` 产生一条 `STATS_REPORT`；请求完成产生 `REQUEST_COMPLETED`（慢请求额外产生 `SLOW_REQUEST_RESULT`）。

### 4.1 生命周期与步骤状态

```
实例状态: active → draining → held_checkpoint → retired
                              ↘ （提交后安全巡检失败）→ reactivating → active
步骤状态: pending → draining → held_checkpoint → committed
                                       ↘ 任何阶段可补偿 → rolled_back
```

- 进入步骤：实例置 `draining`，发出 `DRAIN_STARTED`，调度 drain 超时与该步骤触发的故障；
- **提交条件（全部满足）**：收到 `DRAIN_ACK`（实例所有 lane 空闲后才发出，且 ack 本身可能被分区缓冲/延迟）且 `outstanding()==0`；
- **超时未齐**：`_on_drain_timeout` 汇总缺失项（`drain_confirmation` / `inflight_results:N` / `connectivity`），置 `STEP_HELD(reversible=true)` 并记录 `RESULT_MISSING`；
- **提交前与断联/重连/回滚后都跑安全巡检**：用当前实际在役集合重算向量约束；不可行则记 `BREACH_DETECTED(action="safety-sweep")`，并按 `committed_order` **LIFO 逐个回滚**已提交步骤，每步：
  - 步骤置 `rolled_back`、实例恢复 `active/connected`、重新接流；
  - 发出 `COLD_START(cost_s=mean冷启动)` 与 `STEP_ROLLED_BACK(was_committed, cold_start_cost_s, reversal="restart-process-and-reroute")`；
  - 把本次实测回滚冷启动代价计入该实例的累计冷启动历史（例如 echo `0.300s` → 累计 `9.300s` 量级，beta 单测中 `96.0 + 0.48 = 96.48`）；
  - 每回滚一步重新巡检，约束恢复即停（canonical 演练中只回滚 echo 一个就恢复可行集 `{alpha-a, alpha-b, echo}`）。

### 4.2 故障场景 schema（`examples/scenario.json`）

顶层 `seed` 与 `run`（`RunConfig`）控制仿真；`faults` 为故障声明列表，`target` 支持 `instance:<id>` 或 `role:<role>`（role 取自 fleet 实例的 `role` 字段）：

```json
{
  "kind": "disconnect",
  "target": "role:disconnect_target",
  "trigger": "step_drain_started",   // 或 "at_s": 26.0（绝对逻辑时刻）
  "delay_s": 0.1,                    // trigger 后多久发生断联
  "duration_s": 26.0,                // 持续多久后自动重连
  "pin_slow": {"count": 2, "type": "long_text", "multiplier": [12.0, 20.0]},
  "reason": "..."
}
```

```json
{
  "kind": "late_reports",
  "target": "role:late_reporter",
  "trigger": "step_drain_started",
  "delay_s": 8.0,                    // 额外传输延迟
  "apply_to": ["result", "drain_ack", "stats"],
  "pin_slow": {"count": 3, "type": "long_text", "multiplier": [10.0, 20.0]},
  "reason": "..."
}
```

`RunConfig` 关键参数（均有默认值，见 `retire_tool/runtime.py`）：`horizon_s=60`、`hard_stop_s=80`、`plan_start_s=2`、`step_gap_s=1.2`、`drain_timeout_s=4`、`base_report_delay_s=0.05`、`late_threshold_s=1.0`、`slow_fraction=0.06`、`slow_multiplier=[3,8]`、`jitter=[0.7,1.3]`、`stats_interval_s=5`、`seed=20261203`。

> 迟到延迟的作用域经过专门修正：步骤离开 `draining/held_checkpoint`（如已回滚恢复服务）后，该故障注入的延迟不再作用于该实例的新消息，避免把历史故障错误地永久施加到后续流量上。

---

## 5. 事件日志与回放核对

### 5.1 事件词汇（JSONL，每行一个事件）

每行 `{"seq": 单调序号, "ts": 逻辑秒, "type": ..., "payload": {...}}`，追加写、flush、重开可续号。类型包括：

`RUN_START / RUN_END / PLAN_CREATED / STATS_REPORT / REQUEST_COMPLETED / SLOW_REQUEST_RESULT / REQUEST_REJECTED / DISCONNECT / RECONNECT / DRAIN_STARTED / DRAIN_ACK / RESULT_MISSING / STEP_HELD / STEP_COMMITTED / STEP_ROLLED_BACK / COLD_START / SAFETY_RECHECK / BREACH_DETECTED / FAULT_SCHEDULED`。

### 5.2 回放产出（`ReconciliationReport`）

`reconcile(plan, events, late_threshold_s=...)` 是纯折叠：

- **次序核对**：`planned_order` vs `actual_commit_order`（提交事件顺序，含随后被回滚者）、`final_retired`、`rolled_back`、`held_unresolved`、`order_match` 与逐条 `deviations`；
- **负载差异 `load_diff`**：
  - 分类型：观察请求数 / 观察速率 / `rate_ratio`（实际 vs 计划 demand）/ 计划与实际混合比 / `mix_delta_pp`（百分点）；
  - `instance_shares`：每个实例×类型的实际完成份额与计划容量份额对照；
- **容量轨迹 `capacity_comparison`**：每次提交尝试、安全巡检、断联/重连触发的逐次约束判定（ok / 触发源 / 各类型 demand 与可用容量）；
- **异常台账 `anomaly_ledger`**：断联窗口（起止、持续、是否恢复、flush 消息数）、迟到上报明细（统计 X / 结果 Y，与真正慢请求分开计数，慢请求中迟到的单列）、缺失结果、回滚与冷启动成本、拒绝/未完成数、请求计数；
- **安全汇总 `safety`**：检查次数、末次是否 ok、breach 数、是否已恢复；
- **verdict**：
  - `BREACH`：存在未恢复的容量突破（末次安全检查不 ok）；
  - `PASS`：次序完全一致且无任何异常；
  - `SAFE_DEVIATION`：有故障/迟到/回滚或次序偏差，但约束始终（或最终）安全。
- `render_markdown()` 输出五节中文报告：下线次序核对、原始请求分布 vs 实际负载、容量轨迹、故障与迟到台账、建议。

`replay_from_files(journal_path, plan_path)` 可脱离仿真进程单独复核任意一份日志；测试还验证了**同一种子两次仿真的事件流逐字节一致**（`DeterminismTests`）。

---

## 6. Canonical 演练的已验证结果

`examples/` 自带的舰队与场景在固定种子下产出如下可复现叙事（`python3 main.py demo` 或测试 `CanonicalDrillReplayTests` 均锁定这些断言）：

| 逻辑时刻(s) | 事件 |
| --- | --- |
| 2.0 | 按计划启动第一步 `inst-beta-old`（计划次序 beta→gamma→echo→delta） |
| 2.1 | beta 进入排空 0.1s 后断联，持续 26.0s；2 个 long_text 钉住慢请求在执行 |
| ≈6.0 | beta  drain 超时：缺失 `drain_confirmation, inflight_results:2, connectivity` → **STEP_HELD（可逆）** |
| 7.40 | `inst-gamma-vision` 排空确认到齐、安全巡检通过 → **提交退役** |
| ≈8.6–12.5 | `inst-echo-c` 启动；8s 迟到故障使其 ack/结果/统计在途；超时后于 ≈12.5 滞留（`inflight_results:1`） |
| 13.85 | `inst-delta-long` → **提交退役** |
| 21.74 | echo 的迟到 ack（滞后 8.05s）到达、在途慢请求完成 → echo **提交** |
| 26.00 | 保留锚点 `inst-alpha-a` 意外断联 14.0s；安全巡检发现 `{alpha-b}` 单独接不住分布（short 52 < 80、long 8.5 < 10.67）→ `BREACH` → **LIFO 回滚 echo**（补偿冷启动 0.300s，事件 `COLD_START` + `STEP_ROLLED_BACK`），`{alpha-a, alpha-b, echo}` 重新可行 |
| 28.10 | beta 分区恢复（断联窗口 26.0s），outbox 补 flush（含 2 个跨分区慢结果与补报统计），beta 的滞留步骤解析并**提交** |
| 40.00 | alpha-a 恢复，末次安全巡检 ✅ |

回放核对数字（最近一次完整运行）：

- 结论 **`SAFE_DEVIATION`**；计划 `[beta, gamma, echo, delta]`，实际提交 `[gamma, delta, echo, beta]`；
- 最终退役 `[beta, gamma, delta]`；回滚 `[echo]`；无未解决滞留；
- 总请求 **4599**（short 3675 / long 473 / vision 451），0 拒绝、0 未完成；
- 负载速率比 1.0208 / 0.9854 / 1.0738，混合比最大偏差 0.47 个百分点；
- 断联窗口 2 个（26.0s、14.0s），迟到上报 35 条（统计 10 / 结果 25，最大滞后 23.1s）；真正慢请求结果 288 条，其中迟到 7 条（含 5 个钉住慢请求）；
- 缺失结果滞留 2 次（beta、echo）；回滚 1 次，冷启动补偿合计 0.300s；安全检查 13 次，末次 ok。

> 说明：`demo` 的第二阶段用 `--samples`（默认 32）让真实 TinyModel 重新校准 6 个实例；由于小模型本身毫秒级以下即可完成一次推理、实测 rps 远高于示例舰队的人工测量值，demo 会按 `auto_rates[t] = 0.45 × Σ 实测 cap[i,t]` 自动派生与实测容量同尺度的需求向量（再以 `tu=0.75` 折算，即幸存者需保留 ≥60% 总容量），据此生成 `plan-calibrated.json`（本次实测下最大可退役集合为 beta 与 delta）。`drill/` 下的 canonical 演练则使用 `examples/fleet.json` 中带完整测量上下文的统计与原始流量计数，用于稳定复现上述故障叙事。两条路径都被 CLI 端到端测试覆盖。

---

## 7. 真实小模型与执行记录

`retire_tool/stats.py` 中的 `TinyModel` 不是占位 mock：

- 特征：文本用 blake2b 有符号哈希做 40 维 bag-of-words（按 token 数归一化）；视觉输入是 96 个 16 维 patch，逐 patch 线性编码 + tanh 后散列入桶；
- 网络：4 类 softmax 输出；变体宽度不同——`stable [24,16]`、`legacy [40,28,16]`（旧 1.9.0 版本，更宽更深）、`longopt [32,32]`、`visionopt [32,24]`；权重由 `(variant, seed)` 确定性生成；
- `infer()` 返回标签、概率与 `compute_units`（真实 MAC 计数，含特征阶段）；`timed_infer()` 用 `time.perf_counter()` 测量**真实墙钟耗时**；`cold_start()` 重建模型并计时；
- 工作负载形状：`short_text` 8 token、`long_text` 72 token、`vision` 96×16 patch、`batch` 12 项 × 12 token；因此实测 rps 随类型与变体真实变化（例如 stable 单次约 1460 计算单元、long 约 1524、vision 2988、batch 17568）。

`examples/executions.sample.jsonl` 是用该模型为 `inst-alpha-a / inst-beta-old / inst-gamma-vision` 各生成 1 条冷启动 + 每类型 12 条样本共 **147 条真实计时记录**（文件头 `#` 注释行可被 `collect` 跳过）。你也可以把自己的执行记录写成同样的 JSONL（每行 `{"instance_id","input_type","duration_s","ok"?,"cold_start"?,...}`）后用 `collect` 聚合。

---

## 8. 作为库使用

```python
from pathlib import Path
from retire_tool.model import load_fleet
from retire_tool.planner import plan_retirement, verify_plan
from retire_tool.scenario import load_scenario, run_scenario
from retire_tool.replay import replay_from_files

# 1) 加载舰队与流量，生成计划
fleet = load_fleet("examples/fleet.json")
plan = plan_retirement(fleet)                 # 也可传 options={"ordering": "cold_burden", ...}
print(plan.order)                             # ['inst-beta-old', ...]

# 2) 逐前缀校验
checks = verify_plan(fleet, plan)             # 每条含 feasible 与逐类型 TypeCheck

# 3) 跑故障演练并落盘全部产物
scenario = load_scenario("examples/scenario.json")
result = run_scenario(fleet, scenario, out_dir=Path("/tmp/drill"))
report = result.report
print(report.verdict, report.actual_commit_order, report.rolled_back)
print(report.render_markdown())

# 4) 仅回放已有日志
report2 = replay_from_files("/tmp/drill/events.jsonl", "/tmp/drill/plan.json")
```

核心数据结构（均可 `to_dict()/from_dict()` JSON 往返）：`FleetSpec / TrafficProfile / InstanceStats / ThroughputStat / ColdStartStats`、`PlanOptions / RetirementPlan / PlanStep`、`RunConfig / ScenarioConfig`、`Event / EventJournal`、`ReconciliationReport`。

---

## 9. 目录结构

```
workspace/
├── main.py                     # 根便捷入口：python3 main.py <command>
├── pyproject.toml              # 包元数据（stdlib only；console script: retire-tool）
├── README.md
├── examples/
│   ├── fleet.json              # 6 实例舰队 + 原始流量分布 + 冷启动/分类型统计
│   ├── scenario.json          # canonical 故障演练声明（2 断联 + 1 迟到上报）
│   └── executions.sample.jsonl # TinyModel 真实执行的 147 条计时记录
├── retire_tool/
│   ├── __init__.py             # 公共 API 导出
│   ├── __main__.py             # python3 -m retire_tool 入口
│   ├── model.py                # 领域模型 + fleet JSON 加载/校验
│   ├── stats.py                # 执行记录聚合 + 真实 TinyModel + calibrate
│   ├── planner.py              # 向量约束、精确/贪心可退役集合、成本评分排序
│   ├── journal.py              # append-only JSONL 事件日志与事件词汇
│   ├── runtime.py              # 离散事件编排器：路由/排空/故障/滞留/Saga 回滚
│   ├── replay.py               # 事件 fold、计划-实际核对、verdict、中文 Markdown
│   ├── scenario.py             # 场景 schema、canonical 构建、run_scenario/replay_from_files
│   └── cli.py                  # plan/verify/collect/calibrate/simulate/replay/demo
└── tests/                      # 53 个 unittest（无第三方测试框架）
    ├── _bootstrap.py
    ├── test_planner.py
    ├── test_stats.py
    ├── test_runtime.py
    ├── test_replay.py
    └── test_cli.py
```

退出码约定：`0` 成功（含演练产出 `SAFE_DEVIATION`——那是被正确处理的预期结果）；`2` 用法/输入文件错误；`3` 规划校验发现舰队容量不可行。

---

## 10. 设计边界与扩展提示

- 仿真中的"执行"默认使用统计中的 `rps/mean_latency` 作为服务时长模型；`calibrate` 路径提供的是**真实模型计时**的统计来源，两条路径共享同一套 `ThroughputStat` schema 与规划约束。
- 事件日志是唯一事实来源：`runtime` 不依赖任何内存态才能被复核——删掉进程后用 `replay` 即可重建全部计划-实际差异。
- 想接入真实系统时，把 `runtime` 的事件源替换为你的 drain/ack/上报总线即可：状态机（`StepRuntime`）、提交条件、held 检查点与 LIFO 回滚策略都与仿真解耦；`journal` 的事件词汇可直接作为上报/审计格式。
- 所有随机性都来自显式种子的 `random.Random`，同场景同种子结果可复现（测试中有逐事件流相等的确定性断言）。
