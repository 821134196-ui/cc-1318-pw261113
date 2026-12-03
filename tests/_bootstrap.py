"""Test bootstrap: make the repo root importable when tests are run directly."""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EXAMPLES = REPO_ROOT / "examples"
FLEET_JSON = EXAMPLES / "fleet.json"
SCENARIO_JSON = EXAMPLES / "scenario.json"
EXECUTIONS_JSONL = EXAMPLES / "executions.sample.jsonl"
