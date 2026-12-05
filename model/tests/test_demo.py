"""Demo safety net: the demo runs still give the saved top 5.

Runs each demo profile exactly as the CLI does at seed 42 and compares the
top-5 order, each P(sale) to 1 decimal and each expected revenue to the
dollar against a snapshot:

    marcus, marcus --ai-assisted    examples/demo_snapshot.json (committed)
    Stanley list, --ai-assisted     examples/raw/demo_snapshot.json (gitignored,
                                    with the gitignored raw profile; skipped
                                    when the raw profile is absent)

Run: .venv/bin/python -m pytest model/tests -m demo -q
After a deliberate model change, accept the new numbers with --update-demo.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from model import load_profile, run_model
from model.cli import _config_from_args, build_parser

from .conftest import UPDATE_COMMAND

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SEED = 42
TOP = 5

CASES = {
    "marcus": (EXAMPLES / "marcus_banker_bb.json", [], EXAMPLES / "demo_snapshot.json"),
    "marcus_ai_assisted": (EXAMPLES / "marcus_banker_bb.json", ["--ai-assisted"], EXAMPLES / "demo_snapshot.json"),
    "stanley_ai_assisted": (
        EXAMPLES / "raw" / "marcus_stanley.json",
        ["--ai-assisted"],
        EXAMPLES / "raw" / "demo_snapshot.json",
    ),
}


def demo_top(path: Path, flags: List[str]) -> List[Dict[str, Any]]:
    """The top 5 of a demo run, as the demo shows them."""
    args = build_parser().parse_args(["run", str(path), "--seed", str(SEED)] + flags)
    report = run_model(load_profile(path), _config_from_args(args), seed=SEED)
    return [
        {
            "rank": t["rank"],
            "name": t["name"],
            "p_sale_pct": "%.1f" % (100 * t["p_at_least_one_sale"]),
            "expected_revenue": "%.0f" % t["revenue"]["mean"],
        }
        for t in report["tickets"][:TOP]
    ]


def _read(snapshot: Path) -> Dict[str, Any]:
    return json.loads(snapshot.read_text()) if snapshot.exists() else {}


def _differences(saved: List[Dict[str, Any]], now: List[Dict[str, Any]]) -> List[str]:
    lines = []
    for i in range(max(len(saved), len(now))):
        a = saved[i] if i < len(saved) else None
        b = now[i] if i < len(now) else None
        if a != b:
            show = lambda r: "%s | P %s%% | $%s" % (r["name"], r["p_sale_pct"], r["expected_revenue"]) if r else "(none)"
            lines.append("  #%d saved: %s\n      now:   %s" % (i + 1, show(a), show(b)))
    return lines


@pytest.mark.demo
@pytest.mark.parametrize("case", list(CASES))
def test_demo_run_matches_snapshot(case: str, request) -> None:
    path, flags, snapshot = CASES[case]
    if not path.exists():
        pytest.skip("%s is not present (raw files are not committed)" % path.name)
    now = demo_top(path, flags)
    saved = _read(snapshot)
    if request.config.getoption("--update-demo"):
        saved.setdefault("seed", SEED)
        saved.setdefault("cases", {})[case] = {"profile": path.name, "flags": flags, "top": now}
        snapshot.write_text(json.dumps(saved, indent=2) + "\n")
        return
    if case not in saved.get("cases", {}):
        pytest.fail("No snapshot for %r in %s. Create it with: %s" % (case, snapshot, UPDATE_COMMAND))
    diff = _differences(saved["cases"][case]["top"], now)
    assert not diff, "Demo run %r changed (seed %d, %s):\n%s\nIf the change is deliberate: %s" % (
        case, SEED, " ".join([path.name] + flags), "\n".join(diff), UPDATE_COMMAND,
    )
