"""The "target_segment is not set" warning is kept for products that can sell and dropped for infeasible ones."""

import json
from pathlib import Path

from model import ModelConfig, parse_profile, run_model
from model.profile import unset_segment_warning

MARCUS = Path(__file__).resolve().parents[1] / "examples" / "marcus_banker_bb.json"
FAST = ModelConfig(stability=False, surface=False)
COACHING = 4  # "1:1 coaching", a call with no target_segment in the example


def marcus(calls=False, hours_per_week=None, drop_segment_of=None):
    raw = json.loads(MARCUS.read_text())
    raw["constraints"]["calls"] = calls
    if hours_per_week is not None:
        raw["constraints"]["hours_per_week"] = hours_per_week
    if drop_segment_of is not None:
        raw["candidate_products"][drop_segment_of].pop("target_segment", None)
    return parse_profile(raw)


def ticket(report, name):
    return next(t for t in report["tickets"] if t["name"] == name)


def test_infeasible_call_without_a_segment_gives_no_warning():
    profile = marcus(calls=False)
    assert unset_segment_warning(COACHING) in profile.warnings, "the parser still notes it"
    report = run_model(profile, FAST, seed=42)
    assert not ticket(report, "1:1 coaching")["feasible"]
    assert not [w for w in report["warnings"] if "target_segment is not set" in w]
    assert "target_segment is not set" not in report["summary"]


def test_no_hours_for_calls_is_infeasible_too():
    report = run_model(marcus(calls=True, hours_per_week=0.25), FAST, seed=42)
    assert not ticket(report, "1:1 coaching")["feasible"]
    assert unset_segment_warning(COACHING) not in report["warnings"]


def test_feasible_call_without_a_segment_still_warns():
    report = run_model(marcus(calls=True), FAST, seed=42)
    assert ticket(report, "1:1 coaching")["feasible"]
    assert unset_segment_warning(COACHING) in report["warnings"]


def test_feasible_download_without_a_segment_still_warns():
    report = run_model(marcus(calls=False, drop_segment_of=0), FAST, seed=42)
    assert ticket(report, "The 4-Hour Banker Program")["feasible"]
    assert report["warnings"].count(unset_segment_warning(0)) == 1
    assert unset_segment_warning(COACHING) not in report["warnings"]
