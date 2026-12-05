"""Creation hours per format, the --ai-assisted cut, and their stability ranges."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from model import ModelConfig, load_profile, parse_profile
from model.cli import _config_from_args, build_parser
from model.hours import creation_hours, hours_breakdown, hours_per_sale
from model.priors import DEFAULT_CONFIG
from model.profile import CandidateProduct, ProfileError
from model.stability import parameter_name, ranged_parameters

MARCUS = Path(__file__).resolve().parents[1] / "examples" / "marcus_banker_bb.json"
AI = ModelConfig(ai_assisted=True)


def item(ptype, **extra):
    return CandidateProduct(name=ptype, type=ptype, target_segment="all", thesis="", fit_score=0.5, **extra)


def test_central_creation_hours_per_format():
    assert creation_hours(item("download")) == 12.0
    assert creation_hours(item("download", download_kind="template")) == 5.0
    assert creation_hours(item("webinar")) == 8.0
    assert creation_hours(item("webinar", sessions=3)) == 24.0
    assert creation_hours(item("course")) == 40.0
    assert creation_hours(item("course", video_hours=2.5)) == 100.0
    # Setup once, plus the weekly hours in every week of the 4-week window.
    assert creation_hours(item("community")) == 8.0 + 4.0 * 4
    assert creation_hours(item("membership")) == 8.0 + 4.0 * 4
    assert creation_hours(item("meeting")) == 0.0
    assert hours_per_sale(item("meeting")) == 1.5
    assert all(hours_per_sale(item(t)) == 0.0 for t in ("download", "webinar", "course", "community", "membership"))


def test_ai_assisted_cuts_writing_and_graphics_only():
    assert creation_hours(item("download"), AI) == pytest.approx(12.0 * 0.7)
    assert creation_hours(item("download", download_kind="template"), AI) == pytest.approx(5.0 * 0.7)
    assert creation_hours(item("webinar"), AI) == pytest.approx(8.0 * (1 - 0.6 * 0.3))
    assert creation_hours(item("course"), AI) == pytest.approx(40.0 * (1 - 0.18)), "Tucker's ~18% on a course"
    assert creation_hours(item("community"), AI) == pytest.approx(8.0 * (1 - 0.15) + 16.0), "weekly engagement kept"
    assert creation_hours(item("meeting"), AI) == 0.0 and hours_per_sale(item("meeting"), AI) == 1.5
    breakdown = hours_breakdown(item("community"), AI)
    assert [p["part"] for p in breakdown["parts"]] == ["community_setup", "community_weekly"]
    assert breakdown["parts"][1]["ai_cut"] == 0.0 and breakdown["ai_assisted"] is True


def test_cli_flag_switches_ai_assistance_on():
    args = build_parser().parse_args(["run", str(MARCUS), "--ai-assisted"])
    assert _config_from_args(args).ai_assisted is True
    assert _config_from_args(build_parser().parse_args(["run", str(MARCUS)])).ai_assisted is False


def test_profile_size_fields():
    raw = json.loads(MARCUS.read_text())
    raw["candidate_products"][0]["download_kind"] = "Template"
    raw["candidate_products"][2]["video_hours"] = 2
    raw["candidate_products"][5]["sessions"] = 4
    profile = parse_profile(raw)
    assert profile.candidates[0].download_kind == "template"
    assert profile.candidates[2].video_hours == 2 and profile.candidates[5].sessions == 4
    raw["candidate_products"][0]["download_kind"] = "ebook"
    with pytest.raises(ProfileError) as error:
        parse_profile(raw)
    assert "download_kind must be one of guide, template" in "\n".join(error.value.problems)


def test_hour_ranges_join_the_stability_check():
    profile = load_profile(MARCUS)
    names = {parameter_name(p): r for p, r in ranged_parameters(profile, DEFAULT_CONFIG)}
    assert names["download_hours.guide"] == (4.0, 25.0)
    assert names["webinar_hours_per_session"] == (3.0, 20.0)
    assert names["course_hours_per_video_hour"] == (15.0, 80.0)
    assert names["community_setup_hours"] == (4.0, 15.0) and names["community_weekly_hours"] == (1.0, 10.0)
    assert names["creator_sigma_h"] == (1.2, 2.0)
    assert "ai_writing_cut" not in names
    with_ai = {parameter_name(p): r for p, r in ranged_parameters(profile, AI)}
    assert with_ai["ai_writing_cut"] == (0.2, 0.4)
