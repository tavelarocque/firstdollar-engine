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


def test_judged_hours_override_the_format_and_count_weekly():
    archive = item("membership", setup_hours=4.0, weekly_hours=1.0)
    assert creation_hours(archive) == 4.0 + 1.0 * 4
    # AI: the setup takes the membership setup share (0.5), weekly is not cut.
    assert creation_hours(archive, AI) == pytest.approx(4.0 * (1 - 0.15) + 4.0)
    assert hours_breakdown(archive)["basis"] == "judged" and hours_breakdown(item("membership"))["basis"] == "sourced"


def test_product_key_risk_and_all_segments():
    raw = json.loads(MARCUS.read_text())
    raw["candidate_products"][0]["key_risk"] = "Check employer policy."
    raw["candidate_products"][3]["target_segment"] = "All segments"
    profile = parse_profile(raw)
    assert profile.segment_share("All segments") is None
    assert not [w for w in profile.warnings if "All segments" in w]
    from model import run_model

    report = run_model(profile, ModelConfig(stability=False), seed=1)
    ticket = next(t for t in report["tickets"] if t["name"] == raw["candidate_products"][0]["name"])
    assert ticket["key_risk"] == "Check employer policy." and ticket["key_risk_source"] == "product"
    assert any(n.startswith("Model risk: ") for n in ticket["notes"])


def test_whole_audience_is_neutral_and_a_targeted_segment_keeps_its_boost():
    from model import run_model

    raw = json.loads(MARCUS.read_text())
    raw["candidate_products"][0]["target_segment"] = "all"
    raw["candidate_products"][1]["target_segment"] = "All segments"
    profile = parse_profile(raw)
    report = run_model(profile, ModelConfig(stability=False), seed=1)
    tickets = {t["name"]: t for t in report["tickets"]}

    def segment_step(name):
        return next(s for s in tickets[name]["drivers"]["steps"] if s["key"] == "segment")

    for product in raw["candidate_products"][:2]:
        step = segment_step(product["name"])
        assert step["value"] == pytest.approx(1.0) and "whole audience: neutral" in step["reason"]
    # Busy professionals, 55% of the audience x relevance 2.
    busy = next(p for p in raw["candidate_products"][2:] if p["target_segment"].startswith("Busy"))
    assert segment_step(busy["name"])["value"] == pytest.approx(1.10)
