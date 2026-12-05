"""After launch: keep or pivot, from launch_results.

The verdict runs only when a profile has launch_results; the frozen demo
outputs must not move by a byte otherwise (apart from the new key, null).
"""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from model import ModelConfig, ProfileError, load_profile, parse_profile, priors, run_model

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
MARCUS = EXAMPLES / "marcus_banker_bb.json"
GOOD = EXAMPLES / "marcus_after_launch_good.json"
FLOP = EXAMPLES / "marcus_after_launch_flop.json"
BANKER = "The 4-Hour Banker Program"
FAST = ModelConfig(stability=False, surface=False)
DEMO = ModelConfig(stability=False, surface=False, ai_assisted=True)

# sha256 of the /run output (the server's serialization) at seed 42, recorded
# before the after-launch feature, with the new "after_launch" key removed.
FROZEN = {
    ("marcus_banker_bb.json", False): "9c6c84e31d4bbcb352322123d52ef818cdcc3c0d354df72edf604a2d77f79001",
    ("marcus_banker_bb.json", True): "3e36c00e123e931e17f3ae6c647d9e6220fa94e6ae420d03a93a1df335cad689",
    ("zero_audience.json", False): "d5cb6b38ee7eecbd5e9fc3615dfe95ed8bbc363f6cc836e9113384e090cea4c8",
}


def marcus_with(results, hours_per_week=None):
    raw = json.loads(MARCUS.read_text())
    raw["launch_results"] = results
    if hours_per_week is not None:
        raw["constraints"]["hours_per_week"] = hours_per_week
    return parse_profile(raw)


@pytest.mark.parametrize("name,ai_assisted", sorted(FROZEN))
def test_frozen_demo_outputs_are_byte_identical(name, ai_assisted):
    config = replace(priors.DEFAULT_CONFIG, ai_assisted=ai_assisted)
    report = run_model(load_profile(EXAMPLES / name), config, seed=42, include_calibration=True)
    assert list(report)[-1] == "after_launch" and report.pop("after_launch") is None
    payload = (json.dumps(report, indent=2) + "\n").encode("utf-8")
    assert hashlib.sha256(payload).hexdigest() == FROZEN[(name, ai_assisted)]


def test_good_launch_keeps_and_flop_pivots():
    good = run_model(load_profile(GOOD), DEMO, seed=42)["after_launch"]
    assert good["verdict"] == "keep" and good["switch_to"] is None
    assert good["continue"]["product"] == BANKER
    flop = run_model(load_profile(FLOP), DEMO, seed=42)["after_launch"]
    assert flop["verdict"] == "pivot" and flop["switch_to"] == "45-Minute Family Meal Prep system"
    assert flop["launched"][0]["p_rate_at_least_predicted"] < 0.01
    assert "Switching to 45-Minute Family Meal Prep system" in flop["reason"]
    # Same views: the flop's posterior sits far below the good launch's.
    assert flop["launched"][0]["posterior"]["mean"] < 0.5 * good["launched"][0]["posterior"]["mean"]


def test_flop_without_ai_assistance_keeps_because_nothing_fits_four_hours():
    flop = run_model(load_profile(FLOP), FAST, seed=42)["after_launch"]
    assert flop["remaining_hours"] == 4.0
    assert not any(alt["fits_remaining_hours"] for alt in flop["alternatives"])
    assert flop["verdict"] == "keep" and "no other product fits your remaining 4 hours" in flop["reason"]


def test_tiny_evidence_is_too_early():
    block = run_model(marcus_with([{"product": BANKER, "days": 3, "views": 200, "sales": 1}]), FAST, seed=42)[
        "after_launch"
    ]
    assert block["verdict"] == "too_early" and block["switch_to"] is None
    assert block["launched"][0]["weight_on_observed"] < 0.25
    assert "more views" in block["reason"]


def test_posterior_moves_toward_the_observed_rate_as_views_grow():
    predicted = None
    means, weights = [], []
    for views in (1_000, 10_000, 100_000, 1_000_000):
        sales = round(views * 1e-4)  # about half the predicted rate
        block = run_model(marcus_with([{"product": BANKER, "days": 7, "views": views, "sales": sales}]), FAST, seed=42)[
            "after_launch"
        ]
        row = block["launched"][0]
        predicted = row["predicted_rate"]
        means.append(row["posterior"]["mean"])
        weights.append(row["weight_on_observed"])
        low, high = row["posterior"]["interval"]
        assert low <= row["posterior"]["mean"] <= high
    assert predicted > 1e-4
    assert means == sorted(means, reverse=True) and abs(means[-1] - 1e-4) < abs(means[0] - 1e-4)
    assert weights == sorted(weights) and weights[-1] > 0.9


@pytest.mark.parametrize("hours_per_week", [3, 4, 5, 8, 20])
@pytest.mark.parametrize("ai_assisted", [False, True])
def test_a_pivot_never_names_a_product_that_does_not_fit(hours_per_week, ai_assisted):
    profile = marcus_with([{"product": BANKER, "days": 7, "views": 52_378, "sales": 0}], hours_per_week)
    config = ModelConfig(stability=False, surface=False, ai_assisted=ai_assisted)
    block = run_model(profile, config, seed=42)["after_launch"]
    rows = {row["product"]: row for row in block["alternatives"]}
    if block["verdict"] == "pivot":
        target = rows[block["switch_to"]]
        assert target["fits_remaining_hours"] and target["feasible"]
        assert target["build_hours"] <= block["remaining_hours"] + 1e-9
    else:
        assert block["switch_to"] is None
    assert block["remaining_hours"] == pytest.approx(max(0.0, hours_per_week * 4 - (8.4 if ai_assisted else 12.0)))


def test_validation_rejects_unknown_products_and_sales_above_views():
    with pytest.raises(ProfileError) as unknown:
        marcus_with([{"product": "The 5-Hour Banker Program", "days": 7, "views": 1000, "sales": 1}])
    assert any("is not one of candidate_products" in p for p in unknown.value.problems)
    with pytest.raises(ProfileError) as too_many:
        marcus_with([{"product": BANKER, "days": 7, "views": 10, "sales": 11}])
    assert any("cannot exceed" in p for p in too_many.value.problems)
    with pytest.raises(ProfileError) as bad:
        marcus_with([{"product": BANKER, "days": 31, "views": 10, "sales": 1.5}, {"product": BANKER, "days": 2, "views": 5, "sales": 0}])
    problems = " ".join(bad.value.problems)
    assert "days must be at most 30" in problems and "whole number" in problems and "appears twice" in problems


def test_no_launch_results_means_no_block_and_a_blank_list_is_none():
    assert run_model(load_profile(MARCUS), FAST, seed=42)["after_launch"] is None
    assert run_model(marcus_with([]), FAST, seed=42)["after_launch"] is None


def test_block_is_json_and_names_its_assumptions():
    report = run_model(load_profile(FLOP), DEMO, seed=42)
    block = report["after_launch"]
    assert json.loads(json.dumps(block)) == block
    assert block["creator_share"] == 0.45 and block["min_weight"] == 0.25
    assert len(block["assumptions"]) == 3
    assert "AFTER LAUNCH: PIVOT" in report["summary"]


def test_pivot_brief_only_on_a_pivot():
    flop = run_model(load_profile(FLOP), DEMO, seed=42)["after_launch"]
    brief = flop["pivot_brief"]
    assert brief["remaining_hours"] == flop["remaining_hours"] == 7.6
    assert brief["must_differ_from"] == {
        "type": "download",
        "price": 39.0,
        "target_segment": "Busy professionals who want to stay fit",
        "rule": "change at least one",
    }
    assert brief["idea"]["type"] == "download" and brief["idea"]["target_segment"] == "Busy professionals who want to stay fit"
    assert brief["brief"].startswith("Next idea: under 7.6 hours, ")
    assert brief["brief"].endswith("change the format, price or audience from The 4-Hour Banker Program.")
    # Marcus's reach and warm network keep even a $500 download above 50%: the ceiling is the top of the range.
    assert brief["max_price_for_50pct"] == 500.0 and "at any price up to $500" in brief["brief"]
    assert run_model(load_profile(GOOD), DEMO, seed=42)["after_launch"]["pivot_brief"] is None
    tiny = marcus_with([{"product": BANKER, "days": 3, "views": 200, "sales": 1}])
    assert run_model(tiny, FAST, seed=42)["after_launch"]["pivot_brief"] is None


def smaller_marcus_flop(reach_scale, views_scale=1.0):
    """Marcus with his post views scaled down and no warm network, after a flop on the predicted impressions."""
    raw = json.loads(MARCUS.read_text())
    raw.pop("warm_network", None)
    audience = raw["audience"]
    if audience.get("avg_views_per_post"):
        audience["avg_views_per_post"] *= reach_scale
    for post in audience.get("posts") or []:
        if post.get("views"):
            post["views"] *= reach_scale
    ticket = next(t for t in run_model(parse_profile(raw), DEMO, seed=42)["tickets"] if t["name"] == BANKER)
    views = round(ticket["channels"]["promo_impressions"] * views_scale)
    raw["launch_results"] = [{"product": BANKER, "days": 7, "views": views, "sales": 0}]
    return run_model(parse_profile(raw), DEMO, seed=42)["after_launch"]


def test_price_ceiling_inside_the_range_and_none_when_out_of_reach():
    block = smaller_marcus_flop(0.5)
    assert block["verdict"] == "pivot"
    ceiling = block["pivot_brief"]["max_price_for_50pct"]
    assert 5 < ceiling < 500 and ceiling == int(ceiling)
    assert ("priced at $%d or less" % ceiling) in block["pivot_brief"]["brief"]
    # A deeper flop (twice the views, still no sales) can only lower the ceiling.
    deeper = smaller_marcus_flop(0.5, views_scale=2.0)["pivot_brief"]["max_price_for_50pct"]
    assert deeper is None or deeper <= ceiling
    none = smaller_marcus_flop(0.2)["pivot_brief"]
    assert none["max_price_for_50pct"] is None and "even at $5" in none["brief"]


def test_a_candidate_added_after_launch_is_scored_with_the_revised_creator_rate():
    new = {"name": "Banker Meal Plan", "type": "download", "price": 29, "target_segment": "Busy professionals who want to stay fit",
           "fit_score": 0.6}

    def run(sales, config):
        raw = json.loads(FLOP.read_text())
        raw["candidate_products"].append(new)
        raw["launch_results"][0]["sales"] = sales
        report = run_model(parse_profile(raw), config, seed=42)
        row = next(r for r in report["after_launch"]["alternatives"] if r["product"] == new["name"])
        ticket = next(t for t in report["tickets"] if t["name"] == new["name"])
        launched = report["after_launch"]["launched"][0]
        return row, ticket, launched

    unpooled = replace(DEMO, after_launch_creator_share=0.0)
    for sales, direction in ((0, -1), (35, 1)):
        row, ticket, launched = run(sales, DEMO)
        # Evidence: rho x sales on rho x views x p_launched / p_new.
        p_new = ticket["conversion"]["posterior_mean"]
        assert row["evidence_sales"] == pytest.approx(0.45 * sales, abs=1e-3)
        assert row["evidence_views"] == pytest.approx(0.45 * 52_378 * launched["predicted_rate"] / p_new, rel=2e-3)
        # Against the same run with no pooling, expected sales move with the launch.
        alone, _, _ = run(sales, unpooled)
        assert alone["evidence_views"] == 0 and alone["evidence_sales"] == 0
        assert direction * (row["expected_sales"] - alone["expected_sales"]) > 0
