"""After launch: keep, pivot or next product, from launch_results.

The verdict runs only when a profile has launch_results; the frozen demo
outputs must not move by a byte otherwise (apart from the new key, null).
"""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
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
# before the after-launch feature, with the new "referral" and "after_launch" keys removed.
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
    assert list(report)[-2:] == ["referral", "after_launch"]
    assert report.pop("after_launch") is None and report.pop("referral") is None
    payload = (json.dumps(report, indent=2) + "\n").encode("utf-8")
    assert hashlib.sha256(payload).hexdigest() == FROZEN[(name, ai_assisted)]


def test_good_launch_moves_to_the_next_product_and_flop_pivots():
    good = run_model(load_profile(GOOD), DEMO, seed=42)["after_launch"]
    assert good["verdict"] == "next_product" and good["switch_to"] == "45-Minute Family Meal Prep system"
    assert good["continue"]["product"] == BANKER and good["pivot_brief"] is None
    flop = run_model(load_profile(FLOP), DEMO, seed=42)["after_launch"]
    assert flop["verdict"] == "pivot" and flop["switch_to"] == "45-Minute Family Meal Prep system"
    assert flop["launched"][0]["p_rate_at_least_predicted"] < 0.01
    # A launch that sells as predicted keeps selling; a fresh launch of Meal Prep is ahead by more than 2 points.
    assert good["launched"][0]["p_rate_at_least_predicted"] > 0.1
    assert good["alternatives"][0]["p_first_sale_next_30"] > good["continue"]["p_first_sale_next_30"] + 0.02
    assert "sold about as predicted and keeps selling" in good["reason"]
    assert "Your next best hours: launch 45-Minute Family Meal Prep system to a fresh audience" in good["reason"]
    assert good["reason"].endswith("It fits your remaining 7.6 hours.")
    assert "Switching to 45-Minute Family Meal Prep system" in flop["reason"]
    # Same views: the flop's posterior sits far below the good launch's.
    assert flop["launched"][0]["posterior"]["mean"] < 0.5 * good["launched"][0]["posterior"]["mean"]


@pytest.mark.parametrize("example", [GOOD, FLOP])
def test_without_ai_assistance_both_keep_because_nothing_fits_four_hours(example):
    block = run_model(load_profile(example), FAST, seed=42)["after_launch"]
    assert block["remaining_hours"] == 4.0
    assert not any(alt["fits_remaining_hours"] for alt in block["alternatives"])
    assert block["verdict"] == "keep" and block["switch_to"] is None
    assert "no other product fits your remaining 4 hours" in block["reason"]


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
@pytest.mark.parametrize("sales", [0, 11])
def test_a_switch_never_names_a_product_that_does_not_fit(hours_per_week, ai_assisted, sales):
    profile = marcus_with([{"product": BANKER, "days": 7, "views": 52_378, "sales": sales}], hours_per_week)
    config = ModelConfig(stability=False, surface=False, ai_assisted=ai_assisted)
    block = run_model(profile, config, seed=42)["after_launch"]
    rows = {row["product"]: row for row in block["alternatives"]}
    assert block["verdict"] in ("keep", "pivot", "next_product")
    assert (block["pivot_brief"] is not None) == (block["verdict"] == "pivot")
    if block["verdict"] in ("pivot", "next_product"):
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
    assert block["creator_share"] == pytest.approx(0.92, abs=0.01) and block["min_weight"] == 0.25
    assert len(block["assumptions"]) == 4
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
    # Marcus's reach keeps a download above 50% up to where the calibrated price response stops (about $212).
    assert brief["max_price_searched"] == 212.0 and brief["max_price_for_50pct"] == 212.0
    assert "price is not what holds it back in the range the model covers (up to $212)" in brief["brief"]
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


def test_too_little_evidence_against_the_product_is_not_a_pivot():
    # 9 sales where about 11 were expected: below prediction, but the
    # predicted rate stays inside the 80% interval, so the product keeps
    # selling and the alternative is the next product. 8 sales crosses the
    # line into a pivot.
    def run(sales):
        return run_model(marcus_with([{"product": BANKER, "days": 7, "views": 52_378, "sales": sales}]), DEMO, seed=42)[
            "after_launch"
        ]

    block = run(9)
    assert block["launched"][0]["p_rate_at_least_predicted"] >= 0.1
    assert block["verdict"] == "next_product" and block["pivot_brief"] is None
    assert block["alternatives"][0]["p_first_sale_next_30"] > block["continue"]["p_first_sale_next_30"]
    below = run(8)
    assert below["launched"][0]["p_rate_at_least_predicted"] < 0.1 and below["verdict"] == "pivot"


def test_price_ceiling_inside_the_range_and_none_when_out_of_reach():
    block = smaller_marcus_flop(0.5)
    assert block["verdict"] == "pivot"
    ceiling = block["pivot_brief"]["max_price_for_50pct"]
    assert 5 < ceiling < 212 and ceiling == int(ceiling)
    assert ("priced at $%d or less" % ceiling) in block["pivot_brief"]["brief"]
    # A deeper flop (twice the views, still no sales) can only lower the ceiling.
    deeper = smaller_marcus_flop(0.5, views_scale=2.0)["pivot_brief"]["max_price_for_50pct"]
    assert deeper is None or deeper <= ceiling
    # A fifth of the reach and twice the predicted views with no sales: out of reach at any price.
    none = smaller_marcus_flop(0.2, views_scale=2.0)["pivot_brief"]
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
        rho = launched["creator_share"]
        assert row["evidence_sales"] == pytest.approx(rho * sales, abs=1e-3)
        assert row["evidence_views"] == pytest.approx(rho * 52_378 * launched["predicted_rate"] / p_new, rel=2e-3)
        # Against the same run with no pooling, expected sales move with the launch.
        alone, _, _ = run(sales, unpooled)
        assert alone["evidence_views"] == 0 and alone["evidence_sales"] == 0
        assert direction * (row["expected_sales"] - alone["expected_sales"]) > 0


def test_continue_after_a_zero_sale_launch_is_below_the_alternative():
    flop = run_model(load_profile(FLOP), DEMO, seed=42)["after_launch"]
    top = next(row for row in flop["alternatives"] if row["fits_remaining_hours"])
    assert flop["continue"]["p_first_sale_next_30"] < 0.6
    assert flop["continue"]["p_first_sale_next_30"] < top["p_first_sale_next_30"] - 0.25
    # Continuing reaches an audience that has seen the offer; the alternative gets fresh reach.
    assert flop["continue"]["reach_factor"] == priors.AFTER_LAUNCH_REPEAT_REACH and top["reach_factor"] == 1.0


def test_no_warm_sales_from_contacts_messaged_lowers_the_warm_rate():
    def launched(warm_sales):
        result = {"product": BANKER, "days": 7, "views": 52_378, "sales": warm_sales + 5, "warm_sent": 60,
                  "warm_sales": warm_sales}
        return run_model(marcus_with([result]), DEMO, seed=42)["after_launch"]

    none, some = launched(0), launched(6)
    warm = none["launched"][0]["warm"]
    assert warm["sent"] == 60 and not warm["sent_assumed"] and warm["sales"] == 0
    assert warm["posterior_rate"] < warm["predicted_rate"]
    assert some["launched"][0]["warm"]["posterior_rate"] > some["launched"][0]["warm"]["predicted_rate"]
    # Pooled at rho: the alternatives' outreach moves the same way, less far.
    meal = lambda block: next(r for r in block["alternatives"] if r["product"].startswith("45-Minute"))
    assert meal(none)["warm_factor"] < meal(some)["warm_factor"]
    k = priors.PRIOR_PSEUDO_SALES
    own = warm["posterior_rate"] / warm["predicted_rate"]
    assert own == pytest.approx(k / (k + warm["expected_sales"]), rel=2e-3)
    rho = none["launched"][0]["creator_share"]
    reask_and_pool = (k / (k + rho * warm["expected_sales"])) * priors.AFTER_LAUNCH_REASK_FACTOR
    assert meal(none)["warm_factor"] == pytest.approx(reask_and_pool, rel=2e-3)


def test_continue_gets_no_fresh_warm_sales_from_contacts_already_messaged():
    flop = run_model(load_profile(FLOP), DEMO, seed=42)["after_launch"]
    assert flop["launched"][0]["warm"]["sent_assumed"] and flop["launched"][0]["warm"]["sent"] == 60
    assert flop["continue"]["warm_factor"] == 0 and flop["continue"]["warm_expected_sales"] == 0
    # Half the contacts messaged: continuing can still ask the other half.
    half = run_model(marcus_with([{"product": BANKER, "days": 7, "views": 52_378, "sales": 0, "warm_sent": 30}]),
                     DEMO, seed=42)["after_launch"]
    assert half["continue"]["warm_expected_sales"] > 0
    assert any(row["warm_factor"] > 0 for row in flop["alternatives"])


def test_warm_fields_are_validated():
    with pytest.raises(ProfileError) as bad:
        marcus_with([{"product": BANKER, "days": 7, "views": 1000, "sales": 2, "warm_sent": 61, "warm_sales": 3}])
    problems = " ".join(bad.value.problems)
    assert "cannot exceed warm_network.reachable_contacts" in problems and "warm_sales (3) cannot exceed" in problems
    raw = json.loads(MARCUS.read_text())
    raw.pop("warm_network")
    raw["launch_results"] = [{"product": BANKER, "days": 7, "views": 1000, "sales": 0, "warm_sent": 5}]
    with pytest.raises(ProfileError) as none:
        parse_profile(raw)
    assert any("need warm_network" in p for p in none.value.problems)


def test_creator_share_is_the_prior_variance_split():
    from model.after_launch import prior_creator_share
    from model.simulate import simulate_profile

    profile = load_profile(FLOP)
    sim = next(s for s in simulate_profile(profile, DEMO, 42) if s.product.name == BANKER)
    c = sim.post_sales_rate / sim.reach
    expected = sim.creator_sigma ** 2 / (sim.creator_sigma ** 2 + np.var(np.log(c)))
    assert prior_creator_share(c, sim.creator_sigma) == pytest.approx(expected)
    block = run_model(profile, DEMO, seed=42)["after_launch"]
    assert block["creator_share"] == block["launched"][0]["creator_share"] == pytest.approx(expected, abs=1e-4)
    # About 0.92 for Marcus (sigma_H 1.6 against a product spread of about 0.23 in log variance).
    assert 0.88 < block["creator_share"] < 0.95
    assert "share of the variance" in block["assumptions"][0] and "0.45" in block["assumptions"][0]
    assert priors.REAL_WORLD_CREATOR_SHARE == 0.45
    # A fixed share still overrides it (for sensitivity checks), and no heterogeneity means no creator share.
    fixed = run_model(profile, replace(DEMO, after_launch_creator_share=0.45), seed=42)["after_launch"]
    assert fixed["creator_share"] == 0.45 and "fixed by configuration" in fixed["assumptions"][0]
    flat = run_model(profile, replace(DEMO, creator_heterogeneity=False), seed=42)["after_launch"]
    assert flat["creator_share"] == 0.0


def test_chance_at_least_predicted_includes_the_creator_multiplier():
    from model.after_launch import full_posterior

    rng = np.random.default_rng(7)
    c = rng.beta(5, 5 / 2e-4 - 5, 4000)
    sigma, predicted = 1.6, float(c.mean())
    # No data: the prior chance c x H >= its mean, about P(H >= 1) = 1 - Phi(sigma / 2) = 0.21 for sigma 1.6.
    prior = full_posterior(c, sigma, 1e-6, 0, predicted, 0.8)
    assert prior["p_at_least_predicted"] == pytest.approx(0.21, abs=0.03)
    # Against Monte Carlo: draw c and H, then sales, and keep the draws that match the data.
    n = 3_000_000
    cc = rng.choice(c, n)
    h = np.exp(-0.5 * sigma ** 2 + sigma * rng.standard_normal(n))
    for views, sales in ((52_378, 0), (52_378, 11), (5_000, 1)):
        keep = rng.poisson(views * cc * h) == sales
        truth = float(np.mean(cc[keep] * h[keep] >= predicted))
        got = full_posterior(c, sigma, views, sales, predicted, 0.8)
        assert got["p_at_least_predicted"] == pytest.approx(truth, abs=0.02)
        assert got["interval"][0] <= got["mean"] <= got["interval"][1]
    # The engine reports it: a flop leaves almost no chance, a launch on prediction well under one half,
    # since most creators convert below the average prediction.
    good = run_model(load_profile(GOOD), DEMO, seed=42)["after_launch"]["launched"][0]
    assert 0.2 < good["p_rate_at_least_predicted"] < 0.5
    assert good["posterior_with_creator"]["interval_level"] == 0.8


def test_within_the_near_tie_band_the_product_is_kept():
    # Fix the alternatives' chance against continuing: within 2 points, keep; beyond, next product or pivot.
    from model import after_launch as al

    original = al.simulate_product

    def run(shift, sales):
        result = [{"product": BANKER, "days": 7, "views": 52_378, "sales": sales}]
        lead = run_model(marcus_with(result), DEMO, seed=42)["after_launch"]["continue"]["p_first_sale_next_30"]

        def patched(*args, **kwargs):
            sim = original(*args, **kwargs)
            if kwargs.get("run") == al.AFTER_LAUNCH_RUN and sim.product.name != BANKER and "reach_factor" in kwargs:
                sim.p_sale = lead + shift
            return sim

        al.simulate_product = patched
        try:
            return run_model(marcus_with(result), DEMO, seed=42)["after_launch"]
        finally:
            al.simulate_product = original

    near = run(0.015, 11)
    assert near["verdict"] == "keep" and near["switch_to"] is None and "too close to switch" in near["reason"]
    assert run(0.03, 11)["verdict"] == "next_product"
    assert run(0.015, 0)["verdict"] == "keep"
    assert run(0.03, 0)["verdict"] == "pivot"
