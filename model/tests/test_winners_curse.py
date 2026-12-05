"""Winner's curse correction: winners are re-simulated on independent draws."""

from __future__ import annotations

import numpy as np
import pytest

from model import load_profile, run_model
from model.priors import DEFAULT_CONFIG, ModelConfig
from model.simulate import (
    CONFIRMATION_RUN,
    metric_value,
    resimulate_winners,
    simulate_product,
    simulate_profile,
)

from .helpers import EXAMPLES, make_profile, product


def test_top_two_tickets_show_fresh_numbers_and_keep_the_selection_run():
    report = run_model(load_profile(EXAMPLES / "tiny_account.json"), seed=42)
    tickets = report["tickets"]
    assert [t["resimulated"] for t in tickets] == [True, True, False, False, False]
    for ticket in tickets[:2]:
        before = ticket["selection_run"]
        assert set(before) >= {"revenue", "p_at_least_one_sale", "expected_sales", "revenue_per_creator_hour"}
        assert before["revenue"] != ticket["revenue"], "fresh draws, so the numbers differ"
        assert abs(before["p_at_least_one_sale"] - ticket["p_at_least_one_sale"]) < 0.03
    for ticket in tickets[2:]:
        assert ticket["selection_run"] is None

    curse = report["winners_curse"]
    winner = tickets[0]
    assert curse["winner"] == winner["name"]
    assert curse["resimulated"] == [tickets[0]["name"], tickets[1]["name"]]
    assert curse["metric"] == "p_sale"
    assert curse["selection_estimate"] == pytest.approx(winner["selection_run"]["p_at_least_one_sale"], abs=1e-4)
    assert curse["resimulated_estimate"] == pytest.approx(winner["p_at_least_one_sale"], abs=1e-4)
    assert curse["change"] == pytest.approx(
        curse["resimulated_estimate"] - curse["selection_estimate"], abs=1e-6
    )
    assert "Smith and Winkler (2006)" in curse["reference"]
    assert "WINNER'S CURSE CHECK" in report["summary"]
    assert "in the selection run and" in report["summary"]


def test_confirmation_run_is_independent_of_the_selection_run_and_reproducible():
    profile = make_profile(followers=4_000, avg_views=900, products=[product("Kit"), product("Course", ptype="course")])
    ranked = simulate_profile(profile, DEFAULT_CONFIG, seed=9)
    fresh = resimulate_winners(profile, ranked, DEFAULT_CONFIG, seed=9)
    again = resimulate_winners(profile, ranked, DEFAULT_CONFIG, seed=9)
    assert set(fresh) == {"Kit", "Course"}
    for sim in ranked:
        confirmed = fresh[sim.product.name]
        assert not np.array_equal(sim.reach, confirmed.reach)
        assert abs(np.corrcoef(sim.reach, confirmed.reach)[0, 1]) < 0.05
        assert np.array_equal(confirmed.revenue, again[sim.product.name].revenue)
        direct = simulate_product(profile, sim.product, DEFAULT_CONFIG, seed=9, run=CONFIRMATION_RUN)
        assert np.array_equal(confirmed.revenue, direct.revenue)


def test_correction_can_be_switched_off_or_widened():
    profile = make_profile(products=[product("A"), product("B"), product("C")])
    off = run_model(profile, ModelConfig(resimulate_top_n=0), seed=1)
    assert off["winners_curse"] is None
    assert not any(t["resimulated"] for t in off["tickets"])
    assert "WINNER'S CURSE" not in off["summary"]
    wide = run_model(profile, ModelConfig(resimulate_top_n=3), seed=1)
    assert all(t["resimulated"] for t in wide["tickets"])


def test_infeasible_products_are_never_resimulated():
    profile = make_profile(calls=False, products=[product("Call", ptype="meeting"), product("Kit")])
    report = run_model(profile, seed=1)
    by_name = {t["name"]: t for t in report["tickets"]}
    assert by_name["Kit"]["resimulated"]
    assert not by_name["Call"]["resimulated"]


@pytest.mark.parametrize("metric", ["p_sale", "ev", "ev_per_hour", "sharpe"])
def test_resimulated_estimate_is_not_systematically_above_the_selection_estimate(metric):
    # Eight products that are identical in truth, estimated with few draws, so
    # the ranking is decided by noise alone: the textbook optimizer's curse.
    # The winner's selection estimate is the largest of eight noisy numbers and
    # is biased upward. Its fresh estimate must not be.
    candidates = [product("Kit %d" % i, segment="Segment %d" % i) for i in range(8)]
    profile = make_profile(followers=4_000, avg_views=250, std_views=150, products=candidates)
    # Creator heterogeneity off: with its heavy tail the sharpe metric from
    # 300 draws is biased against the 200,000-draw truth whoever wins, which is
    # a small-sample effect, not the selection effect tested here.
    config = ModelConfig(ranking_metric=metric, n_draws=300, ranking_near_tie=0.0, creator_heterogeneity=False)

    truth = metric_value(
        simulate_product(
            profile, profile.candidates[0], ModelConfig(n_draws=200_000, creator_heterogeneity=False), seed=999
        ),
        metric,
    )
    selected, confirmed = [], []
    for seed in range(60):
        ranked = simulate_profile(profile, config, seed)
        fresh = resimulate_winners(profile, ranked, config, seed)
        winner = ranked[0]
        selected.append(metric_value(winner, metric))
        confirmed.append(metric_value(fresh[winner.product.name], metric))
    selected, confirmed = np.array(selected), np.array(confirmed)
    difference = confirmed - selected
    standard_error = difference.std(ddof=1) / np.sqrt(len(difference))

    assert difference.mean() < 0, "on average the winner's estimate drops when re-simulated"
    assert difference.mean() < -2 * standard_error, "and the drop is not noise"
    assert selected.mean() > truth, "the selection estimate of the winner is biased upward"
    confirmed_error = confirmed.mean() - truth
    assert abs(confirmed_error) < 4 * confirmed.std(ddof=1) / np.sqrt(len(confirmed)), (
        "the fresh estimate is unbiased"
    )


def test_winner_does_not_gain_on_resimulation_at_full_draw_count():
    profile = load_profile(EXAMPLES / "tiny_account.json")
    changes = []
    for seed in range(25):
        ranked = simulate_profile(profile, DEFAULT_CONFIG, seed)
        fresh = resimulate_winners(profile, ranked, DEFAULT_CONFIG, seed)
        winner = ranked[0]
        changes.append(fresh[winner.product.name].p_sale - winner.p_sale)
    changes = np.array(changes)
    standard_error = changes.std(ddof=1) / np.sqrt(len(changes))
    assert changes.mean() < 2 * standard_error, "not systematically above the selection estimate"
    assert np.abs(changes).max() < 0.03, "at 10,000 draws the Monte Carlo part of the curse is small"
