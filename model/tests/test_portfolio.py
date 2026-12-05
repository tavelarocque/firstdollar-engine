"""Correlated pair simulation, Sharpe-like ranking and the Kelly-style split."""

from __future__ import annotations

import numpy as np
import pytest

from model.portfolio import best_pair, evaluate_pair, kelly_time_split, rank_pairs, simulate_pair
from model.priors import DEFAULT_CONFIG, ModelConfig
from model.simulate import simulate_product, simulate_profile

from .helpers import make_profile, product


def big_profile(products):
    """An account large enough that reach, not Poisson noise, drives revenue."""
    return make_profile(
        followers=60_000,
        avg_views=30_000,
        std_views=24_000,
        hours_per_week=20,
        past_sales={"count": 900, "viewers": 300_000},
        products=products,
    )


def test_same_segment_products_share_reach_draws_and_are_correlated():
    profile = big_profile([product("Guide", segment="Segment A"), product("Course", ptype="course", segment="segment a")])
    sim_a = simulate_product(profile, profile.candidates[0], DEFAULT_CONFIG, seed=11)
    sim_b = simulate_product(profile, profile.candidates[1], DEFAULT_CONFIG, seed=11)
    assert np.array_equal(sim_a.reach, sim_b.reach)
    pair = evaluate_pair(sim_a, sim_b)
    assert pair.same_segment
    assert pair.correlation > 0.5


def test_different_segment_products_are_independent():
    profile = big_profile([product("Guide", segment="Segment A"), product("Course", ptype="course", segment="Segment B")])
    off = ModelConfig(creator_heterogeneity=False)
    sim_a = simulate_product(profile, profile.candidates[0], off, seed=11)
    sim_b = simulate_product(profile, profile.candidates[1], off, seed=11)
    assert not np.array_equal(sim_a.reach, sim_b.reach)
    pair = evaluate_pair(sim_a, sim_b)
    assert not pair.same_segment
    assert abs(pair.correlation) < 0.05
    # The creator multiplier is shared by all of a creator's products, so with
    # it on even different-segment products move together.
    on_a = simulate_product(profile, profile.candidates[0], DEFAULT_CONFIG, seed=11)
    on_b = simulate_product(profile, profile.candidates[1], DEFAULT_CONFIG, seed=11)
    assert np.array_equal(on_a.creator_z, on_b.creator_z)
    assert evaluate_pair(on_a, on_b).correlation > 0.05


def test_correlated_pair_is_riskier_than_independent_pair_with_same_mean():
    same = big_profile([product("Guide", segment="Segment A"), product("Course", ptype="course", segment="Segment A")])
    split = big_profile([product("Guide", segment="Segment A"), product("Course", ptype="course", segment="Segment B")])
    pair_same = simulate_pair(same, "Guide", "Course", seed=4)
    pair_split = simulate_pair(split, "Guide", "Course", seed=4)
    assert pair_same.mean == pytest.approx(pair_split.mean, rel=0.05)
    assert pair_same.std > pair_split.std
    assert pair_same.sharpe_like < pair_split.sharpe_like
    assert pair_same.p10 < pair_split.p10


def test_pair_totals_add_up():
    profile = big_profile([product("Guide"), product("Course", ptype="course")])
    sims = simulate_profile(profile, DEFAULT_CONFIG, seed=2)
    pair = evaluate_pair(sims[0], sims[1])
    assert pair.mean == pytest.approx(sims[0].revenue.mean() + sims[1].revenue.mean())
    assert pair.p10 <= pair.median <= pair.p90
    assert pair.creator_hours == pytest.approx(52.0), "a 12 h guide plus a 40 h course"
    assert pair.time_share_a + pair.time_share_b == pytest.approx(1.0)


def test_kelly_split_is_halved_and_capped():
    rng = np.random.default_rng(0)
    steady = rng.normal(10.0, 1.0, 20_000)
    noisy = rng.normal(10.0, 10.0, 20_000)
    share_a, share_b, full_a = kelly_time_split(steady, noisy)
    assert full_a > 0.98
    assert share_a == pytest.approx(0.7), "capped at 70%"
    assert share_b == pytest.approx(0.3)

    similar = rng.normal(10.0, 1.2, 20_000)
    share_a, share_b, full_a = kelly_time_split(steady, similar)
    assert 0.5 < full_a < 0.7
    assert share_a == pytest.approx(0.5 + 0.5 * (full_a - 0.5)), "half way from even to full"

    same_a, same_b, _ = kelly_time_split(steady, steady)
    assert same_a == pytest.approx(0.5)

    uncapped, _, _ = kelly_time_split(steady, noisy, ModelConfig(kelly_fraction=1.0, kelly_cap=1.0))
    assert uncapped > 0.98, "with no halving and no cap the full split is returned"


def test_best_pair_is_top_of_ranking_and_skips_infeasible_products():
    profile = make_profile(
        followers=60_000,
        avg_views=30_000,
        calls=False,
        products=[
            product("Guide"),
            product("Course", ptype="course", segment="Segment B"),
            product("Call", ptype="meeting"),
            product("Club", ptype="community", segment="Segment B"),
        ],
    )
    sims = simulate_profile(profile, DEFAULT_CONFIG, seed=8)
    pairs = rank_pairs(sims)
    assert len(pairs) == 3, "the infeasible meeting is left out"
    assert all("Call" not in (p.name_a, p.name_b) for p in pairs)
    assert [p.sharpe_like for p in pairs] == sorted((p.sharpe_like for p in pairs), reverse=True)
    assert best_pair(sims) == pairs[0]


def test_best_pair_is_none_with_a_single_product():
    sims = simulate_profile(make_profile(), DEFAULT_CONFIG, seed=1)
    assert best_pair(sims) is None
