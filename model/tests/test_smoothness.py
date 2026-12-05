"""No cliffs: the prior and the results move smoothly with follower count."""

from __future__ import annotations

import numpy as np
import pytest

from model import priors
from model.conversion import (
    base_conversion,
    conversion_posterior,
    revenue_anchor,
    tier_base_conversion,
    typical_reach,
)
from model.priors import DEFAULT_CONFIG, ModelConfig
from model.simulate import simulate_product

from .helpers import make_profile, product

STEPS = ModelConfig(interpolate_tiers=False)
MIDPOINTS = {"under_1k": 10 ** 2.5, "1k_10k": 10 ** 3.5, "10k_100k": 10 ** 4.5, "100k_plus": 10 ** 5.5}


def test_interpolation_hits_the_stan_figures_at_tier_midpoints():
    for tier, followers in MIDPOINTS.items():
        assert revenue_anchor(followers, DEFAULT_CONFIG) == pytest.approx(
            priors.STAN_TIER_MONTHLY_REVENUE[tier]
        )
        assert typical_reach(followers, DEFAULT_CONFIG) == pytest.approx(
            priors.TIER_TYPICAL_MONTHLY_REACH[tier]
        )
        assert base_conversion(followers, DEFAULT_CONFIG) == pytest.approx(
            tier_base_conversion(tier, DEFAULT_CONFIG)
        )


def test_values_are_held_flat_beyond_the_first_and_last_midpoints():
    assert base_conversion(50, DEFAULT_CONFIG) == pytest.approx(base_conversion(300, DEFAULT_CONFIG))
    assert revenue_anchor(0, DEFAULT_CONFIG) == pytest.approx(89.0)
    assert revenue_anchor(5_000_000, DEFAULT_CONFIG) == pytest.approx(1378.0)
    assert typical_reach(5_000_000, DEFAULT_CONFIG) == pytest.approx(
        priors.TIER_TYPICAL_MONTHLY_REACH["100k_plus"]
    )


def test_prior_is_monotone_in_followers_over_the_whole_range():
    followers = np.logspace(1.5, 6.5, 400)
    assert np.all(np.diff(revenue_anchor(followers, DEFAULT_CONFIG)) >= 0)
    assert np.all(np.diff(typical_reach(followers, DEFAULT_CONFIG)) >= 0)
    assert np.all(np.diff(base_conversion(followers, DEFAULT_CONFIG)) <= 0)


@pytest.mark.parametrize("boundary", [1_000, 10_000, 100_000])
def test_no_cliff_at_tier_boundaries(boundary):
    below, at, above = (
        float(base_conversion(f, DEFAULT_CONFIG)) for f in (boundary - 1, boundary, boundary + 1)
    )
    assert below > at > above, "monotone across the boundary"
    assert (below - above) / at < 0.005, "continuous: a 2-follower change barely moves the prior"

    step_below, step_above = (float(base_conversion(f, STEPS)) for f in (boundary - 1, boundary + 1))
    assert (step_below - step_above) / step_below > 0.3, "the step function has the cliff"


def test_step_function_is_still_available_and_matches_the_tier_table():
    for tier, followers in MIDPOINTS.items():
        assert base_conversion(followers, STEPS) == pytest.approx(tier_base_conversion(tier, STEPS))
    assert base_conversion(999, STEPS) == pytest.approx(tier_base_conversion("under_1k", STEPS))
    assert base_conversion(1_000, STEPS) == pytest.approx(tier_base_conversion("1k_10k", STEPS))


def run(followers: float, avg_views: float, config: ModelConfig = DEFAULT_CONFIG):
    profile = make_profile(followers=followers, avg_views=avg_views, products=[product("Kit")])
    return simulate_product(profile, profile.candidates[0], config, seed=21)


def analytic_revenue(sim) -> float:
    return sim.reach_centre * sim.posterior.mean * sim.price


def test_results_are_monotone_and_continuous_across_999_to_1001_followers():
    # Same posting performance, only the follower count moves across the boundary.
    fixed = [run(f, avg_views=200.0) for f in (999, 1_000, 1_001)]
    chance = [sim.p_sale for sim in fixed]
    expected = [analytic_revenue(sim) for sim in fixed]
    assert chance[0] >= chance[1] >= chance[2], "more followers at the same views: slightly lower prior"
    assert expected[0] > expected[1] > expected[2]
    assert chance[0] - chance[2] < 0.002
    assert (expected[0] - expected[2]) / expected[1] < 0.005
    simulated = [sim.revenue.mean() for sim in fixed]
    assert max(simulated) / min(simulated) < 1.03

    # Views grow in step with followers (20% view rate): results rise smoothly.
    growing = [run(f, avg_views=0.2 * f) for f in (999, 1_000, 1_001)]
    chance = [sim.p_sale for sim in growing]
    expected = [analytic_revenue(sim) for sim in growing]
    assert chance[0] <= chance[1] <= chance[2]
    assert expected[0] < expected[1] < expected[2]
    assert chance[2] - chance[0] < 0.002
    assert (expected[2] - expected[0]) / expected[1] < 0.005


def test_step_function_would_have_jumped_across_999_to_1001_followers():
    below, above = run(999, 200.0, STEPS), run(1_001, 200.0, STEPS)
    assert below.p_sale - above.p_sale > 0.05
    assert analytic_revenue(below) / analytic_revenue(above) > 1.5


def test_follower_slider_gives_a_smooth_monotone_curve():
    followers = np.unique(np.round(np.logspace(2, 6, 60)))
    chance = np.array([run(f, avg_views=0.15 * f).p_sale for f in followers])
    assert np.all(np.diff(chance) >= -1e-9), "chance of a first sale never falls as the account grows"
    assert np.max(np.abs(np.diff(chance))) < 0.06, "no jumps between neighbouring slider positions"


def test_posterior_reports_the_interpolated_ingredients():
    post = conversion_posterior(1_000, 67.0, 0.5, None, DEFAULT_CONFIG)
    assert post.tier == "1k_10k"
    assert 89.0 < post.revenue_anchor < 273.0
    assert post.base_conversion == pytest.approx(post.revenue_anchor / 67.0 / post.typical_reach)
