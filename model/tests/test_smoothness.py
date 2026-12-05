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
    typical_views_per_post,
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
            priors.TIER_TYPICAL_MONTHLY_REACH[tier], rel=1e-4
        )
        assert base_conversion(followers, DEFAULT_CONFIG) == pytest.approx(
            tier_base_conversion(tier, DEFAULT_CONFIG)
        )


def test_stan_figures_are_held_flat_beyond_the_first_and_last_midpoints():
    assert revenue_anchor(0, DEFAULT_CONFIG) == pytest.approx(89.0)
    assert revenue_anchor(5_000_000, DEFAULT_CONFIG) == pytest.approx(1378.0)


def test_typical_views_follow_the_younIverse_power_law():
    assert DEFAULT_CONFIG.reach_follower_elasticity == 0.71
    assert DEFAULT_CONFIG.reach_ref_followers == 31_623.0
    assert DEFAULT_CONFIG.reach_ref_views_per_follower == 1.0
    assert typical_views_per_post(31_623, DEFAULT_CONFIG) == pytest.approx(31_623.0)
    for followers in (1_000, 10_000, 100_000, 1_000_000):
        assert typical_views_per_post(followers, DEFAULT_CONFIG) == pytest.approx(
            31_623.0 * (followers / 31_623.0) ** 0.71
        )
        assert typical_reach(followers, DEFAULT_CONFIG) == pytest.approx(
            typical_views_per_post(followers, DEFAULT_CONFIG) * 6 * 0.6
        )
    assert typical_reach(10_000, ModelConfig(planned_promotions=12)) == pytest.approx(
        typical_reach(10_000, DEFAULT_CONFIG)
    ), "the typical reach does not move with one run's promotion plan"


def test_typical_reach_keeps_increasing_above_one_million_followers():
    followers = np.array([1e6, 2e6, 5e6, 1e7, 3e7, 1e8])
    reach = typical_reach(followers, DEFAULT_CONFIG)
    assert np.all(np.diff(reach) > 0), "no cap at the top"
    assert reach[3] / reach[0] == pytest.approx(10 ** 0.71), "ten times the followers, 10 ^ 0.71 the reach"


def test_views_per_follower_decline_smoothly_with_size():
    followers = np.logspace(2, 8, 601)
    per_follower = typical_views_per_post(followers, DEFAULT_CONFIG) / followers
    assert np.all(np.diff(per_follower) < 0), "views per follower fall as accounts grow"
    slope = np.diff(np.log(per_follower)) / np.diff(np.log(followers))
    assert slope == pytest.approx(np.full_like(slope, 0.71 - 1.0)), "the same elasticity at every size"
    above = followers > 316_228
    assert np.all(slope[above[1:]] > -0.5), "no 1 / followers cliff above the last tier midpoint"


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
    assert abs(step_below - step_above) / min(step_below, step_above) > 0.3, "the step function has the cliff"


def test_step_function_is_still_available_and_matches_the_tier_table():
    from model.conversion import conversion_adjustment

    for tier, followers in MIDPOINTS.items():
        assert base_conversion(followers, STEPS) == pytest.approx(tier_base_conversion(tier, STEPS))
    # In step mode the Stan figure and the adjustment are flat inside a tier;
    # the reach curve stays smooth.
    assert revenue_anchor(999, STEPS) == 89.0 and revenue_anchor(1_000, STEPS) == 273.0
    assert conversion_adjustment(999, STEPS) == priors.TIER_CONVERSION_ADJUSTMENT["under_1k"]
    assert conversion_adjustment(1_000, STEPS) == priors.TIER_CONVERSION_ADJUSTMENT["1k_10k"]
    assert typical_reach(999, STEPS) == pytest.approx(typical_reach(999, DEFAULT_CONFIG))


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
    assert abs(below.p_sale - above.p_sale) > 0.05
    ratio = analytic_revenue(below) / analytic_revenue(above)
    assert max(ratio, 1 / ratio) > 1.5


def test_follower_slider_gives_a_smooth_monotone_curve():
    followers = np.unique(np.round(np.logspace(2, 6, 60)))
    chance = np.array([run(f, avg_views=0.15 * f).p_sale for f in followers])
    assert np.all(np.diff(chance) >= -1e-9), "chance of a first sale never falls as the account grows"
    assert np.max(np.abs(np.diff(chance))) < 0.06, "no jumps between neighbouring slider positions"


def test_posterior_reports_the_interpolated_ingredients():
    post = conversion_posterior(1_000, 67.0, 0.5, None, DEFAULT_CONFIG)
    assert post.tier == "1k_10k"
    assert 89.0 < post.revenue_anchor < 273.0
    assert post.base_conversion == pytest.approx(
        post.revenue_anchor / 67.0 / post.typical_reach * post.conversion_adjustment
    )
    low, high = sorted(DEFAULT_CONFIG.tier_conversion_adjustment[t] for t in ("under_1k", "1k_10k"))
    assert low < post.conversion_adjustment < high
