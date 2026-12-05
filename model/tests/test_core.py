"""Profile loading, conversion shrinkage and the single-product Monte Carlo."""

from __future__ import annotations

import numpy as np
import pytest

from model.conversion import conversion_posterior, shrinkage_weight, tier_for_followers
from model.priors import DEFAULT_CONFIG, ModelConfig
from model.profile import PastSales, ProfileError, load_profile, parse_profile
from model.simulate import meeting_capacity, reach_sigma, simulate_product, simulate_profile

from .helpers import EXAMPLES, make_profile, product


def test_tiny_example_loads():
    profile = load_profile(EXAMPLES / "tiny_account.json")
    assert profile.audience.followers == 312
    assert len(profile.candidates) == 5
    assert tier_for_followers(profile.audience.followers) == "under_1k"
    assert profile.segment_share("night-shift  NURSES") == 0.55


def test_placeholder_profile_lists_what_is_missing():
    try:
        load_profile(EXAMPLES / "tave_real.json")
    except ProfileError as exc:
        if not any("null" in problem for problem in exc.problems):
            raise
    else:
        return  # the real numbers have been filled in and the profile is valid

    template = {
        "constraints": {"hours_per_week": None, "calls": None, "income_target": None},
        "audience": {"platform": "instagram", "followers": None, "avg_views_per_post": None},
        "past_sales": {"count": None, "viewers": None, "avg_price": None},
        "candidate_products": [{"name": "TODO", "type": "download", "fit_score": None}],
    }
    with pytest.raises(ProfileError) as excinfo:
        parse_profile(template)
    text = "\n".join(excinfo.value.problems)
    for needed in (
        "audience.followers",
        "audience.avg_views_per_post",
        "constraints.hours_per_week",
        "constraints.calls",
        "candidate_products[0].fit_score",
    ):
        assert needed in text


def test_bad_product_type_and_fit_are_reported_together():
    with pytest.raises(ProfileError) as excinfo:
        parse_profile(
            {
                "constraints": {"hours_per_week": 5, "calls": True},
                "audience": {"followers": 100, "avg_views_per_post": 50},
                "candidate_products": [
                    {"name": "X", "type": "podcast", "fit_score": 0.5},
                    {"name": "Y", "type": "course", "fit_score": 1.5},
                ],
            }
        )
    assert len(excinfo.value.problems) == 2


def test_product_type_aliases():
    profile = make_profile(products=[product("Call", ptype="1:1 call"), product("Kit", ptype="Digital Download")])
    assert [c.type for c in profile.candidates] == ["meeting", "download"]


def test_tier_boundaries():
    assert tier_for_followers(0) == "under_1k"
    assert tier_for_followers(999) == "under_1k"
    assert tier_for_followers(1_000) == "1k_10k"
    assert tier_for_followers(10_000) == "10k_100k"
    assert tier_for_followers(100_000) == "100k_plus"
    assert tier_for_followers(5_000_000) == "100k_plus"


@pytest.mark.parametrize("viewers, expected", [(0, 0.0), (500, 0.2), (2_000, 0.5), (18_000, 0.9)])
def test_shrinkage_weight_is_n_over_n_plus_m(viewers, expected):
    assert shrinkage_weight(viewers, 2_000) == pytest.approx(expected)
    past = PastSales(count=viewers * 0.01, viewers=viewers) if viewers else None
    post = conversion_posterior(5_000, 67.0, 0.5, past, DEFAULT_CONFIG)
    assert post.weight_on_own_data == pytest.approx(expected)


def test_posterior_mean_is_weighted_average_of_own_rate_and_prior():
    past = PastSales(count=60, viewers=6_000)
    post = conversion_posterior(5_000, 67.0, 0.5, past, DEFAULT_CONFIG)
    w = 6_000 / 8_000
    assert post.weight_on_own_data == pytest.approx(w)
    assert post.mean == pytest.approx(w * 0.01 + (1 - w) * post.prior_mean)
    no_data = conversion_posterior(5_000, 67.0, 0.5, None, DEFAULT_CONFIG)
    assert no_data.mean == pytest.approx(no_data.prior_mean)
    assert no_data.alpha + no_data.beta == pytest.approx(2_000)


def test_shrinkage_m_is_configurable():
    past = PastSales(count=10, viewers=1_000)
    post = conversion_posterior(5_000, 67.0, 0.5, past, ModelConfig(shrinkage_pseudo_viewers=1_000))
    assert post.weight_on_own_data == pytest.approx(0.5)


def test_prior_adjusts_for_price_and_fit():
    anchor = conversion_posterior(5_000, 67.0, 0.5, None, DEFAULT_CONFIG)
    assert anchor.price_factor == pytest.approx(1.0)
    assert anchor.fit_factor == pytest.approx(1.0)
    assert anchor.prior_mean == pytest.approx(anchor.tier_base)
    pricey = conversion_posterior(5_000, 134.0, 0.5, None, DEFAULT_CONFIG)
    assert pricey.prior_mean == pytest.approx(anchor.prior_mean * 2 ** -0.6)
    assert conversion_posterior(5_000, 67.0, 0.0, None, DEFAULT_CONFIG).fit_factor == pytest.approx(0.5)
    assert conversion_posterior(5_000, 67.0, 1.0, None, DEFAULT_CONFIG).fit_factor == pytest.approx(1.5)


def test_past_sales_price_is_rescaled_with_the_same_elasticity():
    cheap_history = PastSales(count=40, viewers=4_000, avg_price=67.0 / 4)
    post = conversion_posterior(5_000, 67.0, 0.5, cheap_history, DEFAULT_CONFIG)
    assert post.own_sales == pytest.approx(40 * 4 ** -0.6)


def test_reach_sigma_uses_view_variability_with_fallback():
    assert reach_sigma(make_profile(std_views=None).audience, DEFAULT_CONFIG) == 0.5
    sigma = reach_sigma(make_profile(avg_views=1_000, std_views=1_000).audience, DEFAULT_CONFIG)
    assert sigma == pytest.approx(np.sqrt(np.log(2.0)))
    steadier = reach_sigma(
        make_profile(avg_views=1_000, std_views=1_000).audience,
        ModelConfig(promo_view_correlation=0.0),
    )
    assert steadier < sigma


def test_reach_is_centred_on_views_times_promotions_times_overlap():
    profile = make_profile(avg_views=1_000, std_views=400)
    sim = simulate_product(profile, profile.candidates[0], DEFAULT_CONFIG, seed=1)
    assert sim.reach_centre == pytest.approx(1_000 * 6 * 0.6)
    assert sim.reach.mean() == pytest.approx(sim.reach_centre, rel=0.02)


def test_simulated_mean_matches_reach_times_conversion_times_price():
    profile = make_profile(followers=50_000, avg_views=20_000)
    sim = simulate_product(profile, profile.candidates[0], DEFAULT_CONFIG, seed=3)
    expected = sim.reach_centre * sim.posterior.mean * sim.price
    assert sim.revenue.mean() == pytest.approx(expected, rel=0.06)


def test_same_seed_reproduces_and_different_seed_differs():
    profile = load_profile(EXAMPLES / "tiny_account.json")
    first = simulate_profile(profile, DEFAULT_CONFIG, seed=42)
    second = simulate_profile(profile, DEFAULT_CONFIG, seed=42)
    other = simulate_profile(profile, DEFAULT_CONFIG, seed=43)
    for a, b in zip(first, second):
        assert a.product.name == b.product.name
        assert np.array_equal(a.revenue, b.revenue)
        assert a.fan_chart == b.fan_chart
    assert any(not np.array_equal(a.revenue, b.revenue) for a, b in zip(first, other))


def test_product_draws_do_not_depend_on_other_products():
    alone = make_profile(products=[product("Guide")])
    crowded = make_profile(products=[product("Other", ptype="course"), product("Guide")])
    sim_alone = simulate_product(alone, alone.candidates[0], DEFAULT_CONFIG, seed=9)
    sim_crowded = simulate_product(crowded, crowded.candidates[1], DEFAULT_CONFIG, seed=9)
    assert np.array_equal(sim_alone.revenue, sim_crowded.revenue)


def test_meeting_sales_never_exceed_capacity():
    profile = make_profile(
        followers=200_000, avg_views=80_000, hours_per_week=2, products=[product("Call", ptype="meeting")]
    )
    assert meeting_capacity(profile.constraints, DEFAULT_CONFIG) == 8
    sim = simulate_product(profile, profile.candidates[0], DEFAULT_CONFIG, seed=5)
    assert sim.capacity == 8
    assert sim.sales.max() <= 8
    assert sim.revenue.max() <= 8 * 191.0
    assert sim.uncapped_sales.max() > 8, "the cap should actually bind in this scenario"
    assert max(sim.fan_chart["p90"]) <= 8 * 191.0


def test_meeting_is_infeasible_when_calls_are_off():
    profile = make_profile(calls=False, products=[product("Call", ptype="meeting")])
    sim = simulate_product(profile, profile.candidates[0], DEFAULT_CONFIG, seed=5)
    assert not sim.feasible
    assert sim.revenue.max() == 0
    assert sim.notes


def test_non_meeting_products_have_no_cap():
    profile = make_profile(hours_per_week=1, products=[product("Guide")])
    sim = simulate_product(profile, profile.candidates[0], DEFAULT_CONFIG, seed=5)
    assert sim.capacity is None
    assert np.array_equal(sim.sales, sim.uncapped_sales)


def test_fan_chart_shape_and_consistency_with_totals():
    profile = make_profile(followers=50_000, avg_views=20_000)
    sim = simulate_product(profile, profile.candidates[0], DEFAULT_CONFIG, seed=7)
    fan = sim.fan_chart
    assert fan["day"] == list(range(31))
    assert fan["p10"][0] == fan["p50"][0] == fan["p90"][0] == 0.0
    for key in ("p10", "p50", "p90"):
        assert all(b >= a for a, b in zip(fan[key], fan[key][1:])), "cumulative must not fall"
    assert all(lo <= mid <= hi for lo, mid, hi in zip(fan["p10"], fan["p50"], fan["p90"]))
    assert fan["p50"][-1] == pytest.approx(np.percentile(sim.revenue, 50))
    assert fan["p90"][-1] == pytest.approx(np.percentile(sim.revenue, 90))
    assert fan["p50"][15] > 0.5 * fan["p50"][-1], "sales are front-loaded"
