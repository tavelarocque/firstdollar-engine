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


@pytest.mark.parametrize("viewers", [0, 400, 3_000, 50_000])
def test_weight_on_own_data_uses_m_equal_to_pseudo_sales_over_prior_rate(viewers):
    past = PastSales(count=viewers * 0.01, viewers=viewers) if viewers else None
    post = conversion_posterior(5_000, 67.0, 0.5, past, DEFAULT_CONFIG)
    m = 5.0 / post.prior_mean
    assert post.pseudo_sales == 5.0
    assert post.pseudo_viewers == pytest.approx(m)
    assert post.weight_on_own_data == pytest.approx(viewers / (viewers + m))


def test_posterior_mean_is_weighted_average_of_own_rate_and_prior():
    past = PastSales(count=60, viewers=6_000)
    post = conversion_posterior(5_000, 67.0, 0.5, past, DEFAULT_CONFIG)
    w = 6_000 / (6_000 + post.pseudo_viewers)
    assert post.weight_on_own_data == pytest.approx(w)
    assert post.mean == pytest.approx(w * 0.01 + (1 - w) * post.prior_mean)
    no_data = conversion_posterior(5_000, 67.0, 0.5, None, DEFAULT_CONFIG)
    assert no_data.mean == pytest.approx(no_data.prior_mean)
    assert no_data.alpha == pytest.approx(5.0), "the prior holds exactly 5 pseudo-sales"
    assert no_data.alpha + no_data.beta == pytest.approx(5.0 / no_data.prior_mean)


def test_prior_is_equally_informative_for_small_and_large_accounts():
    small = conversion_posterior(300, 67.0, 0.5, None, DEFAULT_CONFIG)
    large = conversion_posterior(300_000, 67.0, 0.5, None, DEFAULT_CONFIG)
    assert small.alpha == large.alpha == 5.0
    assert large.prior_mean < small.prior_mean / 5, "large accounts convert far less per view"
    assert large.pseudo_viewers > 5 * small.pseudo_viewers, "so their prior spans more viewers"

    def relative_spread(post):
        a, b = post.alpha, post.beta
        variance = a * b / ((a + b) ** 2 * (a + b + 1))
        return variance ** 0.5 / post.mean

    assert relative_spread(small) == pytest.approx(5 ** -0.5, rel=0.01)
    assert relative_spread(large) == pytest.approx(relative_spread(small), rel=0.01)

    # Same views-to-sales evidence in sales terms moves both accounts equally:
    # 5 own sales at the prior rate gives a weight of one half either way.
    for post, followers in ((small, 300), (large, 300_000)):
        viewers = 5.0 / post.prior_mean
        updated = conversion_posterior(
            followers, 67.0, 0.5, PastSales(count=5.0, viewers=viewers), DEFAULT_CONFIG
        )
        assert updated.weight_on_own_data == pytest.approx(0.5)

    # With equal expected sales, a small and a large account get the same
    # chance of a first sale. A prior sized in viewers would not do this.
    chances = []
    for followers, post in ((300, small), (300_000, large)):
        views = 1.5 / post.prior_mean / (6 * 0.6)
        profile = make_profile(followers=followers, avg_views=views, std_views=0.5 * views)
        chances.append(simulate_product(profile, profile.candidates[0], ModelConfig(format_conversion_multiplier={}, avg_per_sale={"download": 67.0}), seed=1).p_sale)
    assert chances[0] == pytest.approx(chances[1], abs=0.01)


def test_prior_strength_is_configurable():
    past = PastSales(count=10, viewers=1_000)
    default = conversion_posterior(5_000, 67.0, 0.5, past, DEFAULT_CONFIG)
    stronger = conversion_posterior(5_000, 67.0, 0.5, past, ModelConfig(prior_pseudo_sales=10.0))
    assert stronger.pseudo_viewers == pytest.approx(2 * default.pseudo_viewers)
    assert stronger.weight_on_own_data < default.weight_on_own_data
    assert stronger.alpha - stronger.own_sales == pytest.approx(10.0)


def test_prior_adjusts_for_price_and_fit():
    anchor = conversion_posterior(5_000, 67.0, 0.5, None, DEFAULT_CONFIG)
    assert anchor.price_factor == pytest.approx(1.0)
    assert anchor.fit_factor == pytest.approx(1.0)
    assert anchor.prior_mean == pytest.approx(anchor.base_conversion)
    pricey = conversion_posterior(5_000, 134.0, 0.5, None, DEFAULT_CONFIG)
    assert pricey.prior_mean == pytest.approx(anchor.prior_mean * 2 ** -0.6)
    assert conversion_posterior(5_000, 67.0, 0.0, None, DEFAULT_CONFIG).fit_factor == pytest.approx(0.5)
    assert conversion_posterior(5_000, 67.0, 1.0, None, DEFAULT_CONFIG).fit_factor == pytest.approx(1.5)


def test_past_sales_price_is_rescaled_with_the_same_price_multiplier():
    in_band = PastSales(count=40, viewers=4_000, avg_price=40.0)
    post = conversion_posterior(5_000, 80.0, 0.5, in_band, DEFAULT_CONFIG)
    assert post.own_sales == pytest.approx(40 * 2 ** -0.6), "twice the price, 0.66x the sales"

    very_cheap = PastSales(count=40, viewers=4_000, avg_price=5.0)
    post = conversion_posterior(5_000, 67.0, 0.5, very_cheap, DEFAULT_CONFIG)
    assert post.own_sales == pytest.approx(40 / 1.5), "the history's price effect is clipped too"


def test_price_multiplier_has_its_own_clip():
    from model.conversion import price_factor, raw_price_factor

    assert DEFAULT_CONFIG.price_multiplier_clip == (0.5, 1.5)
    assert float(raw_price_factor(5.0, DEFAULT_CONFIG)) == pytest.approx((5 / 67) ** -0.6)
    assert float(raw_price_factor(5.0, DEFAULT_CONFIG)) > 4.5
    for price in (1.0, 5.0, 15.0, 29.0, 34.0):
        assert float(price_factor(price, DEFAULT_CONFIG)) == pytest.approx(1.5)
    for price in (213.0, 500.0, 5_000.0):
        assert float(price_factor(price, DEFAULT_CONFIG)) == pytest.approx(0.5)
    for price in (35.0, 51.0, 67.0, 96.0, 191.0):
        assert float(price_factor(price, DEFAULT_CONFIG)) == pytest.approx((price / 67) ** -0.6)
    # The band is what Stan's per-sale averages cover: $33 (community) to $191 (meeting).
    assert float(raw_price_factor(33.0, DEFAULT_CONFIG)) == pytest.approx(1.53, abs=0.01)
    assert float(raw_price_factor(191.0, DEFAULT_CONFIG)) == pytest.approx(0.53, abs=0.01)

    wide = ModelConfig(price_multiplier_clip=(0.5, 2.0))
    assert float(price_factor(5.0, wide)) == pytest.approx(2.0)
    post = conversion_posterior(5_000, 5.0, 0.5, None, DEFAULT_CONFIG)
    assert post.price_factor == pytest.approx(1.5)
    assert post.price_factor_unclipped == pytest.approx((5 / 67) ** -0.6)


def price_variant(price, name="Kit", **kwargs):
    profile = make_profile(products=[product(name, price=price)], **kwargs)
    return simulate_product(profile, profile.candidates[0], DEFAULT_CONFIG, seed=42)


def test_chance_of_sale_plateaus_below_the_price_clip():
    sims = {price: price_variant(price) for price in (5, 9, 15, 29, 51, 79, 99)}
    plateau = sims[5].p_sale
    for price in (9, 15, 29):
        assert sims[price].p_sale == pytest.approx(plateau, abs=1e-12), "no reward for going cheaper"
    assert plateau > sims[51].p_sale > sims[79].p_sale > sims[99].p_sale
    revenue = [sims[price].revenue.mean() for price in (5, 9, 15, 29)]
    assert revenue == sorted(revenue), "on the plateau a lower price only costs revenue"
    assert sims[29].revenue.mean() == pytest.approx(sims[5].revenue.mean() * 29 / 5)


def test_five_dollar_version_cannot_beat_the_51_dollar_version_by_more_than_the_guard_allows():
    from model.simulate import rank_simulations

    cheap, full = price_variant(5), price_variant(51)
    # 1. The price clip bounds the edge: $5 gets x1.5, never the unclipped x4.7.
    assert cheap.posterior.price_factor == pytest.approx(1.5)
    assert cheap.posterior.prior_mean / full.posterior.prior_mean == pytest.approx(
        1.5 / (51 / 67) ** -0.6
    )
    edge = cheap.p_sale - full.p_sale
    most_the_clip_allows = price_variant(34).p_sale - full.p_sale
    assert 0 < edge <= most_the_clip_allows + 1e-12
    unclipped = ModelConfig(price_multiplier_clip=(1e-6, 1e6))
    profile = make_profile(products=[product("Kit", price=5)])
    assert simulate_product(profile, profile.candidates[0], unclipped, seed=42).p_sale - full.p_sale > 2 * edge

    # 2. The near-tie guard: when the edge is within 2 points, expected revenue decides.
    for followers, views in ((5_000, 1_000), (60_000, 30_000), (300, 60)):
        profile = make_profile(
            followers=followers,
            avg_views=views,
            products=[product("Kit at 5", price=5), product("Kit at 51", price=51)],
        )
        cheap_sim, full_sim = (
            simulate_product(profile, c, DEFAULT_CONFIG, seed=42) for c in profile.candidates
        )
        ranked = rank_simulations([cheap_sim, full_sim], DEFAULT_CONFIG)
        lead = cheap_sim.p_sale - full_sim.p_sale
        assert full_sim.expected_revenue > cheap_sim.expected_revenue
        if lead <= DEFAULT_CONFIG.ranking_near_tie:
            assert ranked[0].product.name == "Kit at 51", "inside the guard the $51 version wins"
        else:
            assert ranked[0].product.name == "Kit at 5"
            assert lead <= most_the_clip_allows + 0.05, "and the lead is never more than the clip allows"

    # 3. Among prices on the plateau the dearer one always ranks first.
    profile = make_profile(products=[product("Kit at 5", price=5), product("Kit at 29", price=29)])
    ranked = rank_simulations(
        [simulate_product(profile, c, DEFAULT_CONFIG, seed=42) for c in profile.candidates], DEFAULT_CONFIG
    )
    assert ranked[0].product.name == "Kit at 29"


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


NO_CLIP = ModelConfig(multiplier_clip=(1e-6, 1e6), fit_shrinkage=False)


def test_effective_reach_scales_with_segment_share_and_relevance():
    profile = make_profile(
        avg_views=1_000,
        products=[
            product("Neutral", segment="Segment A"),
            product("Broad", segment="Big segment"),
            product("Narrow", segment="Small segment"),
            product("Niche", segment="Tiny segment"),
            product("Unlisted", segment="Somebody else"),
        ],
    )
    sims = {c.name: simulate_product(profile, c, NO_CLIP, seed=1) for c in profile.candidates}
    audience_reach = 1_000 * 6 * 0.6
    assert NO_CLIP.segment_relevance_factor == 2.0
    assert sims["Neutral"].effective_reach_centre == pytest.approx(audience_reach * 0.5 * 2.0)
    assert sims["Broad"].effective_reach_centre == pytest.approx(audience_reach * 0.8 * 2.0)
    assert sims["Narrow"].effective_reach_centre == pytest.approx(audience_reach * 0.25 * 2.0)
    assert sims["Niche"].segment_share_used == 0.1, "a 2% segment is floored at 10%"
    assert sims["Niche"].effective_reach_centre == pytest.approx(audience_reach * 0.1 * 2.0)
    assert sims["Niche"].revenue.mean() > 0, "niche products are discounted, not zeroed"
    assert sims["Unlisted"].segment_multiplier == pytest.approx(1.0), "unknown share is neutral"
    assert any("Somebody else" in warning for warning in profile.warnings)
    assert sims["Broad"].p_sale > sims["Neutral"].p_sale > sims["Narrow"].p_sale > sims["Niche"].p_sale
    neutral = sims["Neutral"].posterior.prior_mean
    for name, multiplier in (("Broad", 1.6), ("Narrow", 0.5), ("Niche", 0.2), ("Unlisted", 1.0)):
        sim = sims[name]
        assert sim.posterior.segment_factor == pytest.approx(multiplier)
        assert sim.posterior.prior_mean == pytest.approx(neutral * multiplier)
        assert sim.reach_centre == pytest.approx(audience_reach), "everyone sees the posts"
        assert sim.sales.mean() == pytest.approx(
            sim.effective_reach_centre * sim.posterior.prior_mean / multiplier, rel=0.08
        )


def test_segment_settings_are_configurable():
    profile = make_profile(avg_views=1_000, products=[product("Niche", segment="Tiny segment")])
    config = ModelConfig(segment_relevance_factor=1.0, segment_share_floor=0.05, multiplier_clip=(1e-6, 1e6))
    sim = simulate_product(profile, profile.candidates[0], config, seed=1)
    assert sim.posterior.segment_factor == pytest.approx(0.05)
    assert sim.effective_reach_centre == pytest.approx(3_600 * 0.05)


def test_stacked_multipliers_are_clipped_to_the_configured_band():
    assert DEFAULT_CONFIG.multiplier_clip == (0.33, 3.0)
    assert DEFAULT_CONFIG.clipped_multipliers == ("fit", "format", "segment", "purchasing_power", "warm_network")
    base = conversion_posterior(5_000, 67.0, 0.5, None, DEFAULT_CONFIG)

    # Everything optimistic at once: fit 1.5 x download 1.422 x segment 2.0 = 4.27.
    high = conversion_posterior(5_000, 67.0, 1.0, None, DEFAULT_CONFIG, product_type="download", segment_factor=2.0)
    assert high.stacked_multiplier == pytest.approx(1.5 * 1.422 * 2.0)
    assert high.clip_factor == pytest.approx(3.0 / high.stacked_multiplier)
    assert high.prior_mean == pytest.approx(base.prior_mean * 3.0)

    # Everything pessimistic at once: fit 0.5 x membership 0.814 x segment 0.2 = 0.08.
    low = conversion_posterior(5_000, 67.0, 0.0, None, DEFAULT_CONFIG, product_type="membership", segment_factor=0.2)
    assert low.stacked_multiplier == pytest.approx(0.5 * 0.814 * 0.2)
    assert low.clip_factor > 1.0
    assert low.prior_mean == pytest.approx(base.prior_mean * 0.33)

    # Inside the band nothing happens.
    inside = conversion_posterior(5_000, 67.0, 0.8, None, DEFAULT_CONFIG, product_type="download", segment_factor=1.1)
    assert inside.clip_factor == pytest.approx(1.0)
    assert inside.prior_mean == pytest.approx(base.prior_mean * 1.3 * 1.422 * 1.1)


def test_price_sits_outside_the_stack_clip_by_default_and_can_be_included():
    stacked = conversion_posterior(5_000, 40.0, 1.0, None, DEFAULT_CONFIG, product_type="download", segment_factor=2.0)
    price = (40 / 67) ** -0.6
    assert stacked.clip_factor < 1.0
    assert stacked.prior_mean == pytest.approx(stacked.base_conversion * price * 3.0), "price multiplies on top"

    with_price = ModelConfig(clipped_multipliers=("price", "fit", "format", "segment"))
    capped = conversion_posterior(5_000, 40.0, 1.0, None, with_price, product_type="download", segment_factor=2.0)
    assert capped.prior_mean == pytest.approx(capped.base_conversion * 3.0)


def test_clip_band_is_configurable_and_flows_into_the_simulation():
    profile = make_profile(
        followers=5_000, avg_views=2_000, products=[product("Hit", fit=1.0, segment="Big segment")]
    )
    clipped = simulate_product(profile, profile.candidates[0], ModelConfig(fit_shrinkage=False), seed=2)
    free = simulate_product(profile, profile.candidates[0], NO_CLIP, seed=2)
    tight = simulate_product(
        profile, profile.candidates[0], ModelConfig(multiplier_clip=(0.8, 1.25), fit_shrinkage=False), seed=2
    )
    assert free.posterior.stacked_multiplier == pytest.approx(1.5 * 1.422 * 1.6)
    assert clipped.posterior.prior_mean == pytest.approx(free.posterior.prior_mean * 3.0 / (1.5 * 1.422 * 1.6))
    assert tight.posterior.prior_mean == pytest.approx(free.posterior.prior_mean * 1.25 / (1.5 * 1.422 * 1.6))
    assert free.sales.mean() > clipped.sales.mean() > tight.sales.mean()
    assert free.p_sale > clipped.p_sale > tight.p_sale


def test_format_multiplier_is_derived_from_stan_units_and_applied_to_the_prior():
    from model import priors

    units = priors.STAN_UNITS_SOLD_2025
    assert units == {"download": 2_200_000.0, "course": 300_000.0, "membership": 236_000.0}
    reference = (units["download"] * units["course"] * units["membership"]) ** (1 / 3)
    multipliers = priors.FORMAT_CONVERSION_MULTIPLIER
    for ptype, sold in units.items():
        assert multipliers[ptype] == pytest.approx((sold / reference) ** 0.25, abs=1e-3)
    assert multipliers["download"] > 1.0 > multipliers["course"] > multipliers["membership"]
    for ptype in ("meeting", "webinar", "community"):
        assert multipliers[ptype] == 1.0, "no unit data, so neutral"

    plain = conversion_posterior(5_000, 67.0, 0.5, None, DEFAULT_CONFIG)
    download = conversion_posterior(5_000, 67.0, 0.5, None, DEFAULT_CONFIG, product_type="download")
    assert plain.format_factor == 1.0
    assert download.format_factor == multipliers["download"]
    assert download.prior_mean == pytest.approx(plain.prior_mean * multipliers["download"])
    flat = ModelConfig(format_conversion_multiplier={})
    assert conversion_posterior(5_000, 67.0, 0.5, None, flat, product_type="download").prior_mean == pytest.approx(
        plain.prior_mean
    )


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
    # 2 h a week x 4 weeks = 8 h, at 1 h per call + 0.5 h prep: 5 bookings.
    assert meeting_capacity(profile.constraints, DEFAULT_CONFIG) == 5
    sim = simulate_product(profile, profile.candidates[0], DEFAULT_CONFIG, seed=5)
    assert sim.capacity == 5
    assert sim.sales.max() <= 5
    assert sim.revenue.max() <= 5 * 191.0
    assert sim.hours.max() <= 8.0 + 1e-9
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
    assert fan["p50"][15] >= 0.5 * fan["p50"][-1], "sales are front-loaded"
