"""Warm network: warm conversion multiplier and the direct outreach channel."""

from __future__ import annotations

from typing import Any, Dict, Optional

import pytest

from model.priors import DEFAULT_CONFIG, ModelConfig
from model.profile import ProfileError, parse_profile
from model.report import run_model
from model.simulate import outreach_scales, simulate_product, simulate_profile
from model.warm import outreach_expected_sales, outreach_rate, warm_conversion_factor, warm_effect, weighted_contacts

from .helpers import product


def profile_dict(warm: Optional[Dict[str, Any]] = None, calls: bool = True) -> Dict[str, Any]:
    data: Dict[str, Any] = {
        "constraints": {"hours_per_week": 10, "calls": calls},
        "audience": {"platform": "instagram", "followers": 5_000, "avg_views_per_post": 1_000,
                     "std_views_per_post": 500, "segments": [{"name": "Segment A", "share": 0.5}]},
        "candidate_products": [product("Guide", fit=0.6), product("Call", ptype="meeting", fit=0.6)],
    }
    if warm is not None:
        data["warm_network"] = warm
    return data


WARM = {"known_personally_share": 0.18, "reachable_contacts": 60, "source": "interview"}


def test_settings_and_formula():
    assert DEFAULT_CONFIG.warm_conversion_multiplier == 1.25
    assert (DEFAULT_CONFIG.outreach_rate_low_price, DEFAULT_CONFIG.outreach_rate_high_price) == (0.05, 0.025)
    assert DEFAULT_CONFIG.outreach_rate_call == 0.02
    assert "warm_network" in DEFAULT_CONFIG.clipped_multipliers
    profile = parse_profile(profile_dict(WARM))
    assert profile.warm_network.known_personally_share == 0.18
    assert profile.warm_network.reachable_contacts == 60 and profile.warm_network.source == "interview"
    assert warm_conversion_factor(profile, DEFAULT_CONFIG) == pytest.approx(0.82 + 0.18 * 1.25)
    assert outreach_expected_sales(profile, DEFAULT_CONFIG, 19.0, "download") == pytest.approx(60 * 0.05)
    assert outreach_expected_sales(profile, DEFAULT_CONFIG, 149.0, "course") == pytest.approx(60 * 0.025)
    assert outreach_expected_sales(profile, DEFAULT_CONFIG, 150.0, "meeting") == pytest.approx(60 * 0.02)

    none = parse_profile(profile_dict())
    assert warm_effect(none, DEFAULT_CONFIG) is None
    assert warm_conversion_factor(none, DEFAULT_CONFIG) == 1.0 and outreach_expected_sales(none, DEFAULT_CONFIG) == 0.0

    off = ModelConfig(warm_network=False)
    assert warm_conversion_factor(profile, off) == 1.0 and outreach_expected_sales(profile, off) == 0.0


def test_bad_warm_network_fields_are_reported():
    for warm, message in (
        ({"known_personally_share": 18, "reachable_contacts": 60}, "warm_network.known_personally_share must be at most 1"),
        ({"known_personally_share": 0.2, "reachable_contacts": 6.5}, "warm_network.reachable_contacts must be a whole number"),
        ({"known_personally_share": 0.2}, "warm_network.reachable_contacts is missing"),
        ({"known_personally_share": 0.2, "reachable_contacts": 10, "close_contacts": 8, "acquaintance_contacts": 5},
         "is more than reachable_contacts"),
        ("lots", "warm_network must be an object or null"),
    ):
        with pytest.raises(ProfileError) as error:
            parse_profile(profile_dict(warm))
        assert message in "\n".join(error.value.problems)


def test_warm_share_raises_conversion_and_outreach_adds_sales():
    config = ModelConfig(n_draws=4_000)
    cold = parse_profile(profile_dict())
    only_warm_share = parse_profile(profile_dict({"known_personally_share": 0.4, "reachable_contacts": 0}))
    both = parse_profile(profile_dict(WARM))
    guide = cold.candidates[0]
    a = simulate_product(cold, guide, config, seed=3)
    b = simulate_product(only_warm_share, guide, config, seed=3)
    c = simulate_product(both, guide, config, seed=3)
    assert b.posterior.warm_network_factor == pytest.approx(1.1)
    assert b.posterior.prior_mean == pytest.approx(1.1 * a.posterior.prior_mean, rel=1e-9)
    flat = 60 * outreach_rate(c.price, "download")
    assert b.outreach_expected_sales == 0.0 and c.outreach_expected_sales == pytest.approx(flat)
    assert b.p_sale > a.p_sale and b.sales.mean() > a.sales.mean()
    extra = c.sales.mean() - simulate_product(
        parse_profile(profile_dict({"known_personally_share": 0.18, "reachable_contacts": 0})), guide, config, seed=3
    ).sales.mean()
    assert extra == pytest.approx(flat, rel=0.1), "outreach adds contacts x the rate at the price"


def test_outreach_does_not_make_an_infeasible_product_sell():
    profile = parse_profile(profile_dict(WARM, calls=False))
    call = next(c for c in profile.candidates if c.type == "meeting")
    sim = simulate_product(profile, call, ModelConfig(n_draws=1_000), seed=1)
    assert not sim.feasible and sim.p_sale == 0.0 and sim.sales.sum() == 0 and sim.outreach_expected_sales == 0.0


def test_outreach_scales_with_conversion_without_price_and_averages_to_one_in_budget():
    profile = parse_profile(profile_dict(WARM))
    config = ModelConfig(n_draws=2_000)
    sims = simulate_profile(profile, config, seed=4)
    feasible = [s for s in sims if s.feasible]
    in_budget = [s for s in feasible if s.within_budget] or feasible
    assert len({round(s.outreach_scale, 6) for s in feasible}) > 1, "products differ, so do their scales"
    for s in feasible:
        expected = 60 * outreach_rate(s.price, s.product.type) * s.outreach_scale
        assert s.outreach_expected_sales == pytest.approx(expected, rel=1e-9)
    # Price enters through the rate, so the scale leaves the price factor out.
    rate = {s.product.name: s.posterior.mean / s.posterior.price_factor for s in feasible}
    best, worst = max(feasible, key=lambda s: rate[s.product.name]), min(feasible, key=lambda s: rate[s.product.name])
    assert best.outreach_scale > worst.outreach_scale
    for s in feasible:
        assert s.outreach_scale == pytest.approx(
            rate[s.product.name] / (sum(rate[x.product.name] for x in in_budget) / len(in_budget)), rel=0.05
        )
    assert all(s.outreach_scale == 0.0 for s in sims if not s.feasible)
    # Exactly the flat rate on average, from the first-pass simulations.
    first = [simulate_product(profile, c, config, seed=4) for c in profile.candidates]
    scales = outreach_scales(first, config)
    pool = [s for s in first if s.feasible and s.within_budget] or [s for s in first if s.feasible]
    assert sum(scales[s.product.name] for s in pool) / len(pool) == pytest.approx(1.0, abs=1e-12)


def test_driver_line_ticket_fields_and_summary():
    report = run_model(parse_profile(profile_dict(WARM)), ModelConfig(n_draws=2_000), seed=5)
    ticket = report["tickets"][0]
    step = next(s for s in ticket["drivers"]["steps"] if s["key"] == "warm_network")
    assert step["value"] == pytest.approx(1.045)
    assert step["reason"].startswith("Warm network: x1.045 (18% know you personally, 60 contacts).")
    assert "EXTRAPOLATED" in step["reason"] and "SECONDARY" in step["reason"]
    assert ticket["conversion"]["warm_network_factor"] == pytest.approx(1.045)
    assert ticket["outreach_expected_sales"] == pytest.approx(
        60 * outreach_rate(ticket["price"], ticket["type"]) * ticket["outreach_scale"], rel=1e-3
    )
    rate = ticket["drivers"]["base_rate"]
    for s in ticket["drivers"]["steps"]:
        rate *= s["value"]
    assert rate == pytest.approx(ticket["drivers"]["final_rate"], rel=1e-9)
    warm = report["warm_network"]
    assert warm["conversion_multiplier"] == pytest.approx(1.045)
    assert warm["weighted_contacts"] == 60 and warm["outreach_rates"]["call"] == 0.02
    assert "vouch/trust" in warm["note"]
    assert "Warm network: 18% of the audience know you personally (conversion x1.045)" in report["summary"]
    assert report["assumptions"]["warm_conversion_multiplier"] == 1.25

    plain = run_model(parse_profile(profile_dict()), ModelConfig(n_draws=2_000), seed=5)
    assert plain["warm_network"] is None
    step = next(s for s in plain["tickets"][0]["drivers"]["steps"] if s["key"] == "warm_network")
    assert step["value"] == 1.0 and "No warm network" in step["reason"]


def test_outreach_rate_falls_with_price_in_log_price():
    assert outreach_rate(10.0, "download") == outreach_rate(39.0, "download") == 0.05
    assert outreach_rate(99.0, "course") == outreach_rate(499.0, "course") == 0.025
    middle = (39.0 * 99.0) ** 0.5
    assert outreach_rate(middle, "download") == pytest.approx((0.05 * 0.025) ** 0.5)
    prices = [39.0, 45.0, 60.0, 75.0, 90.0, 99.0]
    rates = [outreach_rate(p, "download") for p in prices]
    assert rates == sorted(rates, reverse=True) and len(set(rates)) == len(rates)
    assert outreach_rate(19.0, "meeting") == outreach_rate(300.0, "meeting") == 0.02


def test_tie_strength_weights_contacts():
    split = parse_profile(profile_dict({"known_personally_share": 0.2, "close_contacts": 10, "acquaintance_contacts": 20}))
    assert split.warm_network.reachable_contacts == 30
    assert weighted_contacts(split.warm_network) == pytest.approx(10 * 2.0 + 20 * 0.5)
    mixed = parse_profile(profile_dict(
        {"known_personally_share": 0.2, "reachable_contacts": 50, "close_contacts": 10, "acquaintance_contacts": 20}
    ))
    assert mixed.warm_network.unspecified_contacts == 20
    assert weighted_contacts(mixed.warm_network) == pytest.approx(20 + 10 + 20)
    plain = parse_profile(profile_dict({"known_personally_share": 0.2, "reachable_contacts": 30}))
    assert weighted_contacts(plain.warm_network) == 30
    assert outreach_expected_sales(split, DEFAULT_CONFIG, 19.0, "download") == pytest.approx(30 * 0.05)


def test_stability_draws_of_the_outreach_rates_are_centred_on_the_central_value():
    import numpy as np

    from model.stability import _ranged_points

    for name in ("outreach_rate_low_price", "outreach_rate_high_price", "outreach_rate_call"):
        low, high = getattr(DEFAULT_CONFIG, name + "_range")
        centre = getattr(DEFAULT_CONFIG, name)
        points = _ranged_points((name, None), low, high, np.array([0.0, 0.5, 1.0]), centre)
        assert points == pytest.approx([low, centre, high])
