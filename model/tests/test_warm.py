"""Warm network: warm conversion multiplier and the direct outreach channel."""

from __future__ import annotations

from typing import Any, Dict, Optional

import pytest

from model.priors import DEFAULT_CONFIG, ModelConfig
from model.profile import ProfileError, parse_profile
from model.report import run_model
from model.simulate import outreach_scales, simulate_product, simulate_profile
from model.warm import outreach_expected_sales, warm_conversion_factor, warm_effect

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
    assert DEFAULT_CONFIG.outreach_purchase_rate == 0.02
    assert "warm_network" in DEFAULT_CONFIG.clipped_multipliers
    profile = parse_profile(profile_dict(WARM))
    assert profile.warm_network.known_personally_share == 0.18
    assert profile.warm_network.reachable_contacts == 60 and profile.warm_network.source == "interview"
    assert warm_conversion_factor(profile, DEFAULT_CONFIG) == pytest.approx(0.82 + 0.18 * 1.25)
    assert outreach_expected_sales(profile, DEFAULT_CONFIG) == pytest.approx(1.2)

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
    assert b.outreach_expected_sales == 0.0 and c.outreach_expected_sales == pytest.approx(1.2)
    assert b.p_sale > a.p_sale and b.sales.mean() > a.sales.mean()
    extra = c.sales.mean() - simulate_product(
        parse_profile(profile_dict({"known_personally_share": 0.18, "reachable_contacts": 0})), guide, config, seed=3
    ).sales.mean()
    assert extra == pytest.approx(1.2, abs=0.1), "outreach adds contacts x 2% expected sales"


def test_outreach_does_not_make_an_infeasible_product_sell():
    profile = parse_profile(profile_dict(WARM, calls=False))
    call = next(c for c in profile.candidates if c.type == "meeting")
    sim = simulate_product(profile, call, ModelConfig(n_draws=1_000), seed=1)
    assert not sim.feasible and sim.p_sale == 0.0 and sim.sales.sum() == 0 and sim.outreach_expected_sales == 0.0


def test_outreach_scales_with_conversion_and_averages_to_the_flat_rate_in_budget():
    profile = parse_profile(profile_dict(WARM))
    config = ModelConfig(n_draws=2_000)
    sims = simulate_profile(profile, config, seed=4)
    feasible = [s for s in sims if s.feasible]
    in_budget = [s for s in feasible if s.within_budget] or feasible
    assert len({round(s.outreach_scale, 6) for s in feasible}) > 1, "products differ, so do their scales"
    assert sum(s.outreach_expected_sales for s in in_budget) / len(in_budget) == pytest.approx(1.2, rel=0.05)
    rate = {s.product.name: s.posterior.mean for s in feasible}
    best, worst = max(feasible, key=lambda s: rate[s.product.name]), min(feasible, key=lambda s: rate[s.product.name])
    assert best.outreach_expected_sales > worst.outreach_expected_sales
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
    assert "EXTRAPOLATED" in step["reason"] and "ASSUMPTION" in step["reason"]
    assert ticket["conversion"]["warm_network_factor"] == pytest.approx(1.045)
    assert ticket["outreach_expected_sales"] == pytest.approx(1.2 * ticket["outreach_scale"], rel=1e-3)
    rate = ticket["drivers"]["base_rate"]
    for s in ticket["drivers"]["steps"]:
        rate *= s["value"]
    assert rate == pytest.approx(ticket["drivers"]["final_rate"], rel=1e-9)
    warm = report["warm_network"]
    assert warm["conversion_multiplier"] == pytest.approx(1.045)
    assert warm["outreach_expected_sales_per_product"] == pytest.approx(1.2)
    assert "vouch/trust" in warm["note"]
    assert "Warm network: 18% of the audience know you personally (conversion x1.045)" in report["summary"]
    assert report["assumptions"]["warm_conversion_multiplier"] == 1.25

    plain = run_model(parse_profile(profile_dict()), ModelConfig(n_draws=2_000), seed=5)
    assert plain["warm_network"] is None
    step = next(s for s in plain["tickets"][0]["drivers"]["steps"] if s["key"] == "warm_network")
    assert step["value"] == 1.0 and "No warm network" in step["reason"]
