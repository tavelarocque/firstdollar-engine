"""Creators with no audience: every sale comes from the people they already know."""

import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from model import ModelConfig, parse_profile, run_model
from model.conversion import base_conversion, typical_views_per_post
from model.priors import DEFAULT_CONFIG
from model.simulate import lognormal_reach
from model.stability import parameter_name, ranged_parameters

ZERO = Path(__file__).resolve().parents[1] / "examples" / "zero_audience.json"
FAST = ModelConfig(stability=False)


def zero_profile(contacts=None, followers=0, avg_views=None):
    """The example; with ``contacts`` set, that many contacts at the central rate (no tie split)."""
    raw = json.loads(ZERO.read_text())
    if contacts is not None:
        raw["warm_network"]["reachable_contacts"] = contacts
        raw["warm_network"].pop("close_contacts", None)
        raw["warm_network"].pop("acquaintance_contacts", None)
    raw["audience"]["followers"] = followers
    raw["audience"]["avg_views_per_post"] = avg_views
    return parse_profile(raw)


def test_zero_followers_runs_without_error_or_numpy_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = run_model(zero_profile(), seed=42)
    assert report["reach_source"] == "none"
    assert [t["feasible"] for t in report["tickets"]] == [True] * 4
    assert json.loads(json.dumps(report)) == report


def test_social_reach_is_exactly_zero_and_every_sale_is_warm():
    report = run_model(zero_profile(), FAST, seed=42)
    for ticket in report["tickets"]:
        assert ticket["reach"]["centre"] == 0.0
        assert ticket["reach"]["p10"] == ticket["reach"]["p90"] == 0.0
        assert ticket["channels"]["promo_impressions"] == 0.0
        assert ticket["channels"]["social_expected_sales"] == 0.0
        assert ticket["channels"]["warm_share"] == 1.0
        assert ticket["channels"]["warm_expected_sales"] == pytest.approx(ticket["expected_sales"], abs=1e-3)
    assert not [w for w in report["model_warnings"] if "promo impressions is" in w], "no sanity flags"


def test_warm_channel_sales_are_positive_when_there_are_contacts():
    report = run_model(zero_profile(contacts=40), FAST, seed=42)
    assert all(t["channels"]["warm_expected_sales"] > 0 for t in report["tickets"])
    assert all(t["p_at_least_one_sale"] > 0 for t in report["tickets"])
    nobody = run_model(zero_profile(contacts=0), FAST, seed=42)
    assert all(t["expected_sales"] == 0 and t["p_at_least_one_sale"] == 0 for t in nobody["tickets"])
    assert nobody["key_assumption"] is None


def test_chance_of_a_sale_rises_with_reachable_contacts():
    name = "First Tax Year as a Freelancer"
    chances = []
    for contacts in (5, 10, 20, 40, 80, 160):
        report = run_model(zero_profile(contacts=contacts), FAST, seed=42)
        chances.append(next(t for t in report["tickets"] if t["name"] == name)["p_at_least_one_sale"])
    assert chances == sorted(chances) and len(set(chances)) == len(chances)


def test_the_curves_are_defined_at_zero_followers():
    assert float(typical_views_per_post(0, DEFAULT_CONFIG)) == 0.0
    assert np.all(lognormal_reach(0.0, 0.5, np.array([-2.0, 0.0, 3.0])) == 0.0)
    floor = DEFAULT_CONFIG.conversion_min_followers
    held = float(base_conversion(floor, DEFAULT_CONFIG))
    for followers in (0, 1, 50, 300):
        assert float(base_conversion(followers, DEFAULT_CONFIG)) == pytest.approx(held)
    assert float(base_conversion(1_000, DEFAULT_CONFIG)) < held


def test_outreach_rate_is_the_flagged_key_assumption():
    report = run_model(zero_profile(), seed=42)
    key = report["key_assumption"]
    assert key["flagged"] and key["warm_share_of_expected_sales"] == 1.0
    assert key["product"] == report["tickets"][0]["name"]
    assert key["p_sale"]["base"] == pytest.approx(report["tickets"][0]["p_at_least_one_sale"], abs=1e-4)
    assert key["p_sale"]["low"] < key["p_sale"]["base"] < key["p_sale"]["high"]
    assert "KEY ASSUMPTION" in report["summary"]
    assert any(w.startswith("KEY ASSUMPTION") for w in report["model_warnings"])
    assert key["band"] == "up to $39" and key["range"] == [0.01, 0.15] and key["base"] == 0.05
    ranged = {parameter_name(p): r for p, r in ranged_parameters(zero_profile(), DEFAULT_CONFIG)}
    assert ranged["outreach_rate_low_price"] == (0.01, 0.15)
    assert ranged["outreach_rate_high_price"] == (0.005, 0.08)
    assert ranged["outreach_rate_call"] == (0.01, 0.03)
    assert "outreach_rate_low_price" in report["stability"]["perturbations"]["ranged"]


def test_small_audiences_mix_the_two_channels():
    shares = []
    for followers, views in ((50, 25), (300, 150)):
        report = run_model(zero_profile(followers=followers, avg_views=views), FAST, seed=42)
        top = report["tickets"][0]
        assert top["channels"]["promo_impressions"] > 0
        assert 0 < top["channels"]["warm_share"] < 1
        shares.append(top["channels"]["warm_share"])
    assert shares[0] > shares[1], "fewer followers, more of the sales come from contacts"


def test_warm_channel_has_its_own_smaller_spread_from_the_same_creator_draw():
    from model.conversion import creator_multiplier, creator_sigma, creator_sigma_warm
    from model.profile import PastSales
    from model.simulate import simulate_product

    assert DEFAULT_CONFIG.creator_sigma_warm == 1.0
    assert DEFAULT_CONFIG.creator_sigma_warm_range == (0.6, 1.6)
    profile = zero_profile()
    sim = simulate_product(profile, profile.candidates[0], DEFAULT_CONFIG, seed=42)
    assert sim.creator_sigma == pytest.approx(1.6) and sim.creator_sigma_warm == pytest.approx(1.0)
    # Same z: the two multipliers rise and fall together, both with mean 1.
    h_social = creator_multiplier(sim.creator_z, sim.creator_sigma)
    h_warm = creator_multiplier(sim.creator_z, sim.creator_sigma_warm)
    assert np.array_equal(np.argsort(h_social), np.argsort(h_warm))
    assert h_social.mean() == pytest.approx(1.0) and h_warm.mean() == pytest.approx(1.0)
    # With no audience every sale is warm, so P(sale) follows H_warm exactly.
    assert sim.p_sale == pytest.approx(1.0 - np.mean(np.exp(-sim.outreach_expected_sales * h_warm)), rel=1e-9)
    # A smaller spread around the same mean gives a higher chance of a first sale.
    wide = simulate_product(profile, profile.candidates[0], ModelConfig(creator_sigma_warm=1.6), seed=42)
    assert wide.p_sale < sim.p_sale
    assert wide.warm_expected_sales == pytest.approx(sim.warm_expected_sales, rel=1e-9)
    # Own sales narrow both spreads by the same (1 - w).
    sales = PastSales(count=5, viewers=20_000, avg_price=39)
    sigma, w = creator_sigma(0, sales, DEFAULT_CONFIG)
    assert 0 < w < 1 and sigma == pytest.approx(1.6 * (1 - w))
    assert creator_sigma_warm(0, sales, DEFAULT_CONFIG) == pytest.approx(1.0 * (1 - w))
    ranged = {parameter_name(p): r for p, r in ranged_parameters(profile, DEFAULT_CONFIG)}
    assert ranged["creator_sigma_warm"] == (0.6, 1.6)


def test_sanity_rate_is_null_without_promo_impressions():
    report = run_model(zero_profile(), FAST, seed=42)
    for ticket in report["tickets"]:
        assert ticket["sanity"]["purchases_per_1000"] is None
        assert ticket["sanity"]["cold_traffic"] == 0.01 and ticket["sanity"]["warm_email"] == 186
    with_views = run_model(zero_profile(followers=300, avg_views=150), FAST, seed=42)
    assert all(t["sanity"]["purchases_per_1000"] > 0 for t in with_views["tickets"] if t["feasible"])


def test_example_carries_a_tie_strength_split():
    from model.warm import weighted_contacts

    network = zero_profile().warm_network
    assert (network.reachable_contacts, network.close_contacts, network.acquaintance_contacts) == (40, 12, 20)
    assert network.unspecified_contacts == 8
    assert weighted_contacts(network) == pytest.approx(12 * 2.0 + 20 * 0.5 + 8 * 1.0)
