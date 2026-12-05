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


def zero_profile(contacts=40, followers=0, avg_views=None):
    raw = json.loads(ZERO.read_text())
    raw["warm_network"]["reachable_contacts"] = contacts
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
