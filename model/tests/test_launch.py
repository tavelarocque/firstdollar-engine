"""Launch timeline, cart close, sanity band, and the promo reach factor in the stability check."""

from pathlib import Path

import pytest

from model import ModelConfig, load_profile, run_model
from model.cli import _config_from_args, build_parser
from model.launch import launch_day_shares, sanity_band, sanity_flag
from model.priors import DEFAULT_CONFIG
from model.stability import parameter_name, ranged_parameters

MARCUS = Path(__file__).resolve().parents[1] / "examples" / "marcus_banker_bb.json"


def test_open_cart_is_front_loaded():
    shares = launch_day_shares(DEFAULT_CONFIG)
    assert len(shares) == 7 and sum(shares) == pytest.approx(1.0)
    assert shares[0] == pytest.approx(0.40)
    assert sum(shares[:3]) == pytest.approx(0.65)
    assert all(b <= a + 1e-12 for a, b in zip(shares, shares[1:]))


def test_cart_close_moves_forty_percent_into_the_last_two_days():
    open_cart = launch_day_shares(DEFAULT_CONFIG)
    closed = launch_day_shares(ModelConfig(launch_cart_close=True))
    assert sum(closed) == pytest.approx(1.0)
    assert sum(closed[-2:]) == pytest.approx(0.40) and closed[-1] == pytest.approx(0.25)
    head = sum(open_cart[:5])
    assert closed[:5] == pytest.approx([0.6 * s / head for s in open_cart[:5]])


def test_ticket_launch_and_sanity_shapes():
    report = run_model(load_profile(MARCUS), seed=42)
    for ticket in report["tickets"]:
        assert set(ticket["launch"]) == {"days", "expected_sales", "cart_close_day"}
        assert ticket["launch"]["days"] == [1, 2, 3, 4, 5, 6, 7]
        assert ticket["launch"]["cart_close_day"] is None
        assert sum(ticket["launch"]["expected_sales"]) == pytest.approx(ticket["expected_sales"], abs=1e-3)
        assert set(ticket["sanity"]) == {"purchases_per_1000", "cold_traffic", "warm_email"}
        assert ticket["sanity"]["cold_traffic"] == 0.01 and ticket["sanity"]["warm_email"] == 186
        if ticket["feasible"]:
            assert ticket["sanity"]["purchases_per_1000"] == pytest.approx(
                1000 * ticket["drivers"]["final_rate"], abs=1e-4
            )
    closed = run_model(load_profile(MARCUS), ModelConfig(launch_cart_close=True, stability=False), seed=42)
    assert all(t["launch"]["cart_close_day"] == 7 for t in closed["tickets"])
    assert "Launch week:" in report["summary"] and "promo impressions" in report["summary"]


def test_tickets_outside_the_band_are_flagged():
    assert sanity_flag("A", sanity_band(0.000001)) is not None
    assert sanity_flag("A", sanity_band(0.5)) is not None
    assert sanity_flag("A", sanity_band(0.001)) is None
    strict = ModelConfig(sanity_cold_traffic_per_1000=1_000.0, sanity_warm_email_per_1000=2_000.0, stability=False)
    report = run_model(load_profile(MARCUS), strict, seed=42)
    flagged = [w for w in report["model_warnings"] if "below the cold-traffic floor" in w]
    assert len(flagged) == sum(t["feasible"] for t in report["tickets"])
    assert any("below the cold-traffic floor" in n for n in report["tickets"][0]["notes"])


def test_cli_cart_close_flag():
    assert _config_from_args(build_parser().parse_args(["run", str(MARCUS), "--cart-close"])).launch_cart_close


def test_promo_reach_factor_joins_the_stability_check():
    profile = load_profile(MARCUS)
    names = {parameter_name(p): r for p, r in ranged_parameters(profile, DEFAULT_CONFIG)}
    assert names["overlap_discount"] == (0.4, 1.0)
    tier = {parameter_name(p) for p, _ in ranged_parameters(profile, ModelConfig(reach_source="tier"))}
    assert "overlap_discount" not in tier
