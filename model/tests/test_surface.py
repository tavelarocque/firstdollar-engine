"""Decision surface for the #1 product: shape, monotone in reach, current point, no effect on the ranking."""

import json
import time
from pathlib import Path

import numpy as np
import pytest

from model import ModelConfig, load_profile, run_model
from model.cli import _config_from_args, build_parser

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
MARCUS = EXAMPLES / "marcus_banker_bb.json"
ZERO = EXAMPLES / "zero_audience.json"
FAST = ModelConfig(stability=False)


def test_grid_shape_axes_and_labels():
    report = run_model(load_profile(MARCUS), FAST, seed=42)
    surface = report["surface"]
    top = report["tickets"][0]
    assert surface["product"] == top["name"]
    assert surface["x"]["label"] == "Price ($)" and surface["y"]["label"] == "Promo impressions (x expected)"
    x, y = surface["x"]["values"], surface["y"]["values"]
    assert len(x) == len(y) == 12
    assert len(surface["p_sale"]) == len(surface["expected"]) == 12
    assert all(len(row) == 12 for row in surface["p_sale"] + surface["expected"])
    assert y[0] == pytest.approx(0.25) and y[-1] == pytest.approx(4.0)
    assert np.allclose(np.diff(np.log(y)), np.log(16) / 11, atol=1e-3), "log-spaced (values rounded to 4 decimals)"
    assert x[0] == pytest.approx(0.25 * top["price"]) and x[-1] == pytest.approx(4.0 * top["price"])
    assert x == sorted(x)
    assert surface["current"]["x"] == top["price"] and surface["current"]["y"] == 1.0
    assert json.loads(json.dumps(surface)) == surface


def test_price_axis_is_clamped():
    from model import parse_profile

    raw = json.loads(MARCUS.read_text())
    for product in raw["candidate_products"]:
        product["price"] = 3 if product["type"] == "download" else product.get("price")
    report = run_model(parse_profile(raw), FAST, seed=42)
    x = report["surface"]["x"]["values"]
    assert min(x) >= 5.0 and max(x) <= 500.0


def test_more_reach_never_lowers_the_chance_of_a_sale():
    for path in (MARCUS, ZERO):
        surface = run_model(load_profile(path), FAST, seed=42)["surface"]
        p = np.array(surface["p_sale"])
        expected = np.array(surface["expected"])
        # Rows are reach: every column rises from the bottom row to the top row.
        assert np.all(np.diff(p, axis=0) >= -1e-3)
        assert np.all(np.diff(expected, axis=0) >= -0.01)


def test_zero_audience_scales_warm_contacts():
    report = run_model(load_profile(ZERO), FAST, seed=42)
    surface = report["surface"]
    assert surface["axis"] == "warm_contacts" and surface["y"]["label"] == "Warm contacts (x current)"
    p = np.array(surface["p_sale"])
    assert p[-1].min() > p[0].max() - 0.2, "4x the contacts lifts every price well above 0.25x"


@pytest.mark.parametrize("path", [MARCUS, ZERO])
def test_current_point_matches_the_ticket_within_noise(path):
    report = run_model(load_profile(path), FAST, seed=42)
    top, current = report["tickets"][0], report["surface"]["current"]
    assert current["p_sale"] == pytest.approx(top["p_at_least_one_sale"], abs=0.02)
    # 2,000 draws against the ticket's 10,000: within 3 standard errors of the surface's mean.
    assert abs(current["expected"] - top["revenue"]["mean"]) < 3 * current["expected_se"]


def test_surface_changes_no_ranking_and_can_be_switched_off():
    on = run_model(load_profile(MARCUS), FAST, seed=42)
    off = run_model(load_profile(MARCUS), ModelConfig(stability=False, surface=False), seed=42)
    assert off["surface"] is None
    strip = lambda r: [(t["name"], t["p_at_least_one_sale"], t["revenue"]["mean"]) for t in r["tickets"]]
    assert strip(on) == strip(off)
    args = build_parser().parse_args(["run", str(MARCUS), "--no-surface"])
    assert _config_from_args(args).surface is False
    assert _config_from_args(build_parser().parse_args(["run", str(MARCUS)])).surface is True


def test_marcus_full_run_stays_under_three_seconds():
    profile = load_profile(MARCUS)
    run_model(profile, seed=1)
    start = time.perf_counter()
    run_model(profile, seed=42)
    elapsed = time.perf_counter() - start
    assert elapsed < 3.0, "took %.2f s" % elapsed
