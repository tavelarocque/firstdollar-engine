"""Fit shrinkage (Smith and Winkler 2006): scores are pulled toward a group mean."""

from __future__ import annotations

import numpy as np
import pytest

from model import load_profile, run_model
from model.conversion import shrink_fits
from model.priors import DEFAULT_CONFIG, ModelConfig
from model.simulate import simulate_product, simulate_profile

from .helpers import EXAMPLES, make_profile, product


def candidates(*specs):
    """Candidates from (name, type, fit) or (name, type, fit, sd) tuples."""
    items = []
    for spec in specs:
        item = product(spec[0], ptype=spec[1])
        item["fit_score"] = spec[2] if len(spec) == 3 else {"mean": spec[2], "sd": spec[3]}
        items.append(item)
    return make_profile(products=items).candidates


def test_formula_k_is_tau2_over_tau2_plus_sd2():
    cands = candidates(("A", "download", 0.9), ("B", "course", 0.3), ("C", "webinar", 0.6))
    shrunk = shrink_fits(cands, DEFAULT_CONFIG)
    fits = np.array([0.9, 0.3, 0.6])
    tau2 = np.var(fits, ddof=1) - 0.1 ** 2          # sample spread minus the scoring noise
    k = tau2 / (tau2 + 0.1 ** 2)
    for name, fit in zip("ABC", fits):
        s = shrunk[name]
        assert s.raw == fit and s.sd == 0.1
        assert s.target == pytest.approx(0.6) and s.target_source == "the mean of all 3 candidates"
        assert s.tau == pytest.approx(tau2 ** 0.5) and not s.tau_floored
        assert s.k == pytest.approx(k)
        assert s.shrunk == pytest.approx(0.6 + k * (fit - 0.6))
        assert s.sd_after == pytest.approx(0.1 * k ** 0.5)
        assert abs(s.shrunk - 0.6) <= abs(fit - 0.6), "never moves away from the target"

    neutral = shrink_fits(cands, ModelConfig(fit_shrink_fallback="neutral"))
    for name, fit in zip("ABC", fits):
        assert neutral[name].target == 0.5 and neutral[name].target_source == "the neutral fit"
        assert neutral[name].shrunk == pytest.approx(0.5 + k * (fit - 0.5))


def test_tau_has_a_floor_of_one_tenth():
    assert DEFAULT_CONFIG.fit_shrink_tau_floor == 0.1
    similar = shrink_fits(candidates(("A", "download", 0.80), ("B", "course", 0.82), ("C", "webinar", 0.78)), DEFAULT_CONFIG)
    for s in similar.values():
        assert s.tau == pytest.approx(0.1) and s.tau_floored
        assert s.k == pytest.approx(0.5), "at the floor and the default sd, half the gap is kept"
    assert similar["B"].shrunk == pytest.approx(0.80 + 0.5 * 0.02), "toward the mean of all three"

    alone = shrink_fits(candidates(("A", "download", 0.9)), DEFAULT_CONFIG)["A"]
    assert alone.tau_floored and alone.k == pytest.approx(0.5) and alone.shrunk == pytest.approx(0.7)

    lower_floor = shrink_fits(candidates(("A", "download", 0.9)), ModelConfig(fit_shrink_tau_floor=0.05))["A"]
    assert lower_floor.k == pytest.approx(0.0025 / (0.0025 + 0.01))


def test_noisier_scores_are_shrunk_more():
    cands = candidates(("Sure", "download", 0.9, 0.02), ("Unsure", "course", 0.9, 0.3), ("Other", "webinar", 0.2, 0.1))
    shrunk = shrink_fits(cands, DEFAULT_CONFIG)
    assert shrunk["Sure"].k > 0.95 > shrunk["Unsure"].k
    assert shrunk["Sure"].shrunk > shrunk["Unsure"].shrunk, "equal scores, but the noisy one is trusted less"
    certain = shrink_fits(candidates(("A", "download", 0.9, 0.0), ("B", "course", 0.3)), DEFAULT_CONFIG)["A"]
    assert certain.k == 1.0 and certain.shrunk == 0.9, "a score given as certain is left alone"


def test_target_is_the_format_group_mean_when_the_group_is_big_enough():
    assert DEFAULT_CONFIG.fit_shrink_min_group == 3
    cands = candidates(
        ("D1", "download", 0.9), ("D2", "download", 0.7), ("D3", "download", 0.8),
        ("C1", "course", 0.4), ("C2", "course", 0.3),
    )
    shrunk = shrink_fits(cands, DEFAULT_CONFIG)
    for name in ("D1", "D2", "D3"):
        assert shrunk[name].target == pytest.approx(0.8)
        assert shrunk[name].group_size == 3
        assert "3 download candidates" in shrunk[name].target_source
    for name in ("C1", "C2"):
        assert shrunk[name].target == pytest.approx(np.mean([0.9, 0.7, 0.8, 0.4, 0.3])), (
            "two courses are too few: fall back to the mean of all candidates"
        )
        assert shrunk[name].target_source == "the mean of all 5 candidates"
    assert shrunk["D3"].shrunk == pytest.approx(0.8), "a score at its group mean does not move"
    assert shrunk["D1"].shrunk < 0.9 and shrunk["D2"].shrunk > 0.7

    neutral = shrink_fits(cands, ModelConfig(fit_shrink_fallback="neutral"))
    assert neutral["C1"].target == 0.5 and neutral["C1"].target_source == "the neutral fit"
    assert neutral["D1"].target == pytest.approx(0.8), "the format group still comes first"


def test_shrinkage_can_be_switched_off():
    cands = candidates(("A", "download", 0.9), ("B", "course", 0.3))
    off = shrink_fits(cands, ModelConfig(fit_shrinkage=False))
    assert off["A"].k == 1.0 and off["A"].shrunk == 0.9 and off["A"].sd_after == 0.1


def test_simulation_uses_the_shrunk_fit_and_the_ticket_shows_it():
    profile = load_profile(EXAMPLES / "tiny_account.json")
    on = {s.product.name: s for s in simulate_profile(profile, DEFAULT_CONFIG, seed=42)}
    off = {s.product.name: s for s in simulate_profile(profile, ModelConfig(fit_shrinkage=False), seed=42)}
    top, bottom = "Night Shift Money Reset", "Night Shift Circle"       # fits 0.82 and 0.41
    mean_fit = np.mean([0.82, 0.74, 0.63, 0.41, 0.58])                  # no format has 3 candidates
    assert on[top].fit.target == pytest.approx(mean_fit)
    assert on[top].fit.raw == 0.82 and mean_fit < on[top].fit.shrunk < 0.82
    assert on[bottom].fit.raw == 0.41 and 0.41 < on[bottom].fit.shrunk < mean_fit
    assert on[top].posterior.fit_factor == pytest.approx(0.5 + on[top].fit.shrunk)
    assert on[top].p_sale < off[top].p_sale, "the best score is marked down"
    assert on[bottom].p_sale > off[bottom].p_sale, "the worst score is marked up"

    ticket = run_model(profile, seed=42)["tickets"][0]
    assert ticket["name"] == top
    assert ticket["fit_score"] == 0.82
    detail = ticket["fit_shrinkage"]
    assert detail["shrunk"] == pytest.approx(on[top].fit.shrunk, abs=1e-4)
    assert detail["target"] == pytest.approx(mean_fit, abs=1e-4) and 0 < detail["weight_on_score"] < 1
    assert detail["target_source"] == "the mean of all 5 candidates"
    reason = next(s["reason"] for s in ticket["drivers"]["steps"] if s["key"] == "fit_shrinkage")
    assert "toward the mean of all 5 candidates (0.64)" in reason


def test_shrinkage_is_a_visible_line_in_the_drivers_and_they_still_multiply_back():
    report = run_model(load_profile(EXAMPLES / "tiny_account.json"), seed=42)
    for ticket in report["tickets"]:
        drivers = ticket["drivers"]
        steps = {step["key"]: step for step in drivers["steps"]}
        assert list(steps)[1:4] == ["fit", "experience", "fit_shrinkage"]
        raw_factor = 0.5 + ticket["fit_score"]
        shrunk_factor = 0.5 + ticket["fit_shrinkage"]["shrunk"]
        assert steps["fit"]["value"] == pytest.approx(raw_factor)
        assert steps["fit_shrinkage"]["value"] == pytest.approx(shrunk_factor / raw_factor, abs=1e-4)
        assert steps["fit"]["value"] * steps["fit_shrinkage"]["value"] == pytest.approx(
            ticket["conversion"]["fit_factor"], abs=1e-4
        )
        assert "Smith and Winkler" in steps["fit_shrinkage"]["reason"]
        rate = drivers["base_rate"]
        for step in drivers["steps"]:
            rate *= step["value"]
        assert rate == pytest.approx(drivers["final_rate"], rel=1e-9)
    top = {s["key"]: s for s in report["tickets"][0]["drivers"]["steps"]}
    assert top["fit_shrinkage"]["value"] < 1.0, "the highest score is pulled down"


def test_shrinkage_removes_the_overstatement_of_a_lucky_top_score():
    # Six candidates with the same true fit, scored with noise. The best-scoring
    # one is picked, so its raw score overstates the truth. Shrinkage toward
    # the mean of all candidates takes that back: about half of it at the
    # default tau floor of 0.1, most of it with a lower floor.
    rng = np.random.default_rng(3)
    truth = 0.6
    default_floor = ModelConfig(fit_shrink_fallback="all")
    low_floor = ModelConfig(fit_shrink_fallback="all", fit_shrink_tau_floor=0.02)
    raw_gap, shrunk_gap, low_floor_gap = [], [], []
    for _ in range(300):
        scores = np.clip(truth + rng.normal(0, 0.1, 6), 0, 1)
        cands = candidates(*[("P%d" % i, "webinar", float(s)) for i, s in enumerate(scores)])
        best = max(shrink_fits(cands, default_floor).values(), key=lambda s: s.raw)
        raw_gap.append(best.raw - truth)
        shrunk_gap.append(best.shrunk - truth)
        best_low = max(shrink_fits(cands, low_floor).values(), key=lambda s: s.raw)
        low_floor_gap.append(best_low.shrunk - truth)
    raw, shrunk, low = np.mean(raw_gap), np.mean(shrunk_gap), np.mean(low_floor_gap)
    assert raw > 0.10, "the top raw score overstates the truth"
    assert 0.35 * raw < shrunk < 0.65 * raw, "at the floor, shrinkage removes about half"
    assert abs(low) < 0.3 * raw, "with a lower floor it removes most of it"


def test_single_product_helper_path_still_shrinks():
    profile = make_profile(products=[product("Kit", fit=0.9)])
    sim = simulate_product(profile, profile.candidates[0], DEFAULT_CONFIG, seed=1)
    assert sim.fit.shrunk == pytest.approx(0.7)
    assert sim.fit_sd == pytest.approx(0.1 * 0.5 ** 0.5)
