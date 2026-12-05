"""Rank stability check: perturbed experience assumptions, rerank, compare."""

import copy
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from model import ModelConfig, load_profile, parse_profile, run_model
from model.conversion import conversion_posterior
from model.experience import experience_fit_after, product_experience
from model.priors import DEFAULT_CONFIG
from model.simulate import simulate_profile
from model.stability import SCALAR_PARAMETERS, _Evaluator, base_value, kendall_tau, rank_stability, with_values

MARCUS = Path(__file__).resolve().parents[1] / "examples" / "marcus_banker_bb.json"


def random_configs(n, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        values = {p: base_value(DEFAULT_CONFIG, p) * rng.uniform(0.75, 1.25) for p in SCALAR_PARAMETERS}
        values.update(
            {("expertise_loading", f): v * rng.uniform(0.3, 1.7) for f, v in DEFAULT_CONFIG.expertise_loading.items()}
        )
        yield with_values(DEFAULT_CONFIG, values)


def test_lean_fit_function_matches_the_full_experience_detail():
    profile = load_profile(MARCUS)
    for config in random_configs(20):
        fast = experience_fit_after(profile, config)
        for product in profile.candidates:
            assert fast[product.name] == pytest.approx(product_experience(profile, product, config).fit_after, abs=1e-12)


def test_vectorised_conversion_means_match_the_engine_posterior():
    raw = json.loads(MARCUS.read_text())
    raw["past_sales"] = {"count": 3, "viewers": 20_000, "avg_price": 39}
    for profile in (load_profile(MARCUS), parse_profile(raw)):
        sims = simulate_profile(profile, ModelConfig(n_draws=500), seed=1)
        evaluator = _Evaluator(profile, sims, ModelConfig(n_draws=500))
        assert evaluator.conversion_means(ModelConfig(n_draws=500)) == pytest.approx(
            {s.product.name: s.posterior.mean for s in sims if s.feasible}, rel=1e-12
        )
        config = next(random_configs(1, seed=5))
        means = evaluator.conversion_means(config)
        fits = experience_fit_after(profile, config)
        from model.conversion import shrink_fits

        shrunk = shrink_fits([replace(c, fit_score=fits[c.name]) for c in profile.candidates], config)
        for s in sims:
            if not s.feasible:
                continue
            post = conversion_posterior(
                profile.audience.followers, s.price, shrunk[s.product.name].shrunk, profile.past_sales, config,
                product_type=s.product.type, segment_factor=s.posterior.segment_factor,
                purchasing_power_factor=s.posterior.purchasing_power_factor,
                warm_network_factor=s.posterior.warm_network_factor,
            )
            assert means[s.product.name] == pytest.approx(post.mean, rel=1e-12)


def test_kendall_tau():
    assert kendall_tau(list("abcd"), list("abcd")) == 1.0
    assert kendall_tau(list("dcba"), list("abcd")) == -1.0
    assert kendall_tau(list("bacd"), list("abcd")) == pytest.approx(1 - 2 / 6)


def test_marcus_stability_block():
    profile = load_profile(MARCUS)
    report = run_model(profile, seed=42)
    stability = report["stability"]
    assert stability["runs"] == 1_000 and stability["seed"] == 42
    assert stability["matches_engine_ranking"] is True
    assert stability["base_ranking"] == [t["name"] for t in report["tickets"]]
    assert 0.0 <= stability["p_top_unchanged"] <= 1.0 and -1.0 <= stability["mean_kendall_tau"] <= 1.0
    assert sum(stability["top_share"].values()) == pytest.approx(1.0)
    names = {row["parameter"] for row in stability["one_at_a_time"]}
    assert "experience_fit_shift" in names and "expertise_loading.course" in names
    assert "concentration 20" in stability["perturbations"]["loadings"]
    assert "fit shift 0.15" in stability["perturbations"]["experience"]
    assert "RANK STABILITY" in report["summary"]
    again = run_model(profile, seed=42)["stability"]
    assert again == stability, "same seed, same stability block"
    assert run_model(profile, ModelConfig(stability=False), seed=42)["stability"] is None


def two_downloads(fit_b):
    """Two downloads that differ in fit and in how relevant Marcus's careers are."""
    raw = json.loads(MARCUS.read_text())
    a = copy.deepcopy(raw["candidate_products"][0])
    b = copy.deepcopy(raw["candidate_products"][1])
    b["price"], b["target_segment"] = a["price"], a["target_segment"]
    b["fit_score"] = {"mean": fit_b, "sd": 0.15, "source": "judged"}
    return parse_profile(dict(raw, candidate_products=[a, b]))


def test_a_near_tie_flips_and_the_sweep_names_a_parameter():
    config = ModelConfig(n_draws=2_000, ranking_metric="ev", stability_runs=200)
    # Draws fixed from one simulation; only the fit the evaluator reads moves,
    # so the evaluator's ranking is smooth in it. (Re-simulating at each fit
    # would not be: numpy's gamma sampler is a rejection sampler, so a tiny
    # change in a shape parameter can reshuffle a product's draws.)
    sims = simulate_profile(two_downloads(0.81), config, seed=3)

    def evaluator_top(fit_b):
        profile = two_downloads(fit_b)
        return _Evaluator(profile, sims, config).ranking(config)[0]

    low, high = 0.3, 1.0
    first = evaluator_top(low)
    assert evaluator_top(high) != first
    for _ in range(40):
        mid = 0.5 * (low + high)
        if evaluator_top(mid) == first:
            low = mid
        else:
            high = mid
    stability = rank_stability(two_downloads(low), sims, config, seed=3)
    assert stability["base_top"] == first
    assert 0.0 < stability["p_top_unchanged"] < 1.0
    assert stability["mean_kendall_tau"] < 1.0
    most = stability["most_flipping_parameter"]
    assert most is not None and most["flip_share"] > 0 and most["new_top"] != stability["base_top"]
    assert most == stability["one_at_a_time"][0]
    assert "creator_sigma_h" in {row["parameter"] for row in stability["one_at_a_time"]}
