"""Fit scores are uncertain: accepted as a number, a mean and sd, or samples."""

from __future__ import annotations

import json

import numpy as np
import pytest

from model import run_model
from model.conversion import sample_fit
from model.priors import DEFAULT_CONFIG, ModelConfig
from model.profile import ProfileError
from model.simulate import simulate_product

from .helpers import make_profile, product


def with_fit(fit, **kwargs):
    item = product("Kit", ptype="webinar")
    item["fit_score"] = fit
    return make_profile(products=[item], **kwargs)


def test_fit_is_accepted_as_number_mean_sd_or_samples():
    number = with_fit(0.7).candidates[0]
    assert (number.fit_score, number.fit_sd, number.fit_source) == (0.7, None, "number")

    spread = with_fit({"mean": 0.7, "sd": 0.2}).candidates[0]
    assert (spread.fit_score, spread.fit_sd, spread.fit_source) == (0.7, 0.2, "mean_sd")

    mean_only = with_fit({"mean": 0.7}).candidates[0]
    assert (mean_only.fit_score, mean_only.fit_sd) == (0.7, None)

    samples = with_fit([0.6, 0.7, 0.8, 0.7, 0.7]).candidates[0]
    assert samples.fit_score == pytest.approx(0.7)
    assert samples.fit_sd == pytest.approx(np.std([0.6, 0.7, 0.8, 0.7, 0.7], ddof=1))
    assert samples.fit_source == "samples"

    single = with_fit([0.65]).candidates[0]
    assert (single.fit_score, single.fit_sd) == (0.65, None)


@pytest.mark.parametrize(
    "bad",
    [None, "high", {"mean": 1.4, "sd": 0.1}, {"sd": 0.1}, {"mean": 0.5, "sd": -0.1}, [], [0.5, 1.2], [0.5, "x"]],
)
def test_bad_fit_values_are_rejected_with_a_clear_message(bad):
    with pytest.raises(ProfileError) as excinfo:
        with_fit(bad)
    assert any("fit_score" in problem for problem in excinfo.value.problems)


def test_sample_fit_has_the_requested_mean_and_sd():
    rng = np.random.default_rng(0)
    draws = sample_fit(0.7, 0.1, DEFAULT_CONFIG, rng, 200_000)
    assert draws.mean() == pytest.approx(0.7, abs=0.002)
    assert draws.std() == pytest.approx(0.1, abs=0.002)
    assert draws.min() >= 0.0 and draws.max() <= 1.0

    assert sample_fit(0.7, 0.0, DEFAULT_CONFIG, rng, 10) == 0.7, "no spread: nothing to sample"
    assert sample_fit(1.0, 0.1, DEFAULT_CONFIG, rng, 10) == 1.0, "a score of exactly 1 has no room to vary"

    capped = sample_fit(0.95, 0.4, DEFAULT_CONFIG, rng, 200_000)
    assert capped.mean() == pytest.approx(0.95, abs=0.002)
    assert capped.std() == pytest.approx(0.5 * (0.95 * 0.05) ** 0.5, abs=0.003), "sd capped near the edge"

    per_creator = sample_fit(np.array([0.2, 0.5, 0.8, 1.0]), 0.1, DEFAULT_CONFIG, rng, 4)
    assert per_creator.shape == (4,) and per_creator[3] == 1.0


def test_default_sd_applies_to_a_bare_number_and_shows_on_the_ticket():
    assert DEFAULT_CONFIG.fit_sd_default == 0.1
    bare = with_fit(0.7)
    explicit = with_fit({"mean": 0.7, "sd": 0.1})
    sim_bare = simulate_product(bare, bare.candidates[0], DEFAULT_CONFIG, seed=4)
    sim_explicit = simulate_product(explicit, explicit.candidates[0], DEFAULT_CONFIG, seed=4)
    assert sim_bare.fit.sd == sim_explicit.fit.sd == 0.1
    assert np.array_equal(sim_bare.revenue, sim_explicit.revenue)

    ticket = run_model(with_fit([0.6, 0.7, 0.8]), seed=4)["tickets"][0]
    assert ticket["fit_score"] == pytest.approx(0.7)
    assert ticket["fit_sd"] == pytest.approx(0.1)
    assert ticket["fit_source"] == "samples"
    assert "give or take 0.10" in ticket["drivers"]["steps"][1]["reason"]
    assert json.loads(json.dumps(ticket)) == ticket

    other_default = simulate_product(bare, bare.candidates[0], ModelConfig(fit_sd_default=0.2), seed=4)
    assert other_default.fit.sd == 0.2


def test_fit_is_sampled_in_every_draw_and_widens_the_outcome():
    # Creator heterogeneity off: its spread (sigma 1.6) would swamp the fit's.
    config = ModelConfig(creator_heterogeneity=False)

    def run(sd):
        profile = with_fit({"mean": 0.5, "sd": sd}, followers=20_000, avg_views=30_000, std_views=7_500)
        return simulate_product(profile, profile.candidates[0], config, seed=6)

    certain, unsure = run(0.0), run(0.25)
    assert unsure.sales.mean() == pytest.approx(certain.sales.mean(), rel=0.04), "same expected sales"
    assert unsure.revenue.std() > certain.revenue.std(), "but a wider spread of outcomes"
    assert unsure.p_sale < certain.p_sale, "and a slightly lower chance of a first sale"
    assert np.percentile(unsure.revenue, 10) <= np.percentile(certain.revenue, 10)
    assert unsure.posterior.mean == pytest.approx(certain.posterior.mean), "the central rate is unchanged"


def test_fit_draws_respect_the_multiplier_clip():
    item = product("Hit", fit=0.95, segment="Big segment")
    profile = make_profile(followers=20_000, avg_views=6_000, products=[item])
    clipped = simulate_product(profile, profile.candidates[0], ModelConfig(fit_shrinkage=False), seed=3)
    free = simulate_product(
        profile, profile.candidates[0], ModelConfig(multiplier_clip=(1e-6, 1e6), fit_shrinkage=False), seed=3
    )
    base = clipped.posterior.base_conversion * clipped.posterior.price_factor
    cap = 3.0 * base * clipped.reach_centre
    assert clipped.sales.mean() <= cap * 1.03, "no draw of fit can push the rate past the cap"
    assert free.sales.mean() > clipped.sales.mean()
