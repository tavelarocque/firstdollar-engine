"""Thompson sampler updates and the calibration check."""

from __future__ import annotations

from collections import Counter

import pytest

from model import priors
from model.calibration import calibrate, format_calibration_table, suggest_conversion_adjustment
from model.conversion import conversion_posterior
from model.priors import DEFAULT_CONFIG, ModelConfig
from model.thompson import ThompsonSampler


def launch_posterior():
    return conversion_posterior(5_000, 51.0, 0.7, None, DEFAULT_CONFIG)


def test_arms_start_from_the_launch_posterior():
    posterior = launch_posterior()
    sampler = ThompsonSampler.from_launch_posterior(posterior, 51.0, ["hook A", "hook B"], seed=0)
    for arm in sampler.arms.values():
        assert arm.price == 51.0
        assert arm.click_rate * arm.purchase_rate == pytest.approx(posterior.mean)
        assert arm.click_rate == pytest.approx(DEFAULT_CONFIG.thompson_prior_click_rate)
        assert arm.click_alpha + arm.click_beta == pytest.approx(500.0)


def test_price_arms_are_rescaled_by_elasticity():
    posterior = launch_posterior()
    sampler = ThompsonSampler.from_launch_posterior(
        posterior,
        51.0,
        [{"name": "low", "price": 39.0}, {"name": "launch", "price": 51.0}, {"name": "tiny", "price": 5.0}],
        seed=0,
    )
    low, launch, tiny = sampler.arms["low"], sampler.arms["launch"], sampler.arms["tiny"]
    rate = lambda arm: arm.click_rate * arm.purchase_rate
    assert rate(low) == pytest.approx(rate(launch) * (39 / 51) ** -0.6)
    assert rate(tiny) == pytest.approx(rate(launch) * 1.5 / (51 / 67) ** -0.6), "price effect is clipped"


def test_update_adds_counts_to_both_stages():
    sampler = ThompsonSampler.from_launch_posterior(launch_posterior(), 51.0, ["A", "B"], seed=0)
    before = sampler.to_dict()["arms"][0]
    arm = sampler.update("A", views=1_000, clicks=40, purchases=6)
    assert arm.click_alpha == pytest.approx(before["click_alpha"] + 40)
    assert arm.click_beta == pytest.approx(before["click_beta"] + 960)
    assert arm.purchase_alpha == pytest.approx(before["purchase_alpha"] + 6)
    assert arm.purchase_beta == pytest.approx(before["purchase_beta"] + 34)
    assert (arm.views, arm.clicks, arm.purchases) == (1_000, 40, 6)
    untouched = sampler.arms["B"]
    assert untouched.views == 0
    assert untouched.click_alpha == pytest.approx(before["click_alpha"])


def test_update_rejects_impossible_counts():
    sampler = ThompsonSampler.from_launch_posterior(launch_posterior(), 51.0, ["A"], seed=0)
    with pytest.raises(ValueError):
        sampler.update("A", views=100, clicks=120, purchases=1)
    with pytest.raises(ValueError):
        sampler.update("A", views=100, clicks=10, purchases=11)
    with pytest.raises(KeyError):
        sampler.update("missing", views=100, clicks=10, purchases=1)


def test_sampler_learns_to_prefer_the_better_arm():
    sampler = ThompsonSampler.from_launch_posterior(launch_posterior(), 51.0, ["A", "B"], seed=3)
    early = Counter(sampler.pick() for _ in range(400))
    assert 100 < early["A"] < 300, "identical priors should split roughly evenly"
    for _ in range(10):
        sampler.update("A", views=1_000, clicks=15, purchases=1)
        sampler.update("B", views=1_000, clicks=45, purchases=9)
    late = Counter(sampler.pick() for _ in range(400))
    assert late["B"] > 380
    assert sampler.summary()[0]["name"] == "B"


def test_state_round_trips_through_a_dict():
    sampler = ThompsonSampler.from_launch_posterior(launch_posterior(), 51.0, ["A", "B"], seed=0)
    sampler.update("B", views=500, clicks=20, purchases=3)
    restored = ThompsonSampler.from_dict(sampler.to_dict(), seed=0)
    assert restored.to_dict() == sampler.to_dict()


def test_calibration_matches_stan_tiers_within_stated_tolerance():
    assert DEFAULT_CONFIG.calibration_tolerance == 0.10
    rows = calibrate(seed=2026, n_per_tier=100_000)
    assert [row.tier for row in rows] == [tier[0] for tier in priors.TIERS]
    for row in rows:
        assert row.target == priors.STAN_TIER_MONTHLY_REVENUE[row.tier]
        assert row.within_tolerance, "%s is off by %.1f%%" % (row.label, 100 * (row.ratio - 1))
        assert abs(row.ratio - 1.0) <= 0.10
        assert 55.0 < row.avg_per_sale < 75.0, "population price mix should sit near the $67 anchor"
    table = format_calibration_table(rows)
    assert "Under 1K" in table and "100K+" in table and "NO" not in table


def test_calibration_detects_a_mistuned_assumption():
    adjustment = dict(priors.TIER_CONVERSION_ADJUSTMENT)
    adjustment["1k_10k"] *= 0.5
    rows = calibrate(ModelConfig(tier_conversion_adjustment=adjustment), seed=1)
    by_tier = {row.tier: row for row in rows}
    assert not by_tier["1k_10k"].within_tolerance
    assert by_tier["1k_10k"].ratio < 0.75
    assert by_tier["100k_plus"].within_tolerance, "a tier two steps away is unaffected"


def test_suggested_adjustment_recovers_from_a_bad_start():
    bad = {tier: value * 3.0 for tier, value in priors.TIER_CONVERSION_ADJUSTMENT.items()}
    tuned = suggest_conversion_adjustment(
        ModelConfig(tier_conversion_adjustment=bad), n_per_tier=100_000, seed=5
    )
    for tier, value in priors.TIER_CONVERSION_ADJUSTMENT.items():
        assert tuned[tier] == pytest.approx(value, rel=0.10)
