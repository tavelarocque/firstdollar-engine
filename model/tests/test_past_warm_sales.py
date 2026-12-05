"""past_sales.warm_count and warm_asked: sales from contacts asked directly.

They update the direct outreach rate (a Beta worth the prior's pseudo-sales)
and are left out of the per-view evidence. Profiles without them run as before.
"""

import json
from pathlib import Path

import pytest

from model import ModelConfig, ProfileError, parse_profile, priors, run_model
from model.warm import outreach_rate, past_outreach_factor, weighted_contacts

MARCUS = Path(__file__).resolve().parents[1] / "examples" / "marcus_banker_bb.json"
FAST = ModelConfig(stability=False, surface=False)


def marcus(past_sales):
    raw = json.loads(MARCUS.read_text())
    raw["past_sales"] = past_sales
    return parse_profile(raw)


def tickets(profile):
    report = run_model(profile, FAST, seed=42)
    return report, {t["name"]: t for t in report["tickets"]}


def test_warm_sales_are_left_out_of_the_per_view_evidence():
    _, with_warm = tickets(marcus({"count": 5, "viewers": 20_000, "warm_count": 3, "warm_asked": 20}))
    _, views_only = tickets(marcus({"count": 2, "viewers": 20_000}))
    for name, ticket in with_warm.items():
        assert ticket["conversion"]["posterior_mean"] == views_only[name]["conversion"]["posterior_mean"]


def test_warm_sales_update_the_outreach_rate():
    profile = marcus({"count": 0, "viewers": 20_000, "warm_count": 0, "warm_asked": 60})
    network = profile.warm_network
    q = outreach_rate(priors.OUTREACH_LOW_PRICE, None, FAST) * weighted_contacts(network, FAST) / network.reachable_contacts
    k = priors.PRIOR_PSEUDO_SALES
    assert past_outreach_factor(profile, FAST) == pytest.approx(k / (k + 60 * q))
    _, none_bought = tickets(profile)
    _, baseline = tickets(marcus({"count": 0, "viewers": 20_000}))
    _, many_bought = tickets(marcus({"count": 9, "viewers": 20_000, "warm_count": 9, "warm_asked": 60}))
    for name, ticket in baseline.items():
        if ticket["outreach_expected_sales"] > 0:
            assert none_bought[name]["outreach_expected_sales"] < ticket["outreach_expected_sales"]
            assert many_bought[name]["outreach_expected_sales"] > ticket["outreach_expected_sales"]
            # The per-view evidence is the same in all three (0 sales from 20,000 views).
            assert many_bought[name]["conversion"]["posterior_mean"] == ticket["conversion"]["posterior_mean"]


def test_sales_only_from_contacts_are_kept_and_leave_conversion_at_its_prior():
    profile = marcus({"count": 3, "viewers": 0, "warm_count": 3, "warm_asked": 20})
    assert profile.past_sales is not None and profile.past_sales.view_count == 0
    report, by_name = tickets(profile)
    assert report["conversion_basis"] == "prior_only"
    _, prior = tickets(marcus({"count": 0, "viewers": 0}))
    name = next(iter(by_name))
    assert by_name[name]["conversion"]["posterior_mean"] == prior[name]["conversion"]["posterior_mean"]
    assert by_name[name]["outreach_expected_sales"] > prior[name]["outreach_expected_sales"]


def test_warm_past_sales_are_validated():
    cases = [
        ({"count": 2, "viewers": 100, "warm_count": 1}, "go together"),
        ({"count": 2, "viewers": 100, "warm_count": 3, "warm_asked": 10}, "cannot exceed past_sales.count"),
        ({"count": 4, "viewers": 100, "warm_count": 4, "warm_asked": 2}, "cannot exceed past_sales.warm_asked"),
        ({"count": 2, "viewers": 100, "warm_count": 1.5, "warm_asked": 10}, "whole number"),
        ({"count": 10, "viewers": 5, "warm_count": 2, "warm_asked": 10}, "count less warm_count (8)"),
    ]
    for past, message in cases:
        with pytest.raises(ProfileError) as bad:
            marcus(past)
        assert any(message in p for p in bad.value.problems), (past, bad.value.problems)
