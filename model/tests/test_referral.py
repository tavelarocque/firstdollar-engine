"""The referral chain: a branching process from the contacts who opted in.

Reported in its own block only: the ranking, the tickets and every draw of a
profile without referral stay exactly as they were.
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from model import ModelConfig, ProfileError, load_profile, parse_profile, priors, run_model
from model.profile import Referral
from model.referral import chain

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
MARCUS = EXAMPLES / "marcus_banker_bb.json"
REFERRAL = EXAMPLES / "marcus_referral.json"
FAST = ModelConfig(stability=False, surface=False)


def marcus_referral(referral=None, observed=None):
    raw = json.loads(MARCUS.read_text())
    raw["warm_network"]["referral"] = referral if referral is not None else {"enabled": True, "opted_in_contacts": 30}
    if observed is not None:
        raw["warm_network"]["referral_observed"] = observed
    return parse_profile(raw)


def test_referral_changes_nothing_but_its_own_block():
    plain = run_model(load_profile(MARCUS), FAST, seed=42)
    with_chain = run_model(load_profile(REFERRAL), FAST, seed=42)
    assert plain["referral"] is None and with_chain["referral"] is not None
    for key in plain:
        if key != "referral":
            assert with_chain[key] == plain[key], key
    off = run_model(marcus_referral({"enabled": False, "opted_in_contacts": 30}), FAST, seed=42)
    assert off["referral"] is None


def test_constants_and_central_branching_factor():
    r = priors.REFERRAL_RESHARE_P * priors.REFERRAL_FANOUT * priors.REFERRAL_OPEN_RATE
    assert r == pytest.approx(0.125)
    assert priors.REFERRAL_HOP_DECAY == 0.5 and priors.REFERRAL_MAX_DEPTH == 6
    block = run_model(marcus_referral(), FAST, seed=42)["referral"]
    # Without observed data r is the mean over the Beta priors: close to 0.125.
    assert block["r"] == pytest.approx(0.125, abs=0.01)
    assert block["r_interval"][0] < 0.125 < block["r_interval"][1]
    assert block["observed"] is None and len(block["by_hop"]) == 6


@pytest.mark.parametrize("s,o", [(0.10, 0.5), (0.2, 0.6)])
def test_expected_tree_size_is_about_one_over_one_minus_r(s, o):
    n = 20_000
    config = replace(FAST, n_draws=n)
    referral = Referral(enabled=True, opted_in_contacts=200)
    recipients, opened = chain(referral.opted_in_contacts, np.full(n, s), np.full(n, o), config, 7)
    r = s * priors.REFERRAL_FANOUT * o
    size = opened.sum(axis=0).mean() / opened[0].mean()
    # Capped at 6 hops: the geometric sum to r^5, within a hair of 1 / (1 - r) for r below 1.
    assert size == pytest.approx((1 - r ** 6) / (1 - r), rel=0.01)
    assert size == pytest.approx(1 / (1 - r), rel=0.01)
    # Recipients at hop 2 are s x k per opened hop-1 recipient.
    assert recipients[1].mean() == pytest.approx(s * priors.REFERRAL_FANOUT * opened[0].mean(), rel=0.02)


def test_no_resharing_adds_nothing():
    block = run_model(marcus_referral(), replace(FAST, referral_reshare_p=0.0), seed=42)["referral"]
    assert block["r"] == 0 and block["extra_buyers"] == 0
    assert all(row["recipients"] == 0 for row in block["by_hop"][1:])
    assert block["drops_off_at_hop"] == 2
    for row in block["per_ticket"]:
        assert row["p_first_sale_with"] == row["p_first_sale_without"]


def test_with_the_chain_each_ticket_keeps_its_own_chance_and_gains():
    report = run_model(load_profile(REFERRAL), FAST, seed=42)
    tickets = {t["name"]: t for t in report["tickets"]}
    for row in report["referral"]["per_ticket"]:
        assert row["p_first_sale_without"] == pytest.approx(tickets[row["name"]]["p_at_least_one_sale"], abs=1e-4)
        assert row["p_first_sale_with"] >= row["p_first_sale_without"]
    for row in report["referral"]["by_hop"]:
        assert row["recipients_p10"] <= row["recipients"] <= row["recipients_p90"] or row["recipients_p90"] == 0
        assert row["buyers_p10"] <= row["buyers_p90"]


def test_observed_data_moves_the_posteriors_toward_the_observed_rates():
    prior = run_model(marcus_referral(), FAST, seed=42)["referral"]
    small = [{"hop": 1, "sent": 30, "opened": 24, "bought": 3, "reshared": 4},
             {"hop": 2, "sent": 9, "opened": 6, "bought": 1, "reshared": 0}]
    large = [{"hop": 1, "sent": 300, "opened": 240, "bought": 30, "reshared": 40},
             {"hop": 2, "sent": 90, "opened": 60, "bought": 10, "reshared": 0}]
    a = run_model(marcus_referral(observed=small), FAST, seed=42)["referral"]
    b = run_model(marcus_referral(observed=large), FAST, seed=42)["referral"]
    # Reshare: 4 of 30 opened (0.133) against 0.10; open: 30 of 39 sent (0.77) against 0.5.
    reshare_seen, open_seen = 4 / 30, 30 / 39
    assert 0.10 < a["observed"]["reshare_p"]["mean"] < b["observed"]["reshare_p"]["mean"] < reshare_seen
    assert 0.5 < a["observed"]["open_rate"]["mean"] < b["observed"]["open_rate"]["mean"] < open_seen
    hop1_prior = prior["by_hop"][0]["buyers"] / 30
    rate_a, rate_b = (x["observed"]["by_hop"][0]["purchase_rate_mean"] for x in (a, b))
    assert hop1_prior < rate_a < rate_b < 0.1 + 1e-9
    assert a["r"] > prior["r"]
    # The narrower posterior with more data.
    width = lambda x: x["observed"]["open_rate"]["p90"] - x["observed"]["open_rate"]["p10"]
    assert width(b) < width(a)


def test_example_block():
    block = run_model(load_profile(REFERRAL), FAST, seed=42)["referral"]
    assert [row["hop"] for row in block["observed"]["by_hop"]] == [1, 2]
    assert block["drops_off_at_hop"] is not None and block["extra_buyers"] > 0
    assert json.loads(json.dumps(block)) == block


@pytest.mark.parametrize(
    "referral,observed,message",
    [
        ({"enabled": True, "opted_in_contacts": 61}, None, "cannot exceed warm_network.reachable_contacts"),
        (None, None, None),
        ({"enabled": True, "opted_in_contacts": 30}, [{"hop": 1, "sent": 5, "opened": 6, "bought": 0, "reshared": 0}],
         "opened (6) cannot exceed sent (5)"),
        ({"enabled": True, "opted_in_contacts": 30}, [{"hop": 1, "sent": 9, "opened": 6, "bought": 7, "reshared": 0}],
         "bought (7) cannot exceed opened (6)"),
        ({"enabled": True, "opted_in_contacts": 30}, [{"hop": 1, "sent": 9, "opened": 6, "bought": 0, "reshared": 7}],
         "reshared (7) cannot exceed opened (6)"),
        ({"enabled": True, "opted_in_contacts": 30}, [{"hop": 1, "sent": 9, "opened": 6, "bought": 0, "reshared": 1},
                                                      {"hop": 3, "sent": 2, "opened": 1, "bought": 0, "reshared": 0}],
         "hops must run 1, 2, 3"),
        ({"enabled": True, "opted_in_contacts": 30}, [{"hop": 1, "sent": 9.5, "opened": 6, "bought": 0, "reshared": 1}],
         "whole number"),
    ],
)
def test_validation_rejects_bad_referral_input(referral, observed, message):
    raw = json.loads(MARCUS.read_text())
    if referral is None:
        raw["warm_network"]["referral_observed"] = [{"hop": 1, "sent": 1, "opened": 1, "bought": 0, "reshared": 0}]
        message = "referral_observed needs warm_network.referral"
    else:
        raw["warm_network"]["referral"] = referral
        if observed is not None:
            raw["warm_network"]["referral_observed"] = observed
    with pytest.raises(ProfileError) as bad:
        parse_profile(raw)
    assert any(message in p for p in bad.value.problems), bad.value.problems
