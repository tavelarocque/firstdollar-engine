"""The shown order never contradicts the stated ranking rule.

The rule for the default metric, inside each budget group: chance of a first
sale, highest first; when a product's chance is within 2 points of the
product directly above it, the one with the higher expected revenue goes
above. It is checked on the figures each ticket shows.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from model import ModelConfig, load_profile, run_model
from model.simulate import order_breaks_rule, rank_simulations, simulate_product

from .helpers import EXAMPLES, make_profile, product

MARCUS = Path(__file__).resolve().parents[1] / "examples" / "marcus_banker_bb.json"


def broken_pairs(tickets, near_tie=0.02, budget_binds=True):
    """Adjacent tickets in the same budget group whose order breaks the rule.

    Written from the shown JSON figures alone (chance to 4 decimals, revenue
    to the cent), independently of the engine's own check.
    """
    band = round(near_tie * 10_000)
    broken = []
    for above, below in zip(tickets, tickets[1:]):
        if not (above["feasible"] and below["feasible"]):
            continue
        if budget_binds and above["within_time_budget"] != below["within_time_budget"]:
            continue
        p_above = round(above["p_at_least_one_sale"] * 10_000)
        p_below = round(below["p_at_least_one_sale"] * 10_000)
        ev_above = round(above["revenue"]["mean"] * 100)
        ev_below = round(below["revenue"]["mean"] * 100)
        if p_below - p_above > band:
            broken.append((above["name"], below["name"], "chance more than 2 points higher below"))
        elif abs(p_above - p_below) <= band and ev_below > ev_above:
            broken.append((above["name"], below["name"], "near tie with higher revenue below"))
    return broken


def _kits(values):
    """Simulations named Kit 0, Kit 1, ... with the given (chance, expected revenue)."""
    profile = make_profile(products=[product("Kit")])
    base = simulate_product(profile, profile.candidates[0], ModelConfig(), seed=5)
    unit = base.revenue / base.revenue.mean()
    return [
        replace(base, p_sale=p, revenue=unit * ev, product=replace(base.product, name="Kit %d" % i))
        for i, (p, ev) in enumerate(values)
    ]


def test_the_stanley_pattern_follows_the_rule():
    # The five in-budget products below the top three of the Stanley run, in
    # the order the leader-anchored guard used to give them:
    # Resume, Cold Email, Archive, Roadmap, Toolkit.
    figures = {
        "Cold Email": (0.6687, 247.0),
        "Resume": (0.6565, 262.0),
        "Archive": (0.6536, 123.0),
        "Roadmap": (0.6436, 294.0),
        "Toolkit": (0.6293, 281.0),
    }
    sims = _kits(list(figures.values()))
    names = dict(zip(("Kit %d" % i for i in range(len(figures))), figures))
    ranked = [names[s.product.name] for s in rank_simulations(sims, ModelConfig())]
    # Roadmap is 1.0 point behind Archive and earns more, so it goes above it;
    # it stops under Cold Email, which is 2.5 points ahead.
    assert ranked == ["Resume", "Cold Email", "Roadmap", "Archive", "Toolkit"]


def test_random_groups_never_break_the_rule():
    rng = np.random.default_rng(7)
    config = ModelConfig()
    for _ in range(200):
        n = int(rng.integers(2, 12))
        chances = rng.uniform(0.55, 0.65, n).round(4)
        revenues = rng.uniform(50, 600, n).round(2)
        ranked = rank_simulations(_kits(list(zip(chances, revenues))), config)
        for above, below in zip(ranked, ranked[1:]):
            assert order_breaks_rule(
                (above.p_sale, above.expected_revenue), (below.p_sale, below.expected_revenue), config
            ) is None


@pytest.mark.parametrize(
    "path, config",
    [
        (MARCUS, ModelConfig(stability=False)),
        (MARCUS, ModelConfig(stability=False, ai_assisted=True)),
        (EXAMPLES / "tiny_account.json", ModelConfig(stability=False)),
        (EXAMPLES / "tiny_account_close.json", ModelConfig(stability=False)),
        (EXAMPLES / "tiny_account_close.json", ModelConfig(stability=False, budget_binds=False)),
    ],
)
@pytest.mark.parametrize("seed", [1, 42, 2026])
def test_shown_order_never_contradicts_the_rule(path, config, seed):
    report = run_model(load_profile(path), config, seed=seed)
    assert report["rank_basis"] == "shown_figures"
    assert broken_pairs(report["tickets"], budget_binds=config.budget_binds) == []
    # Groups come in order: in budget, then over budget (when the budget binds), then infeasible.
    groups = [(not t["feasible"], config.budget_binds and not t["within_time_budget"]) for t in report["tickets"]]
    assert groups == sorted(groups)
    # The top places show fresh figures.
    feasible = [t for t in report["tickets"] if t["feasible"]]
    assert all(t["resimulated"] for t in feasible[: config.resimulate_top_n])


def test_the_checker_catches_the_old_leader_anchored_order():
    def ticket(name, p, ev):
        return {"name": name, "feasible": True, "within_time_budget": True,
                "p_at_least_one_sale": p, "revenue": {"mean": ev}}

    old = [ticket("Archive", 0.6536, 123.0), ticket("Roadmap", 0.6436, 294.0)]
    assert broken_pairs(old) == [("Archive", "Roadmap", "near tie with higher revenue below")]
    flipped = [ticket("Cold Email", 0.6436, 300.0), ticket("Resume", 0.6687, 100.0)]
    assert broken_pairs(flipped) == [("Cold Email", "Resume", "chance more than 2 points higher below")]
