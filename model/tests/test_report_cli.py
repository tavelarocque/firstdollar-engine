"""Output document, CLI, speed and house style."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from model import load_profile, run_model
from model.cli import main
from model.priors import ModelConfig

from .helpers import EXAMPLES, make_profile, product

PACKAGE_DIR = Path(__file__).resolve().parent.parent


def selection(ticket):
    """The numbers a ticket was ranked on (the selection run)."""
    return ticket["selection_run"] if ticket["resimulated"] else ticket

TYPES = ["download", "course", "meeting", "membership", "webinar", "community"]


def test_report_is_sorted_by_chance_of_first_sale_and_json_serialisable():
    report = run_model(load_profile(EXAMPLES / "tiny_account.json"), seed=42)
    assert report["ranking_metric"] == "p_sale"
    chances = [round(selection(ticket)["p_at_least_one_sale"], 2) for ticket in report["tickets"]]
    assert chances == sorted(chances, reverse=True)
    assert [ticket["rank"] for ticket in report["tickets"]] == [1, 2, 3, 4, 5]
    assert json.loads(json.dumps(report)) == report
    ticket = report["tickets"][0]
    for key in (
        "name", "type", "target_segment", "thesis", "price", "revenue", "p_at_least_one_sale",
        "revenue_per_creator_hour", "creator_hours", "key_risk", "fan_chart", "conversion", "reach",
    ):
        assert key in ticket
    assert set(ticket["revenue"]) == {"mean", "median", "p10", "p90", "std"}
    assert len(ticket["fan_chart"]["day"]) == 31
    assert ticket["fan_chart"]["p50"][-1] == ticket["revenue"]["median"]
    assert report["best_pair"]["products"] == report["pairs"][0]["products"]
    assert sum(report["best_pair"]["time_split"].values()) == pytest.approx(1.0)
    assert report["audience"]["tier"] == "under_1k"
    assert report["summary"].startswith("TRADE TICKETS")


def test_report_is_identical_for_the_same_seed():
    profile = load_profile(EXAMPLES / "tiny_account.json")
    assert run_model(profile, seed=7) == run_model(profile, seed=7)
    assert run_model(profile, seed=7) != run_model(profile, seed=8)


def test_unseeded_run_records_a_seed_that_reproduces_it():
    profile = load_profile(EXAMPLES / "tiny_account.json")
    first = run_model(profile)
    assert run_model(profile, seed=first["seed"]) == first


def test_tiny_account_uses_own_sales_with_the_right_weight():
    report = run_model(load_profile(EXAMPLES / "tiny_account.json"), seed=42)
    for ticket in report["tickets"]:
        conversion = ticket["conversion"]
        m = 5.0 / conversion["prior_mean"]
        assert conversion["prior_pseudo_viewers"] == pytest.approx(m, rel=1e-3)
        assert conversion["weight_on_own_data"] == pytest.approx(400 / (400 + m), abs=1e-3)
        assert 0.0 < conversion["weight_on_own_data"] < 1.0


def test_default_prices_are_the_stan_type_averages_and_can_be_overridden():
    profile = make_profile(products=[product("Call", ptype="meeting"), product("Kit", price=19)])
    tickets = {t["name"]: t for t in run_model(profile, seed=1)["tickets"]}
    assert tickets["Call"]["price"] == 191.0
    assert tickets["Call"]["price_source"] == "stan_type_average"
    assert tickets["Kit"]["price"] == 19.0
    assert tickets["Kit"]["price_source"] == "profile"


def test_config_overrides_change_the_result():
    profile = make_profile(products=[product("Call", ptype="meeting")])
    base = run_model(profile, seed=1)["tickets"][0]
    flat = run_model(profile, ModelConfig(price_elasticity=0.0), seed=1)["tickets"][0]
    assert flat["conversion"]["price_factor"] == 1.0
    assert flat["revenue"]["mean"] > base["revenue"]["mean"]


def test_twenty_products_run_in_under_two_seconds():
    products = [
        product("Product %d" % i, ptype=TYPES[i % 6], segment="Segment %s" % "AB"[i % 2], fit=0.3 + 0.03 * i)
        for i in range(20)
    ]
    profile = make_profile(followers=40_000, avg_views=9_000, products=products)
    run_model(profile, seed=0)
    start = time.perf_counter()
    report = run_model(profile, seed=1)
    elapsed = time.perf_counter() - start
    assert len(report["tickets"]) == 20
    assert elapsed < 2.0, "took %.2f s" % elapsed


def test_cli_run_prints_summary_and_writes_json(tmp_path, capsys):
    out = tmp_path / "tickets.json"
    code = main(["run", str(EXAMPLES / "tiny_account.json"), "--seed", "42", "--out", str(out)])
    assert code == 0
    printed = capsys.readouterr().out
    assert "TRADE TICKETS for @demo_tiny" in printed
    assert "BEST PAIR" in printed
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["seed"] == 42
    assert written == run_model(load_profile(EXAMPLES / "tiny_account.json"), seed=42)


def test_cli_json_mode_prints_only_json(capsys):
    code = main(["run", str(EXAMPLES / "tiny_account.json"), "--seed", "42", "--json", "--draws", "2000"])
    assert code == 0
    document = json.loads(capsys.readouterr().out)
    assert document["n_draws"] == 2000
    assert len(document["tickets"]) == 5


def test_cli_reports_profile_problems_with_exit_code_2(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text('{"audience": {"followers": 10}}', encoding="utf-8")
    assert main(["run", str(bad)]) == 2
    err = capsys.readouterr().err
    assert "audience.avg_views_per_post" in err
    assert "candidate_products" in err


def test_cli_calibrate_prints_the_table(capsys):
    assert main(["calibrate", "--n", "100000"]) == 0
    printed = capsys.readouterr().out
    assert "Stan mean" in printed and "Simulated" in printed


def test_no_em_dashes_anywhere_in_the_package_or_its_output():
    banned = (chr(0x2014), chr(0x2013))  # em dash and en dash
    offenders = []
    for path in PACKAGE_DIR.rglob("*"):
        if path.suffix not in (".py", ".md", ".json", ".txt") or "__pycache__" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        if any(char in text for char in banned):
            offenders.append(str(path.relative_to(PACKAGE_DIR)))
    assert offenders == []
    report = run_model(load_profile(EXAMPLES / "tiny_account.json"), seed=42)
    assert not any(char in json.dumps(report, ensure_ascii=False) for char in banned)


def ranking_profile():
    return make_profile(
        followers=4_000,
        avg_views=900,
        hours_per_week=10,
        products=[
            product("Call", ptype="meeting", fit=0.9),
            product("Course", ptype="course", fit=0.6),
            product("Kit", ptype="download", fit=0.6),
            product("Club", ptype="community", fit=0.6),
        ],
    )


@pytest.mark.parametrize(
    "metric, ticket_value",
    [
        ("p_sale", lambda t: round(t["p_at_least_one_sale"], 2)),
        ("ev", lambda t: t["revenue"]["mean"]),
        ("ev_per_hour", lambda t: t["revenue_per_creator_hour"]),
        ("sharpe", lambda t: t["sharpe_like"]),
    ],
)
def test_ranking_metric_switch_orders_tickets_by_that_metric(metric, ticket_value):
    report = run_model(ranking_profile(), ModelConfig(ranking_metric=metric), seed=3)
    assert report["ranking_metric"] == metric
    values = [ticket_value(selection(ticket)) for ticket in report["tickets"]]
    assert values == sorted(values, reverse=True)
    for ticket in report["tickets"]:
        assert {"mean", "median", "p10", "p90"} <= set(ticket["revenue"])


def test_switching_the_metric_changes_the_winner_but_not_the_numbers():
    by_chance = run_model(ranking_profile(), ModelConfig(ranking_metric="p_sale"), seed=3)
    by_value = run_model(ranking_profile(), ModelConfig(ranking_metric="ev"), seed=3)
    assert by_value["tickets"][0]["name"] == "Call"
    assert by_chance["tickets"][0]["name"] != "Call"
    numbers = lambda report: {t["name"]: selection(t)["revenue"] for t in report["tickets"]}
    assert numbers(by_chance) == numbers(by_value)


def test_ties_on_chance_of_sale_are_broken_by_revenue_per_hour():
    from dataclasses import replace

    from model.simulate import rank_simulations, simulate_product

    profile = make_profile(products=[product("Kit A"), product("Kit B"), product("Kit C")])
    a, b, c = (simulate_product(profile, cand, ModelConfig(), seed=5) for cand in profile.candidates)
    slow = replace(a, p_sale=0.744, hours=a.hours * 4)   # shows as 74%, poor pay per hour
    quick = replace(b, p_sale=0.736)                     # shows as 74%, better pay per hour
    clear_winner = replace(c, p_sale=0.80, hours=c.hours * 10)
    ranked = rank_simulations([slow, quick, clear_winner], ModelConfig())
    assert [s.product.name for s in ranked] == ["Kit C", "Kit B", "Kit A"]
    assert quick.revenue_per_hour > slow.revenue_per_hour
    exact = rank_simulations([slow, quick, clear_winner], ModelConfig(ranking_tie_decimals=6))
    assert [s.product.name for s in exact] == ["Kit C", "Kit A", "Kit B"]


def test_infeasible_products_rank_last_under_every_metric():
    profile = make_profile(calls=False, products=[product("Call", ptype="meeting", fit=1.0), product("Kit")])
    for metric in ("p_sale", "ev", "ev_per_hour", "sharpe"):
        report = run_model(profile, ModelConfig(ranking_metric=metric), seed=1)
        assert [t["name"] for t in report["tickets"]] == ["Kit", "Call"]


def test_unknown_ranking_metric_is_rejected():
    with pytest.raises(ValueError):
        run_model(make_profile(), ModelConfig(ranking_metric="vibes"), seed=1)


def test_cli_rank_by_flag(capsys):
    assert main(["run", str(EXAMPLES / "tiny_account.json"), "--seed", "42", "--rank-by", "ev", "--json"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["ranking_metric"] == "ev"
    means = [selection(t)["revenue"]["mean"] for t in document["tickets"]]
    assert means == sorted(means, reverse=True)
