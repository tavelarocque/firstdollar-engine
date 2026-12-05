"""Output document, CLI, speed and house style."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from model import ModelConfig, load_profile, run_model
from model.cli import main
from model.priors import ModelConfig

from .helpers import EXAMPLES, make_profile, product

PACKAGE_DIR = Path(__file__).resolve().parent.parent


def ranked_on(ticket):
    """The numbers a ticket was ranked on: the figures it shows."""
    return ticket

TYPES = ["download", "course", "meeting", "membership", "webinar", "community"]


def test_report_is_sorted_by_chance_of_first_sale_and_json_serialisable():
    report = run_model(load_profile(EXAMPLES / "tiny_account.json"), seed=42)
    assert report["ranking_metric"] == "p_sale"
    assert report["ranking_near_tie"] == 0.02
    assert report["budget_binds"] is True
    budget = [t["within_time_budget"] for t in report["tickets"]]
    assert budget == sorted(budget, reverse=True), "products that fit the hours budget come first"
    for group in (True, False):
        chances = [ranked_on(t)["p_at_least_one_sale"] for t in report["tickets"] if t["within_time_budget"] is group]
        assert all(a >= b - 0.02 for a, b in zip(chances, chances[1:])), "ordered, up to the near-tie band"
        assert not chances or chances[0] >= max(chances) - 0.02
    assert [ticket["rank"] for ticket in report["tickets"]] == [1, 2, 3, 4, 5]
    assert json.loads(json.dumps(report)) == report
    ticket = report["tickets"][0]
    for key in (
        "name", "type", "target_segment", "thesis", "price", "revenue", "p_at_least_one_sale",
        "revenue_per_creator_hour", "creator_hours", "key_risk", "fan_chart", "conversion", "reach",
    ):
        assert key in ticket
    assert set(ticket["revenue"]) == {"mean", "median", "p10", "p25", "p75", "p90", "std"}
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
    assert written == run_model(
        load_profile(EXAMPLES / "tiny_account.json"), seed=42, include_calibration=True
    )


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
        ("p_sale", lambda t: round(t["p_at_least_one_sale"] / 0.04) * 0.04),
        ("ev", lambda t: t["revenue"]["mean"]),
        ("ev_per_hour", lambda t: t["revenue_per_creator_hour"]),
        ("sharpe", lambda t: t["sharpe_like"]),
    ],
)
def test_ranking_metric_switch_orders_tickets_by_that_metric(metric, ticket_value):
    report = run_model(ranking_profile(), ModelConfig(ranking_metric=metric), seed=3)
    assert report["ranking_metric"] == metric
    values = [ticket_value(ranked_on(ticket)) for ticket in report["tickets"]]
    assert values == sorted(values, reverse=True)
    for ticket in report["tickets"]:
        assert {"mean", "median", "p10", "p90"} <= set(ticket["revenue"])


def test_switching_the_metric_changes_the_winner_but_not_the_numbers():
    by_chance = run_model(ranking_profile(), ModelConfig(ranking_metric="p_sale"), seed=3)
    by_value = run_model(ranking_profile(), ModelConfig(ranking_metric="ev"), seed=3)
    assert by_value["tickets"][0]["name"] == "Call"
    assert by_chance["tickets"][0]["name"] != "Call"
    # The selection run does not depend on the metric (which products get re-simulated does).
    selection = lambda t: t["selection_run"] if t["resimulated"] else t
    numbers = lambda report: {t["name"]: selection(t)["revenue"] for t in report["tickets"]}
    assert numbers(by_chance) == numbers(by_value)


def test_near_ties_on_chance_of_sale_are_broken_by_expected_revenue():
    from dataclasses import replace

    from model.simulate import rank_simulations, simulate_product

    profile = make_profile(products=[product("Kit %s" % c) for c in "ABCD"])
    a, b, c, d = (simulate_product(profile, cand, ModelConfig(), seed=5) for cand in profile.candidates)
    leader = replace(a, p_sale=0.80, revenue=a.revenue * 1.0)       # best chance, modest revenue
    richer = replace(b, p_sale=0.785, revenue=b.revenue * 3.0)      # 1.5 points behind, 3x the revenue
    behind = replace(c, p_sale=0.77, revenue=c.revenue * 10.0)      # 3 points behind the leader
    far = replace(d, p_sale=0.50, revenue=d.revenue * 50.0)
    assert ModelConfig().ranking_near_tie == 0.02

    ranked = [s.product.name for s in rank_simulations([leader, richer, behind, far], ModelConfig())]
    assert ranked == ["Kit B", "Kit A", "Kit C", "Kit D"], (
        "B is within 2 points of A and earns more, so it goes first; C is outside the band"
    )
    strict = [s.product.name for s in rank_simulations([leader, richer, behind, far], ModelConfig(ranking_near_tie=0.0))]
    assert strict == ["Kit A", "Kit B", "Kit C", "Kit D"]
    wide = [s.product.name for s in rank_simulations([leader, richer, behind, far], ModelConfig(ranking_near_tie=0.05))]
    assert wide == ["Kit C", "Kit B", "Kit A", "Kit D"]

    # Exact ties on both chance and revenue fall through to revenue per creator-hour.
    slow = replace(a, p_sale=0.6, hours=a.hours * 4)
    quick = replace(a, p_sale=0.6, product=b.product)
    assert [s.product.name for s in rank_simulations([slow, quick], ModelConfig())] == ["Kit B", "Kit A"]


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
    for group in (True, False):
        means = [ranked_on(t)["revenue"]["mean"] for t in document["tickets"] if t["within_time_budget"] is group]
        assert means == sorted(means, reverse=True), "by expected revenue inside each budget group"


def product_of_drivers(drivers):
    rate = drivers["base_rate"]
    for step in drivers["steps"]:
        rate *= step["value"]
    return rate


def test_every_ticket_has_drivers_that_multiply_back_to_the_final_rate():
    # Heterogeneity off: it leaves the rates alone, but its heavy tail makes the
    # simulated sales check below too noisy at 10,000 draws.
    report = run_model(load_profile(EXAMPLES / "tiny_account.json"), ModelConfig(creator_heterogeneity=False), seed=42)
    for ticket in report["tickets"]:
        drivers = ticket["drivers"]
        assert [step["key"] for step in drivers["steps"]] == [
            "price", "fit", "experience", "fit_shrinkage", "format", "segment", "purchasing_power", "warm_network", "clip", "own_data",
        ]
        assert product_of_drivers(drivers) == pytest.approx(drivers["final_rate"], rel=1e-9)
        assert drivers["steps"][-1]["rate_after"] == pytest.approx(drivers["final_rate"], rel=1e-9)
        assert drivers["final_rate"] == pytest.approx(ticket["conversion"]["posterior_mean"], rel=1e-5)
        assert drivers["base_rate"] == pytest.approx(ticket["conversion"]["base_conversion"], rel=1e-5)
        running = drivers["base_rate"]
        for step in drivers["steps"]:
            running *= step["value"]
            assert step["rate_after"] == pytest.approx(running, rel=1e-9)
            assert step["reason"] and step["label"] and step["value"] > 0
        assert drivers["base_reason"]
        expected_sales = drivers["final_rate"] * ticket["reach"]["centre"]
        if ticket["capacity"] is None:
            assert ticket["expected_sales"] == pytest.approx(expected_sales, rel=0.06)


def test_drivers_show_the_clip_when_it_binds():
    profile = make_profile(
        products=[
            product("Hit", fit=1.0, segment="Big segment"),
            product("Miss", ptype="membership", fit=0.0, segment="Tiny segment"),
            product("Plain", ptype="webinar", fit=0.5, segment="Segment A"),
        ]
    )
    tickets = {t["name"]: t for t in run_model(profile, ModelConfig(fit_shrinkage=False), seed=1)["tickets"]}
    steps = lambda name: {s["key"]: s for s in tickets[name]["drivers"]["steps"]}
    assert all(steps(name)["fit_shrinkage"]["value"] == 1.0 for name in tickets)

    hit = steps("Hit")
    assert tickets["Hit"]["drivers"]["clipped"]
    assert hit["clip"]["value"] == pytest.approx(3.0 / (1.5 * 1.422 * 1.6))
    assert "capped" in hit["clip"]["reason"]
    assert hit["fit"]["value"] * hit["format"]["value"] * hit["segment"]["value"] * hit["clip"]["value"] == pytest.approx(3.0)

    miss = steps("Miss")
    assert miss["clip"]["value"] > 1.0 and "floor" in miss["clip"]["reason"]
    assert miss["fit"]["value"] * miss["format"]["value"] * miss["segment"]["value"] * miss["clip"]["value"] == pytest.approx(0.33)
    assert "floored at 10%" in miss["segment"]["reason"]

    plain = steps("Plain")
    assert not tickets["Plain"]["drivers"]["clipped"]
    assert all(
        plain[key]["value"] == pytest.approx(1.0)
        for key in ("fit", "experience", "fit_shrinkage", "format", "segment", "purchasing_power", "warm_network", "clip", "own_data")
    )
    assert "No own sales data" in plain["own_data"]["reason"]
    for name in tickets:
        assert product_of_drivers(tickets[name]["drivers"]) == pytest.approx(
            tickets[name]["drivers"]["final_rate"], rel=1e-9
        )


def test_drivers_include_the_pull_of_own_sales_data():
    profile = make_profile(past_sales={"count": 30, "viewers": 3_000}, products=[product("Kit", ptype="webinar")])
    ticket = run_model(profile, seed=1)["tickets"][0]
    own = ticket["drivers"]["steps"][-1]
    assert own["key"] == "own_data"
    assert own["value"] == pytest.approx(
        ticket["conversion"]["posterior_mean"] / ticket["conversion"]["prior_mean"], rel=1e-4
    )
    assert own["value"] > 1.0, "a 1% own rate pulls the estimate above the prior"
    assert "30 sales from 3,000 impressions" in own["reason"]


def test_cli_json_prints_the_full_output_for_the_report_and_the_platform(capsys):
    assert main(["run", str(EXAMPLES / "tiny_account.json"), "--seed", "42", "--json"]) == 0
    captured = capsys.readouterr()
    document = json.loads(captured.out)
    assert captured.err == ""
    for key in ("tickets", "best_pair", "pairs", "winners_curse", "calibration", "assumptions", "summary"):
        assert key in document
    for ticket in document["tickets"]:
        assert len(ticket["drivers"]["steps"]) == 10
        assert len(ticket["fan_chart"]["day"]) == len(ticket["fan_chart"]["p50"]) == 31
        assert {"mean", "median", "p10", "p90"} <= set(ticket["revenue"])
    assert set(document["best_pair"]) >= {"products", "revenue", "sharpe_like", "time_split"}

    calibration = document["calibration"]
    assert calibration["tolerance"] == 0.10
    assert calibration["all_within_tolerance"] is True
    assert [row["tier"] for row in calibration["tiers"]] == ["under_1k", "1k_10k", "10k_100k", "100k_plus"]
    assert [row["stan_mean_monthly_revenue"] for row in calibration["tiers"]] == [89.0, 273.0, 666.0, 1378.0]
    for row in calibration["tiers"]:
        assert row["within_tolerance"] and abs(row["ratio"] - 1.0) <= 0.10


def test_calibration_summary_is_opt_in_for_library_calls():
    profile = load_profile(EXAMPLES / "tiny_account.json")
    assert "calibration" not in run_model(profile, seed=1)
    with_summary = run_model(profile, seed=1, include_calibration=True)
    assert with_summary["calibration"]["all_within_tolerance"]
    assert json.loads(json.dumps(with_summary)) == with_summary


def test_close_call_example_is_a_near_tie_at_the_top():
    # The community needs 24 hours against a 20 hour budget, so with the budget
    # binding it ranks after every product that fits. The near tie is about the
    # metric alone, so this test switches the budget rule off.
    report = run_model(load_profile(EXAMPLES / "tiny_account_close.json"), ModelConfig(budget_binds=False), seed=42)
    first, second = (ranked_on(t)["p_at_least_one_sale"] for t in report["tickets"][:2])
    assert abs(first - second) < 0.01
    assert {t["name"] for t in report["tickets"][:2]} == {"Night Shift Money Reset", "Night Shift Circle"}


@pytest.mark.parametrize("metric", ["p_sale", "ev", "ev_per_hour", "sharpe"])
def test_a_40_hour_product_cannot_outrank_a_feasible_12_hour_product_on_a_16_hour_budget(metric):
    from .helpers import make_profile, product

    profile = make_profile(
        hours_per_week=4,
        avg_views=3_000,
        products=[
            product("Big course", ptype="course", fit=0.95, price=60),
            product("Small guide", ptype="download", fit=0.2, price=90),
        ],
    )
    config = ModelConfig(n_draws=4_000, ranking_metric=metric)
    report = run_model(profile, config, seed=11)
    assert report["hours_budget_30_days"] == 16
    course, guide = (next(t for t in report["tickets"] if t["name"] == n) for n in ("Big course", "Small guide"))
    assert course["creator_hours"] == 40 and guide["creator_hours"] == 12
    assert [t["name"] for t in report["tickets"]] == ["Small guide", "Big course"]
    assert course["within_time_budget"] is False and guide["within_time_budget"] is True
    assert course["budget_flag"] == "over budget: needs 40 hrs, you have 16"
    assert guide["budget_flag"] is None
    assert "fit to the hours budget, then" in report["summary"]

    unbound = run_model(profile, ModelConfig(n_draws=4_000, ranking_metric="p_sale", budget_binds=False), seed=11)
    assert unbound["tickets"][0]["name"] == "Big course", "on the metric alone the course would win"


@pytest.mark.parametrize("name", ["marcus_banker_bb.json", "zero_audience.json", "tiny_account.json"])
def test_revenue_quantiles_are_ordered(name):
    report = run_model(load_profile(EXAMPLES / name), ModelConfig(stability=False, surface=False), seed=42)
    assert report["tickets"] and report["pairs"]
    blocks = [t["revenue"] for t in report["tickets"]]
    blocks += [t["selection_run"]["revenue"] for t in report["tickets"] if t["selection_run"]]
    blocks += [pair["revenue"] for pair in report["pairs"]]
    for revenue in blocks:
        assert revenue["p10"] <= revenue["p25"] <= revenue["median"] <= revenue["p75"] <= revenue["p90"]


@pytest.mark.parametrize("ai_assisted", [False, True])
@pytest.mark.parametrize("name", ["marcus_banker_bb.json", "zero_audience.json", "tiny_account.json"])
def test_fan_chart_quantiles_are_ordered_on_every_day(name, ai_assisted):
    config = ModelConfig(stability=False, surface=False, ai_assisted=ai_assisted)
    report = run_model(load_profile(EXAMPLES / name), config, seed=42)
    keys = ("p10", "p25", "p50", "p75", "p90")
    for ticket in report["tickets"]:
        fan = ticket["fan_chart"]
        assert all(len(fan[k]) == len(fan["day"]) == 31 for k in keys), ticket["name"]
        assert all(fan[k][0] == 0.0 for k in keys), "day 0 is pinned at zero"
        for day, row in zip(fan["day"], zip(*(fan[k] for k in keys))):
            assert list(row) == sorted(row), "%s, day %d: %s" % (ticket["name"], day, row)
        # The last day is the 30-day revenue, so it matches the revenue quantiles.
        assert (fan["p25"][-1], fan["p50"][-1], fan["p75"][-1]) == (
            ticket["revenue"]["p25"], ticket["revenue"]["median"], ticket["revenue"]["p75"]
        )
