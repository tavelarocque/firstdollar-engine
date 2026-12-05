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
TYPES = ["download", "course", "meeting", "membership", "webinar", "community"]


def test_report_is_sorted_by_expected_value_and_json_serialisable():
    report = run_model(load_profile(EXAMPLES / "tiny_account.json"), seed=42)
    means = [ticket["revenue"]["mean"] for ticket in report["tickets"]]
    assert means == sorted(means, reverse=True)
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
        assert ticket["conversion"]["weight_on_own_data"] == pytest.approx(400 / 2_400, abs=1e-4)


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
