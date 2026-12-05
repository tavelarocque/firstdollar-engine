"""Per-post data, reach source, purchasing power, intent, momentum, sources."""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional

import numpy as np
import pytest

from model.cli import main
from model.conversion import typical_reach
from model.priors import DEFAULT_CONFIG, ModelConfig
from model.profile import ProfileError, parse_profile
from model.report import run_model
from model.signals import (
    audience_signals,
    fit_post_views,
    intent_signals,
    momentum_signals,
    purchasing_power,
    reach_posts,
    resolve_reach,
)

from .helpers import product

VIEWS = [1200, 800, 4000, 950, 2100, 640, 1500, 3100, 720, 1800, 2600, 1100]


def post(views: float, date: str = "2026-11-01", **extra: Any) -> Dict[str, Any]:
    item: Dict[str, Any] = {"date": date, "label": "post", "views": views}
    item.update(extra)
    return item


def profile_dict(
    posts: Optional[List[Dict[str, Any]]] = None,
    avg_views: Optional[float] = 1_000,
    std_views: Optional[float] = 500,
    past_sales: Optional[Dict[str, Any]] = None,
    **audience_extra: Any,
) -> Dict[str, Any]:
    audience: Dict[str, Any] = {
        "platform": "instagram",
        "followers": 5_000,
        "avg_views_per_post": avg_views,
        "std_views_per_post": std_views,
        "segments": [{"name": "Segment A", "share": 0.5}],
    }
    if posts is not None:
        audience["posts"] = posts
    audience.update(audience_extra)
    return {
        "constraints": {"hours_per_week": 10, "calls": True},
        "audience": audience,
        "past_sales": past_sales,
        "candidate_products": [product("Guide", fit=0.6), product("Course", ptype="course", fit=0.5)],
    }


def twelve_posts() -> List[Dict[str, Any]]:
    return [post(v, shares=v * 0.01, comments=v * 0.001) for v in VIEWS]


# ---- parsing ---------------------------------------------------------------


def test_posts_growth_and_breakdowns_are_parsed():
    data = profile_dict(
        posts=[
            post(1000, likes=50, comments=3, reposts=2, shares=9, tags=["Immature", " Spike "]),
            post(500, sponsored=True),
            post(700, date=None),
        ],
        growth=[{"days": 30, "net_followers": 46, "gross_follows": 100}, {"days": 7, "net_followers": 10, "gross_follows": 25}],
        countries=[{"label": "United States", "share": 0.6}],
        gender=[{"label": "Women", "share": 0.7}, {"label": "Men", "share": 0.3}],
        languages=[{"label": "English", "share": 0.9}],
    )
    profile = parse_profile(data)
    audience = profile.audience
    first, second, third = audience.posts
    assert (first.views, first.likes, first.comments, first.reposts, first.shares) == (1000, 50, 3, 2, 9)
    assert first.tags == ("immature", "spike") and first.date == "2026-11-01"
    assert second.sponsored and not first.sponsored and third.date is None
    assert [w.days for w in audience.growth] == [7, 30], "windows are sorted by length"
    assert audience.countries[0].label == "United States" and audience.countries[0].share == 0.6
    assert [row.label for row in audience.gender] == ["Women", "Men"]
    assert audience.languages[0].share == 0.9
    assert any("no date" in warning for warning in profile.warnings)


def test_bad_post_fields_are_reported_together():
    data = profile_dict(
        posts=[
            post(None),
            post(100, date="last tuesday"),
            post(100, sponsored="yes"),
            post(100, tags="immature"),
            post(-5),
            "not an object",
        ]
    )
    with pytest.raises(ProfileError) as error:
        parse_profile(data)
    text = "\n".join(error.value.problems)
    assert "audience.posts[0].views is missing" in text
    assert "audience.posts[1].date must look like 2026-11-30" in text
    assert "audience.posts[2].sponsored must be true or false" in text
    assert "audience.posts[3].tags must be a list of strings" in text
    assert "audience.posts[4].views must be at least 0" in text
    assert "audience.posts[5] must be an object" in text


def test_shares_entered_as_percentages_raise_a_warning():
    data = profile_dict(countries=[{"label": "United States", "share": 0.6}, {"label": "India", "share": 0.5}])
    assert any("audience.countries shares add up to 1.10" in w for w in parse_profile(data).warnings)
    with pytest.raises(ProfileError) as error:
        parse_profile(profile_dict(countries=[{"label": "United States", "share": 29.1}]))
    assert "audience.countries[0].share must be at most 1" in "\n".join(error.value.problems)


def test_average_views_can_come_from_the_posts():
    profile = parse_profile(profile_dict(posts=twelve_posts(), avg_views=None, std_views=None))
    assert profile.audience.views_source == "posts"
    assert profile.audience.avg_views_per_post == pytest.approx(np.mean(VIEWS))
    assert profile.audience.std_views_per_post == pytest.approx(np.std(VIEWS, ddof=1))

    stated = parse_profile(profile_dict(posts=twelve_posts()))
    assert stated.audience.views_source == "profile" and stated.audience.avg_views_per_post == 1_000

    with pytest.raises(ProfileError) as error:
        parse_profile(profile_dict(posts=twelve_posts()[:9], avg_views=None))
    assert "audience.avg_views_per_post is missing or null" in "\n".join(error.value.problems)


def test_factors_and_sources_are_carried_through():
    data = profile_dict()
    data["factors"] = None
    data["sources"] = {
        "audience.followers": "dashboard",
        "factors": "missing",
        "constraints.income_target": "missing",
    }
    profile = parse_profile(data)
    assert profile.factors is None
    assert profile.missing_fields == ["constraints.income_target", "factors"]
    report = run_model(profile, ModelConfig(n_draws=500), seed=1)
    assert report["factors"] is None
    assert report["sources"]["audience.followers"] == "dashboard"
    assert report["missing_fields"] == ["constraints.income_target", "factors"]
    assert "MISSING FROM THE PROFILE" in report["summary"] and "Factors: not scored yet." in report["summary"]

    data["factors"] = {"credibility": {"score": 0.7, "quote": "ten years on nights"}}
    assert parse_profile(data).factors["credibility"]["score"] == 0.7

    data["sources"] = ["missing"]
    with pytest.raises(ProfileError) as error:
        parse_profile(data)
    assert "sources must be an object" in "\n".join(error.value.problems)


# ---- reach -----------------------------------------------------------------


def test_lognormal_fit_matches_numpy_and_skips_sponsored_and_immature_posts():
    posts = twelve_posts() + [post(90_000, sponsored=True), post(5, tags=["immature"]), post(0)]
    audience = parse_profile(profile_dict(posts=posts)).audience
    usable = reach_posts(audience)
    assert len(usable) == 12
    fit = fit_post_views(usable)
    logs = np.log(VIEWS)
    assert fit.n == 12
    assert fit.median == pytest.approx(np.median(VIEWS))
    assert fit.geometric_mean == pytest.approx(np.exp(logs.mean()))
    assert fit.log_sd == pytest.approx(logs.std(ddof=1))
    assert fit.implied_mean == pytest.approx(np.exp(logs.mean() + 0.5 * logs.var(ddof=1)))
    assert fit.sample_mean == pytest.approx(np.mean(VIEWS))
    assert fit_post_views(usable[:1]) is None


def test_the_post_fit_replaces_the_aggregate_reach_when_there_are_enough_posts():
    assert DEFAULT_CONFIG.reach_source == "auto" and DEFAULT_CONFIG.min_posts_for_reach_fit == 10
    audience = parse_profile(profile_dict(posts=twelve_posts())).audience
    logs = np.log(VIEWS)
    reach = resolve_reach(audience, DEFAULT_CONFIG)
    assert reach.source == "posts"
    assert reach.centre == pytest.approx(np.exp(logs.mean() + 0.5 * logs.var(ddof=1)) * 6 * 0.6)
    assert reach.sigma == pytest.approx(logs.std(ddof=1)), "promotion posts move together by default"
    assert "own 12 organic posts" in reach.note and "replace the follower-tier prior" in reach.note

    independent = resolve_reach(audience, ModelConfig(promo_view_correlation=0.0))
    assert independent.sigma < reach.sigma and independent.centre == pytest.approx(reach.centre)


def test_too_few_posts_fall_back_to_the_profile_average_and_say_so():
    audience = parse_profile(profile_dict(posts=twelve_posts()[:9])).audience
    for source in ("auto", "posts"):
        reach = resolve_reach(audience, ModelConfig(reach_source=source))
        assert reach.source == "profile"
        assert reach.centre == pytest.approx(1_000 * 6 * 0.6)
        assert reach.sigma == pytest.approx(math.sqrt(math.log1p(0.25)))
        assert "only 9 usable organic posts, and the fit needs 10" in reach.note

    no_posts = resolve_reach(parse_profile(profile_dict()).audience, DEFAULT_CONFIG)
    assert no_posts.source == "profile" and no_posts.note == "Promo impressions use the profile's average views per post."


def test_reach_source_can_be_forced_to_the_profile_or_the_tier_prior():
    audience = parse_profile(profile_dict(posts=twelve_posts())).audience
    aggregate = resolve_reach(audience, ModelConfig(reach_source="profile"))
    assert aggregate.source == "profile" and aggregate.centre == pytest.approx(3_600)

    tier = resolve_reach(audience, ModelConfig(reach_source="tier"))
    assert tier.source == "tier"
    assert tier.centre == pytest.approx(float(typical_reach(5_000, DEFAULT_CONFIG)))
    assert tier.sigma == DEFAULT_CONFIG.reach_sigma_fallback
    assert "5,000 followers" in tier.note

    with pytest.raises(ValueError):
        run_model(parse_profile(profile_dict()), ModelConfig(reach_source="guess"), seed=1)


def test_tickets_and_summary_say_where_reach_came_from():
    profile = parse_profile(profile_dict(posts=twelve_posts()))
    config = ModelConfig(n_draws=2_000)
    fitted = run_model(profile, config, seed=3)
    assert fitted["reach_source"] == "posts"
    assert fitted["signals"]["reach"]["post_fit"]["n"] == 12
    assert fitted["signals"]["reach"]["posts_listed"] == 12
    assert fitted["reach_note"] in fitted["summary"]
    for ticket in fitted["tickets"]:
        assert ticket["reach"]["source"] == "posts"
        assert "organic posts" in ticket["reach"]["source_note"]

    tier = run_model(profile, ModelConfig(n_draws=2_000, reach_source="tier"), seed=3)
    assert tier["reach_source"] == "tier"
    assert tier["tickets"][0]["reach"]["centre"] == pytest.approx(
        float(typical_reach(5_000, DEFAULT_CONFIG)), abs=0.1
    )
    assert tier["tickets"][0]["reach"]["centre"] != fitted["tickets"][0]["reach"]["centre"]
    assert fitted["signals"]["reach"]["tier_prior_centre"] == pytest.approx(tier["tickets"][0]["reach"]["centre"], abs=0.1)


def test_excluded_posts_are_listed_with_the_reason():
    posts = twelve_posts() + [post(90_000, sponsored=True, label="ad"), post(5, tags=["immature"], label="new")]
    signals = audience_signals(parse_profile(profile_dict(posts=posts)), DEFAULT_CONFIG)
    excluded = {row["label"]: row["reason"] for row in signals["reach"]["posts_excluded"]}
    assert excluded == {"ad": "sponsored", "new": "immature"}
    assert signals["reach"]["posts_listed"] == 14 and signals["reach"]["posts_used"] == 12


# ---- purchasing power ------------------------------------------------------


def test_purchasing_power_index_from_the_country_mix():
    countries = [
        {"label": "United States", "share": 0.30},
        {"label": "canada", "share": 0.10},
        {"label": "India", "share": 0.20},
        {"label": "Atlantis", "share": 0.10},
    ]
    audience = parse_profile(profile_dict(countries=countries)).audience
    power = purchasing_power(audience, DEFAULT_CONFIG)
    weights = DEFAULT_CONFIG.purchasing_power_weights
    assert weights == {"tier_1": 1.0, "mid": 0.6, "low": 0.25}
    assert power.unlisted_share == pytest.approx(0.30)
    assert power.defaulted_countries == ["Atlantis"]
    assert power.tier_shares["tier_1"] == pytest.approx(0.40)
    assert power.tier_shares["low"] == pytest.approx(0.20)
    assert power.tier_shares["mid"] == pytest.approx(0.40), "unknown country and unlisted share get the default tier"
    assert power.index == pytest.approx(0.40 * 1.0 + 0.20 * 0.25 + 0.40 * 0.6)
    assert power.multiplier == pytest.approx(power.index) and power.applied

    assert purchasing_power(parse_profile(profile_dict()).audience, DEFAULT_CONFIG) is None
    off = purchasing_power(audience, ModelConfig(purchasing_power=False))
    assert off.multiplier == 1.0 and not off.applied and off.index == pytest.approx(power.index)


def test_purchasing_power_scales_conversion_and_shows_in_the_drivers():
    countries = [{"label": "United States", "share": 0.5}, {"label": "India", "share": 0.5}]
    config = ModelConfig(n_draws=2_000)
    plain = run_model(parse_profile(profile_dict()), config, seed=5)
    mixed = run_model(parse_profile(profile_dict(countries=countries)), config, seed=5)
    index = 0.5 * 1.0 + 0.5 * 0.25
    for before, after in zip(plain["tickets"], mixed["tickets"]):
        assert before["name"] == after["name"]
        assert after["conversion"]["purchasing_power_factor"] == pytest.approx(index)
        assert before["conversion"]["purchasing_power_factor"] == 1.0
        assert after["conversion"]["prior_mean"] == pytest.approx(index * before["conversion"]["prior_mean"], rel=1e-3)
        assert after["p_at_least_one_sale"] < before["p_at_least_one_sale"]
        drivers = after["drivers"]
        step = next(s for s in drivers["steps"] if s["key"] == "purchasing_power")
        assert step["value"] == pytest.approx(index)
        assert "50% tier 1, 50% low" in step["reason"] and "assumptions" in step["reason"]
        rate = drivers["base_rate"]
        for s in drivers["steps"]:
            rate *= s["value"]
        assert rate == pytest.approx(drivers["final_rate"], rel=1e-9)
    untouched = next(s for s in plain["tickets"][0]["drivers"]["steps"] if s["key"] == "purchasing_power")
    assert untouched["value"] == 1.0 and "No country mix" in untouched["reason"]
    assert mixed["signals"]["purchasing_power"]["applied_to"] == "conversion"


def test_purchasing_power_sits_inside_the_multiplier_clip():
    assert "purchasing_power" in DEFAULT_CONFIG.clipped_multipliers
    low_weights = ModelConfig(n_draws=500, purchasing_power_weights={"tier_1": 1.0, "mid": 0.6, "low": 0.05})
    data = profile_dict(countries=[{"label": "India", "share": 1.0}])
    ticket = run_model(parse_profile(data), low_weights, seed=2)["tickets"][0]
    assert ticket["conversion"]["purchasing_power_factor"] == pytest.approx(0.05)
    assert ticket["drivers"]["clipped"], "a stack this low is lifted to the floor"
    assert ticket["conversion"]["stacked_multiplier"] * ticket["conversion"]["clip_factor"] == pytest.approx(0.33, rel=1e-3)


# ---- intent and momentum ---------------------------------------------------


def test_intent_rates_are_pooled_and_recency_weighted():
    assert DEFAULT_CONFIG.intent_half_life_days == 90
    posts = [
        post(1_000, date="2026-11-30", shares=30, comments=2),
        post(4_000, date="2026-09-01", shares=40, comments=4),   # 90 days older: half weight
    ]
    intent = intent_signals(parse_profile(profile_dict(posts=posts)).audience, DEFAULT_CONFIG)
    assert intent["posts_used"] == 2 and intent["used_in_ranking"] is False
    assert intent["share_rate"] == pytest.approx((30 + 0.5 * 40) / (1_000 + 0.5 * 4_000))
    assert intent["comment_rate"] == pytest.approx((2 + 0.5 * 4) / (1_000 + 0.5 * 4_000))
    assert intent["share_rate_unweighted"] == pytest.approx(70 / 5_000)
    assert intent["flagged_posts"] == []
    assert intent_signals(parse_profile(profile_dict()).audience, DEFAULT_CONFIG) is None


def test_a_flagged_outlier_is_listed_without_moving_the_norm():
    normal = [post(1_000, shares=10, comments=1) for _ in range(4)]
    spike = post(200, date="2026-11-20", shares=2, comments=10, label="spike", tags=["immature", "comment_spike_unexplained"])
    sponsored = post(900, shares=90, comments=90, sponsored=True, tags=["ad"])
    intent = intent_signals(parse_profile(profile_dict(posts=normal + [spike, sponsored])).audience, DEFAULT_CONFIG)
    assert intent["posts_used"] == 4
    assert intent["comment_rate"] == pytest.approx(0.001), "the spike is not in the norm"
    assert len(intent["flagged_posts"]) == 1, "sponsored posts are not organic outliers"
    flagged = intent["flagged_posts"][0]
    assert flagged["label"] == "spike" and flagged["tags"] == ["immature", "comment_spike_unexplained"]
    assert flagged["comment_rate"] == pytest.approx(0.05)
    assert flagged["comment_rate_vs_norm"] == pytest.approx(50.0)
    assert flagged["in_norm"] is False


def test_momentum_is_net_followers_over_gross_follows():
    growth = [
        {"days": 7, "net_followers": 40, "gross_follows": 100},
        {"days": 30, "net_followers": 300, "gross_follows": 500},
        {"days": 90, "net_followers": 50, "gross_follows": None},
    ]
    momentum = momentum_signals(parse_profile(profile_dict(growth=growth)).audience)
    assert [w["retention"] for w in momentum["windows"]] == [pytest.approx(0.4), pytest.approx(0.6), None]
    assert momentum["used_in_ranking"] is False
    assert momentum_signals(parse_profile(profile_dict()).audience) is None


def test_signals_do_not_change_the_ranking_inputs():
    config = ModelConfig(n_draws=2_000)
    plain = run_model(parse_profile(profile_dict()), config, seed=9)
    extras = profile_dict(
        growth=[{"days": 7, "net_followers": 40, "gross_follows": 100}],
        posts=[post(1_000, shares=500, comments=400) for _ in range(5)],   # too few for the reach fit
    )
    with_signals = run_model(parse_profile(extras), config, seed=9)
    for before, after in zip(plain["tickets"], with_signals["tickets"]):
        assert before["revenue"] == after["revenue"]
        assert before["p_at_least_one_sale"] == after["p_at_least_one_sale"]
    assert "AUDIENCE SIGNALS" in with_signals["summary"] and "AUDIENCE SIGNALS" not in plain["summary"]
    assert "Momentum (net followers / new follows): 7d 40%" in with_signals["summary"]


# ---- conversion basis ------------------------------------------------------


@pytest.mark.parametrize("past_sales", [None, {"count": 0, "viewers": 0, "avg_price": None}])
def test_output_says_conversion_is_prior_only_without_a_sales_history(past_sales):
    report = run_model(parse_profile(profile_dict(past_sales=past_sales)), ModelConfig(n_draws=500), seed=1)
    assert report["conversion_basis"] == "prior_only"
    assert "conversion is prior-only until the first launch" in report["conversion_note"]
    assert "conversion is prior-only until the first launch" in report["summary"]
    assert all(t["conversion"]["weight_on_own_data"] == 0 for t in report["tickets"])


def test_output_does_not_say_prior_only_when_there_are_sales():
    sales = {"count": 3, "viewers": 2_000, "avg_price": 40}
    report = run_model(parse_profile(profile_dict(past_sales=sales)), ModelConfig(n_draws=500), seed=1)
    assert report["conversion_basis"] == "prior_and_own_sales"
    assert "prior-only" not in report["summary"]


# ---- command line ----------------------------------------------------------


def test_cli_reach_source_flag(tmp_path, capsys):
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile_dict(posts=twelve_posts())), encoding="utf-8")
    assert main(["run", str(path), "--seed", "4", "--draws", "500", "--json"]) == 0
    fitted = json.loads(capsys.readouterr().out)
    assert main(["run", str(path), "--seed", "4", "--draws", "500", "--json", "--reach-source", "tier"]) == 0
    tier = json.loads(capsys.readouterr().out)
    assert fitted["reach_source"] == "posts" and tier["reach_source"] == "tier"
    assert fitted["assumptions"]["reach_source"] == "auto" and tier["assumptions"]["reach_source"] == "tier"
    assert tier["signals"]["reach"]["post_fit"] is None or tier["signals"]["reach"]["posts_listed"] == 12


# ---- factor sheet and the demo persona -------------------------------------


def test_factor_quotes_are_checked_against_the_interview():
    data = profile_dict()
    data["interview"] = {"work": "Four years in IB, closed six deals.", "goal": "No calls."}
    data["factors"] = {
        "credibility": {"mean": 0.6, "sd": 0.1, "quotes": ["Four years in IB, closed six deals."]},
        "reach": {"mean": 0.5, "quotes": ["I have a million followers."]},
        "demand_pull": {"mean": 1.4, "quotes": ["No calls."]},
        "expertise_depth": {"mean": 0.5, "quotes": []},
        "charisma": {"mean": 0.5, "quotes": ["No calls."]},
    }
    warnings = "\n".join(parse_profile(data).warnings)
    assert "factors.credibility" not in warnings
    assert "factors.reach quote is not in the interview answers: 'I have a million followers.'" in warnings
    assert "factors.demand_pull.mean should be a number from 0 to 1" in warnings
    assert "factors.expertise_depth has no supporting quote" in warnings
    assert "factors.charisma is not one of the 8 factors" in warnings
    assert "factors.niche_specificity is not scored" in warnings


def test_marcus_demo_persona_is_labelled_fictional_and_runs():
    from model.profile import FACTOR_NAMES, load_profile

    from .helpers import EXAMPLES

    profile = load_profile(EXAMPLES / "marcus_banker_bb.json")
    assert profile.raw["fictional"] is True
    assert profile.raw["note"].startswith("Fictional demo persona. Numbers are invented")
    assert set(profile.factors) == set(FACTOR_NAMES)
    assert not [w for w in profile.warnings if w.startswith("factors.")], "every factor has a verbatim quote"
    assert profile.audience.views_source == "posts"
    assert all(c.fit_sd == 0.15 and c.fit_basis == "judged" for c in profile.candidates)

    report = run_model(profile, ModelConfig(n_draws=2_000), seed=42)
    assert report["reach_source"] == "posts" and report["signals"]["reach"]["posts_used"] == 10, "11 organic posts, the Dec 5 one tagged immature"
    assert report["conversion_basis"] == "prior_only"
    call = report["tickets"][-1]
    assert call["name"] == "1:1 coaching" and call["feasible"] is False
    assert "said no to calls" in " ".join(call["notes"])
    assert report["hours_budget_30_days"] == 16
    assert report["tickets"][0]["fit_basis"] == "judged"
    flagged = report["signals"]["intent"]["flagged_posts"]
    assert [p["label"] for p in flagged] == ["6 AM lift before a 16-hour deal day", "IB analyst vs associate hours"]
    assert flagged[0]["tags"] == ["immature"] and "how_to_demand" in flagged[1]["tags"]
