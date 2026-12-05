"""Experience entries: per-product scores, evidence combination, fit adjustment."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import pytest

from model.conversion import fit_factor
from model.experience import (
    EvidenceItem,
    combine_evidence,
    experience_adjusted,
    fit_spread,
    group_evidence,
    outcome_factor,
    product_experience,
    recency_factor,
    seniority,
    tenure_factor,
)
from model.priors import DEFAULT_CONFIG, ModelConfig
from model.profile import ProfileError, parse_profile
from model.report import run_model

from .helpers import product


def entry(title: str, start: int, end: Optional[int] = None, zone: int = 3, verification: str = "claimed",
          outcomes: Optional[List[Any]] = None, topic: Optional[str] = None) -> Dict[str, Any]:
    return {"title": title, "topic": topic or title, "start_year": start, "end_year": end, "job_zone": zone,
            "verification": verification, "outcomes": outcomes or [], "notes": ""}


def profile_dict(experience=None, products=None, factors=None) -> Dict[str, Any]:
    data: Dict[str, Any] = {
        "as_of": "2026-12-05",
        "constraints": {"hours_per_week": 10, "calls": True},
        "audience": {"platform": "instagram", "followers": 5_000, "avg_views_per_post": 1_000,
                     "std_views_per_post": 500, "segments": [{"name": "Segment A", "share": 0.5}]},
        "candidate_products": products or [product("Guide", fit=0.6), product("Course", ptype="course", fit=0.6)],
    }
    if experience is not None:
        data["experience"] = experience
    if factors is not None:
        data["factors"] = factors
    return data


def judged(item: Dict[str, Any], *rows) -> Dict[str, Any]:
    item["experience_relevance"] = [{"experience": e, "level": level, "reason": "because"} for e, level in rows]
    return item


def test_components_follow_the_stated_formulas():
    assert [seniority(z) for z in (1, 2, 3, 4, 5)] == pytest.approx([0.6, 0.7, 0.8, 0.9, 1.0])
    assert tenure_factor(0) == 0.0
    assert tenure_factor(4) == pytest.approx((1 - math.exp(-4 / 12)) / (1 - math.exp(-25 / 12)))
    assert tenure_factor(25) == pytest.approx(1.0) and tenure_factor(40) == 1.0, "capped at 1"
    assert tenure_factor(2) - tenure_factor(1) > tenure_factor(12) - tenure_factor(11), "concave"
    assert recency_factor(0) == 1.0 and recency_factor(5) == pytest.approx(0.5)
    assert recency_factor(10) == pytest.approx(0.25)
    assert outcome_factor(0) == 1.0
    assert outcome_factor(2) == pytest.approx(1 + 0.2 * math.log(3))
    assert outcome_factor(50) == 1.4, "capped"
    assert DEFAULT_CONFIG.verification_weight == {"claimed": 0.85, "linked": 0.92, "verified": 1.0}
    assert DEFAULT_CONFIG.verification_sd == {"claimed": 0.10, "linked": 0.06, "verified": 0.03}
    assert DEFAULT_CONFIG.experience_relevance == {"same": 1.0, "adjacent": 0.6, "unrelated": 0.2}
    assert DEFAULT_CONFIG.expertise_loading == {
        "meeting": 1.0, "course": 1.0, "webinar": 0.5, "community": 0.5, "membership": 0.5, "download": 0.25,
    }


def test_entry_score_is_the_product_of_its_parts_and_entries_saturate():
    experience = [
        entry("Analyst", 2022, 2024, zone=4, verification="linked", outcomes=["3 deals closed"]),
        entry("Lifting", 2011, None, zone=3, verification="claimed"),
    ]
    products = [judged(product("Course", ptype="course", fit=0.6), ("Analyst", "same"), ("Lifting", "unrelated"))]
    profile = parse_profile(profile_dict(experience, products))
    exp = product_experience(profile, profile.candidates[0], DEFAULT_CONFIG)
    assert len(exp.careers) == 2, "different topics do not merge"
    analyst, lifting = sorted(exp.careers, key=lambda e: e.title)
    assert analyst.tenure_years == 2 and analyst.years_since == 2
    assert analyst.score == pytest.approx(
        1.0 * 0.9 * tenure_factor(2) * recency_factor(2) * 0.92 * outcome_factor(1)
    )
    assert lifting.tenure_years == 15 and lifting.years_since == 0 and lifting.recency == 1.0
    assert lifting.score == pytest.approx(0.2 * 0.8 * tenure_factor(15) * 1.0 * 0.85 * 1.0)
    assert exp.score == pytest.approx(1 - math.exp(-(analyst.score + lifting.score)))
    assert exp.sd == pytest.approx(
        (analyst.score * 0.06 + lifting.score * 0.10) / (analyst.score + lifting.score)
    )
    assert 0 < exp.score < 1


def test_relevance_changes_the_score_and_unjudged_entries_default_to_unrelated():
    experience = [entry("Lifting", 2011)]
    products = [
        judged(product("Same", fit=0.6), ("Lifting", "same")),
        judged(product("Adjacent", fit=0.6), ("Lifting", "adjacent")),
        product("Unjudged", fit=0.6),
    ]
    profile = parse_profile(profile_dict(experience, products))
    scores = {c.name: product_experience(profile, c, DEFAULT_CONFIG) for c in profile.candidates}
    base = scores["Same"].entries[0].score
    assert scores["Adjacent"].entries[0].score == pytest.approx(0.6 * base)
    assert scores["Unjudged"].entries[0].score == pytest.approx(0.2 * base)
    assert scores["Unjudged"].entries[0].relevance_judged is False
    assert scores["Same"].entries[0].relevance_reason == "because"
    assert any("has no relevance judgement for: Lifting" in w for w in profile.warnings)


def test_precision_weighted_combination_matches_the_formula():
    assert DEFAULT_CONFIG.factor_prior_mean == 0.5 and DEFAULT_CONFIG.factor_prior_sd == 0.25
    assert combine_evidence([], DEFAULT_CONFIG) == pytest.approx((0.5, 0.25)), "no evidence: the prior"
    items = [EvidenceItem("a", x=0.8, sigma=0.1), EvidenceItem("b", x=0.4, sigma=0.2, r=0.5, decay=0.5)]
    w_a, w_b, prior = 1 / 0.01, 0.25 / 0.04, 1 / 0.0625
    score, sd = combine_evidence(items, DEFAULT_CONFIG)
    assert score == pytest.approx((0.5 * prior + 0.8 * w_a + 0.4 * w_b) / (prior + w_a + w_b))
    assert sd == pytest.approx((prior + w_a + w_b) ** -0.5)
    weak, _ = combine_evidence([EvidenceItem("a", x=0.9, sigma=0.05)], DEFAULT_CONFIG)
    assert weak > 0.88, "the prior is weak, so good evidence dominates"


def test_correlated_evidence_is_counted_once():
    separate = [EvidenceItem("shares", 0.8, 0.1), EvidenceItem("comments", 0.8, 0.1)]
    grouped = [EvidenceItem("shares", 0.8, 0.1, group="posts"), EvidenceItem("comments", 0.6, 0.1, group="posts")]
    merged = group_evidence(grouped)
    assert len(merged) == 1 and merged[0].x == pytest.approx(0.7) and merged[0].sigma == pytest.approx(0.1)
    _, sd_separate = combine_evidence(separate, DEFAULT_CONFIG)
    _, sd_grouped = combine_evidence(grouped, DEFAULT_CONFIG)
    _, sd_single = combine_evidence([EvidenceItem("one", 0.7, 0.1)], DEFAULT_CONFIG)
    assert sd_grouped == pytest.approx(sd_single), "two metrics from the same posts add no extra precision"
    assert sd_separate < sd_grouped


def test_experience_moves_fit_by_the_format_loading():
    experience = [entry("Expert", 1996, None, zone=5, verification="verified", outcomes=["a", "b", "c"])]
    rows = [("Expert", "same")]
    products = [
        judged(product("Guide", fit=0.6), *rows),
        judged(product("Course", ptype="course", fit=0.6), *rows),
        judged(product("Talk", ptype="webinar", fit=0.6), *rows),
    ]
    profile = parse_profile(profile_dict(experience, products))
    adjusted, detail = experience_adjusted(profile, DEFAULT_CONFIG)
    guide, course, talk = detail["Guide"], detail["Course"], detail["Talk"]
    assert guide.factor == pytest.approx(course.factor) and guide.factor > 0.5
    for exp, loading in ((guide, 0.25), (course, 1.0), (talk, 0.5)):
        assert exp.loading == loading
        assert exp.fit_after == pytest.approx(0.6 + loading * 0.15 * (exp.factor - 0.5) / 0.5)
    assert course.fit_after > talk.fit_after > guide.fit_after > 0.6
    assert [c.fit_score for c in adjusted] == [guide.fit_after, course.fit_after, talk.fit_after]

    thin = parse_profile(profile_dict([entry("Newcomer", 2026)], [judged(product("Course", ptype="course", fit=0.6), ("Newcomer", "same"))]))
    weak = product_experience(thin, thin.candidates[0], DEFAULT_CONFIG)
    assert weak.factor < 0.5 and weak.fit_after < 0.6, "thin experience lowers the fit of a format that leans on it"


def test_interview_factor_scores_are_a_second_evidence_item():
    experience = [entry("Lifting", 2011)]
    products = [judged(product("Course", ptype="course", fit=0.6), ("Lifting", "same"))]
    plain = parse_profile(profile_dict(experience, products))
    factors = {"expertise_depth": {"mean": 0.9, "sd": 0.1, "quotes": ["q"]}}
    backed = parse_profile(profile_dict(experience, products, factors))
    a = product_experience(plain, plain.candidates[0], DEFAULT_CONFIG)
    b = product_experience(backed, backed.candidates[0], DEFAULT_CONFIG)
    assert b.expertise[0] > a.expertise[0] and b.expertise[1] < a.expertise[1]
    assert b.credibility == pytest.approx(a.credibility)


def test_no_experience_entries_changes_nothing():
    config = ModelConfig(n_draws=2_000)
    products = [product("Guide", fit=0.7), product("Course", ptype="course", fit=0.5)]
    report = run_model(parse_profile(profile_dict(None, products)), config, seed=7)
    for ticket in report["tickets"]:
        assert ticket["experience"] is None
        assert ticket["fit_after_experience"] == ticket["fit_score"]
        step = next(s for s in ticket["drivers"]["steps"] if s["key"] == "experience")
        assert step["value"] == 1.0 and "No experience entries" in step["reason"]
    assert report["fit_spread"]["judged"] == pytest.approx(report["fit_spread"]["after_experience"])

    experience = [entry("Expert", 1996, None, zone=5, verification="verified", outcomes=["a"])]
    judged_products = [judged(dict(p), ("Expert", "same")) for p in products]
    off = run_model(parse_profile(profile_dict(experience, judged_products)), ModelConfig(n_draws=2_000, experience=False), seed=7)
    for before, after in zip(report["tickets"], off["tickets"]):
        assert before["revenue"] == after["revenue"], "switched off: same numbers"
    assert "switched off" in next(s for s in off["tickets"][0]["drivers"]["steps"] if s["key"] == "experience")["reason"]


def test_experience_driver_line_and_ticket_block():
    experience = [entry("IB Associate", 2022, None, zone=5, verification="linked", outcomes=["6 deals"])]
    products = [judged(product("Course", ptype="course", fit=0.6), ("IB Associate", "same")), product("Guide", fit=0.5)]
    report = run_model(parse_profile(profile_dict(experience, products)), ModelConfig(n_draws=2_000), seed=7)
    ticket = next(t for t in report["tickets"] if t["name"] == "Course")
    block = ticket["experience"]
    step = next(s for s in ticket["drivers"]["steps"] if s["key"] == "experience")
    expected = float(fit_factor(block["fit_after"], DEFAULT_CONFIG) / fit_factor(0.6, DEFAULT_CONFIG))
    assert step["value"] == pytest.approx(expected, abs=1e-3) and block["multiplier"] == pytest.approx(expected, abs=1e-3)
    assert step["value"] != 1.0
    assert step["reason"].startswith("Experience: x%.2f (IB Associate, 4 yrs, linked, 6 deals)" % expected)
    assert "ASSUMPTION" in step["reason"] and "Lagakos et al. 2018" in step["reason"]
    assert block["entries"][0]["title"] == "IB Associate" and block["entries"][0]["relevance_level"] == "same"
    assert ticket["fit_score"] == 0.6 and ticket["fit_after_experience"] == pytest.approx(block["fit_after"], abs=1e-4)
    drivers = ticket["drivers"]
    rate = drivers["base_rate"]
    for s in drivers["steps"]:
        rate *= s["value"]
    assert rate == pytest.approx(drivers["final_rate"], rel=1e-9)
    assert report["assumptions"]["experience_fit_shift"] == 0.15


def test_fit_spread_guard_checks_the_final_spread_and_the_experience_step():
    from model.experience import FIT_SPREAD_FINAL_WARNING

    assert FIT_SPREAD_FINAL_WARNING == (
        "Judged fit scores are too uncertain to separate products much; ranking is driven mainly by "
        "format, price, segment and budget."
    )
    ok = fit_spread([0.5, 0.7, 0.9], [0.52, 0.7, 0.88], [0.6, 0.7, 0.8], DEFAULT_CONFIG)
    assert ok["judged"] == pytest.approx(0.2) and ok["after_experience"] == pytest.approx(0.18)
    assert ok["after_shrinkage"] == pytest.approx(0.1)
    assert ok["warning"] is None and ok["experience_warning"] is None and not ok["collapsed"]

    shrunk = fit_spread([0.5, 0.7, 0.9], [0.5, 0.7, 0.9], [0.68, 0.7, 0.72], DEFAULT_CONFIG)
    assert shrunk["final_below_threshold"] and shrunk["warning"] == FIT_SPREAD_FINAL_WARNING
    assert shrunk["experience_warning"] is None, "the experience step did not flatten anything"

    flattened = fit_spread([0.5, 0.7, 0.9], [0.69, 0.70, 0.71], [0.7, 0.7, 0.7], DEFAULT_CONFIG)
    assert flattened["collapsed"] and "fell from 0.200 to 0.010" in flattened["experience_warning"]
    assert flattened["warning"] == FIT_SPREAD_FINAL_WARNING
    assert fit_spread([0.5], [0.5], [0.5], DEFAULT_CONFIG)["judged"] is None


def test_marcus_json_carries_the_final_fit_spread_warning():
    from model.experience import FIT_SPREAD_FINAL_WARNING
    from model.profile import load_profile

    from .helpers import EXAMPLES

    report = run_model(load_profile(EXAMPLES / "marcus_banker_bb.json"), ModelConfig(n_draws=1_000), seed=42)
    assert report["fit_spread"]["after_shrinkage"] < 0.05
    assert report["fit_spread"]["warning"] == FIT_SPREAD_FINAL_WARNING
    assert FIT_SPREAD_FINAL_WARNING in report["model_warnings"] and FIT_SPREAD_FINAL_WARNING in report["warnings"]
    assert FIT_SPREAD_FINAL_WARNING in report["summary"]


def test_bad_experience_entries_are_reported():
    experience = [
        {"title": "", "start_year": 2020},
        {"title": "A", "start_year": 2020, "end_year": 2019},
        {"title": "B", "start_year": 2020, "verification": "trust me"},
        {"title": "C", "start_year": 2020, "job_zone": 9},
        {"title": "D", "start_year": 2020, "outcomes": "many"},
        {"title": "E"},
    ]
    products = [dict(product("Guide"), experience_relevance=[{"experience": "A", "level": "close"}])]
    with pytest.raises(ProfileError) as error:
        parse_profile(profile_dict(experience, products))
    text = "\n".join(error.value.problems)
    assert "experience[0].title is missing" in text
    assert "experience[1].end_year (2019) is before start_year (2020)" in text
    assert "experience[2].verification must be one of claimed, linked, verified" in text
    assert "experience[3].job_zone must be at most 5" in text
    assert "experience[4].outcomes must be a list of strings" in text
    assert "experience[5].start_year is missing" in text
    assert "experience_relevance[0].level must be one of same, adjacent, unrelated" in text


def test_marcus_training_program_gains_and_recruiting_course_loses():
    from model.profile import load_profile

    from .helpers import EXAMPLES

    profile = load_profile(EXAMPLES / "marcus_banker_bb.json")
    assert profile.as_of_year == 2026 and len(profile.experience) == 4
    _, detail = experience_adjusted(profile, DEFAULT_CONFIG)
    program, course = detail["The 4-Hour Banker Program"], detail["Non-Target to IB: recruiting mini course"]
    assert program.top_careers[0].title == "Strength training" and program.top_careers[0].tenure_years == 15
    banking = next(c for c in course.careers if c.title == "Investment Banking Associate, M&A")
    assert banking.roles == ("Investment Banking Analyst, M&A", "Investment Banking Associate, M&A")
    assert banking.tenure_years == 4 and banking.seniority == 1.0 and banking.verification_level == "linked"
    assert banking.outcome_count == 6 and banking.outcomes == ("6 deals closed",)
    assert len(course.careers) == 3 and len(course.entries) == 4
    assert program.score > course.score, "15 years of training outweighs a 4-year banking career"
    assert program.fit_after > program.fit_before and course.fit_after < course.fit_before
    assert course.loading == 1.0 and program.loading == 0.25
    assert not [w for w in profile.warnings if "relevance" in w], "every entry is judged for every product"


def test_consecutive_entries_in_the_same_field_merge_into_one_career():
    from model.experience import merge_careers

    experience = [
        entry("Analyst", 2022, 2024, zone=4, verification="linked", topic="banking",
              outcomes=[{"text": "deals closed", "count": 3}]),
        entry("Associate", 2024, None, zone=5, verification="claimed", topic="Banking",
              outcomes=[{"text": "Deals closed", "count": 3}, "led a team"]),
        entry("Lifting", 2011, None, topic="training"),
    ]
    products = [judged(product("Course", ptype="course", fit=0.6), ("Analyst", "same"), ("Associate", "adjacent"))]
    profile = parse_profile(profile_dict(experience, products))
    careers = merge_careers(profile.experience, 2026, DEFAULT_CONFIG)
    banking, lifting = careers
    assert banking.roles == ("Analyst", "Associate") and banking.title == "Associate"
    assert banking.tenure_years == 4, "2022 to 2024 plus 2024 to now, the shared year counted once"
    assert banking.job_zone == 5, "the latest role's job zone"
    assert banking.verification == "linked", "the best verification level"
    assert banking.end_year is None and banking.outcome_count == 7
    assert [str(o) for o in banking.outcomes] == ["6 deals closed", "led a team"]
    assert lifting.roles == ("Lifting",)

    exp = product_experience(profile, profile.candidates[0], DEFAULT_CONFIG)
    career = next(c for c in exp.careers if c.title == "Associate")
    assert career.relevance_level == "same", "the best judged relevance among the roles"
    assert career.score == pytest.approx(1.0 * 1.0 * tenure_factor(4) * 1.0 * 0.92 * outcome_factor(7))
    assert career.score > sum(e.score for e in exp.entries if e.counted_in == "Associate"), (
        "one 4-year career scores more than two 2-year roles on a concave tenure curve"
    )
    assert {e.title: e.counted_in for e in exp.entries} == {"Analyst": "Associate", "Associate": "Associate", "Lifting": "Lifting"}
    assert exp.score == pytest.approx(1 - math.exp(-sum(c.score for c in exp.careers)))


def test_overlaps_count_once_and_gaps_break_a_career():
    from model.experience import merge_careers

    overlapping = parse_profile(profile_dict([
        entry("A", 2010, 2015, topic="x"), entry("B", 2013, 2018, topic="x"),
    ])).experience
    (career,) = merge_careers(overlapping, 2026, DEFAULT_CONFIG)
    assert career.tenure_years == 8 and career.end_year == 2018

    near = parse_profile(profile_dict([entry("A", 2010, 2014, topic="x"), entry("B", 2015, 2018, topic="x")])).experience
    (joined,) = merge_careers(near, 2026, DEFAULT_CONFIG)
    assert joined.tenure_years == 7, "a one-year gap still chains, but the gap year is not counted"

    far = parse_profile(profile_dict([entry("A", 2010, 2012, topic="x"), entry("B", 2016, 2018, topic="x")])).experience
    assert len(merge_careers(far, 2026, DEFAULT_CONFIG)) == 2
    assert len(merge_careers(overlapping, 2026, ModelConfig(merge_careers=False))) == 2


def test_outcome_counts_are_parsed_and_checked():
    profile = parse_profile(profile_dict([entry("A", 2020, outcomes=[{"text": "deals closed", "count": 6}, "a podium"])]))
    (item,) = profile.experience
    assert item.outcome_count == 7 and str(item.outcomes[0]) == "6 deals closed" and str(item.outcomes[1]) == "a podium"
    with pytest.raises(ProfileError) as error:
        parse_profile(profile_dict([entry("A", 2020, outcomes=[{"text": "deals", "count": -1}])]))
    assert "outcomes count must be a number of 0 or more" in "\n".join(error.value.problems)
