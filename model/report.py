"""Turn simulations into trade tickets (JSON) and a plain-text summary."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, List, Optional

import numpy as np

from . import priors
from .calibration import calibration_summary
from .conversion import creator_sigma, creator_sigma_warm, fit_factor, revenue_anchor, tier_for_followers, tier_label
from .experience import fit_spread
from .portfolio import PairResult, rank_pairs
from .priors import DEFAULT_CONFIG, ModelConfig
from .after_launch import after_launch
from .referral import referral_block
from .profile import Profile, is_all_segments, unset_segment_warning
from .signals import audience_signals, purchasing_power
from .hours import hours_breakdown
from .launch import launch_timeline, sanity_band, sanity_flag
from .stability import outreach_sensitivity, rank_stability
from .surface import decision_surface
from .warm import warm_reason, warm_summary
from .simulate import (
    ProductSimulation,
    metric_value,
    rank_shown,
    CONFIRMATION_RUN,
    SELECTION_RUN,
    resolve_seed,
    simulate_profile,
)

MAX_PAIRS_IN_REPORT = 10

RANKING_RULE = (
    "Within each budget group, chance of a first sale, highest first. When a product's chance is within "
    "the near-tie band (2 points) of the product directly above it, the one with the higher expected "
    "revenue goes above. Ranked on the figures each ticket shows: the fresh re-simulation for the top "
    "products, the selection run for the rest."
)

PRIOR_ONLY_NOTE = (
    "No sales history: conversion is prior-only until the first launch. It rests on "
    "Stan's averages and the adjustments in the drivers, not on this person's own buyers."
)
OWN_SALES_NOTE = "Conversion blends the prior with this person's own sales history."

RANKING_LABELS = {
    "p_sale": "chance of at least one sale",
    "ev": "expected 30-day revenue",
    "ev_per_hour": "expected revenue per creator-hour",
    "sharpe": "Sharpe-like ratio (mean over spread of revenue per creator-hour)",
}


def _money(value: float) -> float:
    return round(float(value), 2)


def _prob(value: float) -> float:
    return round(float(value), 4)


def _rate(value: float) -> float:
    return float("%.6g" % float(value))


def _key_risk(sim: ProductSimulation, p_sale: float, p_capacity: float, hours: float, budget: float) -> str:
    """One plain sentence naming the biggest thing that could go wrong."""
    if not sim.feasible:
        return sim.notes[0] if sim.notes else "Not feasible under the stated constraints."
    if p_sale < 0.5:
        return (
            "More likely than not to make zero sales in 30 days "
            "(chance of a first sale is %.0f%%)." % (100 * p_sale)
        )
    if p_capacity >= 0.25:
        return (
            "Call capacity (%d calls) is the limit in %.0f%% of scenarios: revenue is capped "
            "by hours, not demand. A higher price would help." % (sim.capacity, 100 * p_capacity)
        )
    if hours > budget:
        return "Needs about %.0f creator-hours in 30 days, more than the %.0f available." % (
            hours,
            budget,
        )
    if sim.posterior.weight_on_own_data < 0.2:
        return (
            "The conversion estimate is %.0f%% platform prior: there is little own sales "
            "data yet, so the range is wide." % (100 * (1 - sim.posterior.weight_on_own_data))
        )
    return "Promo impressions vary a lot from post to post (sigma %.2f), which drives the range." % sim.reach_sigma


def _entry_phrase(entry: Any) -> str:
    """Short description of one career: title, years, verification, outcomes."""
    title = entry.title
    if len(entry.roles) > 1:
        earlier = len(entry.roles) - 1
        title = "%s and %d earlier role%s" % (title, earlier, "" if earlier == 1 else "s")
    years = "%g yrs" % round(entry.tenure_years, 1)
    outcomes = ", ".join(entry.outcomes) if entry.outcomes else "no outcomes listed"
    return "%s, %s, %s, %s" % (title, years, entry.verification_level, outcomes)


def _experience_reason(sim: ProductSimulation, config: ModelConfig) -> str:
    """One line for the experience driver, with the assumptions named."""
    exp = sim.experience
    if exp is None or not exp.careers:
        return "No experience entries in the profile: no adjustment."
    if not exp.applied:
        return "Experience weighting is switched off (experience score %.2f)." % exp.score
    multiplier = float(fit_factor(exp.fit_after, config)) / float(fit_factor(exp.fit_before, config))
    relevant = [e for e in exp.top_careers if e.relevance_level != "unrelated"][:2] or exp.top_careers[:1]
    return (
        "Experience: x%.2f (%s). Experience score %.2f for this product; the %s format leans on "
        "expertise at %g, so fit moves from %.2f to %.2f. ASSUMPTION: the relevance, seniority, "
        "outcome and loading weights and the size of the fit shift are our own choices. The tenure "
        "curve follows Lagakos et al. 2018 and the verification weights a sourced range."
        % (
            multiplier,
            "; ".join(_entry_phrase(e) for e in relevant),
            exp.score,
            sim.product.type,
            exp.loading,
            exp.fit_before,
            exp.fit_after,
        )
    )


def _score_dict(e: Any) -> Dict[str, Any]:
    """Every component of one scored career or entry."""
    return {
        "title": e.title,
        "roles": list(e.roles),
        "counted_in": e.counted_in,
        "relevance_level": e.relevance_level,
        "relevance_reason": e.relevance_reason,
        "relevance_judged": e.relevance_judged,
        "relevance": e.relevance,
        "seniority": round(e.seniority, 4),
        "tenure_years": e.tenure_years,
        "tenure": round(e.tenure, 4),
        "years_since": e.years_since,
        "recency": round(e.recency, 4),
        "verification_level": e.verification_level,
        "verification": e.verification,
        "sd": e.sd,
        "outcomes": list(e.outcomes),
        "outcome_count": e.outcome_count,
        "outcome": round(e.outcome, 4),
        "score": round(e.score, 4),
    }


def _experience_block(sim: ProductSimulation, config: ModelConfig) -> Optional[Dict[str, Any]]:
    """The experience detail of a ticket, or None without experience entries.

    ``careers`` are what the score is built from. ``entries`` are the
    individual entries scored on their own, for transparency; each names the
    career it is counted in.
    """
    exp = sim.experience
    if exp is None or not exp.careers:
        return None
    return {
        "applied": exp.applied,
        "score": round(exp.score, 4),
        "sd": round(exp.sd, 4),
        "format_loading": exp.loading,
        "expertise": {"mean": round(exp.expertise[0], 4), "sd": round(exp.expertise[1], 4)},
        "credibility": {"mean": round(exp.credibility[0], 4), "sd": round(exp.credibility[1], 4)},
        "factor": round(exp.factor, 4),
        "fit_before": round(exp.fit_before, 4),
        "fit_after": round(exp.fit_after, 4),
        "multiplier": round(
            float(fit_factor(exp.fit_after, config)) / float(fit_factor(exp.fit_before, config)), 4
        ),
        "careers": [_score_dict(e) for e in exp.top_careers],
        "entries": [_score_dict(e) for e in exp.entries],
    }


def build_drivers(sim: ProductSimulation, profile: Profile, config: ModelConfig) -> Dict[str, Any]:
    """Waterfall from the base rate to the final conversion rate for a product.

    Rates are purchases per promo impression. The base rate times
    every step's ``value`` equals ``final_rate`` (the posterior mean the
    simulation is centred on). Each step carries ``rate_after`` so the chart
    can be drawn without redoing the arithmetic.
    """
    post = sim.posterior
    product = sim.product
    anchor = config.overall_avg_per_sale
    low, high = config.multiplier_clip

    price_low, price_high = config.price_multiplier_clip
    if abs(sim.price - anchor) < 0.005:
        price_reason = "Priced at the $%.0f anchor: no price effect." % anchor
    elif post.price_factor < post.price_factor_unclipped - 1e-9:
        price_reason = (
            "Priced at $%s: the price effect is capped at x%g (it would be x%.2f). Stan's "
            "averages do not go this low, so a cheaper price is not assumed to convert better."
            % ("{:,.0f}".format(sim.price), price_high, post.price_factor_unclipped)
        )
    elif post.price_factor > post.price_factor_unclipped + 1e-9:
        price_reason = (
            "Priced at $%s: the price effect is floored at x%g (it would be x%.2f). Stan's "
            "averages do not go this high."
            % ("{:,.0f}".format(sim.price), price_low, post.price_factor_unclipped)
        )
    else:
        price_reason = "Priced at $%s, %s the $%.0f anchor: %s products convert %s often (elasticity %s)." % (
            "{:,.0f}".format(sim.price),
            "below" if sim.price < anchor else "above",
            anchor,
            "cheaper" if sim.price < anchor else "dearer",
            "more" if sim.price < anchor else "less",
            "%g" % config.price_elasticity,
        )

    fit = sim.fit
    judged_fit = product.fit_score
    judged_fit_factor = float(fit_factor(judged_fit, config))
    raw_fit_factor = float(fit_factor(fit.raw, config))
    fit_label = "Judged fit score" if product.fit_basis == "judged" else "Interview fit score"
    if judged_fit == 0.5:
        fit_reason = "%s 0.50, give or take %.2f: neutral." % (fit_label, fit.sd)
    else:
        fit_reason = "%s %.2f, give or take %.2f (0.5 is neutral): %s." % (
            fit_label,
            judged_fit,
            fit.sd,
            "a strong match between this person and this product"
            if judged_fit > 0.5
            else "a weak match between this person and this product",
        )
    experience_reason = _experience_reason(sim, config)
    if not config.fit_shrinkage:
        shrink_reason = "Fit shrinkage is switched off."
    elif fit.k >= 1.0:
        shrink_reason = "The fit score is given as certain (sd 0), so it is not shrunk."
    elif abs(fit.shrunk - fit.raw) < 5e-4:
        shrink_reason = "The fit score already sits at %s (%.2f): nothing to shrink." % (
            fit.target_source, fit.target,
        )
    else:
        shrink_reason = (
            "Fit %.2f shrunk to %.2f, toward %s (%.2f), keeping %.0f%% of the gap: a score is a "
            "noisy reading and the best of several is partly luck (Smith and Winkler 2006)."
            % (fit.raw, fit.shrunk, fit.target_source, fit.target, 100 * fit.k)
        )

    units = priors.STAN_UNITS_SOLD_2025.get(product.type)
    if post.format_factor == 1.0:
        format_reason = "No adjustment for the %s format (Stan publishes no unit count for it)." % product.type
    elif units:
        format_reason = "Format demand: %ss sold %s units on Stan in 2025, %s the average of the formats with data." % (
            product.type,
            "{:,.0f}".format(units),
            "above" if post.format_factor > 1 else "below",
        )
    else:
        format_reason = "Format demand multiplier for the %s format." % product.type

    share = profile.segment_share(product.target_segment)
    relevance = "%g" % config.segment_relevance_factor
    if share is None:
        segment_reason = "Segment share unknown for %r: treated as neutral." % product.target_segment
        if is_all_segments(product.target_segment):
            segment_reason = (
                "Targets the whole audience: neutral. The base rate already describes the whole audience at "
                "average relevance; the relevance boost applies only to a targeted segment's own members."
            )
    elif share < config.segment_share_floor:
        segment_reason = "Targets %s: %.0f%% of the audience, floored at %.0f%%, x relevance %s." % (
            product.target_segment,
            100 * share,
            100 * config.segment_share_floor,
            relevance,
        )
    else:
        segment_reason = "Targets %s: %.0f%% of the audience x relevance %s." % (
            product.target_segment,
            100 * share,
            relevance,
        )

    power = purchasing_power(profile.audience, config)
    if power is None:
        power_reason = "No country mix in the profile: no adjustment."
    elif not power.applied:
        power_reason = "Purchasing power adjustment is switched off (index %.2f)." % power.index
    else:
        mix = ", ".join(
            "%.0f%% %s" % (100 * share, tier.replace("_", " "))
            for tier, share in sorted(power.tier_shares.items(), key=lambda item: -item[1])
            if share > 0
        )
        power_reason = (
            "Audience by country: %s (%.0f%% not listed, counted as %s). Purchasing power index %.2f "
            "against a tier 1 audience. The weights are assumptions with no source yet."
            % (
                mix,
                100 * power.unlisted_share,
                config.purchasing_power_default_tier.replace("_", " "),
                power.index,
            )
        )

    stack_label = " x ".join(name.replace("_", " ") for name in config.clipped_multipliers)
    unclipped = (
        post.base_conversion
        * post.price_factor
        * post.fit_factor
        * post.format_factor
        * post.segment_factor
        * post.purchasing_power_factor
        * post.warm_network_factor
    )
    clip_value = post.prior_mean / unclipped
    if abs(clip_value - 1.0) < 1e-9:
        clip_reason = "Stacked %s multiplier %.2f is inside the %g to %g band: no adjustment." % (
            stack_label, post.stacked_multiplier, low, high,
        )
    elif clip_value < 1.0:
        clip_reason = "Stacked %s multiplier %.2f is above the cap of %g: capped." % (
            stack_label, post.stacked_multiplier, high,
        )
    else:
        clip_reason = "Stacked %s multiplier %.2f is below the floor of %g: lifted to the floor." % (
            stack_label, post.stacked_multiplier, low,
        )

    past = profile.past_sales
    if past is None or post.own_viewers <= 0:
        own_reason = "No own sales data yet: the estimate is the prior."
    else:
        rescaled = ""
        if past.avg_price:
            rescaled = " at $%s, worth %.2f sales at this price" % (
                "{:,.0f}".format(past.avg_price),
                post.own_sales,
            )
        own_reason = "Own history: %g sales from %s impressions%s (weight %.0f%% against the prior)." % (
            past.view_count,
            "{:,.0f}".format(past.viewers),
            rescaled,
            100 * post.weight_on_own_data,
        )

    if past is not None and past.warm_count is not None:
        own_reason += " %g sale%s from %g contacts asked directly update the outreach rate instead." % (
            past.warm_count, "" if past.warm_count == 1 else "s", past.warm_asked)

    raw_steps = [
        ("price", "Price", post.price_factor, price_reason),
        ("fit", "Fit", judged_fit_factor, fit_reason),
        ("experience", "Experience", raw_fit_factor / judged_fit_factor, experience_reason),
        ("fit_shrinkage", "Fit shrinkage", post.fit_factor / raw_fit_factor, shrink_reason),
        ("format", "Format demand", post.format_factor, format_reason),
        ("segment", "Target segment", post.segment_factor, segment_reason),
        ("purchasing_power", "Purchasing power", post.purchasing_power_factor, power_reason),
        ("warm_network", "Warm network", post.warm_network_factor, warm_reason(profile, config, sim.outreach_scale, sim.price, sim.product.type)),
        ("clip", "Multiplier clip", clip_value, clip_reason),
        ("own_data", "Own sales data", post.mean / post.prior_mean, own_reason),
    ]
    steps = []
    rate = post.base_conversion
    for key, label, value, reason in raw_steps:
        rate *= value
        steps.append(
            {"key": key, "label": label, "value": float(value), "rate_after": float(rate), "reason": reason}
        )
    return {
        "unit": "purchases per promo impression (views summed over the promotion posts)",
        "base_rate": float(post.base_conversion),
        "base_reason": "Stan average of $%s per month at %s followers, divided by the $%.0f average sale "
        "and a typical %s promo impressions (typical views per post %s from the YouNiverse slope %g, x %d "
        "posts x %g promo reach factor), times the calibration adjustment %.2f.%s"
        % (
            "{:,.0f}".format(post.revenue_anchor),
            "{:,.0f}".format(max(profile.audience.followers, config.conversion_min_followers)),
            anchor,
            "{:,.0f}".format(post.typical_reach),
            "{:,.0f}".format(post.typical_reach / (priors.PLANNED_PROMOTIONS * priors.OVERLAP_DISCOUNT)),
            config.reach_follower_elasticity,
            priors.PLANNED_PROMOTIONS,
            priors.OVERLAP_DISCOUNT,
            post.conversion_adjustment,
            ""
            if profile.audience.followers >= config.conversion_min_followers
            else " Below %s followers the rate per impression is held at its value there (this account has %s)."
            % (
                "{:,.0f}".format(config.conversion_min_followers),
                "{:,.0f}".format(profile.audience.followers),
            ),
        ),
        "steps": steps,
        "final_rate": float(post.mean),
        "clipped": bool(abs(clip_value - 1.0) >= 1e-9),
    }


def _headline(sim: ProductSimulation, profile: Profile, config: ModelConfig) -> Dict[str, Any]:
    """The headline numbers of one simulation run of a product."""
    p10, p25, median, p75, p90 = np.percentile(sim.revenue, [10, 25, 50, 75, 90])
    mean_revenue = float(sim.revenue.mean())
    mean_hours = float(sim.hours.mean())
    target = profile.constraints.income_target
    return {
        "revenue": {
            "mean": _money(mean_revenue),
            "median": _money(median),
            "p10": _money(p10),
            "p25": _money(p25),
            "p75": _money(p75),
            "p90": _money(p90),
            "std": _money(sim.revenue.std()),
        },
        "expected_sales": round(float(sim.sales.mean()), 3),
        "p_at_least_one_sale": _prob(sim.p_sale),
        "p_hit_income_target": _prob(np.mean(sim.revenue >= target)) if target else None,
        "creator_hours": round(mean_hours, 1),
        "revenue_per_creator_hour": _money(mean_revenue / max(mean_hours, 1e-9)),
        "sharpe_like": round(sim.sharpe_like, 4),
        "ranking_metric_value": _rate(metric_value(sim, config.ranking_metric)),
    }


def _channels(sim: ProductSimulation, expected_sales: float) -> Dict[str, Any]:
    """Where the ticket's expected sales come from: the posts (social) or direct outreach (warm).

    The split is taken before any capacity cap and applied to the expected
    sales shown, so the two parts add up to them.
    """
    social, warm = sim.social_expected_sales, sim.warm_expected_sales
    total = social + warm
    warm_share = warm / total if total > 0 else None
    return {
        "promo_impressions": round(sim.reach_centre, 1),
        "social_expected_sales": round(expected_sales * (1.0 - warm_share), 4) if warm_share is not None else 0.0,
        "warm_expected_sales": round(expected_sales * warm_share, 4) if warm_share is not None else 0.0,
        "warm_share": _prob(warm_share) if warm_share is not None else None,
    }


def build_ticket(
    sim: ProductSimulation,
    profile: Profile,
    config: ModelConfig,
    rank: int,
    selection_sim: Optional[ProductSimulation] = None,
) -> Dict[str, Any]:
    """One trade ticket as a JSON-ready dict.

    ``sim`` supplies the headline figures. For a re-simulated winner, ``sim``
    is the fresh confirmation run and ``selection_sim`` is the run that ranked
    it; the latter is reported under ``selection_run``.
    """
    reach_p10, reach_p50, reach_p90 = np.percentile(sim.reach, [10, 50, 90])
    mean_hours = float(sim.hours.mean())
    p_sale = sim.p_sale
    p_capacity = (
        float(np.mean(sim.uncapped_sales >= sim.capacity))
        if sim.capacity is not None and sim.feasible
        else 0.0
    )
    budget = profile.constraints.hours_per_week * config.weeks_per_month
    post = sim.posterior
    notes = list(sim.notes)
    budget_flag = None
    if mean_hours > budget and sim.feasible:
        budget_flag = "over budget: needs %.0f hrs, you have %.0f" % (mean_hours, budget)
        notes.append(
            "Over budget: needs about %.0f creator-hours; the 30-day budget is %.0f." % (mean_hours, budget)
        )
    headline = _headline(sim, profile, config)
    model_risk = _key_risk(sim, p_sale, p_capacity, mean_hours, budget)
    key_risk = model_risk
    if sim.product.key_risk:
        key_risk = sim.product.key_risk
        notes.append("Model risk: " + model_risk)
    sanity = sanity_band(post.mean if sim.feasible else 0.0, config)
    if sim.reach_centre <= 0:
        # No promo impressions: no purchases per 1,000 impressions to report or check.
        sanity["purchases_per_1000"] = None
    flag = sanity_flag(sim.product.name, sanity) if sim.feasible and sim.reach_centre > 0 else None
    if flag:
        notes.append(flag)
    return {
        "rank": rank,
        "name": sim.product.name,
        "type": sim.product.type,
        "target_segment": sim.product.target_segment,
        "segment_share": profile.segment_share(sim.product.target_segment),
        "thesis": sim.product.thesis,
        "fit_score": round(sim.product.fit_score, 4),
        "fit_after_experience": round(sim.fit.raw, 4),
        "experience": _experience_block(sim, config),
        "fit_sd": round(sim.fit.sd, 4),
        "fit_source": sim.product.fit_source,
        "fit_basis": sim.product.fit_basis,
        "fit_shrinkage": {
            "shrunk": round(sim.fit.shrunk, 4),
            "sd_after": round(sim.fit.sd_after, 4),
            "target": round(sim.fit.target, 4),
            "target_source": sim.fit.target_source,
            "weight_on_score": round(sim.fit.k, 4),
            "tau": round(sim.fit.tau, 4),
            "tau_floored": sim.fit.tau_floored,
        },
        "feasible": sim.feasible,
        "price": _money(sim.price),
        "price_source": sim.price_source,
        "resimulated": selection_sim is not None,
        "revenue": headline["revenue"],
        "expected_sales": headline["expected_sales"],
        "p_at_least_one_sale": headline["p_at_least_one_sale"],
        "p_hit_income_target": headline["p_hit_income_target"],
        "creator_hours": headline["creator_hours"],
        "revenue_per_creator_hour": headline["revenue_per_creator_hour"],
        "sharpe_like": headline["sharpe_like"],
        "ranking_metric_value": headline["ranking_metric_value"],
        "selection_run": _headline(selection_sim, profile, config) if selection_sim else None,
        "channels": _channels(sim, headline["expected_sales"]),
        "outreach_expected_sales": round(sim.outreach_expected_sales, 4),
        "outreach_scale": round(sim.outreach_scale, 4),
        "within_time_budget": bool(mean_hours <= budget),
        "budget_flag": budget_flag,
        "hours": hours_breakdown(sim.product, config),
        "launch": launch_timeline(headline["expected_sales"], config),
        "sanity": sanity,
        "capacity": sim.capacity,
        "p_capacity_binds": _prob(p_capacity),
        "reach": {
            "centre": round(sim.reach_centre, 1),
            "effective_centre": round(sim.effective_reach_centre, 1),
            "sigma": round(sim.reach_sigma, 4),
            "source": sim.reach_source,
            "source_note": sim.reach_note,
            "p10": round(float(reach_p10), 1),
            "p50": round(float(reach_p50), 1),
            "p90": round(float(reach_p90), 1),
        },
        "conversion": {
            "tier": post.tier,
            "revenue_anchor": _money(post.revenue_anchor),
            "typical_reach": round(post.typical_reach, 1),
            "conversion_adjustment": round(post.conversion_adjustment, 4),
            "base_conversion": _rate(post.base_conversion),
            "price_factor": round(post.price_factor, 4),
            "price_factor_unclipped": round(post.price_factor_unclipped, 4),
            "fit_factor": round(post.fit_factor, 4),
            "format_factor": round(post.format_factor, 4),
            "segment_share_used": round(sim.segment_share_used, 4),
            "segment_factor": round(post.segment_factor, 4),
            "purchasing_power_factor": round(post.purchasing_power_factor, 4),
            "warm_network_factor": round(post.warm_network_factor, 4),
            "stacked_multiplier": round(post.stacked_multiplier, 4),
            "clip_factor": round(post.clip_factor, 4),
            "prior_mean": _rate(post.prior_mean),
            "prior_pseudo_sales": post.pseudo_sales,
            "prior_pseudo_viewers": round(post.pseudo_viewers, 1),
            "posterior_mean": _rate(post.mean),
            "weight_on_own_data": _prob(post.weight_on_own_data),
            "alpha": _rate(post.alpha),
            "beta": _rate(post.beta),
        },
        "drivers": build_drivers(sim, profile, config),
        "key_risk": key_risk,
        "key_risk_source": "product" if sim.product.key_risk else "model",
        "notes": notes,
        "fan_chart": {
            "day": sim.fan_chart["day"],
            "p10": [_money(v) for v in sim.fan_chart["p10"]],
            "p25": [_money(v) for v in sim.fan_chart["p25"]],
            "p50": [_money(v) for v in sim.fan_chart["p50"]],
            "p75": [_money(v) for v in sim.fan_chart["p75"]],
            "p90": [_money(v) for v in sim.fan_chart["p90"]],
        },
    }


def _pair_dict(pair: PairResult, budget: float) -> Dict[str, Any]:
    """A PairResult as a JSON-ready dict."""
    return {
        "products": [pair.name_a, pair.name_b],
        "same_segment": pair.same_segment,
        "correlation": round(pair.correlation, 4),
        "revenue": {
            "mean": _money(pair.mean),
            "median": _money(pair.median),
            "p10": _money(pair.p10),
            "p25": _money(pair.p25),
            "p75": _money(pair.p75),
            "p90": _money(pair.p90),
            "std": _money(pair.std),
        },
        "p_at_least_one_sale": _prob(pair.p_at_least_one_sale),
        "creator_hours": round(pair.creator_hours, 1),
        "within_time_budget": bool(pair.creator_hours <= budget),
        "revenue_per_creator_hour": _money(pair.revenue_per_creator_hour),
        "sharpe_like": round(pair.sharpe_like, 4),
        "time_split": {
            pair.name_a: round(pair.time_share_a, 4),
            pair.name_b: round(pair.time_share_b, 4),
        },
        "full_kelly_share_first": round(pair.full_kelly_share_a, 4),
        "method": "heuristic: half-Kelly style split of edge over variance, capped",
    }


def _assumptions(config: ModelConfig) -> Dict[str, Any]:
    """The settings that shaped this run, for display next to the results."""
    return {
        "planned_promotions": config.planned_promotions,
        "overlap_discount": config.overlap_discount,
        "reach_sigma_fallback": config.reach_sigma_fallback,
        "reach_source": config.reach_source,
        "min_posts_for_reach_fit": config.min_posts_for_reach_fit,
        "post_tags_excluded_from_reach": list(config.post_tags_excluded_from_reach),
        "intent_half_life_days": config.intent_half_life_days,
        "purchasing_power": config.purchasing_power,
        "warm_network": config.warm_network,
        "warm_conversion_multiplier": config.warm_conversion_multiplier,
        "outreach_rate_low_price": config.outreach_rate_low_price,
        "outreach_rate_high_price": config.outreach_rate_high_price,
        "outreach_rate_call": config.outreach_rate_call,
        "outreach_price_anchors": [config.outreach_low_price, config.outreach_high_price],
        "outreach_tie_multiplier": dict(config.outreach_tie_multiplier),
        "creator_heterogeneity": config.creator_heterogeneity,
        "creator_sigma_h": config.creator_sigma_h,
        "creator_sigma_h_range": list(config.creator_sigma_h_range),
        "creator_sigma_warm": config.creator_sigma_warm,
        "creator_sigma_warm_range": list(config.creator_sigma_warm_range),
        "stability_runs": config.stability_runs,
        "stability_loading_concentration": config.stability_loading_concentration,
        "stability_experience_range": config.stability_experience_range,
        "stability_grid_points": config.stability_grid_points,
        "stability_draws": config.stability_draws,
        "purchasing_power_weights": dict(config.purchasing_power_weights),
        "purchasing_power_default_tier": config.purchasing_power_default_tier,
        "purchasing_power_reference": config.purchasing_power_reference,
        "promo_view_correlation": config.promo_view_correlation,
        "price_anchor": config.overall_avg_per_sale,
        "price_elasticity": config.price_elasticity,
        "price_multiplier_clip": list(config.price_multiplier_clip),
        "experience": config.experience,
        "experience_relevance": dict(config.experience_relevance),
        "seniority_base": config.seniority_base,
        "seniority_step": config.seniority_step,
        "tenure_scale_years": config.tenure_scale_years,
        "tenure_cap_years": config.tenure_cap_years,
        "recency_half_life_years": config.recency_half_life_years,
        "verification_weight": dict(config.verification_weight),
        "verification_sd": dict(config.verification_sd),
        "outcome_slope": config.outcome_slope,
        "outcome_cap": config.outcome_cap,
        "expertise_loading": dict(config.expertise_loading),
        "factor_prior_mean": config.factor_prior_mean,
        "factor_prior_sd": config.factor_prior_sd,
        "experience_fit_shift": config.experience_fit_shift,
        "fit_spread_warning": config.fit_spread_warning,
        "fit_shrinkage": config.fit_shrinkage,
        "fit_shrink_fallback": config.fit_shrink_fallback,
        "fit_shrink_min_group": config.fit_shrink_min_group,
        "fit_shrink_tau_floor": config.fit_shrink_tau_floor,
        "ranking_near_tie": config.ranking_near_tie,
        "fit_sd_default": config.fit_sd_default,
        "segment_relevance_factor": config.segment_relevance_factor,
        "segment_share_floor": config.segment_share_floor,
        "format_conversion_multiplier": dict(config.format_conversion_multiplier),
        "multiplier_clip": list(config.multiplier_clip),
        "clipped_multipliers": list(config.clipped_multipliers),
        "fit_multiplier_range": list(config.fit_multiplier_range),
        "prior_pseudo_sales": config.prior_pseudo_sales,
        "reach_follower_elasticity": config.reach_follower_elasticity,
        "reach_ref_followers": config.reach_ref_followers,
        "reach_ref_views_per_follower": config.reach_ref_views_per_follower,
        "tier_typical_monthly_reach": dict(priors.TIER_TYPICAL_MONTHLY_REACH),
        "tier_conversion_adjustment": dict(config.tier_conversion_adjustment),
        "interpolate_tiers": config.interpolate_tiers,
        "weeks_per_month": config.weeks_per_month,
        "calls_per_hour": config.calls_per_hour,
        "download_hours": dict(config.download_hours),
        "webinar_hours_per_session": config.webinar_hours_per_session,
        "course_hours_per_video_hour": config.course_hours_per_video_hour,
        "community_setup_hours": config.community_setup_hours,
        "community_weekly_hours": config.community_weekly_hours,
        "meeting_prep_hours": config.meeting_prep_hours,
        "ai_assisted": config.ai_assisted,
        "ai_writing_cut": config.ai_writing_cut,
        "ai_writing_share": dict(config.ai_writing_share),
        "fan_decay_tau_days": config.fan_decay_tau_days,
        "kelly_fraction": config.kelly_fraction,
        "kelly_cap": config.kelly_cap,
        "resimulate_top_n": config.resimulate_top_n,
        "source": priors.STAN_SOURCE_URL,
    }


def _winners_curse(
    sims: List[ProductSimulation], fresh: Dict[str, ProductSimulation], config: ModelConfig
) -> Optional[Dict[str, Any]]:
    """How far the winner's estimate moved when re-simulated on fresh draws."""
    if not fresh or not sims or sims[0].product.name not in fresh:
        return None
    selected, confirmed = sims[0], fresh[sims[0].product.name]
    metric = config.ranking_metric
    before, after = metric_value(selected, metric), metric_value(confirmed, metric)
    return {
        "reference": "Smith and Winkler (2006), The Optimizer's Curse, Management Science 52(3)",
        "method": "top products re-simulated on an independent random stream after ranking",
        "resimulated": [sim.product.name for sim in sims if sim.product.name in fresh],
        "winner": selected.product.name,
        "metric": metric,
        "selection_estimate": _rate(before),
        "resimulated_estimate": _rate(after),
        "change": _rate(after - before),
        "relative_change": round((after - before) / before, 4) if before else None,
        "expected_revenue": {
            "selection": _money(selected.expected_revenue),
            "resimulated": _money(confirmed.expected_revenue),
            "change": _money(confirmed.expected_revenue - selected.expected_revenue),
        },
    }


def _heterogeneity(profile: Profile, config: ModelConfig) -> Dict[str, Any]:
    """The creator heterogeneity block: the spread used and why."""
    sigma, weight = creator_sigma(profile.audience.followers, profile.past_sales, config)
    sigma_warm = creator_sigma_warm(profile.audience.followers, profile.past_sales, config)
    return {
        "applied": bool(config.creator_heterogeneity),
        "sigma_h": round(sigma, 4),
        "sigma_h_central": config.creator_sigma_h,
        "sigma_h_range": list(config.creator_sigma_h_range),
        "sigma_warm": round(sigma_warm, 4),
        "sigma_warm_central": config.creator_sigma_warm,
        "sigma_warm_range": list(config.creator_sigma_warm_range),
        "weight_on_own_data": round(weight, 4),
        "note": "One standard normal creator draw z per simulation draw, shared by all products: creators in "
        "the same tier differ widely. Sales from the posts get H = exp(sigma_H z - sigma_H^2 / 2); sigma_H 1.6 "
        "is an ASSUMPTION below the 1.84 fitted to Patreon earnings (Hecker 2023). Sales from direct outreach "
        "get the same z with sigma_warm 1.0 (DERIVED / ANALOGUE from JustGiving donations, Scharf and Smith "
        "2014). Both have mean 1 and narrow by (1 - w) when the creator has own sales data.",
    }


def build_report(
    profile: Profile,
    sims: List[ProductSimulation],
    pairs: List[PairResult],
    config: ModelConfig,
    seed: int,
    fresh: Optional[Dict[str, ProductSimulation]] = None,
    stability: Optional[Dict[str, Any]] = None,
    key_assumption: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble the full output document: tickets, pairs, assumptions, summary.

    ``sims`` is the selection run in the final order (``rank_shown``: ranked
    on the figures the tickets show). ``fresh`` holds the confirmation run of
    the winners, keyed by product name; their tickets show the fresh figures
    and keep the selection-run figures under ``selection_run``.
    """
    fresh = fresh or {}
    if stability is not None and stability.get("runs") and sims:
        stability = dict(stability)
        stability["shown_top"] = sims[0].product.name
        stability["base_top_is_shown_top"] = stability["base_top"] == sims[0].product.name
    tickets = []
    for i, sim in enumerate(sims):
        confirmed = fresh.get(sim.product.name)
        if confirmed is not None:
            tickets.append(build_ticket(confirmed, profile, config, i + 1, selection_sim=sim))
        else:
            tickets.append(build_ticket(sim, profile, config, i + 1))
    tier = tier_for_followers(profile.audience.followers)
    budget = profile.constraints.hours_per_week * config.weeks_per_month
    signals = audience_signals(profile, config)
    # Past sales only from contacts asked directly leave the conversion at its prior.
    prior_only = profile.past_sales is None or profile.past_sales.viewers <= 0
    spread = fit_spread(
        [sim.product.fit_score for sim in sims],
        [sim.fit.raw for sim in sims],
        [sim.fit.shrunk for sim in sims],
        config,
    )
    # A missing segment cannot matter for a product that cannot sell (a call when calls are off).
    infeasible = {sim.product.name for sim in sims if not sim.feasible}
    moot = {unset_segment_warning(i) for i, c in enumerate(profile.candidates) if c.name in infeasible}
    warnings = [w for w in profile.warnings if w not in moot]
    model_warnings = [w for w in (spread["warning"], spread["experience_warning"]) if w]
    model_warnings.extend(
        flag
        for ticket in tickets
        if ticket["feasible"] and ticket["channels"]["promo_impressions"] > 0
        for flag in [sanity_flag(ticket["name"], ticket["sanity"])]
        if flag
    )
    if key_assumption and key_assumption["flagged"]:
        model_warnings.append(key_assumption["note"])
    warnings.extend(model_warnings)
    report: Dict[str, Any] = {
        "model_version": priors.MODEL_VERSION,
        "seed": seed,
        "n_draws": config.n_draws,
        "horizon_days": config.fan_days,
        "ranking_metric": config.ranking_metric,
        "ranking_near_tie": config.ranking_near_tie if config.ranking_metric == "p_sale" else None,
        "budget_binds": config.budget_binds,
        "ranking_rule": RANKING_RULE if config.ranking_metric == "p_sale" else None,
        "ranking_tie_break": "ev within the near-tie band of the product directly above, then ev_per_hour"
        if config.ranking_metric == "p_sale"
        else "ev_per_hour",
        "rank_basis": "shown_figures",
        "creator": profile.creator,
        "audience": {
            "platform": profile.audience.platform,
            "followers": profile.audience.followers,
            "avg_views_per_post": profile.audience.avg_views_per_post,
            "views_source": profile.audience.views_source,
            "tier": tier,
            "tier_label": tier_label(tier),
            "stan_tier_mean_monthly_revenue": config.tier_monthly_revenue[tier],
            "interpolated_monthly_revenue_anchor": _money(
                revenue_anchor(profile.audience.followers, config)
            ),
        },
        "constraints": asdict(profile.constraints),
        "hours_budget_30_days": budget,
        "reach_source": signals["reach"]["source"],
        "reach_note": signals["reach"]["note"],
        "conversion_basis": "prior_only" if prior_only else "prior_and_own_sales",
        "conversion_note": PRIOR_ONLY_NOTE if prior_only else OWN_SALES_NOTE,
        "signals": signals,
        "warm_network": warm_summary(profile, config),
        "creator_heterogeneity": _heterogeneity(profile, config),
        "factors": profile.factors,
        "sources": dict(profile.sources),
        "missing_fields": profile.missing_fields,
        "tickets": tickets,
        "winners_curse": _winners_curse(sims, fresh, config),
        "best_pair": _pair_dict(pairs[0], budget) if pairs else None,
        "pairs": [_pair_dict(p, budget) for p in pairs[:MAX_PAIRS_IN_REPORT]],
        "assumptions": _assumptions(config),
        "caveats": list(priors.CAVEATS),
        "warnings": warnings,
        "model_warnings": model_warnings,
        "fit_spread": spread,
        "stability": stability,
        "key_assumption": key_assumption,
    }
    report["summary"] = format_summary(report)
    return report


def _percent(value: Optional[float], digits: int = 0) -> str:
    return "n/a" if value is None else "%.*f%%" % (digits, 100 * value)


def _signal_lines(report: Dict[str, Any]) -> List[str]:
    """Plain-text lines for the audience signals block of the summary."""
    signals = report.get("signals") or {}
    lines: List[str] = []
    momentum = signals.get("momentum")
    if momentum:
        parts = [
            "%gd %s" % (w["days"], _percent(w["retention"]))
            for w in momentum["windows"]
            if w["retention"] is not None
        ]
        if parts:
            lines.append("    Momentum (net followers / new follows): %s. Not used in ranking." % ", ".join(parts))
    intent = signals.get("intent")
    if intent:
        lines.append(
            "    Intent over %d organic posts (%g-day half-life): shares per view %s, comments per view %s. "
            "Not used in ranking."
            % (
                intent["posts_used"],
                intent["half_life_days"],
                _percent(intent["share_rate"], 2),
                _percent(intent["comment_rate"], 3),
            )
        )
        for post in intent["flagged_posts"]:
            lines.append(
                "      Flagged post %r [%s]: comments per view %s, shares per view %s."
                % (
                    post["label"],
                    ", ".join(post["tags"]),
                    _percent(post["comment_rate"], 2),
                    _percent(post["share_rate"], 2),
                )
            )
    power = signals.get("purchasing_power")
    if power:
        lines.append(
            "    Purchasing power index %.2f from the country mix, applied to %s (assumed weights)."
            % (power["index"], power["applied_to"])
        )
    if report.get("factors") is None and "factors" in (report.get("missing_fields") or []):
        lines.append("    Factors: not scored yet.")
    return lines


def _dollars(value: float) -> str:
    return "${:,.0f}".format(value)


def _describe_change(metric: str, before: float, after: float) -> str:
    """Sentence fragment: how the winner's estimate moved on re-simulation."""
    direction = "dropped" if after < before else "rose"
    if metric == "p_sale":
        return "chance of a first sale was %.1f%% in the selection run and %.1f%% fresh (%s %.1f points)" % (
            100 * before,
            100 * after,
            direction,
            100 * abs(after - before),
        )
    relative = 100 * abs(after - before) / before if before else 0.0
    if metric == "sharpe":
        return "Sharpe-like ratio was %.3f in the selection run and %.3f fresh (%s %.1f%%)" % (
            before,
            after,
            direction,
            relative,
        )
    label = "expected revenue" if metric == "ev" else "expected revenue per creator-hour"
    return "%s was $%s in the selection run and $%s fresh (%s %.1f%%)" % (
        label,
        "{:,.2f}".format(before),
        "{:,.2f}".format(after),
        direction,
        relative,
    )


def format_summary(report: Dict[str, Any]) -> str:
    """Plain-text summary of a report, for terminals, logs and quick reading."""
    creator = report.get("creator") or {}
    who = creator.get("handle") or creator.get("name") or "creator"
    audience = report["audience"]
    lines: List[str] = [
        "TRADE TICKETS for %s" % who,
        "%s followers on %s (tier %s, Stan tier mean %s per month)"
        % (
            "{:,.0f}".format(audience["followers"]),
            audience["platform"],
            audience["tier_label"],
            _dollars(audience["stan_tier_mean_monthly_revenue"]),
        ),
        "First %d days, %s draws per product, seed %s"
        % (report["horizon_days"], "{:,}".format(report["n_draws"]), report["seed"]),
        "Ranked by %s%s; %s"
        % (
            "fit to the hours budget, then " if report.get("budget_binds") else "",
            RANKING_LABELS[report["ranking_metric"]],
            "when a product is within %g points of the one directly above it, the higher expected revenue "
            "goes first; ranked on the figures shown" % (100 * report["ranking_near_tie"])
            if report.get("ranking_near_tie")
            else "ties broken by revenue per creator-hour",
        ),
    ]
    if report.get("reach_note"):
        lines.append(report["reach_note"])
    if report.get("conversion_basis") == "prior_only":
        lines.append(report["conversion_note"])
    spread = report.get("creator_heterogeneity")
    if spread and spread["applied"]:
        lines.append(
            "Creator spread: each draw is a different possible creator (lognormal, sigma %.2f for the posts%s%s), "
            "so the median is below the mean and the chance of a sale is below what the tier average alone implies."
            % (
                spread["sigma_h"],
                ", %.2f for direct outreach" % spread["sigma_warm"] if report.get("warm_network") else "",
                "" if not spread["weight_on_own_data"] else ", narrowed by own sales data",
            )
        )
    warm = report.get("warm_network")
    if warm and warm["applied"]:
        rates = warm["outreach_rates"]
        outreach = (
            "direct outreach to %d contacts (%.1f weighted by tie strength) buys at %g%% up to $%g, %g%% from $%g "
            "and %g%% for calls (secondary analogues from giving among friends), scaled per product by its fit "
            "and format"
            % (
                warm["reachable_contacts"],
                warm["weighted_contacts"],
                100 * rates["up_to_low_price"],
                rates["low_price"],
                100 * rates["from_high_price"],
                rates["high_price"],
                100 * rates["call"],
            )
        )
        if report.get("reach_source") == "none":
            lines.append("Warm network: no audience to post to; %s." % outreach)
        else:
            lines.append(
                "Warm network: %.0f%% of the audience know you personally (conversion x%.3f); %s."
                % (100 * warm["known_personally_share"], warm["conversion_multiplier"], outreach)
            )
    key = report.get("key_assumption")
    if key and key["flagged"]:
        p = key["p_sale"]
        lines.append("")
        lines.append(
            "KEY ASSUMPTION: the outreach purchase rate (%.1f%% for %s, a secondary analogue)"
            % (100 * key["base"], key["band"])
        )
        lines.append(
            "    %.0f%% of %s's expected sales come from contacts messaged directly. Over %.1f%% to %.1f%%, its "
            "chance of a first sale moves from %.0f%% to %.0f%% (%.0f%% at the centre), %.0f points."
            % (
                100 * key["warm_share_of_expected_sales"],
                key["product"],
                100 * key["range"][0],
                100 * key["range"][1],
                100 * p["low"],
                100 * p["high"],
                100 * p["base"],
                key["p_sale_swing_points"],
            )
        )
    lines.append("")
    for ticket in report["tickets"]:
        revenue = ticket["revenue"]
        lines.append(
            "#%d  %s  [%s, %s]  for: %s"
            % (
                ticket["rank"],
                ticket["name"],
                ticket["type"],
                _dollars(ticket["price"]),
                ticket["target_segment"],
            )
        )
        if not ticket["feasible"]:
            lines.append("    " + ticket["key_risk"])
            lines.append("")
            continue
        lines.append(
            "    Expected %s | median %s | p10 to p90: %s to %s"
            % (
                _dollars(revenue["mean"]),
                _dollars(revenue["median"]),
                _dollars(revenue["p10"]),
                _dollars(revenue["p90"]),
            )
        )
        detail = "    P(at least one sale) %.0f%% | %s per creator-hour (%.0f h)" % (
            100 * ticket["p_at_least_one_sale"],
            "${:,.2f}".format(ticket["revenue_per_creator_hour"]),
            ticket["creator_hours"],
        )
        if ticket["p_hit_income_target"] is not None:
            detail += " | P(hit %s target) %.0f%%" % (
                _dollars(report["constraints"]["income_target"]),
                100 * ticket["p_hit_income_target"],
            )
        lines.append(detail)
        launch = ticket["launch"]["expected_sales"]
        channels = ticket["channels"]
        if channels["promo_impressions"] > 0:
            check = "%.3g purchases per 1,000 promo impressions (band %g to %g)" % (
                ticket["sanity"]["purchases_per_1000"],
                ticket["sanity"]["cold_traffic"],
                ticket["sanity"]["warm_email"],
            )
        else:
            check = "no promo impressions"
        lines.append(
            "    Launch week: %.1f sales on day 1, %.1f by day 3, %.1f by day %d%s | %s"
            % (
                launch[0],
                sum(launch[:3]),
                sum(launch),
                len(launch),
                " (cart closes)" if ticket["launch"]["cart_close_day"] else "",
                check,
            )
        )
        if channels["warm_share"] is not None and channels["warm_expected_sales"] > 0:
            lines.append(
                "    Channels: %.2f expected sales, %.0f%% from direct outreach (warm), %.0f%% from the posts (social)"
                % (
                    ticket["expected_sales"],
                    100 * channels["warm_share"],
                    100 * (1.0 - channels["warm_share"]),
                )
            )
        lines.append("    Key risk: " + ticket["key_risk"])
        if ticket["resimulated"]:
            before = ticket["selection_run"]
            lines.append(
                "    Fresh re-simulation shown. Selection run had: P(sale) %.1f%%, expected %s"
                % (100 * before["p_at_least_one_sale"], _dollars(before["revenue"]["mean"]))
            )
        lines.append("")

    curse = report.get("winners_curse")
    if curse:
        lines.append("WINNER'S CURSE CHECK (Smith and Winkler 2006)")
        lines.append(
            "    The top %d were re-simulated on an independent random stream after ranking."
            % len(curse["resimulated"])
        )
        lines.append(
            "    %s: %s"
            % (
                curse["winner"],
                _describe_change(
                    curse["metric"], curse["selection_estimate"], curse["resimulated_estimate"]
                ),
            )
        )
        revenue = curse["expected_revenue"]
        if curse["metric"] != "ev":
            lines.append(
                "    Its expected revenue went from %s to %s."
                % ("${:,.2f}".format(revenue["selection"]), "${:,.2f}".format(revenue["resimulated"]))
            )
        lines.append("    Re-simulated tickets show the fresh figures, and the ranking uses the figures shown.")
        lines.append("")

    pair = report.get("best_pair")
    if pair:
        first, second = pair["products"]
        revenue = pair["revenue"]
        lines.append("BEST PAIR (heuristic): %s + %s" % (first, second))
        lines.append(
            "    Combined expected %s | p10 to p90: %s to %s"
            % (_dollars(revenue["mean"]), _dollars(revenue["p10"]), _dollars(revenue["p90"]))
        )
        lines.append(
            "    Sharpe-like %.2f | revenue correlation %.2f (%s)"
            % (
                pair["sharpe_like"],
                pair["correlation"],
                "same contacts and the same creator draw"
                if report.get("reach_source") == "none"
                else "same segment, shared impressions"
                if pair["same_segment"]
                else "different segments",
            )
        )
        lines.append(
            "    Suggested time split: %s %.0f%%, %s %.0f%%"
            % (first, 100 * pair["time_split"][first], second, 100 * pair["time_split"][second])
        )
        if not pair["within_time_budget"]:
            lines.append(
                "    Needs about %.0f creator-hours; the 30-day budget is %.0f."
                % (pair["creator_hours"], report["hours_budget_30_days"])
            )
        lines.append("")

    stability = report.get("stability")
    if stability and stability["runs"]:
        lines.append("RANK STABILITY (%d reruns with the experience assumptions perturbed)" % stability["runs"])
        lines.append(
            "  #1 (%s) stays #1 in %.0f%% of runs; mean Kendall tau of the full ranking %.2f."
            % (stability["base_top"], 100 * stability["p_top_unchanged"], stability["mean_kendall_tau"])
        )
        if not stability.get("base_top_is_shown_top", True):
            lines.append(
                "  The check reranks the selection run, where #1 is %s; on the fresh figures shown, %s is #1."
                % (stability["base_top"], stability["shown_top"])
            )
        most = stability["most_flipping_parameter"]
        if most:
            lines.append(
                "  Most sensitive single parameter: %s (base %g) flips #1 in %.0f%% of its range, to %s."
                % (most["parameter"], most["base"], 100 * most["flip_share"], most["new_top"])
            )
        else:
            lines.append("  No single parameter flips #1 on its own.")
        lines.append("")

    signal_lines = _signal_lines(report)
    if signal_lines:
        lines.append("AUDIENCE SIGNALS")
        lines.extend(signal_lines)
        lines.append("")
    if report.get("missing_fields"):
        lines.append("MISSING FROM THE PROFILE")
        lines.extend("  - " + path for path in report["missing_fields"])
        lines.append("")
    if report.get("warnings"):
        lines.append("WARNINGS")
        lines.extend("  - " + warning for warning in report["warnings"])
        lines.append("")
    lines.append("CAVEATS")
    lines.extend("  - " + caveat for caveat in report["caveats"])
    return "\n".join(lines)


def run_model(
    profile: Profile,
    config: ModelConfig = DEFAULT_CONFIG,
    seed: Optional[int] = None,
    include_calibration: bool = False,
) -> Dict[str, Any]:
    """Run the whole engine on a profile and return the output document.

    With ``include_calibration`` the document also carries the calibration
    summary under ``calibration`` (the CLI's JSON output always does).

    Tickets are ordered by ``config.ranking_metric`` (default: chance of at
    least one sale; a product within 2 points of the one directly above it
    and with a higher expected revenue goes above it), on the figures the
    tickets show (``rank_shown``). Pass a seed
    for reproducible output; without one a random seed is chosen and recorded
    in the report so the run can be repeated.
    """
    if config.ranking_metric not in priors.RANKING_METRICS:
        raise ValueError(
            "unknown ranking metric %r: use one of %s"
            % (config.ranking_metric, ", ".join(priors.RANKING_METRICS))
        )
    if config.reach_source not in priors.REACH_SOURCES:
        raise ValueError(
            "unknown reach source %r: use one of %s"
            % (config.reach_source, ", ".join(priors.REACH_SOURCES))
        )
    seed = resolve_seed(seed)
    selection = simulate_profile(profile, config, seed)
    sims, fresh = rank_shown(profile, selection, config, seed)
    pairs = rank_pairs(selection, config)
    stability = rank_stability(profile, selection, config, seed) if config.stability else None
    key = None
    surface = None
    if sims:
        name = sims[0].product.name
        run = CONFIRMATION_RUN if name in fresh else SELECTION_RUN
        key = outreach_sensitivity(profile, fresh.get(name, sims[0]), config, seed, run=run)
        surface = decision_surface(profile, fresh.get(name, sims[0]), config, seed, run=run)
    report = build_report(profile, sims, pairs, config, seed, fresh, stability, key)
    report["surface"] = surface
    if include_calibration:
        report["calibration"] = calibration_summary(config)
    # The referral chain, null unless warm_network.referral is enabled; reported only, never ranked.
    shown = [fresh.get(sim.product.name, sim) for sim in sims]
    launched = profile.launch_results[0].product if profile.launch_results else None
    report["referral"] = referral_block(profile, shown, config, seed, reference=launched)
    # Last key, so a run without launch results is the same document plus "after_launch": null.
    report["after_launch"] = after_launch(profile, sims, config, seed)
    if report["after_launch"] is not None:
        block = report["after_launch"]
        report["summary"] += "\n\nAFTER LAUNCH: %s%s\n  %s" % (
            block["verdict"].upper().replace("_", " "),
            (" (launch %s next)" if block["verdict"] == "next_product" else " (switch to %s)") % block["switch_to"]
            if block["switch_to"] else "",
            block["reason"],
        )
    return report
