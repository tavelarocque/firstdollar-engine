"""Turn simulations into trade tickets (JSON) and a plain-text summary."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, List, Optional

import numpy as np

from . import priors
from .conversion import revenue_anchor, tier_for_followers, tier_label
from .portfolio import PairResult, rank_pairs
from .priors import DEFAULT_CONFIG, ModelConfig
from .profile import Profile
from .simulate import (
    ProductSimulation,
    metric_value,
    resimulate_winners,
    resolve_seed,
    simulate_profile,
)

MAX_PAIRS_IN_REPORT = 10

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
    return "Reach varies a lot from post to post (sigma %.2f), which drives the range." % sim.reach_sigma


def _headline(sim: ProductSimulation, profile: Profile, config: ModelConfig) -> Dict[str, Any]:
    """The headline numbers of one simulation run of a product."""
    p10, median, p90 = np.percentile(sim.revenue, [10, 50, 90])
    mean_revenue = float(sim.revenue.mean())
    mean_hours = float(sim.hours.mean())
    target = profile.constraints.income_target
    return {
        "revenue": {
            "mean": _money(mean_revenue),
            "median": _money(median),
            "p10": _money(p10),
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
    if mean_hours > budget and sim.feasible:
        notes.append(
            "Needs about %.0f creator-hours; the 30-day budget is %.0f." % (mean_hours, budget)
        )
    headline = _headline(sim, profile, config)
    return {
        "rank": rank,
        "name": sim.product.name,
        "type": sim.product.type,
        "target_segment": sim.product.target_segment,
        "segment_share": profile.segment_share(sim.product.target_segment),
        "thesis": sim.product.thesis,
        "fit_score": sim.product.fit_score,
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
        "within_time_budget": bool(mean_hours <= budget),
        "capacity": sim.capacity,
        "p_capacity_binds": _prob(p_capacity),
        "reach": {
            "audience_centre": round(sim.audience_reach_centre, 1),
            "segment_share_used": round(sim.segment_share_used, 4),
            "segment_multiplier": round(sim.segment_multiplier, 4),
            "centre": round(sim.reach_centre, 1),
            "sigma": round(sim.reach_sigma, 4),
            "p10": round(float(reach_p10), 1),
            "p50": round(float(reach_p50), 1),
            "p90": round(float(reach_p90), 1),
        },
        "conversion": {
            "tier": post.tier,
            "revenue_anchor": _money(post.revenue_anchor),
            "typical_reach": round(post.typical_reach, 1),
            "base_conversion": _rate(post.base_conversion),
            "price_factor": round(post.price_factor, 4),
            "fit_factor": round(post.fit_factor, 4),
            "format_factor": round(post.format_factor, 4),
            "prior_mean": _rate(post.prior_mean),
            "prior_pseudo_sales": post.pseudo_sales,
            "prior_pseudo_viewers": round(post.pseudo_viewers, 1),
            "posterior_mean": _rate(post.mean),
            "weight_on_own_data": _prob(post.weight_on_own_data),
            "alpha": _rate(post.alpha),
            "beta": _rate(post.beta),
        },
        "key_risk": _key_risk(sim, p_sale, p_capacity, mean_hours, budget),
        "notes": notes,
        "fan_chart": {
            "day": sim.fan_chart["day"],
            "p10": [_money(v) for v in sim.fan_chart["p10"]],
            "p50": [_money(v) for v in sim.fan_chart["p50"]],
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
        "promo_view_correlation": config.promo_view_correlation,
        "price_anchor": config.overall_avg_per_sale,
        "price_elasticity": config.price_elasticity,
        "segment_relevance_factor": config.segment_relevance_factor,
        "segment_share_floor": config.segment_share_floor,
        "format_conversion_multiplier": dict(config.format_conversion_multiplier),
        "fit_multiplier_range": list(config.fit_multiplier_range),
        "prior_pseudo_sales": config.prior_pseudo_sales,
        "tier_typical_monthly_reach": dict(config.tier_typical_monthly_reach),
        "interpolate_tiers": config.interpolate_tiers,
        "weeks_per_month": config.weeks_per_month,
        "calls_per_hour": config.calls_per_hour,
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
        "resimulated": list(fresh.keys()),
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


def build_report(
    profile: Profile,
    sims: List[ProductSimulation],
    pairs: List[PairResult],
    config: ModelConfig,
    seed: int,
    fresh: Optional[Dict[str, ProductSimulation]] = None,
) -> Dict[str, Any]:
    """Assemble the full output document: tickets, pairs, assumptions, summary.

    ``sims`` is the ranked selection run. ``fresh`` holds the confirmation run
    of the winners, keyed by product name; their tickets show the fresh
    figures and keep the selection-run figures under ``selection_run``.
    """
    fresh = fresh or {}
    tickets = []
    for i, sim in enumerate(sims):
        confirmed = fresh.get(sim.product.name)
        if confirmed is not None:
            tickets.append(build_ticket(confirmed, profile, config, i + 1, selection_sim=sim))
        else:
            tickets.append(build_ticket(sim, profile, config, i + 1))
    tier = tier_for_followers(profile.audience.followers)
    budget = profile.constraints.hours_per_week * config.weeks_per_month
    report: Dict[str, Any] = {
        "model_version": priors.MODEL_VERSION,
        "seed": seed,
        "n_draws": config.n_draws,
        "horizon_days": config.fan_days,
        "ranking_metric": config.ranking_metric,
        "ranking_tie_break": "ev_per_hour",
        "rank_basis": "selection_run",
        "creator": profile.creator,
        "audience": {
            "platform": profile.audience.platform,
            "followers": profile.audience.followers,
            "avg_views_per_post": profile.audience.avg_views_per_post,
            "tier": tier,
            "tier_label": tier_label(tier),
            "stan_tier_mean_monthly_revenue": config.tier_monthly_revenue[tier],
            "interpolated_monthly_revenue_anchor": _money(
                revenue_anchor(profile.audience.followers, config)
            ),
        },
        "constraints": asdict(profile.constraints),
        "hours_budget_30_days": budget,
        "tickets": tickets,
        "winners_curse": _winners_curse(sims, fresh, config),
        "best_pair": _pair_dict(pairs[0], budget) if pairs else None,
        "pairs": [_pair_dict(p, budget) for p in pairs[:MAX_PAIRS_IN_REPORT]],
        "assumptions": _assumptions(config),
        "caveats": list(priors.CAVEATS),
        "warnings": list(profile.warnings),
    }
    report["summary"] = format_summary(report)
    return report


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
        "Ranked by %s; ties broken by revenue per creator-hour"
        % RANKING_LABELS[report["ranking_metric"]],
        "",
    ]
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
        lines.append("    Ranks are from the selection run; re-simulated tickets show the fresh figures.")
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
                "same segment, shared reach" if pair["same_segment"] else "different segments",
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

    if report.get("warnings"):
        lines.append("PROFILE WARNINGS")
        lines.extend("  - " + warning for warning in report["warnings"])
        lines.append("")
    lines.append("CAVEATS")
    lines.extend("  - " + caveat for caveat in report["caveats"])
    return "\n".join(lines)


def run_model(
    profile: Profile,
    config: ModelConfig = DEFAULT_CONFIG,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Run the whole engine on a profile and return the output document.

    Tickets are ordered by ``config.ranking_metric`` (default: chance of at
    least one sale), ties broken by revenue per creator-hour. Pass a seed
    for reproducible output; without one a random seed is chosen and recorded
    in the report so the run can be repeated.
    """
    if config.ranking_metric not in priors.RANKING_METRICS:
        raise ValueError(
            "unknown ranking metric %r: use one of %s"
            % (config.ranking_metric, ", ".join(priors.RANKING_METRICS))
        )
    seed = resolve_seed(seed)
    sims = simulate_profile(profile, config, seed)
    fresh = resimulate_winners(profile, sims, config, seed)
    pairs = rank_pairs(sims, config)
    return build_report(profile, sims, pairs, config, seed, fresh)
