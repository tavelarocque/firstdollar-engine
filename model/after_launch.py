"""After a launch: keep the launched product or pivot to another candidate.

Runs only when the profile has ``launch_results``; otherwise the engine never
calls it and nothing else in the run changes. Its draws use their own random
stream family (AFTER_LAUNCH_RUN), so the main run's draws are untouched.

1. Each launched product's conversion starts from the rate its ticket uses (the
   Beta posterior behind the ticket, worth PRIOR_PSEUDO_SALES pseudo-sales
   plus any past sales) and is updated with the observed views and sales:
   Beta(alpha + sales, beta + views - sales). Reported: the posterior mean,
   its central interval, the weight on the observed data
   views / (views + alpha + beta), and P(true rate >= the predicted rate).
2. Partial pooling: a share rho (AFTER_LAUNCH_CREATOR_SHARE) of that evidence
   is attributed to the creator and updates every other candidate. For a
   candidate j it counts as rho x sales on rho x views x p_L / p_j views, with
   p the predicted rates, so the evidence keeps its expected count when moved
   to j's rate. The same rho x views narrow the creator-level spread H, as
   past sales do.
3. The next 30 days are re-simulated with the same engine and draw count:
   continuing each launched product (no new build hours), and each other
   feasible candidate,
   whose build hours must fit the hours left after the launched products'
   build (the 30-day budget minus their creation hours, floored at 0).
   Direct outreach counts for every option as in the main run, times the
   move of that product's conversion (updated mean over predicted), since
   outreach_scale is a conversion multiplier.
4. Verdict: "too_early" while the weight on the observed data is below
   AFTER_LAUNCH_MIN_WEIGHT, else "keep" if continuing ranks first among the
   options that fit, by the main ranking's rule (chance of a first sale, near
   ties within 2 points broken by expected revenue), else "pivot".
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .hours import creation_hours
from .priors import AFTER_LAUNCH_CREATOR_SHARE_RANGE, DEFAULT_CONFIG, ModelConfig
from .profile import CandidateProduct, LaunchResult, Profile
from .simulate import (
    ProductSimulation,
    _rank_by_metric,
    near_tie_units,
    resolve_price,
    shown_chance,
    simulate_product,
    stream,
)

AFTER_LAUNCH_RUN = "after_launch"


@dataclass
class _Launched:
    """One launched product: its observed results and the prior its ticket used."""

    result: LaunchResult
    product: CandidateProduct
    price: float
    predicted: float
    alpha0: float
    beta0: float
    outreach_scale: float

    @property
    def prior_size(self) -> float:
        return self.alpha0 + self.beta0

    @property
    def weight(self) -> float:
        return self.result.views / (self.result.views + self.prior_size)


def _priced(product: CandidateProduct, price: Optional[float]) -> CandidateProduct:
    return product if price is None or price == product.price else replace(product, price=float(price))


def _continued(product: CandidateProduct, config: ModelConfig) -> CandidateProduct:
    """The product kept on sale: no new build hours, ongoing weekly hours kept."""
    weekly = product.weekly_hours
    if weekly is None and product.type in ("community", "membership"):
        weekly = float(config.community_weekly_hours)
    return replace(product, setup_hours=0.0, weekly_hours=weekly)


def _beta_draws(alpha: float, beta: float, n: int, seed: int, name: str) -> np.ndarray:
    key = name.lower()
    a = stream(seed, AFTER_LAUNCH_RUN, "rate-a", key).standard_gamma(alpha, size=n)
    b = stream(seed, AFTER_LAUNCH_RUN, "rate-b", key).standard_gamma(beta, size=n)
    return a / (a + b)


def _sig(x: float, digits: int = 4) -> float:
    return float("%.*g" % (digits, x))


def _count(x: float) -> str:
    return "{:,}".format(int(round(x)))


def _about(x: float) -> str:
    return "%.1f" % x if x < 10 else _count(x)


def _pct(p: float) -> str:
    if 0 < p < 0.005:
        return "under 1%"
    if 0.995 < p < 1:
        return "over 99%"
    return "%.0f%%" % (100 * p)


def _hours(h: float) -> str:
    return ("%.1f" % h).rstrip("0").rstrip(".")


def _option(sim: ProductSimulation, config: ModelConfig, remaining: float, evidence: Tuple[float, float]) -> Dict[str, Any]:
    build = creation_hours(sim.product, config)
    return {
        "product": sim.product.name,
        "price": round(sim.price, 2),
        "p_first_sale_next_30": round(sim.p_sale, 4),
        "ev": round(sim.expected_revenue, 2),
        "expected_sales": round(float(sim.sales.mean()), 3),
        "build_hours": round(build, 2),
        "feasible": bool(sim.feasible),
        "fits_remaining_hours": bool(sim.feasible and build <= remaining + 1e-9),
        "evidence_views": round(evidence[0], 1),
        "evidence_sales": round(evidence[1], 3),
    }


def after_launch(
    profile: Profile,
    sims: List[ProductSimulation],
    config: ModelConfig = DEFAULT_CONFIG,
    seed: int = 0,
) -> Optional[Dict[str, Any]]:
    """The "after_launch" block, or None when the profile has no launch_results.

    ``sims`` are the main run's simulations, one per candidate.
    """
    if not profile.launch_results:
        return None
    by_name = {s.product.name: s for s in sims}
    rho = float(config.after_launch_creator_share)
    budget = float(profile.constraints.hours_per_week) * float(config.weeks_per_month)

    launched: List[_Launched] = []
    for result in profile.launch_results:
        main = by_name[result.product]
        product = _priced(main.product, result.price)
        price, _ = resolve_price(product, config)
        # The prior is the ticket's own posterior; at another price, the same build at that price.
        posterior = main.posterior if product is main.product else simulate_product(
            profile, product, replace(config, n_draws=64), seed, run=AFTER_LAUNCH_RUN
        ).posterior
        launched.append(
            _Launched(result, product, price, posterior.mean, posterior.alpha, posterior.beta, main.outreach_scale)
        )
    launched_names = {item.result.product for item in launched}
    spent = sum(creation_hours(item.product, config) for item in launched)
    remaining = max(0.0, budget - spent)
    # The next 30 days run on the hours left: this also sets the call capacity.
    after = replace(
        profile,
        constraints=replace(profile.constraints, hours_per_week=remaining / float(config.weeks_per_month)),
    )
    creator_views = rho * sum(item.result.views for item in launched)

    def evidence_for(name: str, predicted: float, own: Optional[_Launched]) -> Tuple[float, float]:
        views = sales = 0.0
        if own is not None:
            views, sales = own.result.views, own.result.sales
        for item in launched:
            if item is own or predicted <= 0:
                continue
            views += rho * item.result.views * item.predicted / predicted
            sales += rho * item.result.sales
        return views, sales

    def updated_scale(outreach_scale: float, alpha0: float, beta0: float, evidence: Tuple[float, float]) -> float:
        # Outreach scales with the product's conversion, as in the main run:
        # times the move of its conversion from the prediction.
        before = alpha0 / (alpha0 + beta0)
        after_mean = (alpha0 + evidence[1]) / (alpha0 + beta0 + evidence[0])
        return outreach_scale * after_mean / before if before > 0 else outreach_scale

    def resimulate(
        product: CandidateProduct, evidence: Tuple[float, float], outreach_scale: float, within: Optional[Profile] = None
    ) -> ProductSimulation:
        return simulate_product(
            after if within is None else within,
            product,
            config,
            seed,
            run=AFTER_LAUNCH_RUN,
            outreach_scale=outreach_scale,
            evidence=evidence,
            creator_extra_viewers=creator_views,
        )

    draws = int(config.after_launch_posterior_draws)
    tail = (1.0 - float(config.after_launch_interval)) / 2.0
    launched_out: List[Dict[str, Any]] = []
    continues: List[Tuple[ProductSimulation, Dict[str, Any], _Launched]] = []
    for item in launched:
        r = item.result
        alpha, beta = item.alpha0 + r.sales, item.beta0 + r.views - r.sales
        rates = _beta_draws(alpha, beta, draws, seed, r.product)
        low, high = np.quantile(rates, [tail, 1.0 - tail])
        launched_out.append(
            {
                "product": r.product,
                "observed": {
                    "days": r.days,
                    "views": r.views,
                    "sales": r.sales,
                    "price": round(item.price, 2),
                    "rate": _sig(r.sales / r.views),
                    "expected_sales": round(item.predicted * r.views, 2),
                },
                "predicted_rate": _sig(item.predicted),
                "posterior": {
                    "mean": _sig(alpha / (alpha + beta)),
                    "interval": [_sig(float(low)), _sig(float(high))],
                    "interval_level": float(config.after_launch_interval),
                },
                "weight_on_observed": round(item.weight, 4),
                "p_rate_at_least_predicted": round(float(np.mean(rates >= item.predicted)), 4),
            }
        )
        evidence = evidence_for(r.product, item.predicted, item)
        scale = updated_scale(item.outreach_scale, item.alpha0, item.beta0, evidence)
        sim = resimulate(_continued(item.product, config), evidence, scale)
        continues.append((sim, _option(sim, config, remaining, evidence), item))

    alternatives: List[Tuple[ProductSimulation, Dict[str, Any]]] = []
    for main in sims:
        if main.product.name in launched_names:
            continue
        evidence = evidence_for(main.product.name, main.posterior.mean, None)
        scale = updated_scale(main.outreach_scale, main.posterior.alpha, main.posterior.beta, evidence)
        sim = resimulate(main.product, evidence, scale)
        alternatives.append((sim, _option(sim, config, remaining, evidence)))

    rule = replace(config, ranking_metric="p_sale")
    eligible = [c[0] for c in continues] + [sim for sim, row in alternatives if row["fits_remaining_hours"]]
    order = _rank_by_metric([s for s in eligible if s.feasible], rule)
    continue_sims = {id(sim) for sim, _, _ in continues}
    best_continue = next((s for s in order if id(s) in continue_sims), continues[0][0])
    kept_sim, kept_row, kept = next(c for c in continues if c[0] is best_continue)
    best_alternative = next((s for s in order if id(s) not in continue_sims), None)
    # Alternatives that fit, in rank order, then the rest in the main run's order.
    ranked_ids = [id(s) for s in order]
    ranked_alts = [row for sim, row in sorted(
        alternatives, key=lambda pair: ranked_ids.index(id(pair[0])) if id(pair[0]) in ranked_ids else len(ranked_ids)
    )]

    lead = max(launched, key=lambda item: item.weight)
    r = kept.result
    observed = "%s sale%s on %s views over %d day%s; we expected about %s." % (
        _count(r.sales), "" if r.sales == 1 else "s", _count(r.views), r.days, "" if r.days == 1 else "s",
        _about(kept.predicted * r.views),
    )
    p_at_least = next(row["p_rate_at_least_predicted"] for row in launched_out if row["product"] == r.product)
    chance = "Chance %s converts as well as predicted: %s." % (r.product, _pct(p_at_least))
    if lead.weight < float(config.after_launch_min_weight):
        verdict, switch_to = "too_early", None
        w_min = float(config.after_launch_min_weight)
        more = max(0.0, lead.prior_size * w_min / (1.0 - w_min) - lead.result.views)
        reason = "%s Too early to judge: the launch data carries %s of the weight and a verdict needs %s. " \
            "Keep promoting %s and rerun after about %s more views." % (
                observed, _pct(lead.weight), _pct(w_min), lead.result.product, _count(more))
    elif best_alternative is None or order[0] is best_continue:
        # Keep when continuing ranks first, or when no other product fits.
        verdict, switch_to = "keep", None
        if best_alternative is not None:
            versus = "against %s for the best alternative that fits your remaining %s hours (%s)" % (
                _pct(best_alternative.p_sale), _hours(remaining), best_alternative.product.name)
            if abs(shown_chance(kept_sim.p_sale) - shown_chance(best_alternative.p_sale)) <= near_tie_units(rule):
                versus += "; within 2 points, so the higher expected revenue decides ($%s against $%s)" % (
                    _count(kept_sim.expected_revenue), _count(best_alternative.expected_revenue))
        else:
            versus = "and no other product fits your remaining %s hours" % _hours(remaining)
        reason = "%s %s Keep going with %s: %s chance of a sale in the next 30 days, %s." % (
            observed, chance, r.product, _pct(kept_sim.p_sale), versus)
    else:
        verdict = "pivot"
        switch_to = best_alternative.product.name if best_alternative is not None else None
        reason = "%s %s Switching to %s: %s chance of a first sale in the next 30 days, fits your remaining " \
            "%s hours (continuing %s: %s)." % (
                observed, chance, switch_to, _pct(best_alternative.p_sale), _hours(remaining), r.product,
                _pct(kept_sim.p_sale))

    pivot_brief = None
    if verdict == "pivot":
        pivot_brief = _pivot_brief(
            after, sims, config, kept, remaining,
            lambda product, predicted: evidence_for(product, predicted, None), updated_scale, resimulate,
        )

    return {
        "launched": launched_out,
        "continue": kept_row,
        "alternatives": ranked_alts,
        "remaining_hours": round(remaining, 2),
        "verdict": verdict,
        "switch_to": switch_to,
        "reason": reason,
        "pivot_brief": pivot_brief,
        "creator_share": rho,
        "min_weight": float(config.after_launch_min_weight),
        "assumptions": [
            "A share of %g of each launch's evidence is attributed to the creator and updates the other "
            "products (partial pooling, SOURCED from creative-career variance studies, range %g to %g); the "
            "rest stays with the launched product." % (rho, AFTER_LAUNCH_CREATOR_SHARE_RANGE[0], AFTER_LAUNCH_CREATOR_SHARE_RANGE[1]),
            "The next 30 days run on the hours left after the launched product's build: %s of %s hours. "
            "Continuing needs no new build hours; another product must fit its build into the hours left."
            % (_hours(remaining), _hours(budget)),
            "Direct outreach counts for every option, as in the main run, scaled by how far the launch "
            "evidence moved that product's conversion from its prediction.",
        ],
    }



IDEA_NAME = "New download idea"


def _main_segment(profile: Profile) -> str:
    """The audience segment with the largest share, or the whole audience without segments."""
    segments = profile.audience.segments
    if not segments:
        return "all segments"
    return max(segments, key=lambda seg: seg.share).name


def _pivot_brief(after, sims, config, flopped, remaining, evidence_for, updated_scale, resimulate) -> Dict[str, Any]:
    """What the next idea needs: hours, a price ceiling for a 50% chance, and what to change.

    The price ceiling is for a new download with the candidates' average fit,
    aimed at the main segment, scored under the revised beliefs exactly as an
    alternative is: the pooled launch evidence, the narrowed creator spread,
    and direct outreach at its scale. Bisection on log price over the
    surface's price clamp; one product name, so every price shares draws.
    """
    segment = _main_segment(after)
    fit = float(np.mean([c.fit_score for c in after.candidates]))
    pool = [s for s in sims if s.feasible and s.within_budget] if config.budget_binds else [s for s in sims if s.feasible]
    pool = pool or [s for s in sims if s.feasible]

    def multiplier(sim: ProductSimulation) -> float:
        return sim.posterior.mean / (sim.posterior.base_conversion * sim.posterior.price_factor)

    average = float(np.mean([multiplier(s) for s in pool])) if pool else 0.0
    profile = replace(after, candidates=list(after.candidates) + [
        CandidateProduct(name=IDEA_NAME, type="download", target_segment=segment, thesis="", fit_score=fit)
    ])

    def chance(price: float) -> float:
        idea = replace(profile.candidates[-1], price=float(price))
        prior = simulate_product(profile, idea, replace(config, n_draws=64), 0, run=AFTER_LAUNCH_RUN).posterior
        evidence = evidence_for(IDEA_NAME, prior.mean)
        base_scale = multiplier_of(prior) / average if average > 0 else 0.0
        scale = updated_scale(base_scale, prior.alpha, prior.beta, evidence)
        return resimulate_in(profile, idea, evidence, scale).p_sale

    def multiplier_of(posterior) -> float:
        return posterior.mean / (posterior.base_conversion * posterior.price_factor)

    def resimulate_in(profile_with_idea, idea, evidence, scale):
        return resimulate(idea, evidence, scale, profile_with_idea)

    low, high = (float(v) for v in config.surface_price_clamp)
    if chance(low) < 0.5:
        ceiling = None
    elif chance(high) >= 0.5:
        ceiling = high
    else:
        lo, hi = np.log(low), np.log(high)
        while np.exp(hi) - np.exp(lo) > 0.5:
            mid = (lo + hi) / 2.0
            if chance(float(np.exp(mid))) >= 0.5:
                lo = mid
            else:
                hi = mid
        ceiling = float(np.floor(np.exp(lo)))
    product = flopped.product
    differ = {
        "type": product.type,
        "price": round(flopped.price, 2),
        "target_segment": product.target_segment,
        "rule": "change at least one",
    }
    if remaining <= 0:
        hours_text = "no build hours are left this month, so wait for next month or reuse what you have"
    else:
        hours_text = "under %s hours" % _hours(remaining)
    if ceiling is None:
        price_text = "no new download reaches a 50%% chance of a first sale even at $%s" % _count(low)
    elif ceiling >= high:
        price_text = "at any price up to $%s (price is not what holds it back)" % _count(high)
    else:
        price_text = "priced at $%s or less" % _count(ceiling)
    brief = "Next idea: %s, %s, and change the format, price or audience from %s." % (
        hours_text, price_text, product.name)
    return {
        "remaining_hours": round(remaining, 2),
        "max_price_for_50pct": ceiling,
        "idea": {"type": "download", "fit_score": round(fit, 4), "target_segment": segment},
        "must_differ_from": differ,
        "brief": brief,
    }
