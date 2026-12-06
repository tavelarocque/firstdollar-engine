"""After a launch: keep the launched product, pivot, or launch the next product.

Runs only when the profile has ``launch_results``; otherwise the engine never
calls it and nothing else in the run changes. Its draws use their own random
stream family (AFTER_LAUNCH_RUN), so the main run's draws are untouched.

1. Each launched product's conversion starts from the rate its ticket uses (the
   Beta posterior behind the ticket, worth PRIOR_PSEUDO_SALES pseudo-sales
   plus any past sales) and is updated with the observed views and the sales
   from them (``sales`` minus ``warm_sales`` when the warm sales are given):
   Beta(alpha + sales, beta + views - sales). Reported: the posterior mean,
   its central interval, the weight on the observed data
   views / (views + alpha + beta). P(true rate >= the predicted rate) and a
   second interval come from the full posterior of c x H, the product's
   conversion c times the creator multiplier H, as the prior has them
   (``full_posterior``).
2. Partial pooling: a share rho of that evidence is attributed to the
   creator and updates every other candidate. rho is the creator's share of
   the variance of the launched product's log rate in the engine's own prior,
   Var(log H) / (Var(log H) + Var(log c)), so the verdict agrees with the
   prior (REAL_WORLD_CREATOR_SHARE is the published split, not used here). For a
   candidate j it counts as rho x sales on rho x views x p_L / p_j views, with
   p the predicted rates, so the evidence keeps its expected count when moved
   to j's rate. The same rho x views narrow the creator-level spread H, as
   past sales do.
3. The warm channel. The launched product's predicted outreach rate per
   contact q is its main-run outreach sales over the reachable contacts. With
   ``warm_sales`` given, q gets a Beta update worth the same pseudo-sales:
   (k + warm sales) / (k / q + warm sent), and every other product's outreach
   moves by the pooled share rho of that evidence. Without it, outreach moves
   with the product's conversion (outreach_scale is a conversion multiplier).
   Contacts messaged for the launch are used up for that product: continuing
   reaches only contacts not yet messaged (all of them are assumed messaged
   when ``warm_sent`` is not given). Another product may ask them again at
   AFTER_LAUNCH_REASK_FACTOR.
4. The next 30 days are re-simulated with the same engine and draw count:
   continuing each launched product (no new build hours, promo impressions x
   AFTER_LAUNCH_REPEAT_REACH since the same audience has seen it), and each
   other feasible candidate (fresh reach), whose build hours must fit the
   hours left after the launched products' build (the 30-day budget minus
   their creation hours, floored at 0).
5. Verdict: "too_early" while the weight on the observed data is below
   AFTER_LAUNCH_MIN_WEIGHT. Otherwise the best option that fits the hours
   left, by the main ranking's rule, is compared with continuing: it "wins"
   when its chance of a first sale is ahead by more than the near-tie band
   (2 points). "pivot" when it wins and the launch underperformed (the
   predicted rate above the AFTER_LAUNCH_INTERVAL interval of the updated
   rate); "next_product" when it wins and the launch did not underperform
   (the product keeps selling on its own and the next hours go into the
   alternative); "keep" otherwise (continuing is best or within the band, or
   nothing else fits).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .conversion import ConversionPosterior
from .hours import creation_hours
from .priors import (
    REAL_WORLD_CREATOR_SHARE,
    AFTER_LAUNCH_REASK_FACTOR_RANGE,
    AFTER_LAUNCH_REPEAT_REACH_RANGE,
    DEFAULT_CONFIG,
    ModelConfig,
)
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
from .warm import outreach_expected_sales, warm_effect

AFTER_LAUNCH_RUN = "after_launch"
IDEA_NAME = "New download idea"


@dataclass
class _Launched:
    """One launched product: its observed results and the priors its ticket used."""

    result: LaunchResult
    product: CandidateProduct
    price: float
    predicted: float
    alpha0: float
    beta0: float
    outreach_scale: float
    warm_rate: float  # predicted purchases per contact messaged
    sent: float  # contacts messaged for the launch
    sent_assumed: bool
    conversion: np.ndarray  # the prior's conversion draws c for this product (creator multiplier excluded)
    creator_sigma: float  # the prior's spread of log H
    share: float  # creator share of the evidence (rho)

    @property
    def prior_size(self) -> float:
        return self.alpha0 + self.beta0

    @property
    def social_sales(self) -> float:
        """Sales from the promo impressions: all sales less those from direct messages, when given."""
        return self.result.sales - (self.result.warm_sales or 0.0)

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


def price_response_top(config: ModelConfig) -> float:
    """The price at which the calibrated price response stops (the low end of the clip binds), in whole dollars."""
    low = float(config.price_multiplier_clip[0])
    return float(np.floor(float(config.overall_avg_per_sale) * low ** (-1.0 / float(config.price_elasticity))))


def prior_creator_share(conversion: np.ndarray, creator_sigma: float) -> float:
    """Var(log H) / (Var(log H) + Var(log c)): the creator's share of the variance of the log rate in the prior.

    H is lognormal with log-sd ``creator_sigma``; c are the product's
    conversion draws (fit and Beta posterior), independent of H.
    """
    var_h = float(creator_sigma) ** 2
    c = conversion[conversion > 0]
    var_c = float(np.var(np.log(c))) if c.size > 1 else 0.0
    return var_h / (var_h + var_c) if var_h + var_c > 0 else 0.0


def full_posterior(
    conversion: np.ndarray, creator_sigma: float, views: float, sales: float, predicted: float, level: float,
    grid: int = 401, max_draws: int = 4000,
) -> Dict[str, Any]:
    """The posterior of the true rate c x H given ``sales`` from ``views``, with the creator multiplier included.

    Prior: the product's conversion draws c times H = exp(sigma z - sigma^2 / 2)
    with z standard normal, independent. Likelihood: Poisson(views x c x H).
    Integrated on the draws of c (at most ``max_draws``, evenly spaced) times a
    grid over log H, so it needs no random draws. Returns the mean, the central
    interval at ``level`` and P(c x H >= predicted).
    """
    c = np.asarray(conversion, dtype=float)
    c = c[c > 0]
    if c.size > max_draws:
        c = np.sort(c)[np.linspace(0, c.size - 1, max_draws).astype(int)]
    sigma = float(creator_sigma)
    if sigma > 0:
        x = np.linspace(-7.0, 7.0, grid)
        log_h = -0.5 * sigma * sigma + sigma * x
        log_prior = -0.5 * x * x
    else:
        log_h, log_prior = np.zeros(1), np.zeros(1)
    log_rate = np.log(c)[:, None] + log_h[None, :]
    lam = views * np.exp(log_rate)
    log_w = log_prior[None, :] + (sales * np.log(np.maximum(lam, 1e-300)) if sales > 0 else 0.0) - lam
    w = np.exp(log_w - log_w.max()).ravel()
    w /= w.sum()
    rate = np.exp(log_rate).ravel()
    order = np.argsort(rate)
    cum = np.cumsum(w[order])
    tail = (1.0 - level) / 2.0
    low = float(rate[order][min(np.searchsorted(cum, tail), cum.size - 1)])
    high = float(rate[order][min(np.searchsorted(cum, 1.0 - tail), cum.size - 1)])
    return {
        "mean": float(np.dot(w, rate)),
        "interval": [low, high],
        "p_at_least_predicted": float(w[rate >= predicted].sum()),
    }


def _option(
    sim: ProductSimulation,
    config: ModelConfig,
    remaining: float,
    evidence: Tuple[float, float],
    reach_factor: float,
    warm_factor: float,
) -> Dict[str, Any]:
    build = creation_hours(sim.product, config)
    return {
        "product": sim.product.name,
        "price": round(sim.price, 2),
        "p_first_sale_next_30": round(sim.p_sale, 4),
        "ev": round(sim.expected_revenue, 2),
        "expected_sales": round(float(sim.sales.mean()), 3),
        "warm_expected_sales": round(sim.outreach_expected_sales, 3),
        "build_hours": round(build, 2),
        "feasible": bool(sim.feasible),
        "fits_remaining_hours": bool(sim.feasible and build <= remaining + 1e-9),
        "evidence_views": round(evidence[0], 1),
        "evidence_sales": round(evidence[1], 3),
        "reach_factor": round(reach_factor, 4),
        "warm_factor": round(warm_factor, 4),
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
    fixed_share = float(config.after_launch_creator_share)
    k = float(config.prior_pseudo_sales)
    reask = float(config.after_launch_reask_factor)
    repeat_reach = float(config.after_launch_repeat_reach)
    budget = float(profile.constraints.hours_per_week) * float(config.weeks_per_month)
    effect = warm_effect(profile, config)
    reachable = float(effect.reachable_contacts) if effect is not None and effect.weighted_contacts > 0 else 0.0

    launched: List[_Launched] = []
    for result in profile.launch_results:
        main = by_name[result.product]
        product = _priced(main.product, result.price)
        price, _ = resolve_price(product, config)
        # The prior is the ticket's own simulation; at another price, the same build at that price.
        prior = main if product is main.product else simulate_product(
            profile, product, config, seed, run=AFTER_LAUNCH_RUN
        )
        posterior = prior.posterior
        conversion = (
            prior.post_sales_rate / np.maximum(prior.reach, 1e-12)
            if prior.post_sales_rate is not None
            else np.full(1, posterior.mean)
        )
        share = fixed_share if fixed_share >= 0 else prior_creator_share(conversion, prior.creator_sigma)
        warm_sales_predicted = outreach_expected_sales(profile, config, price, product.type) * main.outreach_scale
        warm_rate = warm_sales_predicted / reachable if reachable > 0 else 0.0
        sent_assumed = result.warm_sent is None
        sent = reachable if sent_assumed else float(result.warm_sent)
        launched.append(
            _Launched(
                result, product, price, posterior.mean, posterior.alpha, posterior.beta, main.outreach_scale,
                warm_rate, sent, sent_assumed, conversion, float(prior.creator_sigma), share,
            )
        )
    launched_names = {item.result.product for item in launched}
    spent = sum(creation_hours(item.product, config) for item in launched)
    remaining = max(0.0, budget - spent)
    # The next 30 days run on the hours left: this also sets the call capacity.
    after = replace(
        profile,
        constraints=replace(profile.constraints, hours_per_week=remaining / float(config.weeks_per_month)),
    )
    creator_views = sum(item.share * item.result.views for item in launched)
    # Share of the contacts already messaged for some launch (the same people for every product).
    used = min(1.0, max(item.sent for item in launched) / reachable) if reachable > 0 else 0.0
    warm_observed = [item for item in launched if item.result.warm_sales is not None and item.warm_rate > 0]

    def evidence_for(predicted: float, own: Optional[_Launched]) -> Tuple[float, float]:
        views = sales = 0.0
        if own is not None:
            views, sales = own.result.views, own.social_sales
        for item in launched:
            if item is own or predicted <= 0:
                continue
            views += item.share * item.result.views * item.predicted / predicted
            sales += item.share * item.social_sales
        return views, sales

    def warm_move(posterior: ConversionPosterior, evidence: Tuple[float, float], own: Optional[_Launched]) -> float:
        """How far the launch moved this product's outreach rate (1 = as predicted)."""
        if warm_observed:
            # Beta(k, k / q - k) on purchases per contact; the pooled evidence
            # moved to this product's rate leaves q out of the ratio.
            hits = k + sum((1.0 if item is own else item.share) * item.result.warm_sales for item in warm_observed)
            trials = k + sum(
                (1.0 if item is own else item.share) * item.sent * item.warm_rate for item in warm_observed
            )
            return hits / trials
        before = posterior.alpha / (posterior.alpha + posterior.beta)
        after_mean = (posterior.alpha + evidence[1]) / (posterior.alpha + posterior.beta + evidence[0])
        return after_mean / before if before > 0 else 1.0

    def resimulate(
        product: CandidateProduct,
        evidence: Tuple[float, float],
        outreach_scale: float,
        reach_factor: float = 1.0,
        within: Optional[Profile] = None,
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
            reach_factor=reach_factor,
        )

    fresh_contacts = (1.0 - used) + used * reask

    def score_new(
        product: CandidateProduct, posterior: ConversionPosterior, base_scale: float, within: Optional[Profile] = None
    ) -> Tuple[ProductSimulation, Tuple[float, float], float]:
        """An alternative (or a new idea): fresh reach, contacts asked again at the re-ask factor."""
        evidence = evidence_for(posterior.mean, None)
        warm_factor = warm_move(posterior, evidence, None) * fresh_contacts
        return resimulate(product, evidence, base_scale * warm_factor, 1.0, within), evidence, warm_factor

    draws = int(config.after_launch_posterior_draws)
    tail = (1.0 - float(config.after_launch_interval)) / 2.0
    launched_out: List[Dict[str, Any]] = []
    continues: List[Tuple[ProductSimulation, Dict[str, Any], _Launched]] = []
    for item in launched:
        r = item.result
        alpha, beta = item.alpha0 + item.social_sales, item.beta0 + r.views - item.social_sales
        rates = _beta_draws(alpha, beta, draws, seed, r.product)
        low, high = np.quantile(rates, [tail, 1.0 - tail])
        level = float(config.after_launch_interval)
        full = full_posterior(item.conversion, item.creator_sigma, r.views, item.social_sales, item.predicted, level)
        evidence = evidence_for(item.predicted, item)
        main_posterior = by_name[r.product].posterior
        own_move = warm_move(main_posterior, evidence, item)
        warm_block = None
        if reachable > 0:
            warm_block = {
                "sent": item.sent,
                "sent_assumed": item.sent_assumed,
                "sales": r.warm_sales,
                "predicted_rate": _sig(item.warm_rate),
                "expected_sales": round(item.warm_rate * item.sent, 2),
                "posterior_rate": _sig(item.warm_rate * own_move) if r.warm_sales is not None else None,
            }
        launched_out.append(
            {
                "product": r.product,
                "observed": {
                    "days": r.days,
                    "views": r.views,
                    "sales": r.sales,
                    "price": round(item.price, 2),
                    "rate": _sig(item.social_sales / r.views),
                    "expected_sales": round(item.predicted * r.views, 2),
                },
                "predicted_rate": _sig(item.predicted),
                "posterior": {
                    "mean": _sig(alpha / (alpha + beta)),
                    "interval": [_sig(float(low)), _sig(float(high))],
                    "interval_level": float(config.after_launch_interval),
                },
                "posterior_with_creator": {
                    "mean": _sig(full["mean"]),
                    "interval": [_sig(full["interval"][0]), _sig(full["interval"][1])],
                    "interval_level": level,
                },
                "weight_on_observed": round(item.weight, 4),
                "p_rate_at_least_predicted": round(full["p_at_least_predicted"], 4),
                "creator_share": round(item.share, 4),
                "warm": warm_block,
            }
        )
        # Continuing: only contacts not yet messaged, and the audience has seen it once.
        unused = max(0.0, 1.0 - item.sent / reachable) if reachable > 0 else 0.0
        warm_factor = own_move * unused
        sim = resimulate(_continued(item.product, config), evidence, item.outreach_scale * warm_factor, repeat_reach)
        continues.append((sim, _option(sim, config, remaining, evidence, repeat_reach, warm_factor), item))

    alternatives: List[Tuple[ProductSimulation, Dict[str, Any]]] = []
    for main in sims:
        if main.product.name in launched_names:
            continue
        sim, evidence, warm_factor = score_new(main.product, main.posterior, main.outreach_scale)
        alternatives.append((sim, _option(sim, config, remaining, evidence, 1.0, warm_factor)))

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
        _count(kept.social_sales), "" if kept.social_sales == 1 else "s", _count(r.views), r.days,
        "" if r.days == 1 else "s", _about(kept.predicted * r.views),
    )
    if r.warm_sales is not None and kept.warm_rate > 0:
        observed += " %s of %s contacts messaged bought; we expected about %s." % (
            _count(r.warm_sales), _count(kept.sent), _about(kept.warm_rate * kept.sent))
    p_at_least = next(row["p_rate_at_least_predicted"] for row in launched_out if row["product"] == r.product)
    chance = "Chance %s converts as well as predicted: %s." % (
        r.product, "under 1%" if p_at_least < 0.005 else _pct(p_at_least))
    if lead.weight < float(config.after_launch_min_weight):
        verdict, switch_to = "too_early", None
        w_min = float(config.after_launch_min_weight)
        more = max(0.0, lead.prior_size * w_min / (1.0 - w_min) - lead.result.views)
        reason = "%s Too early to judge: the launch data carries %s of the weight and a verdict needs %s. " \
            "Keep promoting %s and rerun after about %s more views." % (
                observed, _pct(lead.weight), _pct(w_min), lead.result.product, _count(more))
    else:
        underperformed = p_at_least < tail
        margin = None if best_alternative is None else (
            shown_chance(best_alternative.p_sale) - shown_chance(kept_sim.p_sale))
        alternative_wins = margin is not None and margin > near_tie_units(rule)
        if alternative_wins and underperformed:
            verdict = "pivot"
            switch_to = best_alternative.product.name
            reason = "%s %s Switching to %s: %s chance of a first sale in the next 30 days, fits your remaining " \
                "%s hours (continuing %s: %s)." % (
                    observed, chance, switch_to, _pct(best_alternative.p_sale), _hours(remaining), r.product,
                    _pct(kept_sim.p_sale))
        elif alternative_wins:
            # The launched product sells as predicted (or better) and stays on sale;
            # the next hours go into launching the alternative to a fresh audience.
            verdict = "next_product"
            switch_to = best_alternative.product.name
            how = "better than predicted" if p_at_least > 1.0 - tail else "about as predicted"
            reason = "%s %s %s sold %s and keeps selling. Your next best hours: launch %s to a fresh audience " \
                "(%s chance of a first sale in the next 30 days vs %s for promoting %s to people who have " \
                "already seen it). It fits your remaining %s hours." % (
                    observed, chance, r.product, how, switch_to, _pct(best_alternative.p_sale),
                    _pct(kept_sim.p_sale), r.product, _hours(remaining))
        else:
            # Continuing is best (or within the near-tie band), or nothing else fits.
            verdict, switch_to = "keep", None
            if best_alternative is None:
                versus = "and no other product fits your remaining %s hours" % _hours(remaining)
            else:
                versus = "against %s for the best alternative that fits your remaining %s hours (%s)" % (
                    _pct(best_alternative.p_sale), _hours(remaining), best_alternative.product.name)
                if abs(margin) <= near_tie_units(rule):
                    versus += "; within %g points, too close to switch" % (100 * float(rule.ranking_near_tie))
            reason = "%s %s Keep going with %s: %s chance of a sale in the next 30 days, %s." % (
                observed, chance, r.product, _pct(kept_sim.p_sale), versus)

    pivot_brief = None
    if verdict == "pivot":
        pivot_brief = _pivot_brief(after, sims, config, kept, remaining, score_new)

    return {
        "launched": launched_out,
        "continue": kept_row,
        "alternatives": ranked_alts,
        "remaining_hours": round(remaining, 2),
        "verdict": verdict,
        "switch_to": switch_to,
        "reason": reason,
        "pivot_brief": pivot_brief,
        "creator_share": round(lead.share, 4),
        "min_weight": float(config.after_launch_min_weight),
        "assumptions": [
            "A share of %.2f of the launch's evidence is attributed to the creator and updates the other "
            "products (partial pooling); the rest stays with the launched product. %s The published "
            "real-world split is about %g; the engine's prior has less product-level spread than that, and "
            "adding it is a planned change to the main simulation." % (
                lead.share,
                "It is fixed by configuration." if fixed_share >= 0 else
                "It is the creator's share of the variance of the launched product's log rate in this "
                "profile's prior, so the verdict agrees with the rest of the model.",
                REAL_WORLD_CREATOR_SHARE),
            "The next 30 days run on the hours left after the launched product's build: %s of %s hours. "
            "Continuing needs no new build hours; another product must fit its build into the hours left."
            % (_hours(remaining), _hours(budget)),
            "Contacts messaged for the launch are used up for that product (all reachable contacts unless "
            "warm_sent says otherwise); another product may ask them again at %g of the first ask (ASSUMPTION, "
            "range %g to %g, direction from Leskovec, Adamic and Huberman 2007). With warm_sales the outreach "
            "rate is updated from them, else it moves with the product's conversion."
            % (reask, AFTER_LAUNCH_REASK_FACTOR_RANGE[0], AFTER_LAUNCH_REASK_FACTOR_RANGE[1]),
            "Continuing reaches the same audience again: its promo impressions count at %g (ASSUMPTION, not "
            "measured, range %g to %g; the likeliest buyers already saw the launch). Other products get fresh "
            "reach." % (repeat_reach, AFTER_LAUNCH_REPEAT_REACH_RANGE[0], AFTER_LAUNCH_REPEAT_REACH_RANGE[1]),
        ],
    }


def _main_segment(profile: Profile) -> str:
    """The audience segment with the largest share, or the whole audience without segments."""
    segments = profile.audience.segments
    if not segments:
        return "all segments"
    return max(segments, key=lambda seg: seg.share).name


def _pivot_brief(
    after: Profile,
    sims: List[ProductSimulation],
    config: ModelConfig,
    flopped: _Launched,
    remaining: float,
    score_new: Callable[..., Tuple[ProductSimulation, Tuple[float, float], float]],
) -> Dict[str, Any]:
    """What the next idea needs: hours, a price ceiling for a 50% chance, and what to change.

    The price ceiling is for a new download with the candidates' average fit,
    aimed at the main segment, scored exactly as an alternative is (pooled
    launch evidence, narrowed creator spread, fresh reach, contacts asked
    again at the re-ask factor). Bisection on log price from the low end of
    the surface's price clamp up to where the calibrated price response stops
    (price_response_top); one product name, so every price shares draws.
    """
    segment = _main_segment(after)
    fit = float(np.mean([c.fit_score for c in after.candidates]))
    pool = [s for s in sims if s.feasible and s.within_budget] if config.budget_binds else [s for s in sims if s.feasible]
    pool = pool or [s for s in sims if s.feasible]

    def multiplier(posterior: ConversionPosterior) -> float:
        # As simulate.outreach_scales: the conversion multiplier without price.
        return posterior.mean / (posterior.base_conversion * posterior.price_factor)

    average = float(np.mean([multiplier(s.posterior) for s in pool])) if pool else 0.0
    profile = replace(after, candidates=list(after.candidates) + [
        CandidateProduct(name=IDEA_NAME, type="download", target_segment=segment, thesis="", fit_score=fit)
    ])

    def chance(price: float) -> float:
        idea = replace(profile.candidates[-1], price=float(price))
        prior = simulate_product(profile, idea, replace(config, n_draws=64), 0, run=AFTER_LAUNCH_RUN).posterior
        base_scale = multiplier(prior) / average if average > 0 else 0.0
        return score_new(idea, prior, base_scale, profile)[0].p_sale

    low = float(config.surface_price_clamp[0])
    high = min(float(config.surface_price_clamp[1]), price_response_top(config))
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
        price_text = "price is not what holds it back in the range the model covers (up to $%s)" % _count(high)
    else:
        price_text = "priced at $%s or less" % _count(ceiling)
    brief = "Next idea: %s, %s, and change the format, price or audience from %s." % (
        hours_text, price_text, product.name)
    return {
        "remaining_hours": round(remaining, 2),
        "max_price_for_50pct": ceiling,
        "max_price_searched": high,
        "idea": {"type": "download", "fit_score": round(fit, 4), "target_segment": segment},
        "must_differ_from": differ,
        "brief": brief,
    }
