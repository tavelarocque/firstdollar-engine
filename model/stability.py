"""Rank stability: how much the ranking depends on the experience assumptions.

The check perturbs the experience assumptions, reranks the products and
compares each ranking with the base ranking:

    loadings     Dirichlet draws centred on the tier weights of the
                 candidates' formats (concentration 20), rescaled to keep
                 their total
    experience   every other experience parameter, including the 0.15 fit
                 shift, times its own uniform factor in 0.75 to 1.25

It reports the chance that #1 is unchanged, the mean Kendall tau of the full
ranking against the base ranking, and, from a one-at-a-time sweep, which
single parameter flips #1 most often. The settings are in priors.py.

Each rerank reuses the main run's draws (common random numbers) instead of
rerunning the Monte Carlo: every product's per-draw sales from the posts are
rescaled by its change in conversion rate, outreach is rescaled per product
as in the main run, and the products are ranked with the engine's own rules
(hours budget first, then the ranking metric with its near-tie guard).
Expected sales stand in for the Poisson sales draws, which leaves expected
revenue and the chance of a sale exact for those draws.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .conversion import (
    beta_parameters,
    capped_poisson_mean,
    creator_multiplier,
    creator_sigma,
    creator_sigma_warm,
    prior_mean_conversion,
    shrink_fits,
)
from .experience import experience_fit_after
from .hours import creation_hours, hours_per_sale
from .priors import DEFAULT_CONFIG, ModelConfig
from .profile import Profile
from .simulate import ProductSimulation, rank_simulations, simulate_product, stream
from .warm import has_outreach, outreach_band, outreach_expected_sales, outreach_rate

# Experience parameters perturbed by a uniform factor: (config field, key in a
# dict field or None). The expertise loadings are handled separately.
SCALAR_PARAMETERS: Tuple[Tuple[str, Optional[str]], ...] = (
    ("experience_relevance", "same"),
    ("experience_relevance", "adjacent"),
    ("experience_relevance", "unrelated"),
    ("seniority_base", None),
    ("seniority_step", None),
    ("tenure_scale_years", None),
    ("tenure_cap_years", None),
    ("recency_half_life_years", None),
    ("verification_weight", "claimed"),
    ("verification_weight", "linked"),
    ("verification_weight", "verified"),
    ("verification_sd", "claimed"),
    ("verification_sd", "linked"),
    ("verification_sd", "verified"),
    ("outcome_slope", None),
    ("outcome_cap", None),
    ("factor_prior_mean", None),
    ("factor_prior_sd", None),
    ("experience_fit_shift", None),
)

Parameter = Tuple[str, Optional[str]]


def parameter_name(parameter: Parameter) -> str:
    """Display name, such as ``experience_fit_shift`` or ``expertise_loading.course``."""
    field_name, key = parameter
    return field_name if key is None else "%s.%s" % (field_name, key)


def base_value(config: ModelConfig, parameter: Parameter) -> float:
    """The parameter's value in ``config``."""
    field_name, key = parameter
    value = getattr(config, field_name)
    return float(value[key] if key is not None else value)


def with_values(config: ModelConfig, values: Dict[Parameter, float]) -> ModelConfig:
    """A copy of ``config`` with the given parameters set."""
    changes: Dict[str, Any] = {}
    for (field_name, key), value in values.items():
        if key is None:
            changes[field_name] = float(value)
        else:
            current = changes.get(field_name, dict(getattr(config, field_name)))
            current[key] = float(value)
            changes[field_name] = current
    return replace(config, **changes)


@dataclass
class _Ranked:
    """The few figures the engine's ranking rules read, for one product."""

    product: Any
    feasible: bool
    within_budget: bool
    p_sale: float
    expected_revenue: float
    revenue_per_hour: float
    sharpe_like: float


class _Evaluator:
    """Reranks the products of one run under perturbed experience settings."""

    def __init__(self, profile: Profile, sims: List[ProductSimulation], config: ModelConfig) -> None:
        self.profile = profile
        self.config = config
        self.sims = sims
        m = max(1, int(config.stability_draws))
        self.post_rate = {
            s.product.name: s.post_sales_rate[:m] for s in sims if s.feasible and s.post_sales_rate is not None
        }
        live = [s for s in sims if s.product.name in self.post_rate]
        # The creator multiplier's standard normal draws, the same for every
        # product (see simulate.py); H is rebuilt from them for each sigma_H.
        self.creator_z = live[0].creator_z[:m] if live and live[0].creator_z is not None else None
        self.names = [s.product.name for s in live]
        self.base = np.array([s.posterior.base_conversion for s in live])
        self.price = np.array([s.price for s in live])
        self.format = np.array([s.posterior.format_factor for s in live])
        self.segment = np.array([s.posterior.segment_factor for s in live])
        self.power = np.array([s.posterior.purchasing_power_factor for s in live])
        self.warm = np.array([s.posterior.warm_network_factor for s in live])
        self.own_viewers = np.array([s.posterior.own_viewers for s in live])
        self.own_sales = np.array([s.posterior.own_sales for s in live])
        self.scales_with_promo_factor = bool(live) and live[0].reach_source != "tier"

    def conversion_means(self, config: ModelConfig) -> Dict[str, float]:
        """Each feasible product's posterior mean conversion rate under ``config``.

        The same numbers as ``conversion_posterior(...).mean``, computed for all
        products in one vectorised call: only the fit scores change between
        reruns, so the follower-tier base and the other factors are reused.
        """
        fits = experience_fit_after(self.profile, config)
        shrunk = shrink_fits([replace(c, fit_score=fits[c.name]) for c in self.profile.candidates], config)
        fit = np.array([shrunk[n].shrunk for n in self.names])
        p0 = prior_mean_conversion(
            self.base, self.price, fit, config, self.format, self.segment, self.power, self.warm
        )
        alpha, beta = beta_parameters(p0, 0.0, 0.0, config)
        alpha = alpha + self.own_sales
        beta = beta + (self.own_viewers - self.own_sales)
        mean = alpha / (alpha + beta)
        return dict(zip(self.names, (float(v) for v in mean)))

    def creator_h(self, config: ModelConfig) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """(H for the posts, H_warm for outreach) per draw under ``config``; None when both are 1."""
        if self.creator_z is None:
            return None
        sigma, _ = creator_sigma(self.profile.audience.followers, self.profile.past_sales, config)
        sigma_warm = creator_sigma_warm(self.profile.audience.followers, self.profile.past_sales, config)
        if sigma <= 0 and sigma_warm <= 0:
            return None
        return creator_multiplier(self.creator_z, sigma), creator_multiplier(self.creator_z, sigma_warm)

    def _figures(
        self,
        sim: ProductSimulation,
        ratio: float,
        outreach: float,
        config: ModelConfig,
        h: Optional[Tuple[np.ndarray, np.ndarray]],
        full: bool,
    ) -> Tuple[float, float, float, float, float]:
        """(p_sale, expected revenue, revenue per hour, sharpe, mean hours) for one product.

        Per draw, expected sales are posts x ``ratio`` x H + ``outreach`` x
        H_warm. Without a capacity cap the means are linear in that rate (and
        both multipliers have mean 1), so only the chance of a sale (and the
        sharpe metric) needs the draws; ``full`` False skips them when only
        the hours are wanted.
        """
        name = sim.product.name
        build = creation_hours(sim.product, config)
        per_sale = hours_per_sale(sim.product, config)
        price = sim.price
        post = self.post_rate[name]
        if h is None:
            rate = post * ratio + outreach
        else:
            rate = post * ratio * h[0] + outreach * h[1]
        if sim.capacity is None and not (full and config.ranking_metric == "sharpe"):
            sales = float(rate.mean())
            mean_hours = build + per_sale * sales
            p_sale = float(1.0 - np.mean(np.exp(-rate))) if full else 0.0
            return p_sale, price * sales, price * sales / max(mean_hours, 1e-9), 0.0, mean_hours
        capped = rate if sim.capacity is None else capped_poisson_mean(rate, sim.capacity)
        revenue = price * capped
        hours = build + per_sale * capped
        mean_hours = float(hours.mean())
        sharpe = 0.0
        if full and config.ranking_metric == "sharpe":
            per_hour = revenue / np.maximum(hours, 1e-9)
            spread = float(per_hour.std())
            sharpe = float(per_hour.mean() / spread) if spread > 0 else 0.0
        return (
            float(1.0 - np.mean(np.exp(-rate))) if full else 0.0,
            float(revenue.mean()),
            float(revenue.mean() / max(mean_hours, 1e-9)),
            sharpe,
            mean_hours,
        )

    def ranking(self, config: ModelConfig) -> List[str]:
        """Product names, best first, under ``config``."""
        means = self.conversion_means(config)
        budget = float(self.profile.constraints.hours_per_week * config.weeks_per_month)
        names = list(means)
        sims = {s.product.name: s for s in self.sims}
        # The promo reach factor scales promo impressions (not the calibrated
        # base rate), except for the tier source, which uses the module default.
        impressions = 1.0
        if self.scales_with_promo_factor:
            impressions = float(config.overlap_discount) / float(self.config.overlap_discount)
        ratio = {n: impressions * means[n] / sims[n].posterior.mean for n in names}
        h = self.creator_h(config)
        flat_outreach = {
            n: outreach_expected_sales(self.profile, config, sims[n].price, sims[n].product.type) for n in names
        }
        scales = {n: 1.0 for n in names}
        if any(v > 0 for v in flat_outreach.values()) and names:
            # As in the main run: a pass at the flat rate decides who fits the
            # budget, then outreach follows each product's conversion multiplier.
            fits = [
                n for n in names
                if self._figures(sims[n], ratio[n], flat_outreach[n], config, h, False)[4] <= budget + 1e-9
            ]
            pool = (fits if config.budget_binds else names) or names
            multiplier = {
                n: means[n] / (sims[n].posterior.base_conversion * sims[n].posterior.price_factor) for n in names
            }
            average = float(np.mean([multiplier[n] for n in pool]))
            scales = {n: multiplier[n] / average if average > 0 else 0.0 for n in names}
        ranked: List[_Ranked] = []
        for sim in self.sims:
            name = sim.product.name
            if name not in ratio:
                ranked.append(_Ranked(sim.product, False, True, 0.0, 0.0, 0.0, 0.0))
                continue
            p_sale, ev, per_hour, sharpe, hours = self._figures(
                sim, ratio[name], flat_outreach[name] * scales[name], config, h, True
            )
            ranked.append(_Ranked(sim.product, True, hours <= budget + 1e-9, p_sale, ev, per_hour, sharpe))
        return [r.product.name for r in rank_simulations(ranked, config)]  # type: ignore[arg-type]


def ranged_parameters(profile: Profile, config: ModelConfig) -> List[Tuple[Parameter, Tuple[float, float]]]:
    """Parameters drawn uniformly over a stated range rather than +/- 25%.

    The promo reach factor over 0.4 to 1.0 (impressions move, the calibrated
    base rate is held, so this is an upper bound on its effect), the creator
    spread sigma_H over its sensitivity range (when heterogeneity
    is on), the creation hours of the formats among the candidates over their
    sourced ranges, and the AI cut over its range (with --ai-assisted).
    """
    out: List[Tuple[Parameter, Tuple[float, float]]] = []
    if config.reach_source != "tier":
        out.append((("overlap_discount", None), tuple(map(float, config.overlap_discount_range))))
    if config.creator_heterogeneity:
        low, high = config.creator_sigma_h_range
        out.append((("creator_sigma_h", None), (float(low), float(high))))
        if has_outreach(profile, config):
            low, high = config.creator_sigma_warm_range
            out.append((("creator_sigma_warm", None), (float(low), float(high))))
    types = {c.type for c in profile.candidates}
    kinds = {c.download_kind or config.download_kind_default for c in profile.candidates if c.type == "download"}
    for kind in sorted(kinds):
        out.append((("download_hours", kind), tuple(map(float, config.download_hours_range[kind]))))
    if "webinar" in types:
        out.append((("webinar_hours_per_session", None), tuple(map(float, config.webinar_hours_per_session_range))))
    if "course" in types:
        out.append(
            (("course_hours_per_video_hour", None), tuple(map(float, config.course_hours_per_video_hour_range)))
        )
    if types & {"community", "membership"}:
        out.append((("community_setup_hours", None), tuple(map(float, config.community_setup_hours_range))))
        out.append((("community_weekly_hours", None), tuple(map(float, config.community_weekly_hours_range))))
    if config.ai_assisted:
        out.append((("ai_writing_cut", None), tuple(map(float, config.ai_writing_cut_range))))
    if has_outreach(profile, config):
        for name in _outreach_parameters(profile, config):
            out.append(((name, None), tuple(map(float, getattr(config, name + "_range")))))
    return out  # type: ignore[return-value]


def _outreach_parameters(profile: Profile, config: ModelConfig) -> List[str]:
    """The outreach rates that apply to at least one candidate."""
    names: List[str] = []
    for candidate in profile.candidates:
        if candidate.type == "meeting":
            wanted = ["outreach_rate_call"]
        else:
            price = candidate.price if candidate.price is not None else config.overall_avg_per_sale
            wanted = []
            if price < config.outreach_high_price:
                wanted.append("outreach_rate_low_price")
            if price > config.outreach_low_price:
                wanted.append("outreach_rate_high_price")
        names.extend(n for n in wanted if n not in names)
    order = ("outreach_rate_low_price", "outreach_rate_high_price", "outreach_rate_call")
    return [n for n in order if n in names]


# Ranged parameters drawn on a log scale, with the median at the central
# value: half the draws between the low end and the centre, half between the
# centre and the high end. Their ranges span up to a factor of 16 and are not
# centred on the central value, so a uniform draw would pull the runs upward.
LOG_RANGED: Tuple[str, ...] = ("outreach_rate_low_price", "outreach_rate_high_price", "outreach_rate_call")


def _ranged_points(
    parameter: Parameter, low: float, high: float, u: np.ndarray, centre: Optional[float] = None
) -> np.ndarray:
    """Map uniform numbers in [0, 1] onto a ranged parameter's range."""
    if parameter[0] in LOG_RANGED and low > 0 and centre is not None and low < centre < high:
        u = np.asarray(u, dtype=float)
        lower = np.exp(np.log(low) + (np.log(centre) - np.log(low)) * (u / 0.5))
        upper = np.exp(np.log(centre) + (np.log(high) - np.log(centre)) * ((u - 0.5) / 0.5))
        return np.where(u < 0.5, lower, upper)
    return low + (high - low) * np.asarray(u, dtype=float)


def kendall_tau(a: Sequence[str], b: Sequence[str]) -> float:
    """Kendall's tau-a between two orderings of the same items (1 = identical)."""
    position = {name: i for i, name in enumerate(b)}
    n = len(a)
    if n < 2:
        return 1.0
    score = 0
    for i in range(n):
        for j in range(i + 1, n):
            score += 1 if position[a[i]] < position[a[j]] else -1
    return score / (n * (n - 1) / 2)


def rank_stability(
    profile: Profile,
    sims: List[ProductSimulation],
    config: ModelConfig = DEFAULT_CONFIG,
    seed: int = 0,
) -> Dict[str, Any]:
    """Perturb the experience assumptions and sigma_H and measure how stable the ranking is.

    ``sims`` is the main run's ranked simulations. Returns the "stability"
    block of the report.
    """
    evaluator = _Evaluator(profile, sims, config)
    engine_ranking = [s.product.name for s in sims]
    base = evaluator.ranking(config)
    runs = int(config.stability_runs)
    spread = float(config.stability_experience_range)
    rng = stream(seed, "stability")

    formats = sorted({c.type for c in profile.candidates if c.type in config.expertise_loading})
    loading_params: List[Parameter] = [("expertise_loading", f) for f in formats]
    loadings = np.array([config.expertise_loading[f] for f in formats], dtype=float)
    total = float(loadings.sum())
    if len(formats) > 1 and total > 0:
        alpha = config.stability_loading_concentration * loadings / total
        loading_draws = rng.dirichlet(alpha, size=runs) * total
    else:
        loading_draws = np.tile(loadings, (runs, 1))
    scalar_params: List[Parameter] = list(SCALAR_PARAMETERS)
    scalar_base = np.array([base_value(config, p) for p in scalar_params])
    scalar_draws = scalar_base * rng.uniform(1.0 - spread, 1.0 + spread, size=(runs, len(scalar_params)))
    ranged = ranged_parameters(profile, config)
    ranged_params: List[Parameter] = [parameter for parameter, _ in ranged]
    ranged_draws = np.array(
        [
            [
                float(
                    _ranged_points(
                        parameter, low, high, np.array(rng.uniform(0.0, 1.0)), base_value(config, parameter)
                    )
                )
                for parameter, (low, high) in ranged
            ]
            for _ in range(runs)
        ]
    ).reshape(runs, len(ranged))

    top_counts: Dict[str, int] = {}
    unchanged = 0
    taus: List[float] = []
    for i in range(runs):
        values = dict(zip(loading_params, loading_draws[i]))
        values.update(zip(scalar_params, scalar_draws[i]))
        values.update(zip(ranged_params, ranged_draws[i]))
        order = evaluator.ranking(with_values(config, values))
        top_counts[order[0]] = top_counts.get(order[0], 0) + 1
        unchanged += order[0] == base[0]
        taus.append(kendall_tau(order, base))

    grid = max(1, int(config.stability_grid_points))
    quantiles = (np.arange(grid) + 0.5) / grid
    sweep: List[Dict[str, Any]] = []
    for k, parameter in enumerate(loading_params + scalar_params + ranged_params):
        if k < len(loading_params):
            points = np.quantile(loading_draws[:, k], quantiles)
        elif k < len(loading_params) + len(scalar_params):
            j = k - len(loading_params)
            points = scalar_base[j] * (1.0 - spread + 2.0 * spread * quantiles)
        else:
            low, high = ranged[k - len(loading_params) - len(scalar_params)][1]
            points = _ranged_points(parameter, low, high, quantiles, base_value(config, parameter))
        new_tops: Dict[str, int] = {}
        for value in points:
            top = evaluator.ranking(with_values(config, {parameter: value}))[0]
            if top != base[0]:
                new_tops[top] = new_tops.get(top, 0) + 1
        flips = sum(new_tops.values())
        sweep.append(
            {
                "parameter": parameter_name(parameter),
                "base": round(base_value(config, parameter), 6),
                "range": [round(float(points.min()), 6), round(float(points.max()), 6)],
                "flip_share": round(flips / grid, 4),
                "new_top": max(new_tops, key=new_tops.get) if new_tops else None,
            }
        )
    sweep.sort(key=lambda row: (-row["flip_share"], row["parameter"]))
    most = sweep[0] if sweep and sweep[0]["flip_share"] > 0 else None

    return {
        "runs": runs,
        "seed": seed,
        "draws_per_product": int(min(config.stability_draws, config.n_draws)),
        "base_ranking": base,
        "matches_engine_ranking": base == engine_ranking,
        "base_top": base[0] if base else None,
        "p_top_unchanged": round(unchanged / runs, 4) if runs else None,
        "mean_kendall_tau": round(float(np.mean(taus)), 4) if taus else None,
        "top_share": {name: round(count / runs, 4) for name, count in sorted(top_counts.items(), key=lambda x: -x[1])},
        "most_flipping_parameter": most,
        "one_at_a_time": sweep,
        "perturbations": {
            "loadings": "Dirichlet centred on the tier weights of %s, concentration %g, rescaled to keep their total %g"
            % (", ".join(formats), config.stability_loading_concentration, total),
            "experience": "%d parameters, each times a uniform factor in %.2f to %.2f, including the fit shift %g"
            % (len(scalar_params), 1.0 - spread, 1.0 + spread, config.experience_fit_shift),
            "ranged": {parameter_name(parameter): [low, high] for parameter, (low, high) in ranged},
        },
        "note": "Reranks reuse the main run's draws (common random numbers) with each product's conversion "
        "rescaled; Kendall tau covers the full ranking, infeasible products included. One-at-a-time: each "
        "parameter moved alone over %d quantiles of its own perturbation range. ASSUMPTION: the "
        "perturbation sizes are our own choices." % grid,
    }


def outreach_sensitivity(
    profile: Profile,
    top: ProductSimulation,
    config: ModelConfig = DEFAULT_CONFIG,
    seed: int = 0,
    run: str = "selection",
) -> Optional[Dict[str, Any]]:
    """How the top product's chance of a first sale moves with the outreach rate.

    Re-simulates the top product (same seed and stream as its ticket) with all
    outreach rates at the low ends of their ranges, at their centres and at
    their high ends; the rate that applies to the product follows its price.
    Flagged as the key assumption when direct outreach carries at least
    ``outreach_key_assumption_share`` of its expected sales. None when there
    is no outreach channel or the top product is infeasible.
    """
    if not top.feasible or not has_outreach(profile, config):
        return None
    names = ("outreach_rate_low_price", "outreach_rate_high_price", "outreach_rate_call")
    configs = {
        "low": replace(config, **{n: float(getattr(config, n + "_range")[0]) for n in names}),
        "base": config,
        "high": replace(config, **{n: float(getattr(config, n + "_range")[1]) for n in names}),
    }
    figures = {}
    rates = {}
    for key, variant in configs.items():
        sim = simulate_product(profile, top.product, variant, seed, run=run, outreach_scale=top.outreach_scale)
        figures[key] = (sim.p_sale, sim.expected_revenue)
        rates[key] = outreach_rate(top.price, top.product.type, variant)
    total = top.social_expected_sales + top.warm_expected_sales
    warm_share = top.warm_expected_sales / total if total > 0 else 0.0
    flagged = warm_share >= float(config.outreach_key_assumption_share)
    p_low, p_base, p_high = (figures[k][0] for k in ("low", "base", "high"))
    band = outreach_band(top.price, top.product.type, config)
    return {
        "parameter": "outreach purchase rate",
        "band": band,
        "base": round(rates["base"], 6),
        "range": [round(rates["low"], 6), round(rates["high"], 6)],
        "product": top.product.name,
        "warm_share_of_expected_sales": round(warm_share, 4),
        "flagged": flagged,
        "p_sale": {k: round(v[0], 4) for k, v in figures.items()},
        "expected_revenue": {k: round(v[1], 2) for k, v in figures.items()},
        "p_sale_swing_points": round(100 * (p_high - p_low), 1),
        "note": (
            "KEY ASSUMPTION: %.0f%% of %s's expected sales come from direct outreach, so the outreach rate "
            "(%.1f%% for %s, a secondary analogue from giving among friends) drives the result. Over %.1f%% to "
            "%.1f%% its chance of a first sale moves from %.0f%% to %.0f%% (%.0f%% at the centre)."
            % (100 * warm_share, top.product.name, 100 * rates["base"], band, 100 * rates["low"],
               100 * rates["high"], 100 * p_low, 100 * p_high, 100 * p_base)
            if flagged
            else "Direct outreach is %.0f%% of %s's expected sales; over %.1f%% to %.1f%% its chance of a first "
            "sale moves from %.0f%% to %.0f%%."
            % (100 * warm_share, top.product.name, 100 * rates["low"], 100 * rates["high"],
               100 * p_low, 100 * p_high)
        ),
    }
