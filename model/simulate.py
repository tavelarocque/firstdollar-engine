"""Monte Carlo simulation of first-30-day revenue for each candidate product.

Expected sales = reach x conversion, where conversion already carries the
target segment's share (so effective reach = reach x segment share x relevance)
together with the price, fit and format multipliers. Per draw: fit ~ beta
(the fit score is uncertain too), reach ~ lognormal, conversion ~ Beta posterior, daily sales ~
Poisson(reach x conversion x day weight). The daily Poissons sum to
Poisson(reach x conversion), so the 30-day totals and the fan chart come from
the same draws and always agree.

Random streams are keyed by (seed, run, purpose, name). The "selection" run
ranks the products; the "confirmation" run re-simulates the winners on
independent draws (winner's curse correction). Reach draws are keyed by the
target segment, so two products aimed at the same segment share the same reach
draws and their revenues are correlated. A product's random streams do not
change when other products are added or removed. Its fit score can, slightly:
fit scores are shrunk toward a group mean (Smith and Winkler 2006), and the
group is the profile's candidates.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

import numpy as np

from .conversion import (
    ConversionPosterior,
    FitShrinkage,
    beta_parameters,
    conversion_posterior,
    creator_multiplier,
    creator_sigma_warm,
    creator_sigma,
    prior_mean_conversion,
    sample_fit,
    segment_multiplier,
    shrink_fits,
)
from .experience import ProductExperience, experience_adjusted, product_experience
from .hours import creation_hours, hours_per_sale
from .priors import DEFAULT_CONFIG, RANKING_METRICS, ModelConfig
from .profile import Audience, CandidateProduct, Constraints, PastSales, Profile, normalise_segment
from .signals import purchasing_power_factor, resolve_reach
from .warm import outreach_expected_sales, warm_conversion_factor

PERCENTILES = (10.0, 25.0, 50.0, 75.0, 90.0)

SELECTION_RUN = "selection"
CONFIRMATION_RUN = "confirmation"


def resolve_seed(seed: Optional[int]) -> int:
    """Return the seed to use: the given one, or a fresh random one."""
    if seed is not None:
        return int(seed)
    return int(np.random.SeedSequence().generate_state(1)[0])


def stream(seed: int, *labels: str) -> np.random.Generator:
    """Independent random generator for (seed, labels). Same inputs, same stream."""
    keys = [int(seed) & 0xFFFFFFFF] + [zlib.crc32(label.encode("utf-8")) for label in labels]
    return np.random.default_rng(np.random.SeedSequence(keys))


def reach_sigma(audience: Audience, config: ModelConfig) -> float:
    """Lognormal sigma of 30-day reach under the configured reach source.

    See ``signals.resolve_reach``: it comes from the creator's post-to-post
    variability, or from the fallback when there is no variability data.
    """
    return resolve_reach(audience, config).sigma


def reach_centre(audience: Audience, config: ModelConfig) -> float:
    """Expected 30-day reach: views per post x promotions x overlap discount.

    Views per post come from the configured reach source, see
    ``signals.resolve_reach``.
    """
    return resolve_reach(audience, config).centre


def lognormal_reach(centre, sigma, z: np.ndarray) -> np.ndarray:
    """Reach draws with mean ``centre`` from standard normal draws ``z``.

    A centre of 0 (no audience) gives exactly 0 reach in every draw.
    """
    centre = np.asarray(centre, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    z = np.asarray(z, dtype=float)
    if np.all(centre <= 0):
        return np.zeros(np.broadcast(centre, sigma, z).shape)
    safe = np.where(centre > 0, centre, 1.0)
    return np.where(centre > 0, np.exp(np.log(safe) - 0.5 * sigma**2 + sigma * z), 0.0)


def meeting_capacity(constraints: Constraints, config: ModelConfig) -> int:
    """Maximum calls in 30 days: the hours budget over (session + prep) per booking.

    Zero if the creator said no to calls.
    """
    if not constraints.calls:
        return 0
    per_booking = 1.0 / config.calls_per_hour + config.meeting_prep_hours
    return int(math.floor(constraints.hours_per_week * config.weeks_per_month / per_booking + 1e-9))


def resolve_price(product: CandidateProduct, config: ModelConfig) -> Tuple[float, str]:
    """Price for a product: its own price if set, else the Stan type average."""
    if product.price is not None:
        return float(product.price), "profile"
    return float(config.avg_per_sale[product.type]), "stan_type_average"


def day_weights(config: ModelConfig) -> np.ndarray:
    """Share of 30-day sales landing on each day 1..N (front-loaded decay)."""
    days = np.arange(config.fan_days, dtype=float)
    weights = np.exp(-days / config.fan_decay_tau_days)
    return weights / weights.sum()


@dataclass
class ProductSimulation:
    """All draws and inputs for one simulated product."""

    product: CandidateProduct
    price: float
    price_source: str
    posterior: ConversionPosterior
    fit: FitShrinkage
    fit_sd: float
    segment_share_used: float
    segment_multiplier: float
    reach_centre: float
    reach_sigma: float
    reach_source: str
    reach_note: str
    capacity: Optional[int]
    feasible: bool
    reach: np.ndarray
    sales: np.ndarray
    revenue: np.ndarray
    hours: np.ndarray
    uncapped_sales: np.ndarray
    p_sale: float = 0.0
    experience: Optional[ProductExperience] = None
    hours_budget: Optional[float] = None
    outreach_expected_sales: float = 0.0
    outreach_scale: float = 1.0
    post_sales_rate: Optional[np.ndarray] = None
    creator_z: Optional[np.ndarray] = None
    creator_sigma: float = 0.0
    creator_sigma_warm: float = 0.0
    creator_weight_on_own_data: float = 0.0
    social_expected_sales: float = 0.0
    warm_expected_sales: float = 0.0
    fan_chart: Dict[str, List[float]] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    @property
    def mean_hours(self) -> float:
        """Expected creator-hours over the launch window."""
        return float(self.hours.mean())

    @property
    def within_budget(self) -> bool:
        """True if the expected creator-hours fit the hours budget (or there is none)."""
        return self.hours_budget is None or self.mean_hours <= self.hours_budget + 1e-9

    @property
    def revenue_per_hour_draws(self) -> np.ndarray:
        """Revenue per creator-hour, per draw."""
        return self.revenue / np.maximum(self.hours, 1e-9)

    @property
    def effective_reach_centre(self) -> float:
        """Expected reach inside the target segment: reach x share x relevance."""
        return self.reach_centre * self.segment_multiplier

    @property
    def expected_revenue(self) -> float:
        """Mean 30-day revenue across draws."""
        return float(self.revenue.mean())

    @property
    def revenue_per_hour(self) -> float:
        """Expected revenue divided by expected creator-hours."""
        return float(self.revenue.mean() / max(float(self.hours.mean()), 1e-9))

    @property
    def sharpe_like(self) -> float:
        """Mean over standard deviation of revenue per creator-hour (heuristic)."""
        per_hour = self.revenue_per_hour_draws
        spread = float(per_hour.std())
        return float(per_hour.mean() / spread) if spread > 0 else 0.0


def _fan_chart(cumulative_revenue: np.ndarray) -> Dict[str, List[float]]:
    """Percentiles of cumulative revenue by day, with day 0 pinned at zero."""
    bands = np.percentile(cumulative_revenue, PERCENTILES, axis=0)
    zero = np.zeros((len(PERCENTILES), 1))
    bands = np.concatenate([zero, bands], axis=1)
    return {
        "day": list(range(bands.shape[1])),
        "p10": [float(v) for v in bands[0]],
        "p25": [float(v) for v in bands[1]],
        "p50": [float(v) for v in bands[2]],
        "p75": [float(v) for v in bands[3]],
        "p90": [float(v) for v in bands[4]],
    }


def simulate_product(
    profile: Profile,
    product: CandidateProduct,
    config: ModelConfig = DEFAULT_CONFIG,
    seed: Optional[int] = None,
    run: str = SELECTION_RUN,
    outreach_scale: float = 1.0,
    evidence: Optional[Tuple[float, float]] = None,
    creator_extra_viewers: float = 0.0,
    reach_factor: float = 1.0,
) -> ProductSimulation:
    """Run the Monte Carlo for one candidate product.

    ``run`` names the random stream family. Two calls with the same seed and
    different ``run`` values are statistically independent.

    ``outreach_scale`` multiplies the direct outreach sales for this product
    (see ``outreach_scales``). 1.0, the flat rate, when the product is
    simulated on its own.

    ``evidence`` (views, sales) and ``creator_extra_viewers`` are used only
    after a launch (after_launch.py): the views and sales update this
    product's conversion on top of any past sales, and the extra viewers
    narrow the creator-level spread as past sales do. ``reach_factor``
    scales the promo impressions after the draw (a product kept on sale
    reaches an audience that has already seen it). Left at their defaults
    the run is unchanged.
    """
    seed = resolve_seed(seed)
    n = int(config.n_draws)
    price, price_source = resolve_price(product, config)
    share_used, share_multiplier = segment_multiplier(
        profile.segment_share(product.target_segment), config
    )
    # Experience moves the fit score first; the one fit shrinkage runs after.
    adjusted, detail = experience_adjusted(profile, config)
    experience = detail.get(product.name)
    if experience is None or experience.fit_before != product.fit_score:
        experience = product_experience(profile, product, config)
        shrinkage = shrink_fits([replace(product, fit_score=experience.fit_after)], config)[product.name]
    else:
        shrinkage = shrink_fits(adjusted, config)[product.name]
    posterior = conversion_posterior(
        profile.audience.followers,
        price,
        shrinkage.shrunk,
        profile.past_sales,
        config,
        product_type=product.type,
        segment_factor=share_multiplier,
        purchasing_power_factor=purchasing_power_factor(profile.audience, config),
        warm_network_factor=warm_conversion_factor(profile, config),
    )
    outreach = outreach_expected_sales(profile, config, price, product.type) * float(outreach_scale)
    fit_sd = shrinkage.sd_after
    reach_model = resolve_reach(profile.audience, config)
    centre, sigma = reach_model.centre, reach_model.sigma

    z = stream(seed, run, "reach", normalise_segment(product.target_segment)).standard_normal(n)
    reach = lognormal_reach(centre, sigma, z)
    if reach_factor != 1.0:
        reach = reach * float(reach_factor)

    capacity: Optional[int] = None
    notes: List[str] = []
    if product.type == "meeting":
        capacity = meeting_capacity(profile.constraints, config)
        if not profile.constraints.calls:
            notes.append("Not feasible: the creator said no to calls.")
        elif capacity == 0:
            notes.append("Not feasible: no hours available for calls.")
    feasible = capacity is None or capacity > 0

    weights = day_weights(config)
    spread_sales = profile.past_sales
    if creator_extra_viewers > 0:
        before = 0.0 if spread_sales is None else float(spread_sales.viewers)
        spread_sales = PastSales(count=0.0, viewers=before + float(creator_extra_viewers))
    sigma_h, creator_w = creator_sigma(profile.audience.followers, spread_sales, config)
    creator_z = stream(seed, run, "creator").standard_normal(n)
    creator_h = creator_multiplier(creator_z, sigma_h)
    # The warm channel: the same creator draw z, a smaller spread.
    sigma_warm = creator_sigma_warm(profile.audience.followers, spread_sales, config)
    creator_h_warm = creator_multiplier(creator_z, sigma_warm)
    if feasible:
        key = product.name.lower()
        # Beta(alpha, beta) built from two gammas on separate streams, and the
        # Poisson step on a third. A small change to an input (a slider moving)
        # then moves the draws smoothly instead of reshuffling them.
        # The fit score is uncertain too: one fit per draw, which moves that
        # draw's prior mean (and so the beta parameter of its posterior).
        fit_draws = sample_fit(
            shrinkage.shrunk, fit_sd, config, stream(seed, run, "fit", key), n
        )
        prior_draws = prior_mean_conversion(
            posterior.base_conversion,
            price,
            fit_draws,
            config,
            posterior.format_factor,
            posterior.segment_factor,
            posterior.purchasing_power_factor,
            posterior.warm_network_factor,
        )
        own_viewers, own_sales = posterior.own_viewers, posterior.own_sales
        if evidence is not None:
            own_viewers, own_sales = own_viewers + float(evidence[0]), own_sales + float(evidence[1])
        alpha, beta = beta_parameters(prior_draws, own_viewers, own_sales, config)
        beta = np.broadcast_to(np.asarray(beta, dtype=float), (n,))
        gamma_a = stream(seed, run, "conversion-a", key).standard_gamma(alpha, size=n)
        gamma_b = stream(seed, run, "conversion-b", key).standard_gamma(beta)
        conversion = gamma_a / (gamma_a + gamma_b)
        rng = stream(seed, run, "sales", key)
        # Sales from the promotion posts times the creator multiplier H, plus
        # the direct outreach channel (contacts messaged personally, see
        # warm.py) times H_warm: the same creator draw z with a smaller spread.
        # z is drawn on a stream keyed by the run only, not the product, so
        # draw i is the same unknown creator for every product.
        expected_sales = reach * conversion * creator_h + outreach * creator_h_warm
        # Chance of a first sale, with the Poisson step integrated exactly:
        # P(sales >= 1 | reach, conversion) = 1 - exp(-expected sales).
        # Less noisy than counting draws, and the capacity cap cannot change it.
        p_sale = float(1.0 - np.mean(np.exp(-expected_sales)))
        post_sales_rate = reach * conversion
        # The two channels before any capacity cap: posts and direct outreach.
        social_expected = float(np.mean(post_sales_rate * creator_h))
        warm_expected = float(outreach * np.mean(creator_h_warm))
        daily = rng.poisson(expected_sales[:, None] * weights[None, :])
        cumulative = np.cumsum(daily, axis=1)
        uncapped_sales = cumulative[:, -1].copy()
        if capacity is not None:
            np.minimum(cumulative, capacity, out=cumulative)
    else:
        cumulative = np.zeros((n, config.fan_days), dtype=np.int64)
        uncapped_sales = np.zeros(n, dtype=np.int64)
        p_sale = 0.0
        post_sales_rate = None
        social_expected = warm_expected = 0.0

    sales = cumulative[:, -1].astype(float)
    revenue = sales * price
    hours = creation_hours(product, config) + hours_per_sale(product, config) * sales

    return ProductSimulation(
        product=product,
        price=price,
        price_source=price_source,
        posterior=posterior,
        fit=shrinkage,
        fit_sd=fit_sd,
        segment_share_used=share_used,
        segment_multiplier=share_multiplier,
        reach_centre=centre,
        reach_sigma=sigma,
        reach_source=reach_model.source,
        reach_note=reach_model.note,
        capacity=capacity,
        feasible=feasible,
        reach=reach,
        sales=sales,
        revenue=revenue,
        hours=hours,
        uncapped_sales=uncapped_sales.astype(float),
        p_sale=p_sale,
        fan_chart=_fan_chart(cumulative * price),
        notes=notes,
        experience=experience,
        hours_budget=float(profile.constraints.hours_per_week * config.weeks_per_month),
        outreach_expected_sales=outreach if feasible else 0.0,
        outreach_scale=float(outreach_scale) if feasible else 0.0,
        post_sales_rate=post_sales_rate,
        creator_z=creator_z,
        creator_sigma=sigma_h,
        creator_sigma_warm=sigma_warm,
        creator_weight_on_own_data=creator_w,
        social_expected_sales=social_expected,
        warm_expected_sales=warm_expected,
    )


def metric_value(sim: ProductSimulation, metric: str) -> float:
    """Value of one ranking metric for a simulated product (higher is better)."""
    if metric == "p_sale":
        return sim.p_sale
    if metric == "ev":
        return sim.expected_revenue
    if metric == "ev_per_hour":
        return sim.revenue_per_hour
    if metric == "sharpe":
        return sim.sharpe_like
    raise ValueError(
        "unknown ranking metric %r: use one of %s" % (metric, ", ".join(RANKING_METRICS))
    )


def shown_chance(p_sale: float) -> int:
    """Chance of a first sale as the report shows it, in hundredths of a point.

    The ticket shows the chance rounded to 4 decimals (0.6565 is 65.65%); the
    ranking compares exactly those figures, so the order can be checked
    against the numbers on screen.
    """
    return int(round(round(float(p_sale), 4) * 10_000))


def shown_revenue(expected_revenue: float) -> int:
    """Expected revenue as the report shows it, in cents."""
    return int(round(round(float(expected_revenue), 2) * 100))


def near_tie_units(config: ModelConfig = DEFAULT_CONFIG) -> int:
    """The near-tie band in the units of ``shown_chance`` (2 points is 200)."""
    return int(round(float(config.ranking_near_tie) * 10_000))


def order_breaks_rule(
    above: Tuple[float, float], below: Tuple[float, float], config: ModelConfig = DEFAULT_CONFIG
) -> Optional[str]:
    """Why ``below`` should not sit directly under ``above``, or None if the order is right.

    Each side is (chance of a first sale, expected revenue) as shown. The rule
    for the default metric: chance of a first sale, highest first; when a
    product's chance is within ``ranking_near_tie`` (2 points) of the product
    directly above it, the one with the higher expected revenue goes above.
    """
    band = near_tie_units(config)
    p_above, p_below = shown_chance(above[0]), shown_chance(below[0])
    if p_below - p_above > band:
        return "the product below has a chance of a sale more than the near-tie band higher"
    if abs(p_above - p_below) <= band and shown_revenue(below[1]) > shown_revenue(above[1]):
        return "within the near-tie band, but the product below has the higher expected revenue"
    return None


def _rank_by_metric(sims: List[ProductSimulation], config: ModelConfig) -> List[ProductSimulation]:
    """Order one group of feasible products by the ranking metric, best first.

    For the chance of a first sale: sort by the chance as shown, then insert
    each product from the bottom and move it up past the product directly
    above while its chance is within the near-tie band of that product's and
    its expected revenue (as shown) is higher. Every product in the list
    either beats its upper neighbour on that test or the list stops it, so no
    two adjacent products break ``order_breaks_rule``.
    """
    metric = config.ranking_metric
    if metric != "p_sale":
        return sorted(sims, key=lambda s: (-metric_value(s, metric), -s.revenue_per_hour, s.product.name))
    band = near_tie_units(config)
    keyed = [
        (shown_chance(s.p_sale), shown_revenue(s.expected_revenue), s.revenue_per_hour, s.product.name, s)
        for s in sims
    ]
    keyed.sort(key=lambda k: (-k[0], -k[1], -k[2], k[3]))
    ranked: List[Tuple[int, int, float, str, ProductSimulation]] = []
    for item in keyed:
        position = len(ranked)
        while position > 0:
            above = ranked[position - 1]
            within = abs(above[0] - item[0]) <= band
            # Higher shown revenue wins; then revenue per creator-hour; then the name.
            better = (item[1], item[2], _reverse_name(item[3])) > (above[1], above[2], _reverse_name(above[3]))
            if not (within and better):
                break
            position -= 1
        ranked.insert(position, item)
    return [k[-1] for k in ranked]


def _reverse_name(name: str) -> Tuple[int, ...]:
    """A key that sorts names in reverse, so the earlier name counts as larger."""
    return tuple(-ord(c) for c in name) + (1,)


def rank_simulations(
    sims: List[ProductSimulation], config: ModelConfig = DEFAULT_CONFIG
) -> List[ProductSimulation]:
    """Order simulations by the configured ranking metric, best first.

    Lexicographic. First, products that fit the hours budget (when
    ``config.budget_binds``), then products that are over it, then infeasible
    products. Inside each group the metric decides.

    For the default metric (chance of a first sale) there is a near-tie guard,
    checked between each product and the one directly above it: chance of a
    first sale, highest first, except that a product whose chance is within
    ``ranking_near_tie`` (2 points) of the product above and whose expected
    revenue is higher goes above it (``order_breaks_rule``). So a small edge
    in the chance of a sale cannot outrank a much larger expected revenue.
    The comparison uses the figures as the ticket shows them.

    Remaining ties are broken by expected revenue per creator-hour.
    """
    if config.ranking_metric not in RANKING_METRICS:
        raise ValueError(
            "unknown ranking metric %r: use one of %s"
            % (config.ranking_metric, ", ".join(RANKING_METRICS))
        )
    feasible = [sim for sim in sims if sim.feasible]
    infeasible = sorted((sim for sim in sims if not sim.feasible), key=lambda s: s.product.name)
    if not config.budget_binds:
        return _rank_by_metric(feasible, config) + infeasible
    fits = [sim for sim in feasible if sim.within_budget]
    over = [sim for sim in feasible if not sim.within_budget]
    return _rank_by_metric(fits, config) + _rank_by_metric(over, config) + infeasible


def resimulate_winners(
    profile: Profile,
    ranked: List[ProductSimulation],
    config: ModelConfig = DEFAULT_CONFIG,
    seed: Optional[int] = None,
) -> Dict[str, ProductSimulation]:
    """Re-simulate the top-ranked feasible products on an independent stream.

    Winner's curse correction (Smith and Winkler 2006): the estimates that won
    the ranking are biased upward by selection, so the winners get fresh
    estimates from draws that played no part in choosing them. Returns the
    fresh simulations keyed by product name.
    """
    seed = resolve_seed(seed)
    winners = [sim for sim in ranked if sim.feasible][: max(int(config.resimulate_top_n), 0)]
    return {
        sim.product.name: simulate_product(
            profile, sim.product, config, seed, run=CONFIRMATION_RUN, outreach_scale=sim.outreach_scale
        )
        for sim in winners
    }


def rank_shown(
    profile: Profile,
    ranked: List[ProductSimulation],
    config: ModelConfig = DEFAULT_CONFIG,
    seed: Optional[int] = None,
) -> Tuple[List[ProductSimulation], Dict[str, ProductSimulation]]:
    """The final order, ranked on the figures the tickets show.

    The winners of the selection run are re-simulated (``resimulate_winners``)
    and their tickets show the fresh figures. The products are then ranked
    again, with the same rule, on the figures shown: fresh for re-simulated
    products, the selection run for the rest. If a product that was not
    re-simulated reaches the top ``resimulate_top_n`` feasible places, it is
    re-simulated too and the ranking repeats, so the top places always show
    fresh figures.

    Returns the selection-run simulations in the final order, and the fresh
    simulations keyed by product name.
    """
    seed = resolve_seed(seed)
    fresh = resimulate_winners(profile, ranked, config, seed)
    by_name = {sim.product.name: sim for sim in ranked}
    top_n = max(int(config.resimulate_top_n), 0)
    while True:
        shown = rank_simulations([fresh.get(sim.product.name, sim) for sim in ranked], config)
        missing = [sim for sim in shown if sim.feasible][:top_n]
        missing = [sim for sim in missing if sim.product.name not in fresh]
        if not missing:
            return [by_name[sim.product.name] for sim in shown], fresh
        for sim in missing:
            fresh[sim.product.name] = simulate_product(
                profile, sim.product, config, seed, run=CONFIRMATION_RUN, outreach_scale=sim.outreach_scale
            )


def simulate_profile(
    profile: Profile,
    config: ModelConfig = DEFAULT_CONFIG,
    seed: Optional[int] = None,
) -> List[ProductSimulation]:
    """Simulate every candidate product, ordered by the configured ranking metric.

    With a warm network, direct outreach is scaled per product: a first pass at
    the flat outreach rate gives each product's conversion multiplier and
    whether it fits the hours budget, ``outreach_scales`` turns those into
    scales, and a second pass simulates with them.
    """
    seed = resolve_seed(seed)
    sims = [simulate_product(profile, product, config, seed) for product in profile.candidates]
    if any(sim.outreach_expected_sales > 0 for sim in sims):
        scales = outreach_scales(sims, config)
        sims = [
            simulate_product(profile, sim.product, config, seed, outreach_scale=scales[sim.product.name])
            for sim in sims
        ]
    return rank_simulations(sims, config)


def outreach_scales(sims: List[ProductSimulation], config: ModelConfig = DEFAULT_CONFIG) -> Dict[str, float]:
    """Per-product scale on the direct outreach sales.

    A contact messaged about a product buys it in proportion to how well that
    product converts. Each feasible product's conversion multiplier without
    the price factor (price is already in the outreach rate, warm.outreach_rate)
    is divided by the average across the products that fit the hours budget,
    so the average in-budget product keeps the rate at its price. With no product in budget, or when the budget does not
    bind, the average runs over all feasible products. Infeasible products get
    0. ASSUMPTION: outreach sales scale one for one with the conversion
    multiplier.
    """
    feasible = [sim for sim in sims if sim.feasible]
    if not feasible:
        return {sim.product.name: 0.0 for sim in sims}

    def multiplier(sim: ProductSimulation) -> float:
        # Without the price factor: price enters outreach through the rate.
        return sim.posterior.mean / (sim.posterior.base_conversion * sim.posterior.price_factor)

    pool = [sim for sim in feasible if sim.within_budget] if config.budget_binds else feasible
    pool = pool or feasible
    average = float(np.mean([multiplier(sim) for sim in pool]))
    return {
        sim.product.name: (multiplier(sim) / average if sim.feasible and average > 0 else 0.0)
        for sim in sims
    }
