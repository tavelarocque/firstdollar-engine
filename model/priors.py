"""Every number the model believes lives in this file.

Two kinds of numbers:

1. STAN DATA: published figures from Stan's State of the Creator Economy 2026
   (https://stan.store/blog/state-of-the-creator-economy). These are platform
   means. They are right-skewed (a few big sellers pull the average up) and
   selection-biased (only creators who are on Stan and selling). Treat them as
   optimistic anchors, not as what a typical person will earn.

2. ASSUMPTION: our own modelling choices. Each one is labelled ASSUMPTION and
   can be overridden per run through ModelConfig, for example
   ``ModelConfig(price_elasticity=0.0)`` for an ablation.

Nothing else in the package hardcodes a modelling number.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

MODEL_VERSION = "0.1.0"

STAN_SOURCE_URL = "https://stan.store/blog/state-of-the-creator-economy"

# ---------------------------------------------------------------------------
# STAN DATA (platform means: right-skewed and selection-biased, see above)
# ---------------------------------------------------------------------------

# Follower tiers: (key, label, min followers inclusive, max followers exclusive).
TIERS: Tuple[Tuple[str, str, int, Optional[int]], ...] = (
    ("under_1k", "Under 1K", 0, 1_000),
    ("1k_10k", "1K to 10K", 1_000, 10_000),
    ("10k_100k", "10K to 100K", 10_000, 100_000),
    ("100k_plus", "100K+", 100_000, None),
)

# Average monthly sales in dollars by follower tier.
STAN_TIER_MONTHLY_REVENUE: Dict[str, float] = {
    "under_1k": 89.0,
    "1k_10k": 273.0,
    "10k_100k": 666.0,
    "100k_plus": 1378.0,
}

# Average earnings per sale in dollars by product type.
STAN_AVG_PER_SALE: Dict[str, float] = {
    "download": 51.0,
    "course": 96.0,
    "meeting": 191.0,
    "membership": 61.0,
    "webinar": 68.0,
    "community": 33.0,
}

# Overall average earnings per sale. Used as the price anchor: the tier revenue
# figures are converted to "sales per month" by dividing by this number.
STAN_OVERALL_AVG_PER_SALE: float = 67.0

# Accepted spellings for product types coming out of the interview.
PRODUCT_TYPE_ALIASES: Dict[str, str] = {
    "digital download": "download",
    "digital_download": "download",
    "digital product": "download",
    "ebook": "download",
    "template": "download",
    "guide": "download",
    "online course": "course",
    "call": "meeting",
    "1:1": "meeting",
    "1:1 call": "meeting",
    "coaching": "meeting",
    "coaching call": "meeting",
    "consultation": "meeting",
    "subscription": "membership",
    "workshop": "webinar",
    "live workshop": "webinar",
}

# ---------------------------------------------------------------------------
# REACH
# ---------------------------------------------------------------------------

# ASSUMPTION: the creator promotes the product in this many posts over 30 days.
PLANNED_PROMOTIONS: int = 6

# ASSUMPTION: the same followers see several of those posts, so unique reach is
# this fraction of the summed views.
OVERLAP_DISCOUNT: float = 0.6

# ASSUMPTION: lognormal sigma of 30-day reach when the profile has no view
# variability (std_views_per_post missing).
REACH_SIGMA_FALLBACK: float = 0.5

# ASSUMPTION: sigma is clamped to this range so one odd analytics export cannot
# make the reach distribution degenerate or explosive.
REACH_SIGMA_BOUNDS: Tuple[float, float] = (0.1, 1.5)

# ASSUMPTION: correlation between the views of the promotion posts in one
# launch. 1.0 means the whole campaign is as volatile as a single post (wide,
# conservative band). 0.0 means posts are independent, so the campaign total
# is steadier by a factor of sqrt(promotions).
PROMO_VIEW_CORRELATION: float = 1.0

# Note on "centred": the reach lognormal is mean-preserving. Its expected value
# equals avg views x promotions x overlap, so the simulated mean revenue agrees
# with the plain formula R = reach x conversion x price. The median reach is
# lower than the centre by a factor of exp(sigma^2 / 2).

# ---------------------------------------------------------------------------
# CONVERSION
# ---------------------------------------------------------------------------

# ASSUMPTION (tuned): typical 30-day promotional reach for a creator in each
# tier, on the same footing as the reach formula above (avg views per post x
# promotions x overlap). The tier conversion prior is
#     (tier monthly revenue / 67) / typical monthly reach.
# These values were tuned with ``python -m model calibrate --suggest`` so that
# the synthetic population below reproduces Stan's four tier revenue figures.
# Re-tune them whenever a calibration assumption changes.
TIER_TYPICAL_MONTHLY_REACH: Dict[str, float] = {
    "under_1k": 490.0,
    "1k_10k": 3_250.0,
    "10k_100k": 18_800.0,
    "100k_plus": 116_000.0,
}
# Implied conversion per viewer at the $67 anchor: about 0.27%, 0.13%, 0.053%
# and 0.018% from the smallest tier to the largest. Stan revenue grows far more
# slowly than audience size, so small accounts convert better per view.

# ASSUMPTION: price elasticity of conversion relative to the $67 anchor.
# conversion multiplier = (price / 67) ** (-PRICE_ELASTICITY).
# At 0.6 a product at twice the anchor price converts about 66% as often.
PRICE_ELASTICITY: float = 0.6

# ASSUMPTION: the interview fit score in [0, 1] maps linearly onto this
# conversion multiplier range. A fit of 0.5 is neutral (multiplier 1.0).
FIT_MULTIPLIER_RANGE: Tuple[float, float] = (0.5, 1.5)

# ASSUMPTION: the prior is worth this many pseudo-viewers. Weight on the
# creator's own sales data is n / (n + m) where n is their own viewer count.
# Side effect worth knowing: the prior holds m x conversion pseudo-sales, so it
# is weaker (wider) for large tiers, where conversion per view is tiny.
SHRINKAGE_PSEUDO_VIEWERS: float = 2_000.0

# Numerical guard rails for the conversion mean (not a modelling choice).
CONVERSION_BOUNDS: Tuple[float, float] = (1e-7, 0.5)

# ---------------------------------------------------------------------------
# CAPACITY AND CREATOR HOURS
# ---------------------------------------------------------------------------

# ASSUMPTION: the 30-day window holds this many working weeks.
WEEKS_PER_MONTH: float = 4.0

# ASSUMPTION: one call per available hour. Meeting sales are capped at
# hours_per_week x WEEKS_PER_MONTH x CALLS_PER_HOUR.
CALLS_PER_HOUR: float = 1.0

# ASSUMPTION: creator hours to build and launch each product type in the first
# 30 days, before any sale.
BUILD_HOURS: Dict[str, float] = {
    "download": 8.0,
    "course": 40.0,
    "meeting": 3.0,
    "membership": 20.0,
    "webinar": 10.0,
    "community": 24.0,
}

# ASSUMPTION: extra creator hours per sale (delivery time).
HOURS_PER_SALE: Dict[str, float] = {
    "download": 0.0,
    "course": 0.0,
    "meeting": 1.0,
    "membership": 0.0,
    "webinar": 0.0,
    "community": 0.0,
}

# ---------------------------------------------------------------------------
# MONTE CARLO AND FAN CHART
# ---------------------------------------------------------------------------

N_DRAWS: int = 10_000

# The launch window in days.
FAN_DAYS: int = 30

# ASSUMPTION: sales are spread over the 30 days and front-loaded. The share of
# sales landing on day d is proportional to exp(-(d - 1) / FAN_DECAY_TAU_DAYS).
# With tau = 10 about 27% of sales land in the first 3 days.
FAN_DECAY_TAU_DAYS: float = 10.0

# ---------------------------------------------------------------------------
# PORTFOLIO (heuristic, not an optimiser)
# ---------------------------------------------------------------------------

# ASSUMPTION: Kelly-style time split between two products. For each product,
# raw weight = edge / variance of revenue per creator-hour. The "full" split is
# the two raw weights normalised to sum to 1. We move only KELLY_FRACTION of
# the way from an even split toward the full split (half Kelly), then cap any
# one product at KELLY_CAP of the creator's time.
KELLY_FRACTION: float = 0.5
KELLY_CAP: float = 0.7

# ---------------------------------------------------------------------------
# THOMPSON SAMPLING (post-launch)
# ---------------------------------------------------------------------------

# ASSUMPTION: share of viewers who click through to the product page before
# any data arrives. The launch conversion (purchases per view) is split into
# click rate x purchase-given-click using this number.
THOMPSON_PRIOR_CLICK_RATE: float = 0.02

# ASSUMPTION: each arm starts with at most this many pseudo-views of belief, so
# real data can pull the arms apart within a few posts.
THOMPSON_MAX_PRIOR_VIEWS: float = 500.0

# ASSUMPTION: purchase-given-click is kept at or below this at initialisation
# (the click rate prior is raised if the launch conversion is unusually high).
THOMPSON_MAX_PRIOR_PURCHASE_RATE: float = 0.5

# ---------------------------------------------------------------------------
# CALIBRATION POPULATION (synthetic creators used to tune the reach defaults)
# ---------------------------------------------------------------------------

# ASSUMPTION: followers are log-uniform inside each tier.
CALIBRATION_FOLLOWER_RANGE: Dict[str, Tuple[float, float]] = {
    "under_1k": (100.0, 1_000.0),
    "1k_10k": (1_000.0, 10_000.0),
    "10k_100k": (10_000.0, 100_000.0),
    "100k_plus": (100_000.0, 1_000_000.0),
}

# ASSUMPTION: median average-views-per-post as a share of followers. Falls with
# account size, as organic reach rates usually do.
CALIBRATION_VIEW_RATE: Dict[str, float] = {
    "under_1k": 0.30,
    "1k_10k": 0.20,
    "10k_100k": 0.12,
    "100k_plus": 0.08,
}

# ASSUMPTION: creator-to-creator lognormal spread of that view rate.
CALIBRATION_VIEW_RATE_SIGMA: float = 0.5

# ASSUMPTION: product type mix of the synthetic population. Chosen so that the
# sales-weighted average price lands near Stan's $67 overall average.
CALIBRATION_PRODUCT_MIX: Dict[str, float] = {
    "download": 0.45,
    "course": 0.15,
    "meeting": 0.15,
    "membership": 0.10,
    "webinar": 0.05,
    "community": 0.10,
}

# ASSUMPTION: fit scores in the population follow Beta(a, b). Beta(2, 2) has
# mean 0.5, which is the neutral fit.
CALIBRATION_FIT_BETA: Tuple[float, float] = (2.0, 2.0)

# ASSUMPTION: hours per week in the population are uniform on this range (only
# matters for the meeting capacity cap).
CALIBRATION_HOURS_RANGE: Tuple[float, float] = (2.0, 15.0)

# Stated tolerance: after tuning, simulated mean monthly revenue per tier must
# be within this relative distance of Stan's figure.
CALIBRATION_TOLERANCE: float = 0.10

CALIBRATION_CREATORS_PER_TIER: int = 20_000

# ---------------------------------------------------------------------------
# CAVEATS shown with every output
# ---------------------------------------------------------------------------

CAVEATS: Tuple[str, ...] = (
    "Priors come from Stan platform averages, which are right-skewed and "
    "selection-biased: most creators earn less than the mean.",
    "Ranges are the model's beliefs before launch. They have not been checked "
    "against real launches yet.",
    "Lines marked ASSUMPTION in model/priors.py are our own choices, not data.",
    "The pair ranking and the time split are heuristics, not optimal advice.",
)


@dataclass(frozen=True)
class ModelConfig:
    """All tunable settings for one model run.

    Defaults are the module-level constants above. Build a variant with
    ``dataclasses.replace(DEFAULT_CONFIG, price_elasticity=0.0)`` or by passing
    keyword arguments, for example ``ModelConfig(n_draws=2000)``.
    """

    tier_monthly_revenue: Dict[str, float] = field(
        default_factory=lambda: dict(STAN_TIER_MONTHLY_REVENUE)
    )
    avg_per_sale: Dict[str, float] = field(default_factory=lambda: dict(STAN_AVG_PER_SALE))
    overall_avg_per_sale: float = STAN_OVERALL_AVG_PER_SALE

    planned_promotions: float = PLANNED_PROMOTIONS
    overlap_discount: float = OVERLAP_DISCOUNT
    reach_sigma_fallback: float = REACH_SIGMA_FALLBACK
    reach_sigma_bounds: Tuple[float, float] = REACH_SIGMA_BOUNDS
    promo_view_correlation: float = PROMO_VIEW_CORRELATION

    tier_typical_monthly_reach: Dict[str, float] = field(
        default_factory=lambda: dict(TIER_TYPICAL_MONTHLY_REACH)
    )
    price_elasticity: float = PRICE_ELASTICITY
    fit_multiplier_range: Tuple[float, float] = FIT_MULTIPLIER_RANGE
    shrinkage_pseudo_viewers: float = SHRINKAGE_PSEUDO_VIEWERS
    conversion_bounds: Tuple[float, float] = CONVERSION_BOUNDS

    weeks_per_month: float = WEEKS_PER_MONTH
    calls_per_hour: float = CALLS_PER_HOUR
    build_hours: Dict[str, float] = field(default_factory=lambda: dict(BUILD_HOURS))
    hours_per_sale: Dict[str, float] = field(default_factory=lambda: dict(HOURS_PER_SALE))

    n_draws: int = N_DRAWS
    fan_days: int = FAN_DAYS
    fan_decay_tau_days: float = FAN_DECAY_TAU_DAYS

    kelly_fraction: float = KELLY_FRACTION
    kelly_cap: float = KELLY_CAP

    thompson_prior_click_rate: float = THOMPSON_PRIOR_CLICK_RATE
    thompson_max_prior_views: float = THOMPSON_MAX_PRIOR_VIEWS
    thompson_max_prior_purchase_rate: float = THOMPSON_MAX_PRIOR_PURCHASE_RATE

    calibration_follower_range: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: dict(CALIBRATION_FOLLOWER_RANGE)
    )
    calibration_view_rate: Dict[str, float] = field(
        default_factory=lambda: dict(CALIBRATION_VIEW_RATE)
    )
    calibration_view_rate_sigma: float = CALIBRATION_VIEW_RATE_SIGMA
    calibration_product_mix: Dict[str, float] = field(
        default_factory=lambda: dict(CALIBRATION_PRODUCT_MIX)
    )
    calibration_fit_beta: Tuple[float, float] = CALIBRATION_FIT_BETA
    calibration_hours_range: Tuple[float, float] = CALIBRATION_HOURS_RANGE
    calibration_tolerance: float = CALIBRATION_TOLERANCE
    calibration_creators_per_tier: int = CALIBRATION_CREATORS_PER_TIER


DEFAULT_CONFIG = ModelConfig()
