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

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

MODEL_VERSION = "0.7.0"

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

# ASSUMPTION: the follower count that represents each tier, as log10(followers).
# It is the midpoint of the tier on a log scale: about 316, 3.2K, 32K and 316K
# followers. The two open-ended tiers are taken as 100 to 1K and 100K to 1M.
# Stan's tier figures are pinned to these points and interpolated in between
# (see INTERPOLATE_TIERS below).
TIER_LOG10_MIDPOINTS: Dict[str, float] = {
    "under_1k": 2.5,
    "1k_10k": 3.5,
    "10k_100k": 4.5,
    "100k_plus": 5.5,
}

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

# Units sold on Stan in 2025 by product type ("most popular digital product
# types by units sold"). The report gives units for these three types only.
STAN_UNITS_SOLD_2025: Dict[str, float] = {
    "download": 2_200_000.0,
    "course": 300_000.0,
    "membership": 236_000.0,
}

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

# Typical views per post for an account of a given size, the reach a typical
# creator gets and that conversion is calibrated against:
#     typical views per post = V_ref x (followers / F_ref) ^ b
# with no cap at the top, so views per follower fall smoothly as
# (followers) ^ (b - 1) at every size.
#
# SOURCED: b = 0.71, the slope of log(views per new video) on log(subscribers)
# across 120,357 YouTube channels in 2019 (95% CI 0.707 to 0.720; 0.73 to 0.81
# inside size segments). YouNiverse, Ribeiro and West, ICWSM 2021, CC BY 4.0.
# See validation/results.json.
REACH_FOLLOWER_ELASTICITY: float = 0.71

# F_ref, the 10K to 100K tier midpoint (10 ^ 4.5).
REACH_REF_FOLLOWERS: float = 31_623.0

# ASSUMPTION: typical views per post per follower at F_ref, so
# V_ref = 1.0 x 31,623 views. It sits between the YouTube median of about
# 1.1x in the 10K to 100K tier (an upper bound, since YouTube's weekly views
# include the back catalogue) and one real Instagram account at about 1.2x.
REACH_REF_VIEWS_PER_FOLLOWER: float = 1.0

# Typical 30-day reach = typical views per post x PLANNED_PROMOTIONS x
# OVERLAP_DISCOUNT, at their default values. A run that changes the planned
# promotions changes that creator's reach, not the typical reach the
# conversion rate is calibrated against.

# ASSUMPTION: lognormal sigma of 30-day reach when the profile has no view
# variability (std_views_per_post missing).
REACH_SIGMA_FALLBACK: float = 0.5

# ASSUMPTION: sigma is clamped to this range so one odd analytics export cannot
# make the reach distribution degenerate or explosive.
REACH_SIGMA_BOUNDS: Tuple[float, float] = (0.1, 1.5)

# Where 30-day reach comes from:
#   "auto"     the lognormal fit to the profile's own posts when it lists at
#              least MIN_POSTS_FOR_REACH_FIT usable posts, else "profile"
#   "posts"    the fit to the profile's own posts (falls back like "auto"
#              when there are too few)
#   "profile"  audience.avg_views_per_post and std_views_per_post
#   "tier"     the typical reach for the follower count (the prior the
#              conversion rate is calibrated against), ignoring the person's
#              own view numbers
REACH_SOURCES: Tuple[str, ...] = ("auto", "posts", "profile", "tier")
REACH_SOURCE: str = "auto"

# ASSUMPTION: fewest usable posts for the fit to replace the aggregate
# numbers. Below this a log-sd estimate is too noisy to trust.
MIN_POSTS_FOR_REACH_FIT: int = 10

# Posts left out of the reach fit: sponsored posts (paid distribution is not
# organic reach) and posts carrying one of these tags. "immature" marks a post
# too young for its view count to have settled.
POST_TAGS_EXCLUDED_FROM_REACH: Tuple[str, ...] = ("immature",)

# ASSUMPTION: correlation between the views of the promotion posts in one
# launch. 1.0 means the whole campaign is as volatile as a single post (wide,
# conservative band). 0.0 means posts are independent, so the campaign total
# is steadier by a factor of sqrt(promotions).
PROMO_VIEW_CORRELATION: float = 1.0

# ASSUMPTION: a product is promoted to the whole audience but only its target
# segment is in the market for it, so
#     effective reach = reach x segment share x relevance factor.
# In the code this is applied as a conversion multiplier per viewer of the
# promotion posts (segment share x relevance), which is the same thing for
# expected sales and lets it sit under the multiplier clip with fit and format.
# The relevance factor says how much more likely a viewer inside the target
# segment is to buy than the average viewer. At 2.0 a product aimed at half of
# the audience is neutral (multiplier 1.0), one aimed at a quarter gets 0.5,
# and one aimed at 80% gets 1.6.
SEGMENT_RELEVANCE_FACTOR: float = 2.0

# ASSUMPTION: segment share is floored here so a niche product is discounted
# but never zeroed out.
SEGMENT_SHARE_FLOOR: float = 0.1

# When a product names no segment, or one the audience data does not list, the
# share is unknown and the neutral share 1 / SEGMENT_RELEVANCE_FACTOR is used
# (multiplier 1.0), with a warning.

# Note on "centred": the reach lognormal is mean-preserving. Its expected value
# equals avg views x promotions x overlap, so the simulated mean revenue agrees
# with the plain formula R = reach x conversion x price. The median reach is
# lower than the centre by a factor of exp(sigma^2 / 2).

# ---------------------------------------------------------------------------
# CONVERSION
# ---------------------------------------------------------------------------

# ASSUMPTION: no cliffs between tiers. Stan's tier revenue and the conversion
# adjustment are pinned at the tier midpoints (TIER_LOG10_MIDPOINTS) and
# interpolated log-linearly in log10(followers) between them, so the conversion
# prior moves smoothly as followers change. Below the first midpoint and above
# the last one the end values are held flat. Set to False to get the raw step
# function by tier (useful to show why the interpolation is there).
INTERPOLATE_TIERS: bool = True

# The conversion prior at the $67 anchor, per viewer of the promotion posts:
#     (Stan monthly revenue / 67) / typical monthly reach x adjustment
# Typical monthly reach comes from the curve in the REACH section.
#
# ASSUMPTION (tuned, backed out): the adjustment per tier midpoint, interpolated
# like the revenue anchor. It is what makes the synthetic population below
# reproduce Stan's four tier revenue figures: it absorbs the population
# averages of the other multipliers (fit, format, segment, price mix, reach
# spread). Tuned with ``python -m model calibrate --suggest``; re-tune whenever
# a calibration assumption changes.
TIER_CONVERSION_ADJUSTMENT: Dict[str, float] = {
    "under_1k": 0.627,
    "1k_10k": 0.768,
    "10k_100k": 0.740,
    "100k_plus": 0.864,
}


def _typical_monthly_reach_at(followers: float) -> float:
    """Typical 30-day reach from the curve above, at the default settings."""
    views = REACH_REF_FOLLOWERS * REACH_REF_VIEWS_PER_FOLLOWER * (
        followers / REACH_REF_FOLLOWERS
    ) ** REACH_FOLLOWER_ELASTICITY
    return views * PLANNED_PROMOTIONS * OVERLAP_DISCOUNT


# DERIVED, not inputs: the typical reach at each tier midpoint, for display and
# for validation/run_validation.py.
TIER_TYPICAL_MONTHLY_REACH: Dict[str, float] = {
    tier: _typical_monthly_reach_at(10 ** mid) for tier, mid in TIER_LOG10_MIDPOINTS.items()
}

# ASSUMPTION: price elasticity of conversion relative to the $67 anchor.
# conversion multiplier = (price / 67) ** (-PRICE_ELASTICITY), clipped to
# PRICE_MULTIPLIER_CLIP (below).
# At 0.6 a product at twice the anchor price converts about 66% as often.
PRICE_ELASTICITY: float = 0.6

# ASSUMPTION: the price effect has its own clip. Stan's per-sale averages run
# from $33 (community) to $191 (meeting), which at elasticity 0.6 is a price
# multiplier of 1.53 down to 0.53. That is the only price range the data
# speaks to, so the multiplier is held inside (0.5, 1.5), the same band rounded:
# it is flat below about $34 and above about $213. Without this, a product
# priced at $5 would get a multiplier of 4.7 and the chance of a first sale
# would keep rising as the price fell, which rewards underpricing with no
# evidence behind it. Widening the top to 2.0 would extend the effect down to
# about $21, below anything in Stan's table.
PRICE_MULTIPLIER_CLIP: Tuple[float, float] = (0.5, 1.5)

# ASSUMPTION about relative demand by format. Stan's units sold by type are very
# uneven (2.2M downloads against 300K courses and 236K memberships). That gap
# mixes two things we cannot separate: how many creators list each format, and
# how readily buyers take it up. We attribute only a fraction of the gap (in
# log terms) to buyer demand:
#     multiplier = (units for the type / geometric mean of known units)
#                  ** FORMAT_DEMAND_EXPONENT
# Types with no published unit count (meeting, webinar, community) stay
# neutral at 1.0. Price already explains part of the gap through the
# elasticity above, which is one reason the exponent is small.
FORMAT_DEMAND_EXPONENT: float = 0.25


def _format_multipliers(units: Dict[str, float], exponent: float) -> Dict[str, float]:
    """Per-format conversion multipliers from units sold (see comment above)."""
    reference = math.exp(sum(math.log(v) for v in units.values()) / len(units))
    multipliers = {ptype: 1.0 for ptype in STAN_AVG_PER_SALE}
    for ptype, sold in units.items():
        multipliers[ptype] = round((sold / reference) ** exponent, 3)
    return multipliers


# Resulting multipliers: download 1.422, course 0.864, membership 0.814,
# meeting 1.0, webinar 1.0, community 1.0. Override the dict through
# ModelConfig(format_conversion_multiplier={...}) to test other beliefs.
FORMAT_CONVERSION_MULTIPLIER: Dict[str, float] = _format_multipliers(
    STAN_UNITS_SOLD_2025, FORMAT_DEMAND_EXPONENT
)

# ASSUMPTION: the interview fit score in [0, 1] maps linearly onto this
# conversion multiplier range. A fit of 0.5 is neutral (multiplier 1.0).
FIT_MULTIPLIER_RANGE: Tuple[float, float] = (0.5, 1.5)

# ASSUMPTION: the fit score is itself uncertain. In every Monte Carlo draw the
# fit is sampled from a beta distribution with the given mean and standard
# deviation. When the profile gives only a number, this default sd is used.
# When it gives repeated LLM scores, their sample sd is used.
FIT_SD_DEFAULT: float = 0.1

# Numerical guard: a beta distribution on [0, 1] cannot have an sd above
# sqrt(mean x (1 - mean)). The sd is capped at this share of that limit, which
# keeps the distribution single-peaked for scores near 0 or 1.
FIT_SD_MAX_SHARE: float = 0.5

# Fit shrinkage (Smith and Winkler 2006, "The Optimizer's Curse"): a fit score
# is a noisy reading, and the highest of several noisy readings is partly luck.
# Each score is pulled toward a group mean m in proportion to how noisy it is:
#     fit_shrunk = m + k x (fit - m),   k = tau^2 / (tau^2 + sd^2)
# where sd is the score's own standard deviation and tau^2 is how much true
# fit really varies across candidates. The per-draw sampling then uses the
# posterior spread sd x sqrt(k).
FIT_SHRINKAGE: bool = True

# m is the mean fit of the candidates of the same format in this profile. With
# fewer candidates than this in the format group, the fallback below is used.
FIT_SHRINK_MIN_GROUP: int = 3

# ASSUMPTION: fallback target when the format group is too small.
#   "all"      the mean fit across all of this person's candidates. It
#              corrects the luck of the top score. In our noise experiment
#              (fit sd 0.1, 400 trials) it was the closest to unbiased.
#   "neutral"  0.5, the neutral fit. It also pulls down a scorer that is
#              generous overall, but it over-corrects when the candidates
#              really are good: in the same experiment it turned a 0.4 point
#              overstatement of the winner into a 1.6 point understatement.
# A profile with a single candidate has no mean to shrink toward, so it always
# uses the neutral fit.
FIT_SHRINK_FALLBACK: str = "all"
FIT_NEUTRAL: float = 0.5

# tau^2 is estimated from the candidates: the sample variance of their fit
# scores minus the average noise variance (their mean sd^2), because observed
# spread = true spread + noise. ASSUMPTION, the floor: tau is never taken
# below 0.1 (tau^2 = 0.01), the same size as the default scoring noise. With a
# handful of candidates the sample estimate is itself very noisy, and without
# a floor a set of similar scores would be shrunk all the way to the mean. At
# the floor and the default sd of 0.1, k = 0.5.
FIT_SHRINK_TAU_FLOOR: float = 0.1

# ASSUMPTION: multiplier discipline. Several adjustments stack on top of the
# base rate, and each one is a judgment call, so their combined effect is kept
# inside a band. The product of the multipliers named in CLIPPED_MULTIPLIERS is
# clipped to MULTIPLIER_CLIP: no stack of optimistic inputs can raise the rate
# more than 3x, and no stack of pessimistic ones can cut it below a third.
MULTIPLIER_CLIP: Tuple[float, float] = (0.33, 3.0)

# Purchasing power: prices are in US dollars, and a viewer in a lower-income
# country is less likely to pay them. The audience's country mix gives an
# index = sum of (share x weight), and conversion is multiplied by
# index / PURCHASING_POWER_REFERENCE. It is applied to conversion only. Scaling
# the price as well would count the same effect twice.
# A profile with no country mix gets no adjustment.
PURCHASING_POWER: bool = True

# ASSUMPTION, NO SOURCE YET: relative chance that a viewer in each country
# tier pays a US dollar price. Placeholders until we find data.
PURCHASING_POWER_WEIGHTS: Dict[str, float] = {
    "tier_1": 1.0,
    "mid": 0.6,
    "low": 0.25,
}

# ASSUMPTION: which tier a country is in. Keys are lower case. Add countries
# here as they come up.
COUNTRY_PURCHASING_TIER: Dict[str, str] = {
    "united states": "tier_1",
    "us": "tier_1",
    "usa": "tier_1",
    "canada": "tier_1",
    "ca": "tier_1",
    "united kingdom": "tier_1",
    "uk": "tier_1",
    "gb": "tier_1",
    "australia": "tier_1",
    "au": "tier_1",
    "india": "low",
    "in": "low",
}

# ASSUMPTION: tier for a country missing from the table above, and for the
# share of the audience the platform does not list by country.
PURCHASING_POWER_DEFAULT_TIER: str = "mid"

# ASSUMPTION: the index of the audiences behind Stan's averages. 1.0 says they
# are mostly tier 1, so any other mix can only lower conversion.
PURCHASING_POWER_REFERENCE: float = 1.0

# Which multipliers are inside the stack clip. Price is not in the stack: it
# has its own clip (PRICE_MULTIPLIER_CLIP above). Add "price" here to put it
# under the stack clip as well.
CLIPPED_MULTIPLIERS: Tuple[str, ...] = ("fit", "format", "segment", "purchasing_power", "warm_network")

# ASSUMPTION: the prior is worth this many pseudo-SALES. The equivalent number
# of pseudo-viewers is m = PRIOR_PSEUDO_SALES / prior conversion rate for the
# product, so the prior is Beta(5, m - 5) by default. Weight on the creator's
# own sales data is n / (n + m), where n is their own viewer count.
# Sizing the prior in sales keeps it equally informative for small and large
# accounts: its relative spread (about 45% at 5 pseudo-sales) does not depend
# on how tiny the conversion rate is. A prior sized in viewers would be much
# vaguer for large accounts, whose conversion per view is far lower.
PRIOR_PSEUDO_SALES: float = 5.0

# Numerical guard rails for the conversion mean (not a modelling choice).
CONVERSION_BOUNDS: Tuple[float, float] = (1e-7, 0.5)

# ---------------------------------------------------------------------------
# EXPERIENCE (the person's own track record, per product)
# ---------------------------------------------------------------------------
#
# Each experience entry j gets a score for each product p:
#     E_jp = R_jp x S x f(t) x D(a) x V x O
# and the entries are combined per product with a saturating sum:
#     E_p = 1 - exp(-sum_j E_jp)
# E_p is an evidence item for the expertise and credibility factors, which
# then move the product's fit score before the one fit shrinkage.
EXPERIENCE: bool = True

# R, relevance of the entry to the product's topic. ASSUMPTION. Judged per
# product for now and stored in the profile with a one-line reason.
EXPERIENCE_RELEVANCE: Dict[str, float] = {"same": 1.0, "adjacent": 0.6, "unrelated": 0.2}

# Relevance used when the profile gives no judgement for an entry and product.
EXPERIENCE_RELEVANCE_DEFAULT: str = "unrelated"

# S, seniority = base + step x (job_zone - 1). ASSUMPTION, anchored to the
# five O*NET Job Zones (1 = little preparation needed, 5 = extensive).
SENIORITY_BASE: float = 0.6
SENIORITY_STEP: float = 0.1

# f(t), tenure with t in years: (1 - exp(-t / scale)) / (1 - exp(-cap / scale)),
# capped at 1. SOURCED SHAPE: fitted to the concave experience-wage profile in
# Lagakos, Moll, Porzio, Qian and Schoellman (2018), "Life Cycle Wage Growth
# across Countries", Journal of Political Economy 126(2). ASSUMPTION: that
# buyers perceive experience along the same curve that wages follow.
TENURE_SCALE_YEARS: float = 12.0
TENURE_CAP_YEARS: float = 25.0

# D(a), recency with a = years since the role ended: exp(-a x ln 2 / half-life).
# 1.0 for a current role. ASSUMPTION: a 5-year half-life. Deliberately mild:
# stable traits should be decayed only lightly (Koren 2009, "Collaborative
# Filtering with Temporal Dynamics", KDD).
RECENCY_HALF_LIFE_YEARS: float = 5.0

# V, verification. SOURCED RANGE: Agrawal, Lacetera and Lyons (2013);
# Kassi and Lehdonvirta (2019); Athey and Palikot (2024), on how much verified
# or platform-certified experience is worth over unverified claims.
VERIFICATION_WEIGHT: Dict[str, float] = {"claimed": 0.85, "linked": 0.92, "verified": 1.0}

# ASSUMPTION: an unverified entry is also a noisier piece of evidence. This is
# the standard deviation it carries into the factor scores.
VERIFICATION_SD: Dict[str, float] = {"claimed": 0.10, "linked": 0.06, "verified": 0.03}

# O, outcome evidence = min(cap, 1 + slope x ln(1 + n)), n = the number of
# quantified outcomes listed for the entry (an outcome given with a count,
# such as {"text": "deals closed", "count": 6}, counts that many). ASSUMPTION.
OUTCOME_SLOPE: float = 0.2
OUTCOME_CAP: float = 1.4

# Career merging. Consecutive or overlapping entries in the same field (the
# same ``topic``) are one career: an analyst who became an associate has one
# 4-year banking career, not two 2-year ones, because the tenure curve is
# concave and would otherwise undercount it. The career's tenure is the union
# of the entries' years (overlaps counted once), its job zone is the latest
# role's, its verification is the best level among them, and its outcomes are
# pooled (counts with the same text add up). The individual entries stay in
# the output for transparency.
MERGE_CAREERS: bool = True

# ASSUMPTION: entries this many years apart or closer still count as
# consecutive (a short gap between roles does not break a career).
CAREER_MERGE_GAP_YEARS: float = 1.0

# How much each format leans on the expertise and credibility factors. COARSE
# TIERS, not fitted numbers: unit-style weights are robust when there is no
# data to fit (Dawes 1979, "The Robust Beauty of Improper Linear Models",
# American Psychologist). Expertise matters more as price and risk rise
# (Zhang et al. 2024, Journal of Innovation and Knowledge; Biswas, Biswas and
# Das 2006, Journal of Advertising; Chiu et al. 2021, JMIR).
# ASSUMPTION: membership is not in the reviewed list and is given the
# community tier.
EXPERTISE_LOADING: Dict[str, float] = {
    "meeting": 1.0,
    "course": 1.0,
    "webinar": 0.5,
    "community": 0.5,
    "membership": 0.5,
    "download": 0.25,
}

# Evidence is combined into a factor score by precision weighting:
#     w_i = r_i x decay_i / sigma_i^2
#     score = (mu0 / tau0^2 + sum w_i x_i) / (1 / tau0^2 + sum w_i)
#     sd    = (1 / tau0^2 + sum w_i) ^ (-1/2)
# ASSUMPTION: a weak prior (mean 0.5, sd 0.25), so the evidence dominates. The
# fit shrinkage above (k = tau^2 / (tau^2 + sd^2)) stays the one deliberate
# shrink in the model.
FACTOR_PRIOR_MEAN: float = 0.5
FACTOR_PRIOR_SD: float = 0.25

# ASSUMPTION: how far the expertise and credibility factors can move a fit
# score. fit_after = fit + loading x shift x (factor - 0.5) / 0.5, so at full
# loading a factor of 1.0 adds this much to the fit and a factor of 0 takes it
# away.
EXPERIENCE_FIT_SHIFT: float = 0.15

# Guard against double shrinkage: warn when the spread (standard deviation) of
# fit scores across the products falls below this after the experience step.
FIT_SPREAD_WARNING: float = 0.05

# ---------------------------------------------------------------------------
# WARM NETWORK
# ---------------------------------------------------------------------------
#
# Some of the people who see the launch know the creator personally, and the
# creator can also message some contacts directly. Two effects:
#
# 1. Warm conversion. A viewer who knows the creator converts at
#    WARM_CONVERSION_MULTIPLIER times a cold viewer. With a warm share s of
#    reach, conversion is multiplied by (1 - s) + s x WARM_CONVERSION_MULTIPLIER.
# 2. Direct outreach. A separate small channel: reachable_contacts x
#    OUTREACH_PURCHASE_RATE expected sales per product in the launch window,
#    on top of the sales from posts.
#
# HOOK: this is the term the future vouch/trust feature extends. A buyer who
# is vouched for by someone in the creator's network would move from the cold
# share to the warm share, or get a multiplier of their own, here.
WARM_NETWORK: bool = True

# EXTRAPOLATED, sourced range 1.2 to 1.3x. Referred customers are worth more
# and stay longer than other customers in Schmitt, Skiera and Van den Bulte
# (2011), "Referral Programs and Customer Value", Journal of Marketing 75(1),
# a German bank. Word of mouth recruits members far more effectively than
# traditional marketing in Trusov, Bucklin and Pauwels (2009), "Effects of
# Word-of-Mouth Versus Traditional Marketing", Journal of Marketing 73(5), a
# social network site. Neither study measures creator product purchases, so
# applying 1.25x to them is an extrapolation.
WARM_CONVERSION_MULTIPLIER: float = 1.25

# ASSUMPTION: share of directly messaged contacts who buy within the launch
# window (response times purchase). No source yet.
OUTREACH_PURCHASE_RATE: float = 0.02

# ---------------------------------------------------------------------------
# AUDIENCE SIGNALS (reported next to the tickets, not used in the ranking)
# ---------------------------------------------------------------------------

# Intent: shares per view and comments per view across the profile's organic
# posts. ASSUMPTION: a post's weight halves every this many days, so recent
# posts count for more.
INTENT_HALF_LIFE_DAYS: float = 90.0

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
# RANKING
# ---------------------------------------------------------------------------

# How trade tickets are ordered. One switch, so the ranking can be changed
# live:
#   "p_sale"       chance of at least one sale in 30 days (default: the promise
#                  of the product is getting someone from 0 to their first sale)
#   "ev"           expected 30-day revenue
#   "ev_per_hour"  expected revenue per creator-hour
#   "sharpe"       mean over standard deviation of revenue per creator-hour
# Remaining ties are broken by expected revenue per creator-hour.
RANKING_METRICS: Tuple[str, ...] = ("p_sale", "ev", "ev_per_hour", "sharpe")
RANKING_METRIC: str = "p_sale"

# ASSUMPTION: near-tie guard for the "p_sale" ranking. Products whose chance
# of a first sale is within this distance of the leader (0.02 = 2 points) count
# as tied with it and are ordered by expected revenue instead. A 2-point edge
# in the chance of a sale is inside what the inputs can resolve, and without
# the guard it would let a much cheaper, much less valuable product win.
RANKING_NEAR_TIE: float = 0.02

# The hours budget binds. Products whose expected creator-hours fit the budget
# over the launch window (hours per week x weeks per month) are ranked first.
# Products that need more hours come after all of them, ranked among
# themselves and flagged "over budget". Infeasible products come last. A plan
# the person has no time to build is not a first product, however good its
# numbers look. Set to False to rank on the metric alone.
BUDGET_BINDS: bool = True

# Winner's curse correction (Smith and Winkler 2006, "The Optimizer's Curse",
# Management Science 52(3)): the option that ranks first on noisy estimates
# tends to be one whose estimate came out too high. After ranking, the top
# RESIMULATE_TOP_N products are simulated again on an independent random
# stream. Those fresh numbers, which played no part in the selection, are the
# headline figures on their tickets; the selection-run numbers are kept next to
# them. This removes the selection bias that comes from Monte Carlo noise. It
# cannot remove bias from the inputs themselves (an over-generous fit score
# still flatters a product); the shrinkage toward the prior is the guard there.
# Set to 0 to switch the correction off.
RESIMULATE_TOP_N: int = 2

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

# The population's median views per post follow the typical-views curve in
# the REACH section, followers by followers.
# DERIVED, not an input: that median as a share of followers at each tier
# midpoint, for display and for validation/run_validation.py.
CALIBRATION_VIEW_RATE: Dict[str, float] = {
    tier: _typical_monthly_reach_at(10 ** mid) / (PLANNED_PROMOTIONS * OVERLAP_DISCOUNT) / 10 ** mid
    for tier, mid in TIER_LOG10_MIDPOINTS.items()
}

# ASSUMPTION: creator-to-creator lognormal spread of that view rate.
CALIBRATION_VIEW_RATE_SIGMA: float = 0.5

# ASSUMPTION: product type mix of the synthetic population (share of creators
# whose product is of each type). Chosen so that the population's
# sales-weighted average price lands near Stan's $67 overall average and its
# unit split across downloads, courses and memberships is close to Stan's
# 2.2M : 300K : 236K.
CALIBRATION_PRODUCT_MIX: Dict[str, float] = {
    "download": 0.40,
    "course": 0.17,
    "meeting": 0.18,
    "membership": 0.10,
    "webinar": 0.06,
    "community": 0.09,
}

# ASSUMPTION: target segment shares in the population follow Beta(a, b), then
# the floor. Beta(2, 2) has mean 0.5, the neutral share.
CALIBRATION_SEGMENT_SHARE_BETA: Tuple[float, float] = (2.0, 2.0)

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
    reach_source: str = REACH_SOURCE
    min_posts_for_reach_fit: int = MIN_POSTS_FOR_REACH_FIT
    post_tags_excluded_from_reach: Tuple[str, ...] = POST_TAGS_EXCLUDED_FROM_REACH
    intent_half_life_days: float = INTENT_HALF_LIFE_DAYS
    segment_relevance_factor: float = SEGMENT_RELEVANCE_FACTOR
    segment_share_floor: float = SEGMENT_SHARE_FLOOR

    reach_follower_elasticity: float = REACH_FOLLOWER_ELASTICITY
    reach_ref_followers: float = REACH_REF_FOLLOWERS
    reach_ref_views_per_follower: float = REACH_REF_VIEWS_PER_FOLLOWER
    tier_conversion_adjustment: Dict[str, float] = field(
        default_factory=lambda: dict(TIER_CONVERSION_ADJUSTMENT)
    )
    tier_log10_midpoints: Dict[str, float] = field(
        default_factory=lambda: dict(TIER_LOG10_MIDPOINTS)
    )
    interpolate_tiers: bool = INTERPOLATE_TIERS
    price_elasticity: float = PRICE_ELASTICITY
    price_multiplier_clip: Tuple[float, float] = PRICE_MULTIPLIER_CLIP
    format_conversion_multiplier: Dict[str, float] = field(
        default_factory=lambda: dict(FORMAT_CONVERSION_MULTIPLIER)
    )
    fit_multiplier_range: Tuple[float, float] = FIT_MULTIPLIER_RANGE
    fit_sd_default: float = FIT_SD_DEFAULT
    fit_sd_max_share: float = FIT_SD_MAX_SHARE
    fit_shrinkage: bool = FIT_SHRINKAGE
    fit_shrink_min_group: int = FIT_SHRINK_MIN_GROUP
    fit_shrink_fallback: str = FIT_SHRINK_FALLBACK
    fit_neutral: float = FIT_NEUTRAL
    fit_shrink_tau_floor: float = FIT_SHRINK_TAU_FLOOR
    multiplier_clip: Tuple[float, float] = MULTIPLIER_CLIP
    clipped_multipliers: Tuple[str, ...] = CLIPPED_MULTIPLIERS
    purchasing_power: bool = PURCHASING_POWER
    warm_network: bool = WARM_NETWORK
    warm_conversion_multiplier: float = WARM_CONVERSION_MULTIPLIER
    outreach_purchase_rate: float = OUTREACH_PURCHASE_RATE
    purchasing_power_weights: Dict[str, float] = field(
        default_factory=lambda: dict(PURCHASING_POWER_WEIGHTS)
    )
    country_purchasing_tier: Dict[str, str] = field(
        default_factory=lambda: dict(COUNTRY_PURCHASING_TIER)
    )
    purchasing_power_default_tier: str = PURCHASING_POWER_DEFAULT_TIER
    purchasing_power_reference: float = PURCHASING_POWER_REFERENCE
    experience: bool = EXPERIENCE
    experience_relevance: Dict[str, float] = field(default_factory=lambda: dict(EXPERIENCE_RELEVANCE))
    experience_relevance_default: str = EXPERIENCE_RELEVANCE_DEFAULT
    seniority_base: float = SENIORITY_BASE
    seniority_step: float = SENIORITY_STEP
    tenure_scale_years: float = TENURE_SCALE_YEARS
    tenure_cap_years: float = TENURE_CAP_YEARS
    recency_half_life_years: float = RECENCY_HALF_LIFE_YEARS
    verification_weight: Dict[str, float] = field(default_factory=lambda: dict(VERIFICATION_WEIGHT))
    verification_sd: Dict[str, float] = field(default_factory=lambda: dict(VERIFICATION_SD))
    outcome_slope: float = OUTCOME_SLOPE
    merge_careers: bool = MERGE_CAREERS
    career_merge_gap_years: float = CAREER_MERGE_GAP_YEARS
    outcome_cap: float = OUTCOME_CAP
    expertise_loading: Dict[str, float] = field(default_factory=lambda: dict(EXPERTISE_LOADING))
    factor_prior_mean: float = FACTOR_PRIOR_MEAN
    factor_prior_sd: float = FACTOR_PRIOR_SD
    experience_fit_shift: float = EXPERIENCE_FIT_SHIFT
    fit_spread_warning: float = FIT_SPREAD_WARNING
    prior_pseudo_sales: float = PRIOR_PSEUDO_SALES
    conversion_bounds: Tuple[float, float] = CONVERSION_BOUNDS

    weeks_per_month: float = WEEKS_PER_MONTH
    calls_per_hour: float = CALLS_PER_HOUR
    build_hours: Dict[str, float] = field(default_factory=lambda: dict(BUILD_HOURS))
    hours_per_sale: Dict[str, float] = field(default_factory=lambda: dict(HOURS_PER_SALE))

    n_draws: int = N_DRAWS
    fan_days: int = FAN_DAYS
    fan_decay_tau_days: float = FAN_DECAY_TAU_DAYS

    ranking_metric: str = RANKING_METRIC
    ranking_near_tie: float = RANKING_NEAR_TIE
    budget_binds: bool = BUDGET_BINDS
    resimulate_top_n: int = RESIMULATE_TOP_N

    kelly_fraction: float = KELLY_FRACTION
    kelly_cap: float = KELLY_CAP

    thompson_prior_click_rate: float = THOMPSON_PRIOR_CLICK_RATE
    thompson_max_prior_views: float = THOMPSON_MAX_PRIOR_VIEWS
    thompson_max_prior_purchase_rate: float = THOMPSON_MAX_PRIOR_PURCHASE_RATE

    calibration_follower_range: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: dict(CALIBRATION_FOLLOWER_RANGE)
    )
    calibration_view_rate_sigma: float = CALIBRATION_VIEW_RATE_SIGMA
    calibration_product_mix: Dict[str, float] = field(
        default_factory=lambda: dict(CALIBRATION_PRODUCT_MIX)
    )
    calibration_segment_share_beta: Tuple[float, float] = CALIBRATION_SEGMENT_SHARE_BETA
    calibration_fit_beta: Tuple[float, float] = CALIBRATION_FIT_BETA
    calibration_hours_range: Tuple[float, float] = CALIBRATION_HOURS_RANGE
    calibration_tolerance: float = CALIBRATION_TOLERANCE
    calibration_creators_per_tier: int = CALIBRATION_CREATORS_PER_TIER


DEFAULT_CONFIG = ModelConfig()
