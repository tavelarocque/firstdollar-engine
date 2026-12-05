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

# SETTING: accepted spellings for product types coming out of the interview.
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

# "Reach" in this model is total promo IMPRESSIONS: views summed over the
# promotion posts, not unique people. Repeat posts mostly reach the same
# followers, and no source measures that overlap.
#
# ASSUMPTION: the promo reach factor, how a post promoting the creator's own
# product does against their normal posts. 0.6 base; the rank stability check
# draws it from 0.4 to 1.0. Sources, all on likes for brand sponsorships, not
# reach on a creator's own product, so only a guide: Ershov and Mitchell 2025,
# RAND Journal of Economics (disclosed sponsored posts get 0.39 to 0.55 of
# normal likes; undisclosed about parity); Fractl 2016; Socialinsider 2022 and
# Penn 2021 (no measurable link-in-bio penalty). The level matters little:
# conversion per impression is backed out of Stan's tier revenue at this same
# factor, so the calibration absorbs it.
OVERLAP_DISCOUNT: float = 0.6
OVERLAP_DISCOUNT_RANGE: Tuple[float, float] = (0.4, 1.0)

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
# ASSUMPTION: the reference point of the reach curve, placed at this midpoint.
REACH_REF_FOLLOWERS: float = 31_623.0

# ASSUMPTION: typical views per post per follower at F_ref, so
# V_ref = 1.0 x 31,623 views. 1.0 at 31,623 followers is a deliberate
# discount: the YouNiverse 10K-100K median is ~1.98x and 100K-1M is ~1.11x,
# both upper bounds because YouTube weekly views include the back catalogue;
# one real Instagram account sits at ~1.2x.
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
# SETTING: where reach comes from, and the default.
REACH_SOURCES: Tuple[str, ...] = ("auto", "posts", "profile", "tier")
REACH_SOURCE: str = "auto"

# ASSUMPTION: fewest usable posts for the fit to replace the aggregate
# numbers. Below this a log-sd estimate is too noisy to trust.
MIN_POSTS_FOR_REACH_FIT: int = 10

# SETTING: posts left out of the reach fit: sponsored posts (paid distribution is not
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
# SETTING: switch for the interpolation between tier midpoints (on by default).
INTERPOLATE_TIERS: bool = True

# ASSUMPTION: below the first tier midpoint (10^2.5, about 316 followers) the
# base conversion rate per promo impression is held at its value there. The
# Under 1K revenue figure is one average for the whole tier; holding the
# revenue flat while the typical reach keeps shrinking would push the rate per
# impression up without limit (about 3.6x at 50 followers, 58x at 1). With the
# rate held, revenue from the posts falls with reach instead, and an account
# with no followers gets no promo impressions at all (see the reach curve).
CONVERSION_MIN_FOLLOWERS: float = 10 ** 2.5

# The conversion prior at the $67 anchor, per viewer of the promotion posts:
#     (Stan monthly revenue / 67) / typical monthly reach x adjustment
# Typical monthly reach comes from the curve in the REACH section.
#
# ASSUMPTION (tuned, backed out): the adjustment per tier midpoint, interpolated
# like the revenue anchor. It is what makes the synthetic population below
# reproduce Stan's four tier revenue figures: it absorbs the population
# averages of the other multipliers (fit, format, segment, price mix, reach
# spread). Tuned with ``python -m model calibrate --suggest``; re-tune whenever
# a calibration assumption changes. Last re-tuned for creator heterogeneity:
# H has mean 1, but calls are capped at the creator's capacity, which clips
# the high-H creators, so tiers with more sales needed 1% to 9% more; again
# for the 0.5 h prep per call, which lowers call capacity; and again when the
# rate per impression was held flat below 316 followers
# (CONVERSION_MIN_FOLLOWERS): the smallest synthetic creators lost the inflated
# rate, so Under 1K needed about 19% more (0.641 to 0.765).
TIER_CONVERSION_ADJUSTMENT: Dict[str, float] = {
    "under_1k": 0.765,
    "1k_10k": 0.797,
    "10k_100k": 0.811,
    "100k_plus": 0.965,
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
# SETTING: switch for the fit shrinkage (on by default).
FIT_SHRINKAGE: bool = True

# m is the mean fit of the candidates of the same format in this profile. With
# fewer candidates than this in the format group, the fallback below is used.
# ASSUMPTION: 3 candidates is the smallest format group whose own mean is used.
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
# SETTING: switch for the purchasing power index (on by default).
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

# ASSUMPTION: which multipliers are inside the stack clip. Price is not in the stack: it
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

# Creator heterogeneity. Creators in the same follower tier differ widely in
# what they earn, far more than launch noise around one creator's mean. Without
# a creator-level term, sales are Poisson around the tier mean and at about 10
# expected sales a month the chance of no sale is near zero, which overstates
# P(first sale). So every simulation draw also draws one creator multiplier
#     H ~ lognormal(mu = -sigma_H^2 / 2, sigma_H),  E[H] = 1,
# shared by ALL products in that draw (a common random number): the products
# are compared for the same unknown creator, and since E[H] = 1 the
# calibration to Stan's tier MEANS is unchanged. H multiplies expected sales
# from the posts. Direct outreach gets its own, smaller spread from the SAME
# standard normal draw z (creator quality moves both channels together):
#     H_social = exp(sigma_H z - sigma_H^2 / 2)
#     H_warm   = exp(sigma_warm z - sigma_warm^2 / 2)
# Both have mean 1, so the calibration is unchanged.
#
# ASSUMPTION: sigma_H = 1.6 central, sensitivity range 1.2 to 2.0. Sources:
#   - Hecker 2023, "Life in Patreonia" (Graphtreon data, about 130K Patreon
#     projects, Dec 2022): monthly earnings are lognormal with sigma 1.84 and a
#     median of about $25. https://frankhecker.com/2023/01/21/life-in-patreonia/
#   - Strauss, Yang and Mazzucato 2025, arXiv 2509.26523: monthly mean / median
#     ratios of 3.2 to 5.3 across Patreon, YouTube, Instagram and Facebook
#     (a lognormal mean / median ratio of exp(sigma^2 / 2) gives sigma 1.5 to
#     1.8).
#   - Gumroad 2020 annual data: median creator $70 a year, mean about $3,000;
#     a lognormal fit gives sigma about 2.7. Pooled and annual, so a ceiling,
#     not a target. https://gumroad.com/blog/p/last-year-in-the-creator-economy
# 1.6 is below Hecker's 1.84 because conditioning on the follower tier (and on
# our factors) removes part of the pooled spread.
# SETTING: switch for the creator multiplier H (on by default).
CREATOR_HETEROGENEITY: bool = True
# ASSUMPTION: sigma_H 1.6, sensitivity range 1.2 to 2.0 (sources and reasoning above).
CREATOR_SIGMA_H: float = 1.6
CREATOR_SIGMA_H_RANGE: Tuple[float, float] = (1.2, 2.0)
# Own sales history narrows it. ASSUMPTION: sigma_H x (1 - w), where w is the
# weight the conversion posterior already gives the creator's own data,
# w = n / (n + k / p_base): n the viewers in past_sales, k the pseudo-sales
# above and p_base the base conversion rate for the follower count. One w per
# creator, so H stays common to all products. A creator with no history keeps
# the full spread; one whose own data dominates the prior keeps almost none.
# This is the bridge to the Thompson loop: each launch's results add to the
# own data, raise w, and shrink the creator-level uncertainty further. The
# same (1 - w) narrows sigma_warm.

# DERIVED / ANALOGUE: sigma_warm 1.0, the creator-level spread of sales to
# contacts messaged directly. Scharf and Smith (2016), CESifo Working Paper
# 5952 (https://www.ifo.de/DocDL/cesifo1_wp5952.pdf), 39,238 JustGiving
# pages: a page collects on average 14.5 donations against a median of 9, a mean / median ratio of about 1.6. For a lognormal
# mean / median = exp(sigma^2 / 2), so sigma = sqrt(2 ln 1.6) = 0.97. Giving to
# a friend's page stands in for buying a friend's product. Sensitivity range
# 0.6 to 1.6 (up to the posts' sigma_H) in the rank stability check.
CREATOR_SIGMA_WARM: float = 1.0
CREATOR_SIGMA_WARM_RANGE: Tuple[float, float] = (0.6, 1.6)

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
# SETTING: switch for the experience step (on by default).
EXPERIENCE: bool = True

# R, relevance of the entry to the product's topic. ASSUMPTION. Judged per
# product for now and stored in the profile with a one-line reason.
EXPERIENCE_RELEVANCE: Dict[str, float] = {"same": 1.0, "adjacent": 0.6, "unrelated": 0.2}

# ASSUMPTION: relevance used when the profile gives no judgement for an entry
# and product.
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
# SETTING: switch for merging entries into careers (on by default).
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
# ASSUMPTION: 0.05, our threshold for a collapsed fit spread.
FIT_SPREAD_WARNING: float = 0.05

# ---------------------------------------------------------------------------
# RANK STABILITY CHECK
# ---------------------------------------------------------------------------
#
# How much does the ranking depend on the experience assumptions above? The
# check perturbs them and reranks the products:
#   - the expertise loadings of the candidates' formats: Dirichlet draws
#     centred on the tier weights (normalised to sum to 1) with concentration
#     STABILITY_LOADING_CONCENTRATION, rescaled so the loadings keep their
#     total;
#   - every other experience parameter (relevance levels, seniority, tenure,
#     recency, verification weights and sds, outcome slope and cap, the factor
#     prior and the 0.15 fit shift), each times its own uniform factor between
#     1 - STABILITY_EXPERIENCE_RANGE and 1 + STABILITY_EXPERIENCE_RANGE.
# Each rerank reuses the main run's draws (common random numbers): every
# product's conversion draws are rescaled by its change in conversion rate,
# so only the perturbation moves the result. ASSUMPTION: all settings below
# are our own choices.
# SETTING: switch for the rank stability check (on by default).
STABILITY: bool = True
# SETTING: reruns in the stability check.
STABILITY_RUNS: int = 1_000
# ASSUMPTION: the perturbation sizes (concentration 20, +/- 25%).
STABILITY_LOADING_CONCENTRATION: float = 20.0
STABILITY_EXPERIENCE_RANGE: float = 0.25
# Which single parameter flips #1 most often: each parameter is moved alone,
# the others held at base, over this many evenly spaced quantiles of its own
# perturbation distribution.
# SETTING: points per parameter in the one-at-a-time sweep.
STABILITY_GRID_POINTS: int = 21
# Draws per product reused from the main run. Fewer than n_draws keeps the
# check inside the run-time budget.
# SETTING: draws per product reused by the stability check.
STABILITY_DRAWS: int = 2_000

# ---------------------------------------------------------------------------
# AFTER LAUNCH (keep or pivot; only when the profile has launch_results)
# ---------------------------------------------------------------------------
# A launched product's observed views and sales update its own conversion
# (Beta prior at the ticket's predicted rate, worth PRIOR_PSEUDO_SALES), and
# a share of that evidence updates the creator-level conversion of the other
# candidates (partial pooling). None of these is in the rank stability check.

# SOURCED: the real-world split, not used by the verdict. Share of the
# variance in success due to the creator rather than the work, 0.45,
# documented range 0.20 to 0.55. With one observation, the weight a flop puts
# on the creator equals the creator's share of the variance in success.
# The engine's prior currently has less product-level spread than this, so
# the verdict uses the prior's own split for coherence: Var(log H) /
# (Var(log H) + Var(log c)) for the launched product, with H the creator
# multiplier and c the product's conversion draws (about 0.92 for Marcus).
# Adding product-level spread to match is a planned change (it would change
# the main simulation).
# - Janosov, Battiston and Sinatra, "Success and luck in creative careers"
#   (https://arxiv.org/abs/1909.07956): per-work luck explains 0.507 to 0.555
#   of the variance in log success across books, music, film and science, so
#   the creator share is about 0.45 to 0.49.
# - Sinatra et al. 2016, Science, "Quantifying the evolution of individual
#   scientific impact": creator share about 0.18 where the individual item
#   dominates; the lower bound of the range.
# - Butticè, Colombo and Wright, "Serial Crowdfunding, Social Capital, and
#   Project Success": repeat creators succeed more (45.8% vs 28.8%), mostly
#   through their backer community, and the effect fades after about 1.5
#   years.
REAL_WORLD_CREATOR_SHARE: float = 0.45
REAL_WORLD_CREATOR_SHARE_RANGE: Tuple[float, float] = (0.20, 0.55)
# SETTING: the creator share the verdict uses. A negative value (the default)
# means the prior's own split for the profile and product; a value from 0 to 1
# fixes it (for sensitivity checks).
AFTER_LAUNCH_CREATOR_SHARE_FROM_PRIOR: float = -1.0
# SETTING: below this weight on the observed data the verdict is "too_early".
AFTER_LAUNCH_MIN_WEIGHT: float = 0.25
# SETTING: the central interval reported for the updated conversion rate.
AFTER_LAUNCH_INTERVAL: float = 0.80
# SETTING: posterior draws for that interval and for P(rate >= predicted).
AFTER_LAUNCH_POSTERIOR_DRAWS: int = 100_000

# ASSUMPTION: second ask to the same contacts for a different product, as a
# share of the first ask's yield, 0.5, documented range 0.3 to 0.8. Contacts
# messaged for the launch may be asked again for another product at this
# factor; continuing the same product gets no fresh sales from them. No study
# measures asking friends to buy a second product: 0.5 reflects a short gap
# and the social cost of re-asking friends.
# - Adena and Huck 2019, "Giving once, giving twice"
#   (https://discovery-pp.ucl.ac.uk/10068574/1/Huck_ii17-305r2_edited.pdf):
#   year-2 non-donors gave at about 0.8 to 1.1x the first-ask rate, but they
#   were strangers asked a year apart; the top of the range.
# - Damgaard and Gravert, "The hidden costs of nudging"
#   (https://repec.econ.au.dk/repec/afn/wp/16/wp16_03.pdf): reminders raised
#   unsubscribes from 2.14% to 3.67%, a relationship cost of asking again.
# - Leskovec, Adamic and Huberman 2007, "The dynamics of viral marketing"
#   (https://arxiv.org/abs/physics/0509039): recommendations between the same
#   two people lose effect after 2 to 3; the direction only.
AFTER_LAUNCH_REASK_FACTOR: float = 0.5
AFTER_LAUNCH_REASK_FACTOR_RANGE: Tuple[float, float] = (0.3, 0.8)
# SOURCED (indirect): promo impressions when continuing the launched product,
# as a share of a fresh launch's, 0.4, documented range 0.25 to 0.6. The same
# audience has already seen the offer, and the likeliest buyers saw the
# launch. Other products get full fresh reach (new product, new hook).
# - Damgaard and Gravert, "The hidden costs of nudging"
#   (https://repec.econ.au.dk/repec/afn/wp/16/wp16_03.pdf): a reminder 7 days
#   after the first ask raised giving from 0.35% to 0.53%, about half the
#   first ask's yield, with a deadline.
# - Mailchimp, "The value of a resend campaign, by the numbers"
#   (https://mailchimp.com/resources/the-value-of-a-resend-campaign-by-the-numbers/):
#   resending to non-openers added about a third of the original opens.
# Set below 0.5 because a second month has no new deadline and reaches people
# who already saw the offer.
AFTER_LAUNCH_REPEAT_REACH: float = 0.4
AFTER_LAUNCH_REPEAT_REACH_RANGE: Tuple[float, float] = (0.25, 0.6)

# ---------------------------------------------------------------------------
# REFERRAL CHAIN (only when warm_network.referral.enabled)
# ---------------------------------------------------------------------------
# Reported in its own block, never in the ranking, and none of it is in the
# rank stability check.
# Hop 1 is the creator's own messages to contacts who opted in; each opened
# recipient reshares with probability s to k people, who open with
# probability o. The branching factor is r = s x k x o: at the central values
# r = 0.10 x 2.5 x 0.5 = 0.125. r < 1 means chains die out, with an expected
# tree size of about 1 / (1 - r) per opened seed (1.14 here). Cross-check:
# Goel, Watts and Goldstein 2012 (https://5harad.com/papers/diffusion.pdf):
# 73% to 96% of cascades never spread and 94% to 99% of adoptions are within
# one degree of the seed; Goel, Anderson, Hofman and Watts 2016
# (https://5harad.com/papers/twiral.pdf): mean cascade size 1.3 on Twitter.

# SOURCED: probability an opened recipient reshares, 0.10, documented range
# 0.03 to 0.28.
# - Leskovec, Adamic and Huberman 2007, "The dynamics of viral marketing"
#   (https://arxiv.org/abs/physics/0509039): 27.8% of buyers recommended the
#   product; the top of the range (buyers, not all recipients).
# - Gershon and Jiang 2024: 7.6% to 11.9% of customers made a successful
#   referral.
REFERRAL_RESHARE_P: float = 0.10
REFERRAL_RESHARE_P_RANGE: Tuple[float, float] = (0.03, 0.28)
# SOURCED: people each resharer sends it to, 2.5, documented range 1 to 10.
# - Leskovec, Adamic and Huberman 2007: about 2 recommendations per sender for
#   books and music, about 10 for DVDs.
REFERRAL_FANOUT: float = 2.5
REFERRAL_FANOUT_RANGE: Tuple[float, float] = (1.0, 10.0)
# SOURCED (bracketed): probability a reshared message is opened, 0.5,
# documented range 0.3 to 0.75.
# - Jagatic et al. 2007, "Social phishing", controlled experiment
#   (https://webpages.charlotte.edu/richter/classes/2007/6010/readings/phishing-preprint.pdf):
#   72% clicked a link in an email that appeared to come from a friend against
#   16% from an unknown sender; an upper bound, since the link had no sales
#   framing.
# - Klaviyo benchmark: brand SMS click rate about 5.6% (vendor figure; a
#   brand, not a friend, so a floor).
# The widely repeated "98% of SMS are opened" comes from a 2010 Mobilesquared
# paper whose authors no longer stand by it (now about 55% read); not used.
REFERRAL_OPEN_RATE: float = 0.5
REFERRAL_OPEN_RATE_RANGE: Tuple[float, float] = (0.3, 0.75)
# ASSUMPTION: purchase rate at hop h is the hop-1 rate x d^(h - 1), d = 0.5,
# documented range 0.3 to 0.65. Analogy: Christakis and Fowler 2008, "The
# collective dynamics of smoking in a large social network": contagion falls
# to about 0.64 of its one-step effect at two steps; the top of the range.
REFERRAL_HOP_DECAY: float = 0.5
REFERRAL_HOP_DECAY_RANGE: Tuple[float, float] = (0.3, 0.65)
# SETTING: the Beta priors on s, o and each hop's purchase rate are worth this
# many pseudo-recipients; observed referral data updates them.
REFERRAL_PRIOR_RECIPIENTS: float = 10.0
# SETTING: hops simulated (hop 1 is the creator's own messages).
REFERRAL_MAX_DEPTH: int = 6

# ---------------------------------------------------------------------------
# DECISION SURFACE (reported for the #1 product, not used in the ranking)
# ---------------------------------------------------------------------------
# P(first sale) and expected revenue over a grid of price and reach for the
# #1 ticket, everything else held fixed. Reach is the expected promo
# impressions, or the warm contacts when the creator has no audience.
# SETTING: switch, grid size, draws per grid point, the span either side of
# the current value (0.25x to 4x) and the price clamp ($5 to $500).
SURFACE: bool = True
SURFACE_POINTS: int = 12
SURFACE_DRAWS: int = 2_000
SURFACE_SPAN: Tuple[float, float] = (0.25, 4.0)
SURFACE_PRICE_CLAMP: Tuple[float, float] = (5.0, 500.0)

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
# 2. Direct outreach. A separate channel: contacts (weighted by tie
#    strength) x the outreach rate at the product's price (below) expected
#    sales in the launch window, on top of the sales from posts. Each product
#    also gets its conversion multiplier without the price factor, over the
#    in-budget average (ASSUMPTION: one for one), so a product that fits
#    better also sells better to contacts; price enters once, through the
#    rate. See simulate.outreach_scales.
#
# HOOK: this is the term the future vouch/trust feature extends. A buyer who
# is vouched for by someone in the creator's network would move from the cold
# share to the warm share, or get a multiplier of their own, here.
# SETTING: switch for the warm network terms (on by default). The numbers below are marked one by one.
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

# Outreach purchase rate: the share of warm contacts messaged directly who buy
# within the launch window, by price. For a creator with no audience every sale
# comes through this rate, so it is the key assumption there: the report flags
# it and shows the chance of a first sale at both ends of its range.
#
#   up to $39       5%    (range 1% to 15%)
#   $39 to $99      log-linear in price between the two anchors
#   $99 and up      2.5%  (range 0.5% to 8%), held flat above $99 (no data)
#   1:1 calls       2%    (range 1% to 3%), at any price
#
# SECONDARY / ANALOGUE: none of these sources measures digital product
# purchases by friends. They are the nearest evidence on how often people one
# knows put money behind one's ask.
#
# Base rate, up to $39: 5%, BRACKETED rather than measured. It sits between
# the two kinds of ask a creator's outreach mixes:
# - Broadcast asks convert about 1% to 5%. Scharf and Smith (2016), CESifo
#   Working Paper 5952, JustGiving: about 15 donations per page against about
#   330 Facebook friends (about 4.4%), about GBP 24 per gift.
#   https://www.ifo.de/DocDL/cesifo1_wp5952.pdf
# - Personal one-to-one asks convert about 10% to 15%. Aral and Walker (2011),
#   "Creating Social Contagion Through Viral Product Design", Management
#   Science: personal invitations, 16 adoptions of 160 (10%).
#   https://pdodds.w3.uvm.edu/teaching/courses/2009-08UVM-300/docs/others/2011/aral2011a.pdf
#   DellaVigna, List and Malmendier, "Testing for Altruism and Social Pressure
#   in Charitable Giving", NBER Working Paper 15629: about 15% of those asked
#   in person at the door gave. https://www.nber.org/papers/w15629.pdf
# The 1% to 15% range spans both kinds of ask.
#
# Other evidence behind the shape:
# - Meer (2011), "Brother, Can You Spare a Dime? Peer Pressure in Charitable
#   Solicitation", Journal of Public Economics 95(7-8): social ties raise the
#   probability of giving, not the amount. Supports a per-contact rate that
#   depends on tie strength (below).
# - Mollick (2014), "The Dynamics of Crowdfunding: An Exploratory Study",
#   Journal of Business Venturing 29(1): Kickstarter success rises from about
#   9% to 20% to 40% at 10, 100 and 1,000 Facebook friends. Network size
#   matters; outreach sales scale with contacts.
# - Barry (2013): 8.5% of a 6,467-person launch list bought. An upper bound:
#   an opted-in list that asked for the product, not friends.
# - DiMaggio and Louch (1998), "Socially Embedded Consumer Transactions",
#   American Sociological Review 63(5), from the General Social Survey:
#   discussing price with friends is "usually awkward" for 73%. Supports a
#   lower rate at higher prices.
#
# ASSUMPTION: the 5% central value within its bracket. ASSUMPTION: the $99
# slope, that is the price anchors, the log-linear step between them and the
# 2.5% at $99 and up (direction supported by DiMaggio and Louch 1998;
# magnitude not measured). ASSUMPTION: the 2% for calls (a booked hour asks
# more of a friend than a download). The ranges are wide on purpose.
OUTREACH_RATE_LOW_PRICE: float = 0.05
OUTREACH_RATE_LOW_PRICE_RANGE: Tuple[float, float] = (0.01, 0.15)
OUTREACH_RATE_HIGH_PRICE: float = 0.025
OUTREACH_RATE_HIGH_PRICE_RANGE: Tuple[float, float] = (0.005, 0.08)
OUTREACH_RATE_CALL: float = 0.02
OUTREACH_RATE_CALL_RANGE: Tuple[float, float] = (0.01, 0.03)
# SETTING: the prices of the two anchors.
OUTREACH_LOW_PRICE: float = 39.0
OUTREACH_HIGH_PRICE: float = 99.0

# ASSUMPTION: tie strength weights. When the profile splits its contacts into
# close contacts and acquaintances, close contacts buy at 2x the rate above
# and acquaintances at 0.5x. Direction supported by Brown and Reingen (1987),
# "Social Ties and Word-of-Mouth Referral Behavior", Journal of Consumer
# Research 14(3), and Bapna et al. (2017), "Trust and the Strength of Ties in
# Online Social Networks: An Exploratory Field Experiment", MIS Quarterly
# 41(1), both finding stronger ties more influential, and by
# Meer (2011) above; the 2x and 0.5x magnitudes are not measured. Contacts
# given only as reachable_contacts buy at the rate above (1x).
OUTREACH_TIE_MULTIPLIER: Dict[str, float] = {"close": 2.0, "acquaintance": 0.5, "unspecified": 1.0}

# ASSUMPTION: the outreach rate is flagged as the key assumption when direct
# outreach carries at least this share of the top product's expected sales.
OUTREACH_KEY_ASSUMPTION_SHARE: float = 0.5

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

# ASSUMPTION: a call lasts 1 / CALLS_PER_HOUR hours (one hour).
CALLS_PER_HOUR: float = 1.0

# Creation hours in the 30-day window, per format. Central values, with the
# range the rank stability check draws from. The hours budget rule is
# unchanged: hours_per_week x WEEKS_PER_MONTH.
#
# Download, a short PDF guide of about 5,000 words: 12 h (4 to 25).
# SOURCED (short-guide case): Orbit Media's 2026 blogger survey (n = 1,042,
# self-reported, 92% use AI) puts a 1,312-word post at about 3 h 20 min, about
# 390 words an hour, so 5,000 words is about 12.8 h of writing.
# https://www.orbitmedia.com/blog/blogging-statistics/
# A longer guide of about 10,000 words plus layout would take about 18 to 30 h;
# the stability range (4 to 25 h) reaches into that, though not its top end.
# Templates and checklists: 5 h (1 to 10). ASSUMPTION (template: rule of thumb).
DOWNLOAD_HOURS: Dict[str, float] = {"guide": 12.0, "template": 5.0}
DOWNLOAD_HOURS_RANGE: Dict[str, Tuple[float, float]] = {"guide": (4.0, 25.0), "template": (1.0, 10.0)}
# ASSUMPTION: a download is a guide unless the profile says "template".
DOWNLOAD_KIND_DEFAULT: str = "guide"

# Webinar, 60 minutes on existing know-how: 8 h per session (3 to 20).
# TwentyThree, State of Webinars 2026 (n = 133); may include team hours.
# SOURCED: TwentyThree, State of Webinars 2026.
WEBINAR_HOURS_PER_SESSION: float = 8.0
WEBINAR_HOURS_PER_SESSION_RANGE: Tuple[float, float] = (3.0, 20.0)

# Mini course: 40 h per finished hour of video (15 to 80). One Udemy
# instructor's time log (about 39 to 72 : 1) and the Chapman Alliance 2010
# survey (instructor-led 43 : 1, Level 1 e-learning 79 : 1; corporate team
# builds, so an upper bound for a solo creator).
# SOURCED: one Udemy instructor's time log and the Chapman Alliance 2010 survey.
COURSE_HOURS_PER_VIDEO_HOUR: float = 40.0
COURSE_HOURS_PER_VIDEO_HOUR_RANGE: Tuple[float, float] = (15.0, 80.0)
# ASSUMPTION: a mini course has one finished hour of video unless the profile
# says otherwise.
COURSE_VIDEO_HOURS_DEFAULT: float = 1.0

# Community and membership: 8 h setup (4 to 15) plus 4 h a week ongoing (1 to
# 10). Rule of thumb only (Skool creator posts); no survey exists. The ongoing
# hours count against the budget every week of the window, not once.
# ASSUMPTION: rule of thumb from Skool creator posts; no survey exists.
COMMUNITY_SETUP_HOURS: float = 8.0
COMMUNITY_SETUP_HOURS_RANGE: Tuple[float, float] = (4.0, 15.0)
COMMUNITY_WEEKLY_HOURS: float = 4.0
COMMUNITY_WEEKLY_HOURS_RANGE: Tuple[float, float] = (1.0, 10.0)

# 1:1 calls: the session (1 / CALLS_PER_HOUR) plus this much prep and admin per
# booking. ASSUMPTION, no source. Meeting sales are capped at the bookings the
# hours budget holds: hours_per_week x WEEKS_PER_MONTH / (session + prep).
MEETING_PREP_HOURS: float = 0.5

# --ai-assisted (off by default): cut the writing and graphics share of the
# creation hours by AI_WRITING_CUT. Never recording or live delivery.
# ASSUMPTION: 30% (range 20 to 40%), informed by:
#   Noy and Zhang 2023, Science: randomised trial, n = 453 professionals, 40%
#   less time on writing tasks with ChatGPT.
#   https://conference.nber.org/conf_papers/f184551.pdf
#   Dell'Acqua et al. 2023, BCG field experiment: 758 consultants, 25% faster
#   on tasks inside the AI frontier.
#   ATD 2025 survey (37% say AI greatly reduced design time); Tucker 2025
#   estimate (about 18% on a full course).
# SETTING: switch for --ai-assisted (off by default; the demo turns it on).
AI_ASSISTED: bool = False
# ASSUMPTION: the 30% cut and its 20 to 40% range (sources above).
AI_WRITING_CUT: float = 0.30
AI_WRITING_CUT_RANGE: Tuple[float, float] = (0.20, 0.40)
# ASSUMPTION: the writing and graphics share of each part's creation hours.
#   guide, template      1.0  all writing and design
#   webinar              0.6  slides and script; rehearsal and the live hour
#                             are not cut
#   course               0.6  script, slides, worksheets; recording is not
#                             cut. 0.6 x 30% = 18%, Tucker's full-course figure
#   community_setup      0.5  welcome posts and onboarding; platform setup is not
#   community_weekly     0.0  live engagement
#   meeting              0.0  live delivery and admin
AI_WRITING_SHARE: Dict[str, float] = {
    "guide": 1.0,
    "template": 1.0,
    "webinar": 0.6,
    "course": 0.6,
    "community_setup": 0.5,
    "community_weekly": 0.0,
    "meeting": 0.0,
}

# ---------------------------------------------------------------------------
# LAUNCH TIMELINE AND SANITY BAND
# ---------------------------------------------------------------------------

# SETTING: length of the launch timeline in days.
LAUNCH_DAYS: int = 7

# Each ticket's expected sales split over a 7-day launch, front-loaded.
# SOURCED: about 40% on day 1 (Stan's Ellie case study 2026, about 42% on day 1;
# Nathan Barry 2013). EXTRAPOLATED: about 65% by day 3. ASSUMPTION: how the
# rest spreads over days 2 to 7.
LAUNCH_DAY_SHARES: Tuple[float, ...] = (0.40, 0.15, 0.10, 0.10, 0.09, 0.08, 0.08)

# SETTING: cart close on the last day (off by default; --cart-close turns it on).
LAUNCH_CART_CLOSE: bool = False
# SOURCED: a cart close moves about 40% of sales into the last two days
# (Duffield-Thomas 2022). ASSUMPTION: 15% on day 6 and 25% on the closing
# day; days 1 to 5 keep their open-cart shape for the other 60%.
LAUNCH_CART_CLOSE_SHARE: float = 0.40
LAUNCH_CART_CLOSE_SPLIT: Tuple[float, float] = (0.15, 0.25)

# Sanity band: each ticket's implied purchases per 1,000 promo impressions
# against two reference bounds; tickets outside the band are flagged.
# SOURCED, cold traffic about 0.01 per 1,000: Databox medians (1.7% of
# impressions visit the profile, 3% of those click the bio link), Linktree
# (about 83% click through the link page) and a 2 to 4% product page
# conversion (Shopify 2026): 0.017 x 0.03 x 0.83 x 0.03 = about 0.013.
SANITY_COLD_TRAFFIC_PER_1000: float = 0.01
# SOURCED, warm email list about 186 per 1,000: Nathan Barry, 18.6% of a
# dedicated list bought.
SANITY_WARM_EMAIL_PER_1000: float = 186.0

# ---------------------------------------------------------------------------
# MONTE CARLO AND FAN CHART
# ---------------------------------------------------------------------------

# SETTING: Monte Carlo draws per product.
N_DRAWS: int = 10_000

# The launch window in days.
# SETTING: days in the launch window and the fan chart.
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
# SETTING: the ranking metrics on offer and the default.
RANKING_METRICS: Tuple[str, ...] = ("p_sale", "ev", "ev_per_hour", "sharpe")
RANKING_METRIC: str = "p_sale"

# ASSUMPTION: near-tie guard for the "p_sale" ranking, checked between each
# product and the one directly above it. When their chances of a first sale
# are within this distance (0.02 = 2 points), the one with the higher expected
# revenue goes above. A 2-point edge in the chance of a sale is inside what
# the inputs can resolve, and without the guard it would let a much cheaper,
# much less valuable product win. The ranking compares the figures the
# tickets show, so the order can be checked on screen.
RANKING_NEAR_TIE: float = 0.02

# The hours budget binds. Products whose expected creator-hours fit the budget
# over the launch window (hours per week x weeks per month) are ranked first.
# Products that need more hours come after all of them, ranked among
# themselves and flagged "over budget". Infeasible products come last. A plan
# the person has no time to build is not a first product, however good its
# numbers look. Set to False to rank on the metric alone.
# SETTING: switch for the hours budget rule (on by default).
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
# ASSUMPTION: re-simulate the top 2 (the method is Smith and Winkler 2006; the number is ours).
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
# ASSUMPTION: 10%, our tolerance for the calibration check.
CALIBRATION_TOLERANCE: float = 0.10

# SETTING: synthetic creators per tier in the calibration check.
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
    overlap_discount_range: Tuple[float, float] = OVERLAP_DISCOUNT_RANGE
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
    conversion_min_followers: float = CONVERSION_MIN_FOLLOWERS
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
    outreach_rate_low_price: float = OUTREACH_RATE_LOW_PRICE
    outreach_rate_low_price_range: Tuple[float, float] = OUTREACH_RATE_LOW_PRICE_RANGE
    outreach_rate_high_price: float = OUTREACH_RATE_HIGH_PRICE
    outreach_rate_high_price_range: Tuple[float, float] = OUTREACH_RATE_HIGH_PRICE_RANGE
    outreach_rate_call: float = OUTREACH_RATE_CALL
    outreach_rate_call_range: Tuple[float, float] = OUTREACH_RATE_CALL_RANGE
    outreach_low_price: float = OUTREACH_LOW_PRICE
    outreach_high_price: float = OUTREACH_HIGH_PRICE
    outreach_tie_multiplier: Dict[str, float] = field(default_factory=lambda: dict(OUTREACH_TIE_MULTIPLIER))
    outreach_key_assumption_share: float = OUTREACH_KEY_ASSUMPTION_SHARE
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
    stability: bool = STABILITY
    surface: bool = SURFACE
    surface_points: int = SURFACE_POINTS
    surface_draws: int = SURFACE_DRAWS
    surface_span: Tuple[float, float] = SURFACE_SPAN
    surface_price_clamp: Tuple[float, float] = SURFACE_PRICE_CLAMP
    after_launch_creator_share: float = AFTER_LAUNCH_CREATOR_SHARE_FROM_PRIOR
    after_launch_min_weight: float = AFTER_LAUNCH_MIN_WEIGHT
    after_launch_interval: float = AFTER_LAUNCH_INTERVAL
    after_launch_posterior_draws: int = AFTER_LAUNCH_POSTERIOR_DRAWS
    after_launch_reask_factor: float = AFTER_LAUNCH_REASK_FACTOR
    after_launch_repeat_reach: float = AFTER_LAUNCH_REPEAT_REACH
    referral_reshare_p: float = REFERRAL_RESHARE_P
    referral_fanout: float = REFERRAL_FANOUT
    referral_open_rate: float = REFERRAL_OPEN_RATE
    referral_hop_decay: float = REFERRAL_HOP_DECAY
    referral_prior_recipients: float = REFERRAL_PRIOR_RECIPIENTS
    referral_max_depth: int = REFERRAL_MAX_DEPTH
    stability_runs: int = STABILITY_RUNS
    stability_loading_concentration: float = STABILITY_LOADING_CONCENTRATION
    stability_experience_range: float = STABILITY_EXPERIENCE_RANGE
    stability_grid_points: int = STABILITY_GRID_POINTS
    stability_draws: int = STABILITY_DRAWS
    prior_pseudo_sales: float = PRIOR_PSEUDO_SALES
    creator_heterogeneity: bool = CREATOR_HETEROGENEITY
    creator_sigma_h: float = CREATOR_SIGMA_H
    creator_sigma_h_range: Tuple[float, float] = CREATOR_SIGMA_H_RANGE
    creator_sigma_warm: float = CREATOR_SIGMA_WARM
    creator_sigma_warm_range: Tuple[float, float] = CREATOR_SIGMA_WARM_RANGE
    conversion_bounds: Tuple[float, float] = CONVERSION_BOUNDS

    weeks_per_month: float = WEEKS_PER_MONTH
    calls_per_hour: float = CALLS_PER_HOUR
    download_hours: Dict[str, float] = field(default_factory=lambda: dict(DOWNLOAD_HOURS))
    download_hours_range: Dict[str, Tuple[float, float]] = field(default_factory=lambda: dict(DOWNLOAD_HOURS_RANGE))
    download_kind_default: str = DOWNLOAD_KIND_DEFAULT
    webinar_hours_per_session: float = WEBINAR_HOURS_PER_SESSION
    webinar_hours_per_session_range: Tuple[float, float] = WEBINAR_HOURS_PER_SESSION_RANGE
    course_hours_per_video_hour: float = COURSE_HOURS_PER_VIDEO_HOUR
    course_hours_per_video_hour_range: Tuple[float, float] = COURSE_HOURS_PER_VIDEO_HOUR_RANGE
    course_video_hours_default: float = COURSE_VIDEO_HOURS_DEFAULT
    community_setup_hours: float = COMMUNITY_SETUP_HOURS
    community_setup_hours_range: Tuple[float, float] = COMMUNITY_SETUP_HOURS_RANGE
    community_weekly_hours: float = COMMUNITY_WEEKLY_HOURS
    community_weekly_hours_range: Tuple[float, float] = COMMUNITY_WEEKLY_HOURS_RANGE
    meeting_prep_hours: float = MEETING_PREP_HOURS
    ai_assisted: bool = AI_ASSISTED
    ai_writing_cut: float = AI_WRITING_CUT
    ai_writing_cut_range: Tuple[float, float] = AI_WRITING_CUT_RANGE
    ai_writing_share: Dict[str, float] = field(default_factory=lambda: dict(AI_WRITING_SHARE))
    launch_days: int = LAUNCH_DAYS
    launch_day_shares: Tuple[float, ...] = LAUNCH_DAY_SHARES
    launch_cart_close: bool = LAUNCH_CART_CLOSE
    launch_cart_close_share: float = LAUNCH_CART_CLOSE_SHARE
    launch_cart_close_split: Tuple[float, float] = LAUNCH_CART_CLOSE_SPLIT
    sanity_cold_traffic_per_1000: float = SANITY_COLD_TRAFFIC_PER_1000
    sanity_warm_email_per_1000: float = SANITY_WARM_EMAIL_PER_1000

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
