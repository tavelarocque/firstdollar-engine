#!/usr/bin/env python3
"""Generate docs/ASSUMPTIONS.md, the assumptions register, from model/priors.py.

    python3 docs/make_assumptions.py            # writes docs/ASSUMPTIONS.md
    python3 docs/make_assumptions.py --check    # exit 1 if the file is out of date

Standard library only. It reads the engine without importing the package:
  - values: priors.py is executed on its own (it imports only the standard
    library), so derived values such as the format multipliers are exact;
  - comments, order and sections: parsed from the source text with ast;
  - stability ranges: parsed from model/stability.py.

Status is assigned by fixed rules from the markers in each parameter's
comment, never guessed (see STATUS_RULES). A parameter whose comment carries
no marker is listed as "status unclear". The short source and "what it
affects" texts are curated below; a parameter that is new in priors.py and
has no curated text falls back to its comment and is reported on stderr.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DOCS = Path(__file__).resolve().parent
REPO = DOCS.parent
PRIORS = REPO / "model" / "priors.py"
STABILITY = REPO / "model" / "stability.py"
OUT = DOCS / "ASSUMPTIONS.md"

STAGES = [
    "Reach",
    "Conversion",
    "Fit and factors",
    "Experience",
    "Warm network",
    "Budget and hours",
    "Simulation and ranking",
    "Decision surface",
    "After launch",
    "Referral chain",
]

# Section header in priors.py -> stage.
SECTION_STAGE = {
    "STAN DATA": "Conversion",
    "REACH": "Reach",
    "CONVERSION": "Conversion",
    "EXPERIENCE": "Experience",
    "RANK STABILITY CHECK": "Simulation and ranking",
    "WARM NETWORK": "Warm network",
    "AUDIENCE SIGNALS": "Reach",
    "CAPACITY AND CREATOR HOURS": "Budget and hours",
    "MONTE CARLO AND FAN CHART": "Simulation and ranking",
    "RANKING": "Simulation and ranking",
    "PORTFOLIO": "Simulation and ranking",
    "THOMPSON SAMPLING": "Simulation and ranking",
    "CALIBRATION POPULATION": "Conversion",
    "LAUNCH TIMELINE AND SANITY BAND": "Simulation and ranking",
    "DECISION SURFACE": "Decision surface",
    "AFTER LAUNCH": "After launch",
    "REFERRAL CHAIN": "Referral chain",
}

# Name prefixes that belong to a different stage than their section.
NAME_STAGE = [
    ("FIT_SPREAD_WARNING", "Fit and factors"),
    ("FIT_", "Fit and factors"),
    ("EXPERTISE_LOADING", "Fit and factors"),
    ("FACTOR_PRIOR_", "Fit and factors"),
    ("EXPERIENCE_FIT_SHIFT", "Fit and factors"),
]

# Not parameters: metadata and display text.
SKIP = {"MODEL_VERSION", "STAN_SOURCE_URL", "CAVEATS", "DEFAULT_CONFIG"}

# Status rules, applied in order to the comment that governs a parameter.
# (status, regex the comment must match, regex the parameter name must match)
STATUS_RULES: List[Tuple[str, str, str]] = [
    # "DERIVED / ANALOGUE": an input worked out from a study of a different
    # setting, so a secondary source; plain "DERIVED" is computed from other
    # parameters.
    ("secondary source", r"\bDERIVED / ANALOGUE\b", r""),
    ("derived (not an input)", r"\bDERIVED\b|Resulting multipliers", r""),
    ("numerical guard", r"[Nn]umerical guard", r""),
    ("setting", r"\bSETTING\b", r""),
    ("measured", r"validation/results\.json", r""),
    # SOURCED, EXTRAPOLATED and ASSUMPTION: one status, or all of those
    # present joined with " + " (see marker_status below).
    ("MARKERS", r"\b(SOURCED|EXTRAPOLATED|ASSUMPTION)\b", r""),
    # Stan's published figures carry no marker of their own: the module
    # docstring declares the STAN DATA block as published data.
    ("sourced", r"", r"^(STAN_|TIERS$)"),
]
STATUS_UNCLEAR = "status unclear"

STAN = "Stan, State of the Creator Economy 2026 ([link](https://stan.store/blog/state-of-the-creator-economy))"
YOUNIVERSE = "Ribeiro and West 2021, YouNiverse, ICWSM; measured in [validation/](../validation/README.md)"
SMITH = "Smith and Winkler 2006, The Optimizer's Curse, Management Science 52(3)"
OUTREACH_SRC = (
    "Bracketed, not measured: broadcast asks about 1 to 5% (Scharf and Smith 2016, CESifo WP 5952, "
    "[link](https://www.ifo.de/DocDL/cesifo1_wp5952.pdf)); personal one-to-one asks about 10 to 15% "
    "(Aral and Walker 2011, Management Science, "
    "[link](https://pdodds.w3.uvm.edu/teaching/courses/2009-08UVM-300/docs/others/2011/aral2011a.pdf); "
    "DellaVigna, List and Malmendier, NBER WP 15629, [link](https://www.nber.org/papers/w15629.pdf))"
)

# Curated short source (only where the comment cites one) and "what it affects".
CURATED: Dict[str, Tuple[str, str]] = {
    # Stan data and tiers
    "TIERS": (STAN, "Follower tier boundaries for Stan's figures and the output's tier label."),
    "TIER_LOG10_MIDPOINTS": ("", "Follower count each tier's figures are pinned to before interpolation."),
    "STAN_TIER_MONTHLY_REVENUE": (STAN, "Revenue anchor behind the conversion prior, per tier."),
    "STAN_AVG_PER_SALE": (STAN, "Default price per format when the product gives none."),
    "STAN_OVERALL_AVG_PER_SALE": (STAN, "Price anchor: turns tier revenue into sales; reference price for the price effect."),
    "STAN_UNITS_SOLD_2025": (STAN, "Input to the format demand multiplier."),
    "PRODUCT_TYPE_ALIASES": ("", "Which spellings of a product type are accepted from the interview."),
    # Reach
    "PLANNED_PROMOTIONS": ("", "Posts promoting the product in 30 days; scales reach."),
    "OVERLAP_DISCOUNT": ("Ershov and Mitchell 2025, RAND J. Economics; Fractl 2016; Socialinsider 2022; Penn 2021 (likes on brand sponsorships, a guide only)", "Promo reach factor: views of a post promoting the creator's own product, relative to their normal posts; scales promo impressions."),
    "OVERLAP_DISCOUNT_RANGE": ("As above", "Range of the promo reach factor in the stability check."),
    "REACH_FOLLOWER_ELASTICITY": (YOUNIVERSE, "Slope b of typical views per post on followers; typical reach and so the conversion prior."),
    "REACH_REF_FOLLOWERS": ("", "Reference size F_ref of the typical-views curve."),
    "REACH_REF_VIEWS_PER_FOLLOWER": ("YouNiverse medians as an upper bound (comment)", "Level of the typical-views curve at F_ref; typical reach and so the conversion prior."),
    "REACH_SIGMA_FALLBACK": ("", "Spread of 30-day reach when the profile gives no view variability."),
    "REACH_SIGMA_BOUNDS": ("", "Clamp on the reach spread."),
    "REACH_SOURCES": ("", "Allowed reach sources."),
    "REACH_SOURCE": ("", "Default reach source (own posts when enough, else profile averages)."),
    "MIN_POSTS_FOR_REACH_FIT": ("", "Posts needed before the creator's own posts set reach."),
    "POST_TAGS_EXCLUDED_FROM_REACH": ("", "Post tags left out of the reach fit."),
    "PROMO_VIEW_CORRELATION": ("", "How volatile the whole campaign is relative to one post; width of the band."),
    "SEGMENT_RELEVANCE_FACTOR": ("", "Segment multiplier = share x this; a product's effective reach."),
    "SEGMENT_SHARE_FLOOR": ("", "Lowest segment share, so a niche product is never zeroed."),
    "INTENT_HALF_LIFE_DAYS": ("", "Weighting of recent posts in the intent signal (reported, not ranked)."),
    # Conversion
    "INTERPOLATE_TIERS": ("", "Smooth interpolation between tier midpoints instead of steps."),
    "TIER_CONVERSION_ADJUSTMENT": ("Tuned to Stan tier means", "Per-tier factor on the conversion prior, backed out by calibration."),
    "TIER_TYPICAL_MONTHLY_REACH": ("", "Display only: typical 30-day reach at each tier midpoint."),
    "PRICE_ELASTICITY": ("", "How conversion falls as price rises above the $67 anchor."),
    "PRICE_MULTIPLIER_CLIP": ("Range of Stan's per-sale averages", "Bounds of the price multiplier."),
    "FORMAT_DEMAND_EXPONENT": ("", "Share of Stan's unit-sales gap attributed to buyer demand."),
    "FORMAT_CONVERSION_MULTIPLIER": (STAN, "Per-format conversion multiplier."),
    "MULTIPLIER_CLIP": ("", "Bounds on the product of the stacked multipliers."),
    "CLIPPED_MULTIPLIERS": ("", "Which multipliers sit under the stack clip."),
    "PURCHASING_POWER": ("", "Switch: country-mix adjustment to conversion."),
    "PURCHASING_POWER_WEIGHTS": ("None yet (comment says placeholders)", "Conversion weight per country tier."),
    "COUNTRY_PURCHASING_TIER": ("", "Country to purchasing tier map."),
    "PURCHASING_POWER_DEFAULT_TIER": ("", "Tier for unlisted countries and unknown audience share."),
    "PURCHASING_POWER_REFERENCE": ("", "Index of the audiences behind Stan's averages."),
    "CONVERSION_MIN_FOLLOWERS": ("", "Follower count below which the base conversion per promo impression is held flat (about 316); creators with tiny or no audiences."),
    "PRIOR_PSEUDO_SALES": ("", "Strength of the conversion prior; weight on own sales history."),
    "CREATOR_HETEROGENEITY": ("", "Switch: creator-level multiplier H in every draw."),
    "CREATOR_SIGMA_H": ("Hecker 2023 ([link](https://frankhecker.com/2023/01/21/life-in-patreonia/)); Strauss, Yang and Mazzucato 2025, arXiv 2509.26523; Gumroad 2020 ([link](https://gumroad.com/blog/p/last-year-in-the-creator-economy))", "Spread of H: chance of no sale and width of every revenue band."),
    "CREATOR_SIGMA_H_RANGE": ("As above", "Range of sigma_H in the stability check."),
    "CREATOR_SIGMA_WARM": ("Scharf and Smith 2016, CESifo WP 5952 ([link](https://www.ifo.de/DocDL/cesifo1_wp5952.pdf)): JustGiving donations per page, mean / median 1.6", "Spread of the creator multiplier on direct outreach sales (same draw as sigma_H, smaller spread)."),
    "CREATOR_SIGMA_WARM_RANGE": ("As above", "Range of sigma_warm in the stability check."),
    "CONVERSION_BOUNDS": ("", "Bounds on the conversion mean."),
    "CALIBRATION_FOLLOWER_RANGE": ("", "Follower spread of the synthetic population per tier."),
    "CALIBRATION_VIEW_RATE": ("", "Display only: typical views per follower at the tier midpoints."),
    "CALIBRATION_VIEW_RATE_SIGMA": ("", "Creator-to-creator spread of views per follower in the population."),
    "CALIBRATION_PRODUCT_MIX": (STAN, "Format mix of the synthetic population."),
    "CALIBRATION_SEGMENT_SHARE_BETA": ("", "Segment shares in the population."),
    "CALIBRATION_FIT_BETA": ("", "Fit scores in the population."),
    "CALIBRATION_HOURS_RANGE": ("", "Hours per week in the population (meeting cap only)."),
    "CALIBRATION_TOLERANCE": ("", "Pass mark for the calibration table."),
    "CALIBRATION_CREATORS_PER_TIER": ("", "Size of the synthetic population per tier."),
    # Fit and factors
    "FIT_MULTIPLIER_RANGE": ("", "Conversion multiplier at fit 0 and fit 1."),
    "FIT_SD_DEFAULT": ("", "Uncertainty of a fit score given as a single number."),
    "FIT_SD_MAX_SHARE": ("", "Cap on the fit sd so the beta stays single-peaked."),
    "FIT_SHRINKAGE": (SMITH, "Switch: shrink fit scores toward the candidate mean."),
    "FIT_SHRINK_MIN_GROUP": ("", "Candidates of one format needed to shrink within the format."),
    "FIT_SHRINK_FALLBACK": ("Own noise experiment (comment)", "Shrinkage target when the format group is small."),
    "FIT_NEUTRAL": ("", "Neutral fit score; shrink target for a single candidate."),
    "FIT_SHRINK_TAU_FLOOR": ("", "Floor on the true spread of fit; sets the minimum shrink weight."),
    "EXPERTISE_LOADING": ("Dawes 1979; Zhang et al. 2024; Biswas, Biswas and Das 2006; Chiu et al. 2021", "How much each format's fit moves with expertise and credibility."),
    "FACTOR_PRIOR_MEAN": ("", "Prior mean of the expertise and credibility factors."),
    "FACTOR_PRIOR_SD": ("", "Prior sd of those factors (weak, so evidence dominates)."),
    "EXPERIENCE_FIT_SHIFT": ("", "Largest move of a fit score from the factors at full loading."),
    "FIT_SPREAD_WARNING": ("", "Spread of fit scores below which the output warns."),
    # Experience
    "EXPERIENCE": ("", "Switch: experience entries move fit scores."),
    "EXPERIENCE_RELEVANCE": ("", "Weight R of an entry by relevance to the product."),
    "EXPERIENCE_RELEVANCE_DEFAULT": ("", "Relevance when the profile gives no judgement."),
    "SENIORITY_BASE": ("O*NET Job Zones", "Seniority S at job zone 1."),
    "SENIORITY_STEP": ("O*NET Job Zones", "Seniority added per job zone."),
    "TENURE_SCALE_YEARS": ("Lagakos, Moll, Porzio, Qian and Schoellman 2018, JPE 126(2)", "Curvature of the tenure curve f(t)."),
    "TENURE_CAP_YEARS": ("Lagakos et al. 2018 (shape)", "Years at which tenure stops adding."),
    "RECENCY_HALF_LIFE_YEARS": ("Koren 2009, KDD", "How fast a past role's weight decays."),
    "VERIFICATION_WEIGHT": ("Agrawal, Lacetera and Lyons 2013; Kassi and Lehdonvirta 2019; Athey and Palikot 2024", "Weight V of claimed, linked and verified entries."),
    "VERIFICATION_SD": ("", "Noise each verification level carries into the factor scores."),
    "OUTCOME_SLOPE": ("", "Gain per log quantified outcome."),
    "OUTCOME_CAP": ("", "Cap on the outcome weight O."),
    "MERGE_CAREERS": ("", "Switch: merge consecutive same-topic entries into one career."),
    "CAREER_MERGE_GAP_YEARS": ("", "Largest gap between roles that still chains a career."),
    # Warm network
    "WARM_NETWORK": ("", "Switch: warm conversion and direct outreach."),
    "WARM_CONVERSION_MULTIPLIER": ("Schmitt, Skiera and Van den Bulte 2011, J. Marketing 75(1); Trusov, Bucklin and Pauwels 2009, J. Marketing 73(5)", "Conversion of a viewer who knows the creator, relative to a cold one."),
    "OUTREACH_RATE_LOW_PRICE": (OUTREACH_SRC, "Share of tie-weighted contacts messaged directly who buy a product up to $39 (5%, the central value inside the bracket); outreach sales and the chance of a first sale."),
    "OUTREACH_RATE_LOW_PRICE_RANGE": ("As above", "Range of that rate in the stability check (log scale, median at 5%)."),
    "OUTREACH_RATE_HIGH_PRICE": ("Slope to $99 is an assumption; direction from DiMaggio and Louch 1998, ASR 63(5) (price talk with friends is awkward); magnitude not measured", "Outreach rate from $99 up (2.5%), and so the log-linear slope between $39 and $99."),
    "OUTREACH_RATE_HIGH_PRICE_RANGE": ("As above", "Range of that rate in the stability check (log scale, median at 2.5%)."),
    "OUTREACH_RATE_CALL": ("Assumption: a booked hour asks more of a friend than a download", "Outreach rate for 1:1 calls at any price (2%)."),
    "OUTREACH_RATE_CALL_RANGE": ("As above", "Range of the call rate in the stability check (log scale, median at 2%)."),
    "OUTREACH_LOW_PRICE": ("", "Price up to which the low-price outreach rate applies."),
    "OUTREACH_HIGH_PRICE": ("", "Price from which the high-price outreach rate applies."),
    "OUTREACH_TIE_MULTIPLIER": ("Assumption; direction from Brown and Reingen 1987, J. Consumer Research 14(3), and Bapna et al. 2017, MIS Quarterly 41(1) (stronger ties more influential); magnitudes not measured", "Outreach weight of a close contact (x2), an acquaintance (x0.5) and an unspecified contact (x1)."),
    "OUTREACH_KEY_ASSUMPTION_SHARE": ("", "Share of #1's expected sales from direct outreach at which the outreach rate is flagged as the key assumption."),
    # Budget and hours
    "WEEKS_PER_MONTH": ("", "Hours budget = hours per week x this; meeting capacity."),
    "CALLS_PER_HOUR": ("", "Meeting capacity per available hour."),
    "DOWNLOAD_HOURS": ("Guide, short-guide case: Orbit Media 2026 blogger survey (n = 1,042, self-reported), about 390 words an hour, so about 12.8 h for 5,000 words ([link](https://www.orbitmedia.com/blog/blogging-statistics/)). Template: rule of thumb", "Creation hours for a download, by kind (guide or template); the budget rule and revenue per hour."),
    "DOWNLOAD_HOURS_RANGE": ("As above", "Range of download hours in the stability check."),
    "DOWNLOAD_KIND_DEFAULT": ("", "Download kind used when the profile does not say."),
    "WEBINAR_HOURS_PER_SESSION": ("TwentyThree, State of Webinars 2026", "Creation hours per 60-minute webinar session."),
    "WEBINAR_HOURS_PER_SESSION_RANGE": ("As above", "Range of webinar hours in the stability check."),
    "COURSE_HOURS_PER_VIDEO_HOUR": ("One Udemy instructor's time log; Chapman Alliance 2010 survey", "Creation hours per finished hour of course video."),
    "COURSE_HOURS_PER_VIDEO_HOUR_RANGE": ("As above", "Range of course hours per video hour in the stability check."),
    "COURSE_VIDEO_HOURS_DEFAULT": ("", "Finished video hours of a mini course when the profile does not say."),
    "COMMUNITY_SETUP_HOURS": ("Rule of thumb from Skool creator posts; no survey exists", "One-off setup hours for a community or membership."),
    "COMMUNITY_SETUP_HOURS_RANGE": ("As above", "Range of community setup hours in the stability check."),
    "COMMUNITY_WEEKLY_HOURS": ("As above", "Ongoing hours a week for a community or membership, counted every week of the window."),
    "COMMUNITY_WEEKLY_HOURS_RANGE": ("As above", "Range of weekly community hours in the stability check."),
    "MEETING_PREP_HOURS": ("None cited", "Prep and admin hours per call booking; with the call itself, caps meeting sales at the bookings the hours budget holds."),
    "AI_ASSISTED": ("", "Switch: the creator uses AI writing tools, which cuts the writing and graphics share of creation hours (off by default; on in the demo)."),
    "AI_WRITING_CUT": ("Noy and Zhang 2023, Science (RCT, n = 453, 40% less time on writing, [link](https://conference.nber.org/conf_papers/f184551.pdf)); Dell'Acqua et al. 2023 (BCG field experiment, 758 consultants, 25% faster inside the AI frontier); ATD 2025 survey; Tucker 2025", "Share of writing and graphics hours saved with AI writing tools (the 30% is an assumption)."),
    "AI_WRITING_CUT_RANGE": ("As above", "Range of the AI cut in the stability check."),
    "AI_WRITING_SHARE": ("Tucker 2025 (course: 0.6 x 30% = 18%)", "Writing and graphics share of each format's creation hours, the part the AI cut applies to; live delivery and recording are never cut."),
    # Simulation and ranking
    "LAUNCH_DAYS": ("", "Length of the launch timeline on each ticket, in days."),
    "LAUNCH_DAY_SHARES": ("Stan, Ellie case study 2026; Nathan Barry 2013 (day 1)", "Share of a ticket's expected sales on each launch day (front-loaded)."),
    "LAUNCH_CART_CLOSE": ("", "Switch: close the cart on the last launch day (off by default)."),
    "LAUNCH_CART_CLOSE_SHARE": ("Duffield-Thomas 2022", "Share of sales a cart close moves into the last two days."),
    "LAUNCH_CART_CLOSE_SPLIT": ("As above (total); split assumed", "How that share splits between the second-to-last and the closing day."),
    "SANITY_COLD_TRAFFIC_PER_1000": ("Databox medians; Linktree; Shopify 2026", "Lower reference bound: purchases per 1,000 cold promo impressions; tickets below are flagged."),
    "SANITY_WARM_EMAIL_PER_1000": ("Nathan Barry (18.6% of a dedicated list bought)", "Upper reference bound: purchases per 1,000 on a warm email list; tickets above are flagged."),
    "N_DRAWS": ("", "Monte Carlo draws per product."),
    "FAN_DAYS": ("", "Launch window length in days."),
    "FAN_DECAY_TAU_DAYS": ("", "How front-loaded sales are over the window (fan chart)."),
    "RANKING_METRICS": ("", "Allowed ranking metrics."),
    "RANKING_METRIC": ("", "Default ranking: chance of at least one sale."),
    "RANKING_NEAR_TIE": ("", "Gap in P(first sale) treated as a tie, then ordered by expected revenue."),
    "BUDGET_BINDS": ("", "Switch: products within the hours budget rank first."),
    "RESIMULATE_TOP_N": (SMITH, "Products re-simulated on a fresh stream for the headline figures."),
    "KELLY_FRACTION": ("", "How far the time split moves from even toward full Kelly."),
    "KELLY_CAP": ("", "Largest share of time for one product in a pair."),
    "THOMPSON_PRIOR_CLICK_RATE": ("", "Starting click rate when the launch conversion is split into two stages."),
    "THOMPSON_MAX_PRIOR_VIEWS": ("", "Most pseudo-views of belief per arm at the start."),
    "THOMPSON_MAX_PRIOR_PURCHASE_RATE": ("", "Cap on purchase-given-click at the start."),
    "STABILITY": ("", "Switch: run the rank stability check."),
    "STABILITY_RUNS": ("", "Reruns in the stability check."),
    "STABILITY_LOADING_CONCENTRATION": ("", "Dirichlet concentration for the expertise loadings in the check."),
    "STABILITY_EXPERIENCE_RANGE": ("", "Plus or minus range for experience parameters in the check."),
    "STABILITY_GRID_POINTS": ("", "Points per parameter in the one-at-a-time sweep."),
    "STABILITY_DRAWS": ("", "Draws per product reused by the check."),
    # Decision surface
    "SURFACE": ("", "Switch: the price x reach grid for the #1 product (report only, not used in the ranking)."),
    "SURFACE_POINTS": ("", "Grid points along each axis."),
    "SURFACE_DRAWS": ("", "Monte Carlo draws per price point of the grid."),
    "SURFACE_SPAN": ("", "Span of both axes around the current price and reach (0.25x to 4x)."),
    "SURFACE_PRICE_CLAMP": ("", "Lowest and highest price on the grid."),
    # After launch
    "REAL_WORLD_CREATOR_SHARE": ("Janosov, Battiston and Sinatra, Success and luck in creative careers ([link](https://arxiv.org/abs/1909.07956)): luck explains 0.507 to 0.555 of the variance in log success, creator share about 0.45 to 0.49; Sinatra et al. 2016, Science (about 0.18, lower bound); Butticè, Colombo and Wright, Serial Crowdfunding (repeat creators 45.8% vs 28.8%)", "The real-world split of the variance in success between creator and work. Not used by the verdict: the engine's prior has less product-level spread than this, so the verdict uses the prior's own split, Var(log H) / (Var(log H) + Var(log c)) (about 0.92 for Marcus), for coherence. Adding product-level spread to match is a planned change (it would change the main simulation). Not in the stability check."),
    "REAL_WORLD_CREATOR_SHARE_RANGE": ("As above", "Documented range of the real-world split (0.20 to 0.55); not drawn in the stability check."),
    "AFTER_LAUNCH_CREATOR_SHARE_FROM_PRIOR": ("", "Default of the verdict's creator share: a negative value means the prior's own split for the profile and launched product; a value from 0 to 1 fixes it, for sensitivity checks."),
    "AFTER_LAUNCH_MIN_WEIGHT": ("", "Weight on the launch data below which the verdict is too_early."),
    "AFTER_LAUNCH_INTERVAL": ("", "Level of the interval reported for the updated conversion rate."),
    "AFTER_LAUNCH_POSTERIOR_DRAWS": ("", "Draws for that interval and for the chance the rate is at least the predicted rate."),
    "AFTER_LAUNCH_REASK_FACTOR": ("Adena and Huck 2019, Giving once, giving twice ([link](https://discovery-pp.ucl.ac.uk/10068574/1/Huck_ii17-305r2_edited.pdf)): year-2 non-donors gave at about 0.8 to 1.1x first-ask rates, strangers a year apart; Damgaard and Gravert, The hidden costs of nudging ([link](https://repec.econ.au.dk/repec/afn/wp/16/wp16_03.pdf)): reminders raised unsubscribes from 2.14% to 3.67%; Leskovec, Adamic and Huberman 2007 ([link](https://arxiv.org/abs/physics/0509039)): recommendations between the same two people lose effect after 2 to 3", "Second ask to the same contacts for a different product, as a share of the first ask's yield. 0.5 reflects a short gap and the social cost of re-asking friends; no study measures asking friends to buy a second product. Continuing the same product gets no fresh sales from contacts already messaged. Not in the stability check."),
    "AFTER_LAUNCH_REASK_FACTOR_RANGE": ("As above", "Documented range of the re-ask factor (0.3 to 0.8); not drawn in the stability check."),
    "AFTER_LAUNCH_REPEAT_REACH": ("Indirect: Damgaard and Gravert, The hidden costs of nudging ([link](https://repec.econ.au.dk/repec/afn/wp/16/wp16_03.pdf)): a reminder 7 days after the first ask raised giving from 0.35% to 0.53%, about half the first ask's yield, with a deadline; Mailchimp resend data ([link](https://mailchimp.com/resources/the-value-of-a-resend-campaign-by-the-numbers/)): resending to non-openers added about a third of the original opens", "Promo impressions when continuing the launched product, as a share of a fresh launch's: the same audience has seen the offer. Set below 0.5 because a second month has no new deadline and reaches people who already saw it. Other products get fresh reach. Not in the stability check."),
    "AFTER_LAUNCH_REPEAT_REACH_RANGE": ("As above", "Documented range of the repeat-reach factor (0.25 to 0.6); not drawn in the stability check."),
    # Referral chain
    "REFERRAL_RESHARE_P": ("Leskovec, Adamic and Huberman 2007 ([link](https://arxiv.org/abs/physics/0509039)): 27.8% of buyers recommended; Gershon and Jiang 2024: 7.6% to 11.9% of customers made a successful referral", "Probability an opened recipient reshares the product. With the fanout and open rate it sets the branching factor r = 0.10 x 2.5 x 0.5 = 0.125; below 1 chains die out (Goel, Watts and Goldstein 2012, [link](https://5harad.com/papers/diffusion.pdf); Goel, Anderson, Hofman and Watts 2016, [link](https://5harad.com/papers/twiral.pdf)). Referral block only; not in the stability check."),
    "REFERRAL_RESHARE_P_RANGE": ("As above", "Documented range (0.03 to 0.28); not drawn in the stability check."),
    "REFERRAL_FANOUT": ("Leskovec, Adamic and Huberman 2007 ([link](https://arxiv.org/abs/physics/0509039)): about 2 recommendations per sender for books and music, about 10 for DVDs", "People each resharer sends it to. Referral block only; not in the stability check."),
    "REFERRAL_FANOUT_RANGE": ("As above", "Documented range (1 to 10); not drawn in the stability check."),
    "REFERRAL_OPEN_RATE": ("Bracketed: Jagatic et al. 2007 ([link](https://webpages.charlotte.edu/richter/classes/2007/6010/readings/phishing-preprint.pdf)): 72% clicked a link that appeared to come from a friend against 16% from an unknown sender, an upper bound; Klaviyo brand SMS click rate about 5.6% (vendor). The \"98% of SMS are opened\" figure comes from a 2010 Mobilesquared paper whose authors no longer stand by it", "Probability a reshared message is opened. Referral block only; not in the stability check."),
    "REFERRAL_OPEN_RATE_RANGE": ("As above", "Documented range (0.3 to 0.75); not drawn in the stability check."),
    "REFERRAL_HOP_DECAY": ("Analogy: Christakis and Fowler 2008: contagion falls to about 0.64 of its one-step effect at two steps", "Purchase rate at hop h is the hop-1 rate x d^(h - 1). Referral block only; not in the stability check."),
    "REFERRAL_HOP_DECAY_RANGE": ("As above", "Documented range (0.3 to 0.65); not drawn in the stability check."),
    "REFERRAL_PRIOR_RECIPIENTS": ("", "Pseudo-recipients behind the Beta priors on the reshare probability, the open rate and each hop's purchase rate; observed referral data updates them."),
    "REFERRAL_MAX_DEPTH": ("", "Hops simulated in the referral chain (hop 1 is the creator's own messages)."),
}


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def load_values(path: Path) -> Dict[str, Any]:
    spec = importlib.util.spec_from_file_location("_priors_for_docs", str(path))
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module  # dataclasses look the module up while it loads
    try:
        spec.loader.exec_module(module)  # priors.py imports only the standard library
    finally:
        sys.modules.pop(spec.name, None)
    return vars(module)


def parse_parameters(path: Path) -> List[Dict[str, Any]]:
    """Module-level UPPER_CASE assignments, in order, with section and comment."""
    source = path.read_text(encoding="utf-8")
    lines = source.splitlines()
    tree = ast.parse(source)

    # Section headers: a "# ---" line, a "# NAME" line, a "# ---" line.
    sections: List[Tuple[int, str]] = []
    for i in range(1, len(lines) - 1):
        if lines[i - 1].startswith("# ---") and lines[i + 1].startswith("# ---") and lines[i].startswith("# "):
            name = re.sub(r"\s*\(.*\)\s*$", "", lines[i][2:].strip())
            sections.append((i + 1, name))  # 1-based line of the name

    def section_at(lineno: int) -> str:
        current = ""
        for start, name in sections:
            if start < lineno:
                current = name
        return current

    def comment_above(lineno: int) -> Tuple[str, bool]:
        """Comment block directly above a line; True if a blank line or code
        separates it from the previous statement (a fresh block)."""
        i = lineno - 2
        block: List[str] = []
        while i >= 0 and lines[i].startswith("#") and not lines[i].startswith("# ---"):
            block.append(lines[i].lstrip("#").strip())
            i -= 1
        block.reverse()
        fresh = bool(block) or (i >= 0 and lines[i].strip() == "")
        return " ".join(b for b in block if b), fresh

    params: List[Dict[str, Any]] = []
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        else:
            continue
        if not name.isupper() or name in SKIP:
            continue
        comment, fresh = comment_above(node.lineno)
        params.append({"name": name, "line": node.lineno, "section": section_at(node.lineno),
                       "own_comment": comment, "fresh": fresh})

    # A parameter with no comment of its own that directly follows another
    # (no blank line) shares that parameter's comment. A comment that says
    # "all settings below" governs the rest of its section.
    sticky: Dict[str, str] = {}
    previous: Optional[Dict[str, Any]] = None
    for p in params:
        governing = p["own_comment"]
        if not governing and previous is not None and not p["fresh"] and previous["section"] == p["section"]:
            governing = previous["governing"]
        if p["section"] in sticky:
            governing = (governing + " " + sticky[p["section"]]).strip()
        if re.search(r"all settings below", p["own_comment"]):
            m = re.search(r"(ASSUMPTION[^.]*all settings below[^.]*\.)", p["own_comment"])
            sticky[p["section"]] = m.group(1) if m else "ASSUMPTION"
        p["governing"] = governing
        previous = p
    return params


MARKER_STATUS = [("SOURCED", "sourced"), ("EXTRAPOLATED", "secondary source"), ("ASSUMPTION", "assumption")]


def marker_status(comment: str) -> str:
    """Every source marker in the comment, in a fixed order, joined with " + "."""
    found = [label for marker, label in MARKER_STATUS if re.search(r"\b%s\b" % marker, comment)]
    return " + ".join(found)


def classify(p: Dict[str, Any]) -> str:
    for status, comment_re, name_re in STATUS_RULES:
        if comment_re and not re.search(comment_re, p["governing"]):
            continue
        if name_re and not (re.search(name_re, p["name"]) and p["section"] == "STAN DATA"):
            continue
        return marker_status(p["governing"]) if status == "MARKERS" else status
    return STATUS_UNCLEAR


def stage_of(p: Dict[str, Any]) -> str:
    for prefix, stage in NAME_STAGE:
        if p["name"].startswith(prefix):
            return stage
    return SECTION_STAGE.get(p["section"], "Unassigned")


def target_of(node: ast.AST) -> Optional[ast.AST]:
    """The assigned name of a module-level assignment, else None."""
    if isinstance(node, ast.Assign) and len(node.targets) == 1:
        return node.targets[0]
    if isinstance(node, ast.AnnAssign):
        return node.target
    return None


def stability_ranges(path: Path, values: Dict[str, Any]) -> Dict[str, str]:
    """Constant name -> the range the rank stability check draws from."""
    if not path.exists():
        return {}
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    spread = float(values.get("STABILITY_EXPERIENCE_RANGE", 0.0))
    out: Dict[str, str] = {}

    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if isinstance(target, ast.Name) and target.id == "SCALAR_PARAMETERS":
                for field, key in ast.literal_eval(node.value):
                    const = field.upper()
                    value = values.get(const)
                    if key is None and isinstance(value, (int, float)):
                        text = "%s to %s (x %g to %g)" % (_num(value * (1 - spread)), _num(value * (1 + spread)), 1 - spread, 1 + spread)
                        out[const] = text
                    elif isinstance(value, dict):
                        part = "%s %s to %s" % (key, _num(value[key] * (1 - spread)), _num(value[key] * (1 + spread)))
                        out[const] = (out[const] + "; " + part) if const in out else part
        if isinstance(target_of(node), ast.Name) and target_of(node).id == "LOG_RANGED":
            # Drawn by name (getattr(config, name + "_range")), on a log scale
            # with the median at the central value.
            for field in ast.literal_eval(node.value):
                rng = values.get(field.upper() + "_RANGE")
                if rng:
                    out[field.upper()] = "%s to %s (log scale, median at %s)" % (
                        _num(rng[0]), _num(rng[1]), _num(values.get(field.upper())))
                    out[field.upper() + "_RANGE"] = "used as the range for %s" % field.upper()
        if isinstance(node, ast.FunctionDef) and node.name == "ranged_parameters":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Attribute) and sub.attr.endswith("_range"):
                    const_range = sub.attr.upper()
                    base = sub.attr[: -len("_range")].upper()
                    rng = values.get(const_range)
                    if isinstance(rng, dict):  # one range per key, e.g. per download kind
                        out[base] = "; ".join("%s %s to %s" % (k, _num(r[0]), _num(r[1])) for k, r in rng.items()) + " (uniform)"
                        out[const_range] = "used as the range for %s" % base
                    elif rng:
                        out[base] = "%s to %s (uniform)" % (_num(rng[0]), _num(rng[1]))
                        out[const_range] = "used as the range for %s" % base
    if "dirichlet" in source and "expertise_loading" in source:
        out["EXPERTISE_LOADING"] = "Dirichlet centred on these weights, concentration %s, total kept" % _num(
            values.get("STABILITY_LOADING_CONCENTRATION", 0))
    return out


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def _num(v: Any) -> str:
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return "{:,}".format(v)
    if isinstance(v, float):
        if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e6):
            return "{:.3g}".format(v)
        if v == int(v) and abs(v) >= 1000:
            return "{:,}".format(int(v))
        return "{:.4g}".format(v)
    return str(v)


def fmt_tiers(v: Any) -> str:
    """TIERS: (key, label, min, max) rows as "label: min to max"."""
    return "; ".join("%s: %s to %s" % (row[1], _num(row[2]), _num(row[3])) if row[3] is not None
                     else "%s: %s and up" % (row[1], _num(row[2])) for row in v)


def fmt_value(v: Any, limit: int = 160, name: str = "") -> str:
    if name == "TIERS":
        return fmt_tiers(v)
    if isinstance(v, dict):
        text = ", ".join("%s: %s" % (k, fmt_value(x)) for k, x in v.items())
    elif isinstance(v, tuple):
        if v and all(isinstance(x, tuple) for x in v):
            text = "; ".join(" ".join(_num(y) if not isinstance(y, str) else y for y in x if y is not None) for x in v)
        else:
            text = "(" + ", ".join(fmt_value(x) for x in v) + ")"
    else:
        text = _num(v)
    if len(text) > limit:
        n = len(v) if hasattr(v, "__len__") else 0
        text = text[:limit].rsplit(",", 1)[0] + ", ... (%d entries)" % n
    return text


def cell(text: str) -> str:
    return text.replace("|", "/").replace("\n", " ")


def first_sentence(comment: str) -> str:
    text = re.sub(r"^(ASSUMPTION[^:]*:|SOURCED[^:]*:|EXTRAPOLATED[^:]*:)\s*", "", comment)
    m = re.match(r"(.+?\.)(\s|$)", text)
    return (m.group(1) if m else text)[:140]


# ---------------------------------------------------------------------------

HEADER = """# Assumptions register

No published study links creator signals (followers, views, experience, an interview) to the probability of a first sale. So the engine has no fitted model to borrow: every weight in it is either taken from a published source on a nearby question or is a prior we chose and labelled. This register lists every parameter in [model/priors.py](../model/priors.py), where it comes from, and how far the rank stability check moves it. The validation loop is the launch itself: after launch, Thompson sampling updates each product's conversion from real clicks and sales, and those results are what will confirm or correct these priors.

Generated by `python3 docs/make_assumptions.py` from the engine source (engine {version}). Do not edit by hand: change `model/priors.py` and rerun.

**Status** is set by fixed rules from the marker in each parameter's comment in `priors.py`, never by judgement:

| Status | Rule |
|---|---|
| measured | Estimated by this project from public data; the comment points to `validation/`. |
| sourced | Taken from a published source: marked `SOURCED` (value, range or shape), or a published Stan figure. |
| secondary source | Marked `EXTRAPOLATED` or `DERIVED / ANALOGUE`: sourced from, or worked out from, a study of a different setting. |
| a + b | The comment carries more than one of `SOURCED`, `EXTRAPOLATED` and `ASSUMPTION`, for example a sourced day-1 share with the rest of the curve assumed. All of them are listed. |
| assumption | Marked `ASSUMPTION`: our own choice. Many cite sources that informed it; those appear in the source column. |
| setting | Marked `SETTING`: a switch or run setting, not a belief about the world. |
| derived (not an input) | Computed from other parameters; shown for reference. |
| numerical guard | A bound that keeps the maths well-defined, not a modelling belief. |
| status unclear | The comment carries none of these markers. |

**Range in stability check** comes from `model/stability.py`: the expertise loadings get a Dirichlet draw, the listed experience parameters a uniform factor of {lo:g} to {hi:g}, and the ranged parameters a draw over their own range (uniform, or on a log scale with the median at the central value for the outreach rates). Some ranged parameters vary only when they apply to the profile: creation hours for the formats among the candidates, the AI cut with `--ai-assisted`, the outreach rates and sigma_warm when there is a warm network with contacts, and the promo reach factor unless reach comes from the tier. Everything else is held fixed in that check.
"""


def build(values: Dict[str, Any]) -> Tuple[str, List[str], List[str]]:
    params = parse_parameters(PRIORS)
    ranges = stability_ranges(STABILITY, values)
    by_stage: Dict[str, List[Dict[str, Any]]] = {s: [] for s in STAGES}
    unclear: List[str] = []
    uncurated: List[str] = []
    for p in params:
        p["status"] = classify(p)
        p["stage"] = stage_of(p)
        by_stage.setdefault(p["stage"], []).append(p)
        if p["status"] == STATUS_UNCLEAR:
            unclear.append(p["name"])
        if p["name"] not in CURATED:
            uncurated.append(p["name"])

    spread = float(values.get("STABILITY_EXPERIENCE_RANGE", 0.0))
    out = [HEADER.format(version=values.get("MODEL_VERSION", "?"), lo=1 - spread, hi=1 + spread)]
    counts: Dict[str, int] = {}
    for p in params:
        counts[p["status"]] = counts.get(p["status"], 0) + 1
    out.append("**Totals:** %d parameters. %s.\n" % (
        len(params), ", ".join("%s %d" % (k, v) for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))))

    for stage, rows in by_stage.items():
        if not rows:
            continue
        out.append("## %s\n" % stage)
        out.append("| Parameter | Value | Range in stability check | Status | Source | What it affects |")
        out.append("|---|---|---|---|---|---|")
        for p in rows:
            source, affects = CURATED.get(p["name"], ("", "(from comment) " + first_sentence(p["governing"])))
            out.append("| `%s` | %s | %s | %s | %s | %s |" % (
                p["name"], cell(fmt_value(values.get(p["name"]), name=p["name"])), cell(ranges.get(p["name"], "fixed")),
                p["status"], cell(source or "none cited"), cell(affects)))
        out.append("")

    if unclear:
        out.append("## Status unclear\n")
        out.append("These parameters carry no status marker in `priors.py`. Most are switches or run settings rather than beliefs about the world; marking them in the source will move them into a status above.\n")
        out.append(", ".join("`%s`" % n for n in unclear) + "\n")
    return "\n".join(out), unclear, uncurated


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if docs/ASSUMPTIONS.md is out of date")
    args = ap.parse_args(argv)
    values = load_values(PRIORS)
    text, unclear, uncurated = build(values)
    if uncurated:
        print("No curated source or effect text yet (fell back to the comment): " + ", ".join(uncurated), file=sys.stderr)
    stale = sorted(set(CURATED) - {p["name"] for p in parse_parameters(PRIORS)})
    if stale:
        print("Curated text for parameters no longer in priors.py (remove from CURATED): " + ", ".join(stale), file=sys.stderr)
    if args.check:
        current = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
        if current != text:
            print("docs/ASSUMPTIONS.md is out of date: run python3 docs/make_assumptions.py", file=sys.stderr)
            return 1
        return 0
    OUT.write_text(text, encoding="utf-8")
    print("wrote %s: %d status unclear" % (OUT.relative_to(REPO), len(unclear)))
    if unclear:
        print("status unclear: " + ", ".join(unclear))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
