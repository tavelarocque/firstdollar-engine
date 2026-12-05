"""Signals read from the creator's own platform data.

Everything here is computed from aggregates the creator exports from their own
dashboard: per-post counts, follower growth and the audience's country mix.

Two of the signals feed the model:

    reach              a lognormal fit to the views of the creator's own
                       organic posts replaces the aggregate view numbers when
                       there are enough posts (see ``resolve_reach``)
    purchasing power   the country mix scales conversion

The others (intent, momentum) are reported next to the tickets and are not
used in the ranking.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .conversion import typical_reach
from .priors import DEFAULT_CONFIG, ModelConfig
from .profile import Audience, Post, Profile, parse_date, post_counts_for_reach


def reach_posts(audience: Audience, config: ModelConfig = DEFAULT_CONFIG) -> List[Post]:
    """Posts the reach fit can use: organic, settled, with views."""
    return [p for p in audience.posts if post_counts_for_reach(p, config.post_tags_excluded_from_reach)]


@dataclass(frozen=True)
class PostViewFit:
    """Lognormal fit to views per post: log(views) ~ Normal(mu, log_sd)."""

    n: int
    median: float
    geometric_mean: float
    log_sd: float
    implied_mean: float
    sample_mean: float
    sample_sd: float


def fit_post_views(posts: List[Post]) -> Optional[PostViewFit]:
    """Fit a lognormal to the views of the given posts (needs at least two)."""
    views = sorted(float(p.views) for p in posts if p.views > 0)
    n = len(views)
    if n < 2:
        return None
    logs = [math.log(v) for v in views]
    mu = sum(logs) / n
    log_sd = math.sqrt(sum((x - mu) ** 2 for x in logs) / (n - 1))
    mean = sum(views) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in views) / (n - 1))
    median = views[n // 2] if n % 2 else 0.5 * (views[n // 2 - 1] + views[n // 2])
    return PostViewFit(
        n=n,
        median=median,
        geometric_mean=math.exp(mu),
        log_sd=log_sd,
        implied_mean=math.exp(mu + 0.5 * log_sd**2),
        sample_mean=mean,
        sample_sd=sd,
    )


@dataclass(frozen=True)
class ReachModel:
    """Where 30-day reach comes from, and its lognormal centre (mean) and sigma."""

    source: str
    centre: float
    sigma: float
    note: str
    post_fit: Optional[PostViewFit] = None


def _campaign_sigma(per_post_cv2: float, config: ModelConfig) -> float:
    """Lognormal sigma of the campaign total from the per-post cv squared.

    The total over k promotion posts with pairwise correlation rho has
    cv_total^2 = cv^2 x (1 + (k - 1) x rho) / k, and a lognormal with that cv
    has sigma = sqrt(ln(1 + cv_total^2)), kept inside the configured bounds.
    """
    low, high = config.reach_sigma_bounds
    k = max(float(config.planned_promotions), 1.0)
    rho = min(max(config.promo_view_correlation, 0.0), 1.0)
    sigma = math.sqrt(math.log1p(per_post_cv2 * (1.0 + (k - 1.0) * rho) / k))
    return float(min(max(sigma, low), high))


def resolve_reach(audience: Audience, config: ModelConfig = DEFAULT_CONFIG) -> ReachModel:
    """Pick the reach model for this audience under ``config.reach_source``.

    "posts": per-post views are lognormal(mu, s) fitted to the creator's own
    organic posts. Centre = fitted mean per post x promotions x overlap.
    "profile": the same from avg_views_per_post and std_views_per_post.
    "tier": the typical reach for the follower count, with the fallback sigma.
    "auto" uses the posts when there are enough of them, else the profile.
    """
    source = config.reach_source
    campaign = config.planned_promotions * config.overlap_discount
    low, high = config.reach_sigma_bounds
    if audience.followers <= 0 and audience.avg_views_per_post <= 0 and not reach_posts(audience, config):
        return ReachModel(
            source="none",
            centre=0.0,
            sigma=float(min(max(config.reach_sigma_fallback, low), high)),
            note="No audience: 0 followers and no post views, so there are no promo impressions. "
            "Every sale has to come from the warm network (people messaged directly).",
        )
    if source == "tier":
        return ReachModel(
            source="tier",
            centre=float(typical_reach(audience.followers, config)),
            sigma=float(min(max(config.reach_sigma_fallback, low), high)),
            note="Promo impressions use the typical figure for an account with %s followers, "
            "not this person's own view numbers." % format(int(round(audience.followers)), ","),
        )

    usable = reach_posts(audience, config)
    fit = fit_post_views(usable)
    enough = fit is not None and fit.n >= config.min_posts_for_reach_fit
    if source in ("auto", "posts") and enough:
        log_sd = min(fit.log_sd, high)
        mean_per_post = math.exp(math.log(fit.geometric_mean) + 0.5 * log_sd**2)
        return ReachModel(
            source="posts",
            centre=mean_per_post * campaign,
            sigma=_campaign_sigma(math.expm1(log_sd**2), config),
            note="Promo impressions are fitted to this person's own %d organic posts "
            "(median %s views, log-sd %.2f). They replace the follower-tier prior."
            % (fit.n, format(int(round(fit.median)), ","), fit.log_sd),
            post_fit=fit,
        )

    std = audience.std_views_per_post
    if std is None or std <= 0 or audience.avg_views_per_post <= 0:
        sigma = float(min(max(config.reach_sigma_fallback, low), high))
    else:
        sigma = _campaign_sigma((std / audience.avg_views_per_post) ** 2, config)
    note = "Promo impressions use the profile's average views per post."
    if source == "posts" or (audience.posts and not enough):
        note = "Promo impressions use average views per post: only %d usable organic posts, and the fit needs %d." % (
            len(usable), config.min_posts_for_reach_fit,
        )
    return ReachModel(
        source="profile",
        centre=audience.avg_views_per_post * campaign,
        sigma=sigma,
        note=note,
        post_fit=fit,
    )


def _rate(numerator: float, denominator: float) -> Optional[float]:
    return numerator / denominator if denominator > 0 else None


def intent_signals(audience: Audience, config: ModelConfig = DEFAULT_CONFIG) -> Optional[Dict[str, Any]]:
    """Shares per view and comments per view across the organic posts.

    The headline rates are pooled over the posts the reach fit uses (total
    shares / total views), with each post weighted by 0.5 ^ (age / half-life),
    age counted back from the newest post. Organic posts that carry a tag
    (an immature post, an unexplained spike) are listed separately with their
    own rates, so an outlier stays visible without moving the norm.
    """
    usable = [p for p in reach_posts(audience, config) if p.shares is not None or p.comments is not None]
    if not usable:
        return None
    dates = [parse_date(p.date) for p in audience.posts if p.date]
    newest = max(dates) if dates else None

    def weight(post: Post) -> float:
        when = parse_date(post.date)
        if when is None or newest is None:
            return 1.0
        return 0.5 ** ((newest - when).days / config.intent_half_life_days)

    def pooled(key: str, weighted: bool) -> Optional[float]:
        rows = [(p, weight(p) if weighted else 1.0) for p in usable if getattr(p, key) is not None]
        return _rate(sum(w * getattr(p, key) for p, w in rows), sum(w * p.views for p, w in rows))

    share_rate, comment_rate = pooled("shares", True), pooled("comments", True)
    flagged = []
    for post in audience.posts:
        if post.sponsored or not post.tags or post.views <= 0:
            continue
        own_comment = _rate(post.comments or 0.0, post.views) if post.comments is not None else None
        own_share = _rate(post.shares or 0.0, post.views) if post.shares is not None else None
        flagged.append(
            {
                "label": post.label,
                "date": post.date,
                "tags": list(post.tags),
                "views": post.views,
                "share_rate": own_share,
                "comment_rate": own_comment,
                "comment_rate_vs_norm": (own_comment / comment_rate) if own_comment and comment_rate else None,
                "share_rate_vs_norm": (own_share / share_rate) if own_share and share_rate else None,
                "in_norm": post_counts_for_reach(post, config.post_tags_excluded_from_reach),
            }
        )
    return {
        "posts_used": len(usable),
        "half_life_days": config.intent_half_life_days,
        "share_rate": share_rate,
        "comment_rate": comment_rate,
        "share_rate_unweighted": pooled("shares", False),
        "comment_rate_unweighted": pooled("comments", False),
        "flagged_posts": flagged,
        "used_in_ranking": False,
    }


def momentum_signals(audience: Audience) -> Optional[Dict[str, Any]]:
    """Follower retention per window: net new followers / gross new follows."""
    if not audience.growth:
        return None
    windows = []
    for window in audience.growth:
        retention = None
        if window.net_followers is not None and window.gross_follows:
            retention = window.net_followers / window.gross_follows
        windows.append(
            {
                "days": window.days,
                "net_followers": window.net_followers,
                "gross_follows": window.gross_follows,
                "retention": retention,
            }
        )
    return {"windows": windows, "used_in_ranking": False}


@dataclass(frozen=True)
class PurchasingPower:
    """Country-mix purchasing power index and the conversion multiplier it gives."""

    index: float
    multiplier: float
    tier_shares: Dict[str, float]
    unlisted_share: float
    defaulted_countries: List[str]
    applied: bool


def purchasing_power(audience: Audience, config: ModelConfig = DEFAULT_CONFIG) -> Optional[PurchasingPower]:
    """Purchasing power of the audience from its country mix, or None without one.

    index = sum of (share x tier weight). Countries missing from the table and
    the share the platform does not list both get the default tier.
    """
    if not audience.countries:
        return None
    weights = config.purchasing_power_weights
    default_tier = config.purchasing_power_default_tier
    tier_shares = {tier: 0.0 for tier in weights}
    defaulted: List[str] = []
    listed = 0.0
    for row in audience.countries:
        tier = config.country_purchasing_tier.get(" ".join(row.label.lower().split()))
        if tier is None:
            tier = default_tier
            defaulted.append(row.label)
        tier_shares[tier] = tier_shares.get(tier, 0.0) + row.share
        listed += row.share
    unlisted = max(0.0, 1.0 - listed)
    tier_shares[default_tier] = tier_shares.get(default_tier, 0.0) + unlisted
    total = sum(tier_shares.values())
    index = sum(share * weights[tier] for tier, share in tier_shares.items()) / total
    multiplier = index / config.purchasing_power_reference if config.purchasing_power else 1.0
    return PurchasingPower(
        index=index,
        multiplier=multiplier,
        tier_shares={tier: share / total for tier, share in tier_shares.items()},
        unlisted_share=unlisted,
        defaulted_countries=defaulted,
        applied=bool(config.purchasing_power),
    )


def purchasing_power_factor(audience: Audience, config: ModelConfig = DEFAULT_CONFIG) -> float:
    """Conversion multiplier from the country mix (1.0 when there is none)."""
    result = purchasing_power(audience, config)
    return 1.0 if result is None else float(result.multiplier)


def audience_signals(profile: Profile, config: ModelConfig = DEFAULT_CONFIG) -> Dict[str, Any]:
    """Everything read from the creator's own platform data, for the report."""
    audience = profile.audience
    reach = resolve_reach(audience, config)
    fit = reach.post_fit or fit_post_views(reach_posts(audience, config))
    power = purchasing_power(audience, config)
    excluded = [
        {
            "label": post.label,
            "date": post.date,
            "views": post.views,
            "reason": "sponsored" if post.sponsored else ", ".join(post.tags) or "no views",
        }
        for post in audience.posts
        if not post_counts_for_reach(post, config.post_tags_excluded_from_reach)
    ]
    return {
        "reach": {
            "source": reach.source,
            "note": reach.note,
            "centre": reach.centre,
            "sigma": reach.sigma,
            "tier_prior_centre": float(typical_reach(audience.followers, config)),
            "posts_listed": len(audience.posts),
            "posts_used": 0 if fit is None else fit.n,
            "posts_needed": config.min_posts_for_reach_fit,
            "posts_excluded": excluded,
            "post_fit": None
            if fit is None
            else {
                "n": fit.n,
                "median": fit.median,
                "geometric_mean": fit.geometric_mean,
                "log_sd": fit.log_sd,
                "implied_mean": fit.implied_mean,
                "sample_mean": fit.sample_mean,
                "sample_sd": fit.sample_sd,
            },
        },
        "purchasing_power": None
        if power is None
        else {
            "index": power.index,
            "multiplier": power.multiplier,
            "applied_to": "conversion" if power.applied else "nothing (switched off)",
            "tier_shares": power.tier_shares,
            "tier_weights": dict(config.purchasing_power_weights),
            "unlisted_share": power.unlisted_share,
            "defaulted_countries": power.defaulted_countries,
            "note": "The tier weights are assumptions with no source yet.",
        },
        "intent": intent_signals(audience, config),
        "momentum": momentum_signals(audience),
    }
