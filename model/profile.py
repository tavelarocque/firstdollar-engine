"""Profile loading and validation.

A profile is the JSON document produced by the onboarding interview and the
audience upload. See model/schema.md for the field reference. Only a few fields
drive the model; the rest are carried through untouched so the app can display
them next to the trade tickets.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from datetime import date as _date
from typing import Any, Dict, List, Optional, Tuple, Union

from . import priors

PRODUCT_TYPES = tuple(priors.STAN_AVG_PER_SALE.keys())

# The person factor sheet (docs/SPEC.md). Each is scored 0 to 1 with a quote.
FACTOR_NAMES = (
    "expertise_depth",
    "credibility",
    "transformation_strength",
    "reach",
    "audience_purchasing_power",
    "niche_specificity",
    "demand_pull",
    "teaching_ability_and_capacity",
)


class ProfileError(ValueError):
    """Raised when a profile cannot be used by the model.

    ``problems`` lists every issue found, so the caller can show them all at
    once instead of fixing one field per run.
    """

    def __init__(self, problems: List[str]):
        self.problems = list(problems)
        super().__init__("Invalid profile:\n" + "\n".join("  - " + p for p in self.problems))


@dataclass(frozen=True)
class Segment:
    """One aggregate audience segment and its share of the audience (0 to 1)."""

    name: str
    share: Optional[float] = None
    description: str = ""


@dataclass(frozen=True)
class Post:
    """One of the creator's own posts, as the platform dashboard reports it.

    ``sponsored`` posts and posts tagged as excluded (see priors.py) are left
    out of the reach fit. ``tags`` are free labels such as "immature" or
    "comment_spike_unexplained".
    """

    views: float
    date: Optional[str] = None
    label: str = ""
    likes: Optional[float] = None
    comments: Optional[float] = None
    reposts: Optional[float] = None
    shares: Optional[float] = None
    sponsored: bool = False
    tags: Tuple[str, ...] = ()


@dataclass(frozen=True)
class GrowthWindow:
    """Follower change over the last ``days`` days: net, and gross new follows."""

    days: float
    net_followers: Optional[float] = None
    gross_follows: Optional[float] = None


@dataclass(frozen=True)
class Share:
    """One row of a breakdown: a label and its share of the audience (0 to 1)."""

    label: str
    share: float


@dataclass(frozen=True)
class Audience:
    """Platform aggregates for the creator's own audience.

    ``views_source`` says where ``avg_views_per_post`` came from: "profile"
    when the profile states it, "posts" when it was computed from the posts.
    """

    platform: str
    followers: float
    avg_views_per_post: float
    std_views_per_post: Optional[float] = None
    posts_last_90_days: Optional[float] = None
    engagement_rate: Optional[float] = None
    segments: List[Segment] = field(default_factory=list)
    posts: List[Post] = field(default_factory=list)
    growth: List[GrowthWindow] = field(default_factory=list)
    countries: List[Share] = field(default_factory=list)
    gender: List[Share] = field(default_factory=list)
    languages: List[Share] = field(default_factory=list)
    views_source: str = "profile"


@dataclass(frozen=True)
class Constraints:
    """What the creator can give: time, calls, and what they hope to earn."""

    hours_per_week: float
    calls: bool
    income_target: Optional[float] = None


@dataclass(frozen=True)
class LaunchResult:
    """What one product did after launch: ``sales`` from ``views`` promo impressions over ``days``.

    ``warm_sent`` is how many contacts were messaged directly and
    ``warm_sales`` how many of ``sales`` came from those messages; both
    optional, and only with a warm network.
    """

    product: str
    days: int
    views: float
    sales: float
    price: Optional[float] = None
    warm_sent: Optional[float] = None
    warm_sales: Optional[float] = None


@dataclass(frozen=True)
class PastSales:
    """The creator's own sales history: ``count`` sales from ``viewers`` views.

    ``warm_count`` of those sales came from ``warm_asked`` contacts asked
    directly (both optional, given together). They update the direct outreach
    rate and are left out of the per-view evidence.
    """

    count: float
    viewers: float
    avg_price: Optional[float] = None
    warm_count: Optional[float] = None
    warm_asked: Optional[float] = None

    @property
    def view_count(self) -> float:
        """Sales from views: ``count`` less ``warm_count``."""
        return float(self.count) - float(self.warm_count or 0.0)


VERIFICATION_LEVELS = tuple(priors.VERIFICATION_WEIGHT.keys())
RELEVANCE_LEVELS = tuple(priors.EXPERIENCE_RELEVANCE.keys())


@dataclass(frozen=True)
class Outcome:
    """One quantified achievement.

    A plain string counts as one outcome. ``{"text": "deals closed", "count": 6}``
    counts as six; ``counted`` records that the count was given explicitly.
    """

    text: str
    count: float = 1.0
    counted: bool = False

    def __str__(self) -> str:
        return "%g %s" % (self.count, self.text) if self.counted else self.text


@dataclass(frozen=True)
class ExperienceEntry:
    """One entry of the person's track record (a job, a sport, a practice).

    ``end_year`` None means the role is current. ``job_zone`` is the O*NET Job
    Zone, 1 to 5. ``outcomes`` are quantified achievements, one string each.
    """

    title: str
    start_year: float
    end_year: Optional[float] = None
    topic: str = ""
    job_zone: int = 3
    verification: str = "claimed"
    outcomes: Tuple[Outcome, ...] = ()
    notes: str = ""

    @property
    def outcome_count(self) -> float:
        """n, the number of quantified outcomes: the sum of their counts."""
        return float(sum(outcome.count for outcome in self.outcomes))


@dataclass(frozen=True)
class RelevanceJudgement:
    """How relevant one experience entry is to one product, with the reason."""

    level: str
    reason: str = ""


@dataclass(frozen=True)
class CandidateProduct:
    """One candidate product (a "trade") proposed by the interview.

    ``fit_score`` is the mean fit. ``fit_sd`` is its standard deviation, or
    None to use the model default. ``fit_source`` records how the profile gave
    it: "number", "mean_sd" or "samples". ``fit_basis`` is the optional
    ``source`` label of an object-form fit, for example "judged".
    """

    name: str
    type: str
    target_segment: str
    thesis: str
    fit_score: float
    price: Optional[float] = None
    fit_sd: Optional[float] = None
    fit_source: str = "number"
    fit_basis: Optional[str] = None
    topic: str = ""
    experience_relevance: Dict[str, RelevanceJudgement] = field(default_factory=dict)
    # Size of the build, for the creation hours (see priors.py): a download is
    # a "guide" or a "template", a webinar runs ``sessions`` times, a course
    # has ``video_hours`` of finished video. None means the default.
    download_kind: Optional[str] = None
    sessions: Optional[float] = None
    video_hours: Optional[float] = None
    # Judged hours for this product, overriding the format's sourced hours:
    # one-off setup hours and ongoing hours per week.
    setup_hours: Optional[float] = None
    weekly_hours: Optional[float] = None
    # A product-specific risk given with the idea (for example a compliance
    # risk), shown as the ticket's key risk.
    key_risk: Optional[str] = None
    source: Optional[str] = None


DOWNLOAD_KINDS = ("guide", "template")

# Segment names that mean the whole audience. Such a product is NEUTRAL
# (segment factor 1.0): the base rate already describes the whole audience at
# average relevance, and the relevance boost applies only to a targeted
# segment's own members.
ALL_SEGMENT_NAMES = ("all", "all segments", "everyone", "whole audience")


def is_all_segments(name: str) -> bool:
    """True if the segment name means the whole audience."""
    return normalise_segment(name) in ALL_SEGMENT_NAMES


@dataclass(frozen=True)
class ReferralHop:
    """Observed referral figures for one hop (hop 1 = sent directly by the creator)."""

    hop: int
    sent: float
    opened: float
    bought: float
    reshared: float


@dataclass(frozen=True)
class Referral:
    """The referral chain: contacts who opted in to hear about the launch, and any observed tree."""

    enabled: bool
    opted_in_contacts: int
    observed: Optional[List[ReferralHop]] = None


@dataclass(frozen=True)
class WarmNetwork:
    """People who know the creator: the warm share of reach and direct contacts.

    ``known_personally_share`` is the share of the launch's reach who know the
    creator personally (0 to 1). ``reachable_contacts`` is how many people the
    creator can message directly. ``close_contacts`` and
    ``acquaintance_contacts`` optionally split them by tie strength; the rest
    of ``reachable_contacts`` is unspecified. ``source`` says where the
    numbers came from.
    """

    known_personally_share: float = 0.0
    reachable_contacts: int = 0
    source: str = "interview"
    notes: str = ""
    close_contacts: int = 0
    acquaintance_contacts: int = 0
    referral: Optional[Referral] = None

    @property
    def unspecified_contacts(self) -> int:
        """Contacts not split by tie strength."""
        return max(0, self.reachable_contacts - self.close_contacts - self.acquaintance_contacts)


@dataclass(frozen=True)
class Profile:
    """A validated profile. ``raw`` keeps the full original document."""

    audience: Audience
    constraints: Constraints
    candidates: List[CandidateProduct]
    past_sales: Optional[PastSales] = None
    creator: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)
    factors: Any = None
    sources: Dict[str, str] = field(default_factory=dict)
    experience: List[ExperienceEntry] = field(default_factory=list)
    as_of_year: Optional[float] = None
    warm_network: Optional[WarmNetwork] = None
    launch_results: Optional[List[LaunchResult]] = None

    @property
    def missing_fields(self) -> List[str]:
        """Field paths the profile's ``sources`` map marks as missing."""
        return sorted(path for path, source in self.sources.items() if source == "missing")

    def segment_share(self, segment_name: str) -> Optional[float]:
        """Share of the audience in the named segment, if the profile has it.

        None for a whole-audience name (see ALL_SEGMENT_NAMES), which makes the
        product neutral.
        """
        key = normalise_segment(segment_name)
        if key in ALL_SEGMENT_NAMES:
            return None
        for seg in self.audience.segments:
            if normalise_segment(seg.name) == key:
                return seg.share
        return None


def normalise_segment(name: str) -> str:
    """Canonical key for a segment name: lower case, single spaces."""
    return " ".join(str(name).lower().split())


def normalise_product_type(value: Any) -> Optional[str]:
    """Map a free-text product type onto one of the six Stan types, or None."""
    if not isinstance(value, str):
        return None
    key = " ".join(value.lower().replace("-", " ").split())
    if key in PRODUCT_TYPES:
        return key
    return priors.PRODUCT_TYPE_ALIASES.get(key)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == value


def _number(
    obj: Dict[str, Any],
    key: str,
    path: str,
    problems: List[str],
    required: bool = True,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    exclusive_minimum: bool = False,
) -> Optional[float]:
    """Read a numeric field, recording a problem if it is missing or invalid."""
    value = obj.get(key)
    label = path + "." + key
    if value is None:
        if required:
            problems.append(label + " is missing or null: fill it in")
        return None
    if not _is_number(value):
        problems.append(label + " must be a number, got " + repr(value))
        return None
    value = float(value)
    if minimum is not None:
        if exclusive_minimum and value <= minimum:
            problems.append("%s must be greater than %g, got %g" % (label, minimum, value))
            return None
        if value < minimum:
            problems.append("%s must be at least %g, got %g" % (label, minimum, value))
            return None
    if maximum is not None and value > maximum:
        problems.append("%s must be at most %g, got %g" % (label, maximum, value))
        return None
    return value


def _parse_fit(value: Any, path: str, problems: List[str]):
    """Read a fit score given as a number, {"mean", "sd"} or a list of samples.

    Returns (mean, sd, source). sd is None when the profile does not pin it
    down (a bare number, or a single sample), so the model default applies.
    """
    label = path + ".fit_score"
    if value is None:
        problems.append(label + " is missing or null: fill it in")
        return None, None, "number"
    if isinstance(value, dict):
        mean = _number(value, "mean", label, problems, minimum=0, maximum=1)
        sd = _number(value, "sd", label, problems, required=False, minimum=0)
        return mean, sd, "mean_sd"
    if isinstance(value, (list, tuple)):
        if not value or not all(_is_number(v) and 0 <= v <= 1 for v in value):
            problems.append(label + " as a list must hold one or more numbers between 0 and 1")
            return None, None, "samples"
        samples = [float(v) for v in value]
        mean = sum(samples) / len(samples)
        sd = None
        if len(samples) > 1:
            sd = (sum((v - mean) ** 2 for v in samples) / (len(samples) - 1)) ** 0.5
        return mean, sd, "samples"
    mean = _number({"fit_score": value}, "fit_score", path, problems, minimum=0, maximum=1)
    return mean, None, "number"


def parse_date(value: Any) -> Optional[_date]:
    """Read a YYYY-MM-DD date string, or return None."""
    if not isinstance(value, str):
        return None
    try:
        return _date.fromisoformat(value.strip()[:10])
    except ValueError:
        return None


def post_counts_for_reach(post: Post, excluded_tags: Tuple[str, ...] = priors.POST_TAGS_EXCLUDED_FROM_REACH) -> bool:
    """True if a post is organic, settled and has views, so the reach fit can use it."""
    return (not post.sponsored) and post.views > 0 and not (set(post.tags) & set(excluded_tags))


def _parse_posts(data: Any, problems: List[str], warnings: List[str]) -> List[Post]:
    if data is None:
        return []
    if not isinstance(data, list):
        problems.append("audience.posts must be a list")
        return []
    posts: List[Post] = []
    undated = 0
    for i, item in enumerate(data):
        path = "audience.posts[%d]" % i
        if not isinstance(item, dict):
            problems.append(path + " must be an object")
            continue
        before = len(problems)
        views = _number(item, "views", path, problems, minimum=0)
        counts = {
            key: _number(item, key, path, problems, required=False, minimum=0)
            for key in ("likes", "comments", "reposts", "shares")
        }
        sponsored = item.get("sponsored", False)
        if sponsored is None:
            sponsored = False
        if not isinstance(sponsored, bool):
            problems.append(path + ".sponsored must be true or false")
        tags = item.get("tags") or []
        if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
            problems.append(path + ".tags must be a list of strings")
            tags = []
        when = item.get("date")
        if when is not None and parse_date(when) is None:
            problems.append(path + ".date must look like 2026-11-30, got %r" % (when,))
        if when is None:
            undated += 1
        if len(problems) > before:
            continue
        posts.append(
            Post(
                views=views,
                date=None if when is None else when.strip()[:10],
                label=str(item.get("label") or ""),
                sponsored=sponsored,
                tags=tuple(tag.strip().lower() for tag in tags if tag.strip()),
                **counts,
            )
        )
    if undated and posts:
        warnings.append(
            "%d of the audience.posts have no date: they get full weight in the intent rates" % undated
        )
    return posts


def _parse_growth(data: Any, problems: List[str]) -> List[GrowthWindow]:
    if data is None:
        return []
    if not isinstance(data, list):
        problems.append("audience.growth must be a list")
        return []
    windows: List[GrowthWindow] = []
    for i, item in enumerate(data):
        path = "audience.growth[%d]" % i
        if not isinstance(item, dict):
            problems.append(path + " must be an object")
            continue
        before = len(problems)
        days = _number(item, "days", path, problems, minimum=0, exclusive_minimum=True)
        net = _number(item, "net_followers", path, problems, required=False)
        gross = _number(item, "gross_follows", path, problems, required=False, minimum=0)
        if len(problems) == before:
            windows.append(GrowthWindow(days=days, net_followers=net, gross_follows=gross))
    return sorted(windows, key=lambda window: window.days)


def _parse_shares(data: Any, path: str, problems: List[str], warnings: List[str]) -> List[Share]:
    """Read a breakdown list of {label, share}. Rows with a null share are skipped."""
    if data is None:
        return []
    if not isinstance(data, list):
        problems.append(path + " must be a list")
        return []
    rows: List[Share] = []
    for i, item in enumerate(data):
        item_path = "%s[%d]" % (path, i)
        if not isinstance(item, dict) or not isinstance(item.get("label"), str) or not item["label"].strip():
            problems.append(item_path + " needs a label")
            continue
        share = _number(item, "share", item_path, problems, required=False, minimum=0, maximum=1)
        if share is not None:
            rows.append(Share(label=item["label"].strip(), share=share))
    if sum(row.share for row in rows) > 1.02:
        warnings.append(
            "%s shares add up to %.2f: shares are fractions (0.29, not 29)" % (path, sum(r.share for r in rows))
        )
    return rows


def _parse_audience(data: Any, problems: List[str], warnings: List[str]) -> Optional[Audience]:
    if not isinstance(data, dict):
        problems.append("audience is missing: it must be an object")
        return None
    followers = _number(data, "followers", "audience", problems, minimum=0)
    posts = _parse_posts(data.get("posts"), problems, warnings)
    growth = _parse_growth(data.get("growth"), problems)
    countries = _parse_shares(data.get("countries"), "audience.countries", problems, warnings)
    gender = _parse_shares(data.get("gender"), "audience.gender", problems, warnings)
    languages = _parse_shares(data.get("languages"), "audience.languages", problems, warnings)

    # Views per post can come from the profile or, when it is not stated, from
    # the posts themselves (enough usable ones are needed).
    usable_views = [post.views for post in posts if post_counts_for_reach(post)]
    views_source = "profile"
    no_audience = followers == 0 and not usable_views and not data.get("avg_views_per_post")
    if no_audience:
        # No followers and no views: a real zero, not a missing number.
        views_source = "none"
        data = dict(data, avg_views_per_post=0.0)
        if data.get("std_views_per_post") is None:
            data["std_views_per_post"] = 0.0
    elif data.get("avg_views_per_post") is None and len(usable_views) >= priors.MIN_POSTS_FOR_REACH_FIT:
        views_source = "posts"
        mean = sum(usable_views) / len(usable_views)
        variance = sum((v - mean) ** 2 for v in usable_views) / (len(usable_views) - 1)
        data = dict(data, avg_views_per_post=mean)
        if data.get("std_views_per_post") is None:
            data["std_views_per_post"] = variance ** 0.5
    avg_views = _number(
        data, "avg_views_per_post", "audience", problems, minimum=0, exclusive_minimum=not no_audience
    )
    std_views = _number(data, "std_views_per_post", "audience", problems, required=False, minimum=0)
    posts_90 = _number(data, "posts_last_90_days", "audience", problems, required=False, minimum=0)
    engagement = _number(
        data, "engagement_rate", "audience", problems, required=False, minimum=0, maximum=1
    )
    if std_views is None and "audience.std_views_per_post" not in " ".join(problems):
        warnings.append(
            "audience.std_views_per_post is not set: using the fallback reach spread"
        )

    segments: List[Segment] = []
    raw_segments = data.get("segments") or []
    if not isinstance(raw_segments, list):
        problems.append("audience.segments must be a list")
        raw_segments = []
    for i, seg in enumerate(raw_segments):
        path = "audience.segments[%d]" % i
        if not isinstance(seg, dict) or not isinstance(seg.get("name"), str) or not seg["name"].strip():
            problems.append(path + " needs a name")
            continue
        share = _number(seg, "share", path, problems, required=False, minimum=0, maximum=1)
        segments.append(
            Segment(name=seg["name"].strip(), share=share, description=str(seg.get("description") or ""))
        )
    shares = [s.share for s in segments if s.share is not None]
    if shares and sum(shares) > 1.05:
        warnings.append(
            "audience.segments shares add up to %.2f: segments overlap or are mis-entered"
            % sum(shares)
        )

    if followers is None or avg_views is None:
        return None
    return Audience(
        platform=str(data.get("platform") or "unknown"),
        followers=followers,
        avg_views_per_post=avg_views,
        std_views_per_post=std_views,
        posts_last_90_days=posts_90,
        engagement_rate=engagement,
        segments=segments,
        posts=posts,
        growth=growth,
        countries=countries,
        gender=gender,
        languages=languages,
        views_source=views_source,
    )


def _parse_outcomes(data: Any, path: str, problems: List[str]) -> Tuple[Outcome, ...]:
    """Read outcomes given as strings or as {"text": ..., "count": ...} objects."""
    if data is None:
        return ()
    message = path + '.outcomes must be a list of strings or {"text", "count"} objects'
    if not isinstance(data, list):
        problems.append(message)
        return ()
    outcomes: List[Outcome] = []
    for item in data:
        if isinstance(item, str):
            if item.strip():
                outcomes.append(Outcome(text=item.strip()))
            continue
        if isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"].strip():
            count = item.get("count", 1)
            if not _is_number(count) or count < 0:
                problems.append("%s.outcomes count must be a number of 0 or more, got %r" % (path, count))
                return ()
            outcomes.append(Outcome(text=item["text"].strip(), count=float(count), counted="count" in item))
            continue
        problems.append(message)
        return ()
    return tuple(outcomes)


def _parse_experience(data: Any, problems: List[str]) -> List[ExperienceEntry]:
    if data is None:
        return []
    if not isinstance(data, list):
        problems.append("experience must be a list")
        return []
    entries: List[ExperienceEntry] = []
    seen = set()
    for i, item in enumerate(data):
        path = "experience[%d]" % i
        if not isinstance(item, dict):
            problems.append(path + " must be an object")
            continue
        before = len(problems)
        title = item.get("title")
        if not isinstance(title, str) or not title.strip():
            problems.append(path + ".title is missing")
        elif normalise_segment(title) in seen:
            problems.append(path + ".title duplicates another entry: " + title.strip())
        else:
            seen.add(normalise_segment(title))
        start = _number(item, "start_year", path, problems, minimum=1900, maximum=2200)
        end = _number(item, "end_year", path, problems, required=False, minimum=1900, maximum=2200)
        if start is not None and end is not None and end < start:
            problems.append("%s.end_year (%g) is before start_year (%g)" % (path, end, start))
        zone = _number(item, "job_zone", path, problems, required=False, minimum=1, maximum=5)
        verification = item.get("verification") or "claimed"
        if verification not in VERIFICATION_LEVELS:
            problems.append(
                "%s.verification must be one of %s, got %r" % (path, ", ".join(VERIFICATION_LEVELS), verification)
            )
        outcomes = _parse_outcomes(item.get("outcomes"), path, problems)
        if len(problems) > before:
            continue
        entries.append(
            ExperienceEntry(
                title=title.strip(),
                start_year=start,
                end_year=end,
                topic=str(item.get("topic") or ""),
                job_zone=3 if zone is None else int(round(zone)),
                verification=verification,
                outcomes=outcomes,
                notes=str(item.get("notes") or ""),
            )
        )
    return entries


def _parse_relevance(
    data: Any, path: str, known_titles: Dict[str, str], problems: List[str], warnings: List[str]
) -> Dict[str, RelevanceJudgement]:
    """Read a product's judgements of how relevant each experience entry is."""
    if data is None:
        return {}
    if not isinstance(data, list):
        problems.append(path + ".experience_relevance must be a list")
        return {}
    judgements: Dict[str, RelevanceJudgement] = {}
    for i, item in enumerate(data):
        item_path = "%s.experience_relevance[%d]" % (path, i)
        if not isinstance(item, dict) or not isinstance(item.get("experience"), str):
            problems.append(item_path + " needs an experience title")
            continue
        level = item.get("level")
        if level not in RELEVANCE_LEVELS:
            problems.append("%s.level must be one of %s, got %r" % (item_path, ", ".join(RELEVANCE_LEVELS), level))
            continue
        key = normalise_segment(item["experience"])
        if key not in known_titles:
            warnings.append("%s names an experience entry that is not in the profile: %r" % (item_path, item["experience"]))
            continue
        judgements[key] = RelevanceJudgement(level=level, reason=str(item.get("reason") or ""))
    return judgements


def _parse_warm_network(data: Any, problems: List[str]) -> Optional[WarmNetwork]:
    if data is None:
        return None
    if not isinstance(data, dict):
        problems.append("warm_network must be an object or null")
        return None
    before = len(problems)
    share = _number(data, "known_personally_share", "warm_network", problems, minimum=0, maximum=1)
    split = data.get("close_contacts") is not None or data.get("acquaintance_contacts") is not None
    counts = {}
    for key in ("reachable_contacts", "close_contacts", "acquaintance_contacts"):
        required = key == "reachable_contacts" and not split
        value = _number(data, key, "warm_network", problems, required=required, minimum=0)
        if value is not None and value != int(value):
            problems.append("warm_network.%s must be a whole number, got %g" % (key, value))
        counts[key] = None if value is None else int(value)
    close, acquaintance = counts["close_contacts"] or 0, counts["acquaintance_contacts"] or 0
    contacts = counts["reachable_contacts"]
    if contacts is None:
        contacts = close + acquaintance
    elif close + acquaintance > contacts:
        problems.append(
            "warm_network.close_contacts + acquaintance_contacts (%d) is more than reachable_contacts (%d)"
            % (close + acquaintance, contacts)
        )
    referral = _parse_referral(data.get("referral"), data.get("referral_observed"), contacts, problems)
    if len(problems) > before:
        return None
    return WarmNetwork(
        known_personally_share=share,
        reachable_contacts=int(contacts),
        source=str(data.get("source") or "interview"),
        notes=str(data.get("notes") or ""),
        close_contacts=close,
        acquaintance_contacts=acquaintance,
        referral=referral,
    )


def _parse_referral(data: Any, observed: Any, contacts: Optional[int], problems: List[str]) -> Optional[Referral]:
    """warm_network.referral and warm_network.referral_observed (per-hop aggregates)."""
    if data is None:
        if observed is not None:
            problems.append("warm_network.referral_observed needs warm_network.referral")
        return None
    if not isinstance(data, dict):
        problems.append("warm_network.referral must be an object or null")
        return None
    enabled = data.get("enabled", False)
    if not isinstance(enabled, bool):
        problems.append("warm_network.referral.enabled must be true or false")
        return None
    opted = _number(data, "opted_in_contacts", "warm_network.referral", problems, required=enabled, minimum=0)
    if opted is not None and opted != int(opted):
        problems.append("warm_network.referral.opted_in_contacts must be a whole number, got %g" % opted)
    if opted is not None and contacts is not None and opted > contacts:
        problems.append(
            "warm_network.referral.opted_in_contacts (%g) cannot exceed warm_network.reachable_contacts (%d)"
            % (opted, contacts)
        )
    hops: Optional[List[ReferralHop]] = None
    if observed is not None:
        if not isinstance(observed, list):
            problems.append("warm_network.referral_observed must be a list or null")
        else:
            hops = []
            for i, item in enumerate(observed):
                path = "warm_network.referral_observed[%d]" % i
                if not isinstance(item, dict):
                    problems.append(path + " must be an object")
                    continue
                values = {}
                for key in ("hop", "sent", "opened", "bought", "reshared"):
                    value = _number(item, key, path, problems, minimum=1 if key == "hop" else 0)
                    if value is not None and value != int(value):
                        problems.append("%s.%s must be a whole number, got %g" % (path, key, value))
                    values[key] = value
                if any(v is None for v in values.values()):
                    continue
                if values["hop"] != i + 1:
                    problems.append("%s.hop is %g: hops must run 1, 2, 3 and so on in order" % (path, values["hop"]))
                if values["opened"] > values["sent"]:
                    problems.append("%s.opened (%g) cannot exceed sent (%g)" % (path, values["opened"], values["sent"]))
                for key in ("bought", "reshared"):
                    if values[key] > values["opened"]:
                        problems.append(
                            "%s.%s (%g) cannot exceed opened (%g)" % (path, key, values[key], values["opened"])
                        )
                hops.append(ReferralHop(int(values["hop"]), float(values["sent"]), float(values["opened"]),
                                        float(values["bought"]), float(values["reshared"])))
            hops = hops or None
    if opted is None:
        return None
    return Referral(enabled=enabled, opted_in_contacts=int(opted), observed=hops)


def _parse_constraints(data: Any, problems: List[str]) -> Optional[Constraints]:
    if not isinstance(data, dict):
        problems.append("constraints is missing: it must be an object")
        return None
    hours = _number(data, "hours_per_week", "constraints", problems, minimum=0)
    calls = data.get("calls")
    if not isinstance(calls, bool):
        problems.append("constraints.calls must be true or false")
        calls = None
    target = _number(data, "income_target", "constraints", problems, required=False, minimum=0)
    if hours is None or calls is None:
        return None
    return Constraints(hours_per_week=hours, calls=calls, income_target=target)


def _parse_past_sales(data: Any, problems: List[str]) -> Optional[PastSales]:
    if data is None:
        return None
    if not isinstance(data, dict):
        problems.append("past_sales must be an object or null")
        return None
    if data.get("count") is None and data.get("viewers") is None:
        return None
    count = _number(data, "count", "past_sales", problems, minimum=0)
    viewers = _number(data, "viewers", "past_sales", problems, minimum=0)
    avg_price = _number(
        data, "avg_price", "past_sales", problems, required=False, minimum=0, exclusive_minimum=True
    )
    warm_count = _number(data, "warm_count", "past_sales", problems, required=False, minimum=0)
    warm_asked = _number(data, "warm_asked", "past_sales", problems, required=False, minimum=0)
    for key, value in (("warm_count", warm_count), ("warm_asked", warm_asked)):
        if value is not None and value != int(value):
            problems.append("past_sales.%s must be a whole number, got %g" % (key, value))
    if (warm_count is None) != (warm_asked is None):
        problems.append("past_sales.warm_count and past_sales.warm_asked go together: give both or neither")
    if warm_count is not None and warm_asked is not None and warm_count > warm_asked:
        problems.append(
            "past_sales.warm_count (%g) cannot exceed past_sales.warm_asked (%g)" % (warm_count, warm_asked)
        )
    if warm_count is not None and count is not None and warm_count > count:
        problems.append("past_sales.warm_count (%g) cannot exceed past_sales.count (%g)" % (warm_count, count))
    if count is None or viewers is None:
        return None
    if count - (warm_count or 0.0) > viewers:
        if warm_count is None:
            problems.append("past_sales.count (%g) cannot exceed past_sales.viewers (%g)" % (count, viewers))
        else:
            problems.append(
                "past_sales.count less warm_count (%g) cannot exceed past_sales.viewers (%g)"
                % (count - warm_count, viewers)
            )
        return None
    if viewers == 0 and warm_count is None:
        return None
    if warm_count is not None and (warm_asked is None or warm_count > warm_asked or warm_count > count):
        return None
    return PastSales(count=count, viewers=viewers, avg_price=avg_price, warm_count=warm_count, warm_asked=warm_asked)


def _parse_launch_results(
    data: Any,
    candidates: List[CandidateProduct],
    problems: List[str],
    warm_network: Optional[WarmNetwork] = None,
) -> Optional[List[LaunchResult]]:
    """The optional launch_results list: one entry per launched candidate."""
    if data is None:
        return None
    if not isinstance(data, list):
        problems.append("launch_results must be a list or null")
        return None
    if not data:
        return None
    names = [c.name for c in candidates]
    results: List[LaunchResult] = []
    seen = set()
    for i, item in enumerate(data):
        path = "launch_results[%d]" % i
        if not isinstance(item, dict):
            problems.append(path + " must be an object")
            continue
        count_before = len(problems)
        product = item.get("product")
        if not isinstance(product, str) or not product.strip():
            problems.append(path + ".product is missing: give the name of one of candidate_products")
            product = None
        elif product.strip() not in names:
            problems.append(
                "%s.product %r is not one of candidate_products (%s)" % (path, product, ", ".join(names))
            )
        elif product.strip() in seen:
            problems.append("%s.product %r appears twice: give one entry per product" % (path, product))
        else:
            seen.add(product.strip())
        days = _number(item, "days", path, problems, minimum=1, maximum=30)
        if days is not None and days != int(days):
            problems.append("%s.days must be a whole number of days, got %g" % (path, days))
        views = _number(item, "views", path, problems, minimum=0, exclusive_minimum=True)
        sales = _number(item, "sales", path, problems, minimum=0)
        if sales is not None and sales != int(sales):
            problems.append("%s.sales must be a whole number, got %g" % (path, sales))
        if views is not None and sales is not None and sales > views:
            problems.append("%s.sales (%g) cannot exceed %s.views (%g)" % (path, sales, path, views))
        price = _number(item, "price", path, problems, required=False, minimum=0, exclusive_minimum=True)
        warm_sent = _number(item, "warm_sent", path, problems, required=False, minimum=0)
        warm_sales = _number(item, "warm_sales", path, problems, required=False, minimum=0)
        for key, value in (("warm_sent", warm_sent), ("warm_sales", warm_sales)):
            if value is not None and value != int(value):
                problems.append("%s.%s must be a whole number, got %g" % (path, key, value))
        if warm_sent is not None or warm_sales is not None:
            contacts = 0 if warm_network is None else warm_network.reachable_contacts
            if contacts <= 0:
                problems.append(
                    "%s.warm_sent and warm_sales need warm_network.reachable_contacts: add the warm network "
                    "or leave them out" % path
                )
            elif warm_sent is not None and warm_sent > contacts:
                problems.append(
                    "%s.warm_sent (%g) cannot exceed warm_network.reachable_contacts (%d)" % (path, warm_sent, contacts)
                )
        if warm_sales is not None:
            if sales is not None and warm_sales > sales:
                problems.append("%s.warm_sales (%g) cannot exceed %s.sales (%g)" % (path, warm_sales, path, sales))
            if warm_sent is not None and warm_sales > warm_sent:
                problems.append(
                    "%s.warm_sales (%g) cannot exceed %s.warm_sent (%g)" % (path, warm_sales, path, warm_sent)
                )
            elif warm_sent is None and warm_network is not None and warm_sales > warm_network.reachable_contacts:
                problems.append(
                    "%s.warm_sales (%g) cannot exceed warm_network.reachable_contacts (%d)"
                    % (path, warm_sales, warm_network.reachable_contacts)
                )
        if len(problems) > count_before or product is None:
            continue
        results.append(
            LaunchResult(
                product=product.strip(),
                days=int(days),
                views=float(views),
                sales=float(sales),
                price=price,
                warm_sent=None if warm_sent is None else float(warm_sent),
                warm_sales=None if warm_sales is None else float(warm_sales),
            )
        )
    return results or None


def unset_segment_warning(index: int) -> str:
    """The profile warning for a candidate with no target_segment (the report drops it for infeasible ones)."""
    return "candidate_products[%d].target_segment is not set: segment share treated as neutral" % index


def _parse_candidates(
    data: Any,
    audience: Optional[Audience],
    problems: List[str],
    warnings: List[str],
    experience: Optional[List[ExperienceEntry]] = None,
) -> List[CandidateProduct]:
    if not isinstance(data, list) or not data:
        problems.append("candidate_products must be a non-empty list")
        return []
    known_segments = {normalise_segment(s.name) for s in audience.segments} if audience else set()
    seen_names = set()
    known_titles = {normalise_segment(entry.title): entry.title for entry in (experience or [])}
    candidates: List[CandidateProduct] = []
    for i, item in enumerate(data):
        path = "candidate_products[%d]" % i
        if not isinstance(item, dict):
            problems.append(path + " must be an object")
            continue
        count_before = len(problems)
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            problems.append(path + ".name is missing")
            name = None
        elif name.strip().lower() in seen_names:
            problems.append(path + ".name duplicates another product: " + name.strip())
        else:
            seen_names.add(name.strip().lower())
        ptype = normalise_product_type(item.get("type"))
        if ptype is None:
            problems.append(
                "%s.type must be one of %s, got %r"
                % (path, ", ".join(PRODUCT_TYPES), item.get("type"))
            )
        fit, fit_sd, fit_source = _parse_fit(item.get("fit_score"), path, problems)
        fit_basis = None
        if isinstance(item.get("fit_score"), dict) and isinstance(item["fit_score"].get("source"), str):
            fit_basis = item["fit_score"]["source"].strip() or None
        price = _number(
            item, "price", path, problems, required=False, minimum=0, exclusive_minimum=True
        )
        segment = item.get("target_segment")
        if not isinstance(segment, str) or not segment.strip():
            segment = "all"
            warnings.append(unset_segment_warning(i))
        elif known_segments and normalise_segment(segment) not in known_segments | set(ALL_SEGMENT_NAMES):
            warnings.append(
                "%s.target_segment %r is not listed in audience.segments: share treated as neutral"
                % (path, segment)
            )
        relevance = _parse_relevance(
            item.get("experience_relevance"), path, known_titles, problems, warnings
        )
        unjudged = [title for key, title in known_titles.items() if key not in relevance]
        if known_titles and unjudged:
            warnings.append(
                "%s has no relevance judgement for: %s (treated as %s)"
                % (path, ", ".join(unjudged), priors.EXPERIENCE_RELEVANCE_DEFAULT)
            )
        kind = item.get("download_kind")
        if kind is not None and (not isinstance(kind, str) or kind.strip().lower() not in DOWNLOAD_KINDS):
            problems.append("%s.download_kind must be one of %s, got %r" % (path, ", ".join(DOWNLOAD_KINDS), kind))
            kind = None
        elif isinstance(kind, str):
            kind = kind.strip().lower()
        sessions = _number(item, "sessions", path, problems, required=False, minimum=0, exclusive_minimum=True)
        video_hours = _number(item, "video_hours", path, problems, required=False, minimum=0, exclusive_minimum=True)
        setup_hours = _number(item, "setup_hours", path, problems, required=False, minimum=0)
        weekly_hours = _number(item, "weekly_hours", path, problems, required=False, minimum=0)
        key_risk = item.get("key_risk")
        if key_risk is not None and not isinstance(key_risk, str):
            problems.append(path + ".key_risk must be text")
        if len(problems) > count_before:
            continue
        candidates.append(
            CandidateProduct(
                name=name.strip(),
                type=ptype,
                target_segment=segment.strip(),
                thesis=str(item.get("thesis") or ""),
                fit_score=fit,
                price=price,
                fit_sd=fit_sd,
                fit_source=fit_source,
                fit_basis=fit_basis,
                topic=str(item.get("topic") or ""),
                experience_relevance=relevance,
                download_kind=kind,
                sessions=sessions,
                video_hours=video_hours,
                setup_hours=setup_hours,
                weekly_hours=weekly_hours,
                key_risk=key_risk.strip() if isinstance(key_risk, str) and key_risk.strip() else None,
                source=str(item["source"]) if isinstance(item.get("source"), str) else None,
            )
        )
    return candidates


def _soft_checks(data: Dict[str, Any], warnings: List[str]) -> None:
    """Checks on fields the model does not use. They only produce warnings."""
    for i, skill in enumerate(data.get("skills") or []):
        if not isinstance(skill, dict):
            continue
        level = skill.get("proficiency")
        if level is not None and (not _is_number(level) or not 1 <= level <= 5):
            warnings.append("skills[%d].proficiency should be 1 to 5, got %r" % (i, level))
        if not skill.get("evidence_quote"):
            warnings.append("skills[%d] has no evidence_quote" % i)
    _check_factors(data, warnings)


def _check_factors(data: Dict[str, Any], warnings: List[str]) -> None:
    """Soft checks on the factor sheet: scores in range, a quote behind each one.

    When the profile carries the interview answers, every quote must appear in
    them word for word. A quote that does not is reported, so nothing invented
    can sit behind a score.
    """
    factors = data.get("factors")
    if not isinstance(factors, dict):
        return
    interview = data.get("interview")
    transcript = None
    if isinstance(interview, dict):
        transcript = " ".join(" ".join(str(v).split()) for v in interview.values() if isinstance(v, str))
    for name in FACTOR_NAMES:
        if name not in factors:
            warnings.append("factors.%s is not scored" % name)
    for name, value in factors.items():
        if name not in FACTOR_NAMES:
            warnings.append("factors.%s is not one of the 8 factors in the schema" % name)
        if not isinstance(value, dict):
            continue
        mean = value.get("mean")
        if not _is_number(mean) or not 0 <= mean <= 1:
            warnings.append("factors.%s.mean should be a number from 0 to 1, got %r" % (name, mean))
        quotes = value.get("quotes")
        if not isinstance(quotes, list) or not quotes:
            warnings.append("factors.%s has no supporting quote" % name)
            continue
        if transcript is None:
            continue
        for quote in quotes:
            if " ".join(str(quote).split()) not in transcript:
                warnings.append("factors.%s quote is not in the interview answers: %r" % (name, quote))


def parse_profile(data: Dict[str, Any]) -> Profile:
    """Validate a profile dict and return a Profile.

    Raises ProfileError listing every problem if the model cannot run on it.
    """
    if not isinstance(data, dict):
        raise ProfileError(["the profile must be a JSON object"])
    problems: List[str] = []
    warnings: List[str] = []
    audience = _parse_audience(data.get("audience"), problems, warnings)
    constraints = _parse_constraints(data.get("constraints"), problems)
    past_sales = _parse_past_sales(data.get("past_sales"), problems)
    experience = _parse_experience(data.get("experience"), problems)
    warm_network = _parse_warm_network(data.get("warm_network"), problems)
    candidates = _parse_candidates(
        data.get("candidate_products"), audience, problems, warnings, experience
    )
    launch_results = _parse_launch_results(data.get("launch_results"), candidates, problems, warm_network)
    as_of_year = None
    if data.get("as_of") is not None:
        when = parse_date(data["as_of"]) if isinstance(data["as_of"], str) else None
        if when is not None:
            as_of_year = float(when.year)
        elif _is_number(data["as_of"]) and 1900 <= data["as_of"] <= 2200:
            as_of_year = float(data["as_of"])
        else:
            problems.append("as_of must be a year or a date like 2026-12-05, got %r" % (data["as_of"],))
    _soft_checks(data, warnings)
    sources: Dict[str, str] = {}
    raw_sources = data.get("sources")
    if raw_sources is not None:
        if isinstance(raw_sources, dict) and all(isinstance(v, str) for v in raw_sources.values()):
            sources = {str(key): value for key, value in raw_sources.items()}
        else:
            problems.append('sources must be an object of field path to text, like {"audience.followers": "dashboard"}')
    if problems or audience is None or constraints is None:
        raise ProfileError(problems or ["the profile is incomplete"])
    creator = data.get("creator") if isinstance(data.get("creator"), dict) else {}
    return Profile(
        audience=audience,
        constraints=constraints,
        candidates=candidates,
        past_sales=past_sales,
        creator=dict(creator),
        warnings=warnings,
        raw=data,
        factors=data.get("factors"),
        sources=sources,
        experience=experience,
        as_of_year=as_of_year,
        warm_network=warm_network,
        launch_results=launch_results,
    )


def load_profile(path: Union[str, Path]) -> Profile:
    """Read and validate a profile JSON file."""
    path = Path(path)
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        raise ProfileError(["profile file not found: %s" % path])
    except json.JSONDecodeError as exc:
        raise ProfileError(["%s is not valid JSON: %s" % (path, exc)])
    return parse_profile(data)
