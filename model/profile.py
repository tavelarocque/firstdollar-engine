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
class PastSales:
    """The creator's own sales history: ``count`` sales from ``viewers`` views."""

    count: float
    viewers: float
    avg_price: Optional[float] = None


@dataclass(frozen=True)
class CandidateProduct:
    """One candidate product (a "trade") proposed by the interview.

    ``fit_score`` is the mean fit. ``fit_sd`` is its standard deviation, or
    None to use the model default. ``fit_source`` records how the profile gave
    it: "number", "mean_sd" or "samples".
    """

    name: str
    type: str
    target_segment: str
    thesis: str
    fit_score: float
    price: Optional[float] = None
    fit_sd: Optional[float] = None
    fit_source: str = "number"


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

    @property
    def missing_fields(self) -> List[str]:
        """Field paths the profile's ``sources`` map marks as missing."""
        return sorted(path for path, source in self.sources.items() if source == "missing")

    def segment_share(self, segment_name: str) -> Optional[float]:
        """Share of the audience in the named segment, if the profile has it."""
        key = normalise_segment(segment_name)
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
    if data.get("avg_views_per_post") is None and len(usable_views) >= priors.MIN_POSTS_FOR_REACH_FIT:
        views_source = "posts"
        mean = sum(usable_views) / len(usable_views)
        variance = sum((v - mean) ** 2 for v in usable_views) / (len(usable_views) - 1)
        data = dict(data, avg_views_per_post=mean)
        if data.get("std_views_per_post") is None:
            data["std_views_per_post"] = variance ** 0.5
    avg_views = _number(
        data, "avg_views_per_post", "audience", problems, minimum=0, exclusive_minimum=True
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
    if count is None or viewers is None:
        return None
    if count > viewers:
        problems.append(
            "past_sales.count (%g) cannot exceed past_sales.viewers (%g)" % (count, viewers)
        )
        return None
    if viewers == 0:
        return None
    return PastSales(count=count, viewers=viewers, avg_price=avg_price)


def _parse_candidates(
    data: Any, audience: Optional[Audience], problems: List[str], warnings: List[str]
) -> List[CandidateProduct]:
    if not isinstance(data, list) or not data:
        problems.append("candidate_products must be a non-empty list")
        return []
    known_segments = {normalise_segment(s.name) for s in audience.segments} if audience else set()
    seen_names = set()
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
        price = _number(
            item, "price", path, problems, required=False, minimum=0, exclusive_minimum=True
        )
        segment = item.get("target_segment")
        if not isinstance(segment, str) or not segment.strip():
            segment = "all"
            warnings.append(path + ".target_segment is not set: segment share treated as neutral")
        elif known_segments and normalise_segment(segment) not in known_segments:
            warnings.append(
                "%s.target_segment %r is not listed in audience.segments: share treated as neutral"
                % (path, segment)
            )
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
    candidates = _parse_candidates(data.get("candidate_products"), audience, problems, warnings)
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
