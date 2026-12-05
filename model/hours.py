"""Creator hours: creation hours per product and hours per sale.

The numbers and their sources are in priors.py (CAPACITY AND CREATOR HOURS).
Each product's creation hours are built from parts, so --ai-assisted can cut
the writing and graphics share of each part and leave recording and live
delivery alone:

    download     guide 12 h or template 5 h
    webinar      8 h per session x sessions
    course       40 h per finished hour of video x video hours
    community,   8 h setup + 4 h a week x the weeks in the window
    membership
    meeting      no creation hours; session + 0.5 h prep per booking
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .priors import DEFAULT_CONFIG, ModelConfig
from .profile import CandidateProduct


def _format_share_key(product: CandidateProduct, config: ModelConfig) -> str:
    """The AI_WRITING_SHARE key for a product's one-off build."""
    if product.type == "download":
        return product.download_kind or config.download_kind_default
    if product.type in ("community", "membership"):
        return "community_setup"
    return product.type


def creation_parts(product: CandidateProduct, config: ModelConfig = DEFAULT_CONFIG) -> List[Tuple[str, float]]:
    """The product's creation hours as (part, hours) before any AI cut.

    Judged ``setup_hours`` and ``weekly_hours`` on the product replace the
    format's sourced hours; the weekly hours count in every week of the window.
    """
    if product.setup_hours is not None or product.weekly_hours is not None:
        parts = [("setup (judged)", float(product.setup_hours or 0.0))]
        if product.weekly_hours:
            parts.append(("weekly (judged)", float(product.weekly_hours) * float(config.weeks_per_month)))
        return parts
    ptype = product.type
    if ptype == "download":
        kind = product.download_kind or config.download_kind_default
        return [(kind, float(config.download_hours[kind]))]
    if ptype == "webinar":
        sessions = product.sessions if product.sessions is not None else 1.0
        return [("webinar", float(config.webinar_hours_per_session) * sessions)]
    if ptype == "course":
        video = product.video_hours if product.video_hours is not None else config.course_video_hours_default
        return [("course", float(config.course_hours_per_video_hour) * video)]
    if ptype in ("community", "membership"):
        return [
            ("community_setup", float(config.community_setup_hours)),
            ("community_weekly", float(config.community_weekly_hours) * float(config.weeks_per_month)),
        ]
    return []


def ai_cut(part: str, config: ModelConfig = DEFAULT_CONFIG, product: Optional[CandidateProduct] = None) -> float:
    """Share of a part's hours that --ai-assisted removes (0 when it is off).

    Judged setup hours take the share of the product's format; judged weekly
    hours take the community weekly share (ongoing engagement, not cut).
    """
    if not config.ai_assisted:
        return 0.0
    key = part
    if part == "setup (judged)" and product is not None:
        key = _format_share_key(product, config)
    elif part == "weekly (judged)":
        key = "community_weekly"
    return float(config.ai_writing_share.get(key, 0.0)) * float(config.ai_writing_cut)


def creation_hours(product: CandidateProduct, config: ModelConfig = DEFAULT_CONFIG) -> float:
    """Creator hours to build and run the product in the 30-day window, before any sale."""
    return sum(hours * (1.0 - ai_cut(part, config, product)) for part, hours in creation_parts(product, config))


def session_hours(config: ModelConfig = DEFAULT_CONFIG) -> float:
    """Length of one 1:1 call."""
    return 1.0 / float(config.calls_per_hour)


def hours_per_sale(product: CandidateProduct, config: ModelConfig = DEFAULT_CONFIG) -> float:
    """Creator hours per sale: a call's session plus prep and admin, else 0."""
    if product.type == "meeting":
        return session_hours(config) + float(config.meeting_prep_hours)
    return 0.0


def hours_breakdown(product: CandidateProduct, config: ModelConfig = DEFAULT_CONFIG) -> Dict[str, object]:
    """The parts behind a product's hours, for the report."""
    parts = creation_parts(product, config)
    return {
        "parts": [
            {
                "part": part,
                "hours": round(hours, 3),
                "ai_cut": round(ai_cut(part, config, product), 3),
                "hours_after_ai": round(hours * (1.0 - ai_cut(part, config, product)), 3),
            }
            for part, hours in parts
        ],
        "creation_hours": round(creation_hours(product, config), 3),
        "hours_per_sale": round(hours_per_sale(product, config), 3),
        "ai_assisted": bool(config.ai_assisted),
        "basis": "judged" if (product.setup_hours is not None or product.weekly_hours is not None) else "sourced",
    }
