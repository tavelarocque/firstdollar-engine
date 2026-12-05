"""Shared builders for the tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from model.profile import Profile, parse_profile

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def product(
    name: str,
    ptype: str = "download",
    segment: str = "Segment A",
    fit: float = 0.5,
    price: Optional[float] = None,
) -> Dict[str, Any]:
    """A candidate product dict."""
    item: Dict[str, Any] = {
        "name": name,
        "type": ptype,
        "target_segment": segment,
        "thesis": "test",
        "fit_score": fit,
    }
    if price is not None:
        item["price"] = price
    return item


def make_profile(
    followers: float = 5_000,
    avg_views: float = 1_000,
    std_views: Optional[float] = 500,
    hours_per_week: float = 10,
    calls: bool = True,
    past_sales: Optional[Dict[str, Any]] = None,
    products: Optional[List[Dict[str, Any]]] = None,
    income_target: Optional[float] = None,
) -> Profile:
    """A minimal valid profile with overridable model inputs."""
    data: Dict[str, Any] = {
        "constraints": {
            "hours_per_week": hours_per_week,
            "calls": calls,
            "income_target": income_target,
        },
        "audience": {
            "platform": "instagram",
            "followers": followers,
            "avg_views_per_post": avg_views,
            "std_views_per_post": std_views,
            "segments": [
                {"name": "Segment A", "share": 0.5},
                {"name": "Segment B", "share": 0.5},
                {"name": "Big segment", "share": 0.8},
                {"name": "Small segment", "share": 0.25},
                {"name": "Tiny segment", "share": 0.02},
            ],
        },
        "past_sales": past_sales,
        "candidate_products": products or [product("Guide")],
    }
    return parse_profile(data)
