"""Thompson sampling for after launch: keep testing price points or hooks.

STUB for the post-launch loop. Each arm (a price point or a hook) carries two
Beta posteriors:

    click rate            = clicks per view
    purchase given click  = purchases per click

Both start from the launch conversion posterior, split into the two stages
with an assumed click rate (see priors.py). To choose what to post next, draw
one sample from every arm's posteriors and pick the arm with the highest
sampled revenue per view (click rate x purchase rate x price). Feed the
observed (views, clicks, purchases) back with ``update``.

State is plain numbers, so ``to_dict`` and ``from_dict`` let the app store the
sampler between requests.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from .conversion import ConversionPosterior, price_factor
from .priors import DEFAULT_CONFIG, ModelConfig


@dataclass
class Arm:
    """One option being tested, with its two-stage Beta posteriors."""

    name: str
    price: float
    click_alpha: float
    click_beta: float
    purchase_alpha: float
    purchase_beta: float
    views: float = 0.0
    clicks: float = 0.0
    purchases: float = 0.0

    @property
    def click_rate(self) -> float:
        """Posterior mean clicks per view."""
        return self.click_alpha / (self.click_alpha + self.click_beta)

    @property
    def purchase_rate(self) -> float:
        """Posterior mean purchases per click."""
        return self.purchase_alpha / (self.purchase_alpha + self.purchase_beta)

    @property
    def expected_revenue_per_view(self) -> float:
        """Posterior mean revenue per view."""
        return self.click_rate * self.purchase_rate * self.price


class ThompsonSampler:
    """Two-stage Thompson sampler over a small set of arms."""

    def __init__(self, arms: Sequence[Arm], seed: Optional[int] = None):
        if not arms:
            raise ValueError("at least one arm is required")
        names = [arm.name for arm in arms]
        if len(set(names)) != len(names):
            raise ValueError("arm names must be unique")
        self.arms: Dict[str, Arm] = {arm.name: arm for arm in arms}
        self._rng = np.random.default_rng(seed)

    @classmethod
    def from_launch_posterior(
        cls,
        posterior: ConversionPosterior,
        launch_price: float,
        arms: Sequence[Union[str, Dict[str, Any]]],
        config: ModelConfig = DEFAULT_CONFIG,
        seed: Optional[int] = None,
    ) -> "ThompsonSampler":
        """Initialise every arm from the launch conversion posterior.

        ``arms`` is a list of names (hooks at the launch price) or dicts like
        ``{"name": "$39", "price": 39}`` (price points). An arm at a different
        price starts from the launch conversion rescaled by the (clipped)
        price multiplier. Prior strength is the launch posterior's strength, capped
        at ``thompson_max_prior_views`` pseudo-views so data can move it.
        """
        strength = min(posterior.alpha + posterior.beta, config.thompson_max_prior_views)
        built: List[Arm] = []
        for spec in arms:
            if isinstance(spec, str):
                name, price = spec, float(launch_price)
            else:
                name = str(spec["name"])
                price = float(spec.get("price") or launch_price)
            conversion = posterior.mean * float(
                price_factor(price, config) / price_factor(launch_price, config)
            )
            conversion = min(max(conversion, 1e-9), 0.5)
            click_rate = max(
                config.thompson_prior_click_rate,
                conversion / config.thompson_max_prior_purchase_rate,
            )
            click_rate = min(click_rate, 1.0)
            purchase_rate = conversion / click_rate
            pseudo_clicks = strength * click_rate
            built.append(
                Arm(
                    name=name,
                    price=price,
                    click_alpha=click_rate * strength,
                    click_beta=(1.0 - click_rate) * strength,
                    purchase_alpha=purchase_rate * pseudo_clicks,
                    purchase_beta=(1.0 - purchase_rate) * pseudo_clicks,
                )
            )
        return cls(built, seed=seed)

    def sample_values(self) -> Dict[str, float]:
        """One posterior draw of revenue per view for every arm."""
        values: Dict[str, float] = {}
        for arm in self.arms.values():
            click = self._rng.beta(arm.click_alpha, arm.click_beta)
            purchase = self._rng.beta(arm.purchase_alpha, arm.purchase_beta)
            values[arm.name] = float(click * purchase * arm.price)
        return values

    def pick(self) -> str:
        """Choose the arm to show next: the best arm in one posterior draw."""
        values = self.sample_values()
        return max(values, key=lambda name: values[name])

    def update(self, name: str, views: float, clicks: float, purchases: float) -> Arm:
        """Record what happened after showing an arm.

        Requires 0 <= purchases <= clicks <= views.
        """
        if name not in self.arms:
            raise KeyError("unknown arm: %s" % name)
        if not 0 <= purchases <= clicks <= views:
            raise ValueError("need 0 <= purchases <= clicks <= views")
        arm = self.arms[name]
        arm.click_alpha += clicks
        arm.click_beta += views - clicks
        arm.purchase_alpha += purchases
        arm.purchase_beta += clicks - purchases
        arm.views += views
        arm.clicks += clicks
        arm.purchases += purchases
        return arm

    def summary(self) -> List[Dict[str, Any]]:
        """Posterior means per arm, best expected revenue per view first."""
        rows = [
            {
                "name": arm.name,
                "price": arm.price,
                "views": arm.views,
                "clicks": arm.clicks,
                "purchases": arm.purchases,
                "click_rate": arm.click_rate,
                "purchase_rate": arm.purchase_rate,
                "expected_revenue_per_view": arm.expected_revenue_per_view,
            }
            for arm in self.arms.values()
        ]
        rows.sort(key=lambda row: -row["expected_revenue_per_view"])
        return rows

    def to_dict(self) -> Dict[str, Any]:
        """Serialisable state (arms only; the random generator is not stored)."""
        return {"arms": [asdict(arm) for arm in self.arms.values()]}

    @classmethod
    def from_dict(cls, data: Dict[str, Any], seed: Optional[int] = None) -> "ThompsonSampler":
        """Rebuild a sampler from ``to_dict`` output."""
        return cls([Arm(**arm) for arm in data["arms"]], seed=seed)
