"""Decision surface for the #1 product: P(first sale) and expected revenue over price x reach.

Reported next to the tickets; it changes nothing in the ranking. The settings
are in priors.py (DECISION SURFACE).

    x   price, ``surface_points`` log-spaced points from 0.25x to 4x the
        product's price, clamped to $5 to $500
    y   reach, the same span around 1x: the expected promo impressions, or,
        for a creator with no audience, the warm contacts
    z   P(first sale) and expected revenue at each grid point

Each price point is one Monte Carlo run of ``surface_draws`` draws on the #1
ticket's own seed and random stream, with everything else held fixed. The
reach points reuse that run's draws (common random numbers): per draw,
expected sales are posts x H x m + outreach x H_warm (m scales the posts), or
posts x H + outreach x H_warm x m for a zero-audience creator. P(first sale)
is then exact for those draws, as in the engine, and expected revenue is the
price x the expected sales, capped at the call capacity for 1:1 calls.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Optional

import numpy as np

from .conversion import capped_poisson_mean, creator_multiplier
from .priors import DEFAULT_CONFIG, ModelConfig
from .profile import Profile
from .simulate import ProductSimulation, simulate_product


def _span(config: ModelConfig) -> np.ndarray:
    low, high = (float(v) for v in config.surface_span)
    return np.exp(np.linspace(np.log(low), np.log(high), int(config.surface_points)))


def _row(sim: ProductSimulation, multipliers: np.ndarray, scale_warm: bool, price: float) -> Dict[str, List[float]]:
    """P(first sale) and expected revenue at each reach multiplier, from one run's draws."""
    n = sim.creator_z.size if sim.creator_z is not None else sim.revenue.size
    post = sim.post_sales_rate if sim.post_sales_rate is not None else np.zeros(n)
    h = creator_multiplier(sim.creator_z, sim.creator_sigma) if sim.creator_z is not None else 1.0
    h_warm = creator_multiplier(sim.creator_z, sim.creator_sigma_warm) if sim.creator_z is not None else 1.0
    social = post * h
    warm = sim.outreach_expected_sales * h_warm
    p_sale, expected, expected_se = [], [], []
    for m in multipliers:
        rate = social + warm * m if scale_warm else social * m + warm
        sales = rate if sim.capacity is None else capped_poisson_mean(rate, sim.capacity)
        p_sale.append(round(float(1.0 - np.mean(np.exp(-rate))), 4))
        expected.append(round(float(price * np.mean(sales)), 2))
        # Standard error of that mean across draws (Poisson noise adds the mean itself to the variance).
        expected_se.append(round(float(price * np.sqrt((np.var(sales) + np.mean(sales)) / sales.size)), 2))
    return {"p_sale": p_sale, "expected": expected, "expected_se": expected_se}


def decision_surface(
    profile: Profile,
    top: ProductSimulation,
    config: ModelConfig = DEFAULT_CONFIG,
    seed: int = 0,
    run: str = "selection",
) -> Optional[Dict[str, Any]]:
    """The "surface" block for the #1 ticket, or None when it is infeasible or the surface is off.

    ``top`` is the simulation behind the #1 ticket, and ``run`` its random
    stream, so the current point matches the ticket within simulation noise.
    """
    if not config.surface or not top.feasible:
        return None
    draws = replace(config, n_draws=int(config.surface_draws))
    span = _span(config)
    low, high = (float(v) for v in config.surface_price_clamp)
    prices = [float(np.clip(top.price * s, low, high)) for s in span]
    scale_warm = top.reach_centre <= 0
    if scale_warm:
        y_label = "Warm contacts (x current)"
    else:
        y_label = "Promo impressions (x expected)"

    def simulate_at(price: float) -> ProductSimulation:
        product = replace(top.product, price=price)
        return simulate_product(profile, product, draws, seed, run=run, outreach_scale=top.outreach_scale)

    p_grid, e_grid = [], []
    rows = {price: _row(simulate_at(price), span, scale_warm, price) for price in sorted(set(prices))}
    # Rows are reach (y), columns are price (x): p_sale[i][j] is at y[i], x[j].
    for i in range(len(span)):
        p_grid.append([rows[price]["p_sale"][i] for price in prices])
        e_grid.append([rows[price]["expected"][i] for price in prices])
    current = _row(simulate_at(top.price), np.array([1.0]), scale_warm, top.price)
    return {
        "product": top.product.name,
        "x": {"label": "Price ($)", "values": [round(p, 2) for p in prices]},
        "y": {"label": y_label, "values": [round(float(m), 4) for m in span]},
        "p_sale": p_grid,
        "expected": e_grid,
        "current": {
            "x": round(top.price, 2),
            "y": 1.0,
            "p_sale": current["p_sale"][0],
            "expected": current["expected"][0],
            "expected_se": current["expected_se"][0],
        },
        "draws_per_point": int(config.surface_draws),
        "axis": "warm_contacts" if scale_warm else "promo_impressions",
        "note": "Rows are y (reach), columns are x (price): p_sale[i][j] is at y[i], x[j]. Everything else is held "
        "at the #1 ticket's inputs, on its own seed and random stream, %d draws per point. Reach scales the "
        "%s only." % (int(config.surface_draws), "warm contacts" if scale_warm else "promo impressions"),
    }
