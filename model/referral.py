"""The referral chain: contacts who opted in, and the people they reshare to.

Runs only when ``warm_network.referral.enabled``; otherwise the engine never
calls it and the output's "referral" key is null. It has its own random
stream family (REFERRAL_RUN), so the main run's draws are untouched, and it
never changes the ranking: it is reported in its own block.

Hop 1 is the creator's own messages to the ``opted_in_contacts``. They are
contacts the warm channel already counts, so hop-1 buyers are part of each
ticket's existing warm sales; the chain adds the buyers from hop 2 on.

Each opened recipient reshares with probability s to k people (the fanout),
who open with probability o, so the branching factor is r = s x k x o. In
each Monte Carlo draw i:

    S_1 = opted-in contacts,          O_1 ~ Binomial(S_1, o_i)
    S_h ~ Poisson(s_i x k x O_{h-1}), O_h ~ Binomial(S_h, o_i)   (h = 2 .. 6)

so each opened recipient has Poisson offspring with mean r_i among the next
hop's openers. s_i and o_i are drawn from Beta priors worth
REFERRAL_PRIOR_RECIPIENTS pseudo-recipients at the central values, updated by
any ``referral_observed`` (reshared of opened, opened of sent).

Purchases: the hop-1 rate per recipient is the ticket's warm outreach rate
per contact (its outreach sales over the reachable contacts, so the tie
weights and the product's scale carry over); hop h buys at that rate x
d^(h - 1). Buyers at hop h ~ Poisson(S_h x rate_h x H_warm_i), with H_warm
the ticket's own creator draw for the warm channel. Observed purchases
update each hop's rate with a Beta worth the same pseudo-recipients, as a
multiplier on the prior rate; hops beyond the observed ones keep the deepest
observed hop's multiplier.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .conversion import creator_multiplier
from .priors import DEFAULT_CONFIG, ModelConfig
from .profile import Profile, Referral
from .simulate import ProductSimulation, stream

REFERRAL_RUN = "referral"


def _beta(alpha: float, beta: float, n: int, seed: int, label: str) -> np.ndarray:
    a = stream(seed, REFERRAL_RUN, label + "-a").standard_gamma(max(alpha, 0.0), size=n)
    b = stream(seed, REFERRAL_RUN, label + "-b").standard_gamma(max(beta, 0.0), size=n)
    total = a + b
    return np.divide(a, total, out=np.zeros(n), where=total > 0)


def parameter_draws(referral: Referral, config: ModelConfig, seed: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Draws of the reshare probability s and the open rate o, with their Beta parameters."""
    n = int(config.n_draws)
    m = float(config.referral_prior_recipients)
    s0, o0 = float(config.referral_reshare_p), float(config.referral_open_rate)
    hops = referral.observed or []
    s_a = m * s0 + sum(h.reshared for h in hops)
    s_b = m * (1.0 - s0) + sum(h.opened - h.reshared for h in hops)
    o_a = m * o0 + sum(h.opened for h in hops)
    o_b = m * (1.0 - o0) + sum(h.sent - h.opened for h in hops)
    s = _beta(s_a, s_b, n, seed, "reshare")
    o = _beta(o_a, o_b, n, seed, "open")
    return s, o, {"reshare": (s_a, s_b), "open": (o_a, o_b)}


def chain(opted_in: int, s: np.ndarray, o: np.ndarray, config: ModelConfig, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Recipients S and openers O per hop, shape (depth, draws): the branching process."""
    depth = int(config.referral_max_depth)
    k = float(config.referral_fanout)
    n = s.size
    recipients = np.zeros((depth, n))
    opened = np.zeros((depth, n))
    recipients[0] = float(opted_in)
    opened[0] = stream(seed, REFERRAL_RUN, "opened", "1").binomial(int(opted_in), o)
    for h in range(1, depth):
        recipients[h] = stream(seed, REFERRAL_RUN, "recipients", str(h + 1)).poisson(s * k * opened[h - 1])
        opened[h] = stream(seed, REFERRAL_RUN, "opened", str(h + 1)).binomial(recipients[h].astype(np.int64), o)
    return recipients, opened


def _rate_multipliers(referral: Referral, reference_rate: float, config: ModelConfig) -> Tuple[List[float], List[Dict[str, Any]]]:
    """Per-hop multipliers on the prior purchase rate from observed purchases, and the observed rows."""
    depth = int(config.referral_max_depth)
    m = float(config.referral_prior_recipients)
    d = float(config.referral_hop_decay)
    multipliers = [1.0] * depth
    rows = []
    last = 1.0
    for h in range(depth):
        prior = min(reference_rate * d ** h, 1.0)
        observed = next((x for x in (referral.observed or []) if x.hop == h + 1), None)
        if observed is not None:
            posterior = (m * prior + observed.bought) / (m + observed.sent)
            last = posterior / prior if prior > 0 else 1.0
            rows.append({
                "hop": observed.hop,
                "sent": observed.sent,
                "opened": observed.opened,
                "bought": observed.bought,
                "reshared": observed.reshared,
                "purchase_rate_mean": round(posterior, 4),
            })
        multipliers[h] = last
    return multipliers, rows


def hop_rates(sim: ProductSimulation, reachable: float, multipliers: List[float], config: ModelConfig) -> np.ndarray:
    """Purchase rate per recipient at each hop for one ticket."""
    q1 = sim.outreach_expected_sales / reachable if reachable > 0 else 0.0
    d = float(config.referral_hop_decay)
    return np.array([min(q1 * d ** h * multipliers[h], 1.0) for h in range(len(multipliers))])


def _warm_h(sim: ProductSimulation) -> np.ndarray:
    return creator_multiplier(sim.creator_z, sim.creator_sigma_warm)


def chances(sim: ProductSimulation, extra: np.ndarray) -> Tuple[float, float]:
    """(without, with): P(at least one sale) with the Poisson step integrated, as the ticket's p_sale is.

    ``extra`` is each draw's expected buyers from hop 2 on.
    """
    if not sim.feasible or sim.post_sales_rate is None:
        return 0.0, 0.0
    h = creator_multiplier(sim.creator_z, sim.creator_sigma)
    expected = sim.post_sales_rate * h + sim.outreach_expected_sales * _warm_h(sim)
    return float(1.0 - np.mean(np.exp(-expected))), float(1.0 - np.mean(np.exp(-(expected + extra))))


def _summary(x: np.ndarray, digits: int = 4) -> Dict[str, float]:
    p10, p90 = np.quantile(x, [0.1, 0.9])
    return {"mean": round(float(np.mean(x)), digits), "p10": round(float(p10), digits), "p90": round(float(p90), digits)}


def referral_block(
    profile: Profile,
    sims: List[ProductSimulation],
    config: ModelConfig = DEFAULT_CONFIG,
    seed: int = 0,
    reference: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """The "referral" block, or None unless the warm network has referral enabled.

    ``sims`` are the simulations the tickets show, in ticket order.
    ``reference`` names the product whose chain ``by_hop`` shows and whose
    rate the observed purchases are compared with (default: the #1 ticket).
    """
    network = profile.warm_network
    if network is None or network.referral is None or not network.referral.enabled or not sims:
        return None
    referral = network.referral
    reachable = float(network.reachable_contacts) if config.warm_network else 0.0
    k = float(config.referral_fanout)
    s, o, _ = parameter_draws(referral, config, seed)
    r = s * k * o
    recipients, _opened = chain(referral.opted_in_contacts, s, o, config, seed)
    by_name = {sim.product.name: sim for sim in sims}
    ref_sim = by_name.get(reference) if reference else None
    ref_sim = ref_sim or next((sim for sim in sims if sim.feasible), sims[0])
    ref_q1 = ref_sim.outreach_expected_sales / reachable if reachable > 0 else 0.0
    multipliers, observed_rows = _rate_multipliers(referral, ref_q1, config)

    by_hop = []
    rates = hop_rates(ref_sim, reachable, multipliers, config)
    h_warm = _warm_h(ref_sim) if ref_sim.feasible else np.zeros(s.size)
    for h in range(recipients.shape[0]):
        expected = recipients[h] * rates[h] * h_warm
        buyers = stream(seed, REFERRAL_RUN, "buyers", str(h + 1)).poisson(expected)
        rp10, rp90 = np.quantile(recipients[h], [0.1, 0.9])
        bp10, bp90 = np.quantile(buyers, [0.1, 0.9])
        by_hop.append({
            "hop": h + 1,
            "recipients": round(float(recipients[h].mean()), 3),
            "buyers": round(float(expected.mean()), 4),
            "recipients_p10": float(rp10),
            "recipients_p90": float(rp90),
            "buyers_p10": float(bp10),
            "buyers_p90": float(bp90),
        })
    extra_buyers = sum(row["buyers"] for row in by_hop[1:])
    drops = next((row["hop"] for row in by_hop if row["recipients"] < 1), None)

    per_ticket = []
    for sim in sims:
        if sim.feasible and sim.post_sales_rate is not None:
            extra = (recipients[1:] * hop_rates(sim, reachable, multipliers, config)[1:, None]).sum(axis=0) * _warm_h(sim)
        else:
            extra = np.zeros(s.size)
        without, with_chain = chances(sim, extra)
        per_ticket.append({
            "name": sim.product.name,
            "p_first_sale_without": round(without, 4),
            "p_first_sale_with": round(with_chain, 4),
        })

    observed = None
    if referral.observed:
        observed = {
            "reshare_p": _summary(s),
            "open_rate": _summary(o),
            "by_hop": observed_rows,
        }
    r_low, r_high = np.quantile(r, [0.1, 0.9])
    return {
        "r": round(float(r.mean()), 4),
        "r_interval": [round(float(r_low), 4), round(float(r_high), 4)],
        "by_hop": by_hop,
        "extra_buyers": round(extra_buyers, 4),
        "per_ticket": per_ticket,
        "drops_off_at_hop": drops,
        "observed": observed,
        "assumptions": [
            "Hop 1 is your own messages to the %d contacts who opted in; its buyers are already in each "
            "ticket's warm sales, so the chain adds only the buyers from hop 2 on (%s)." % (
                referral.opted_in_contacts, ref_sim.product.name),
            "Each opened recipient reshares with probability %g to %g people, who open with probability %g: "
            "r = %g at those values (SOURCED: Leskovec, Adamic and Huberman 2007; Gershon and Jiang 2024; "
            "Jagatic et al. 2007). Below 1, chains die out: most stop at the first hop, as in Goel, Watts "
            "and Goldstein 2012." % (
                config.referral_reshare_p, k, config.referral_open_rate,
                float(config.referral_reshare_p) * k * float(config.referral_open_rate)),
            "The purchase rate halves with each hop (x%g per hop, ASSUMPTION by analogy with Christakis and "
            "Fowler 2008), starting from the warm outreach rate. The chain never changes the ranking."
            % config.referral_hop_decay,
            "The reshare and open probabilities are Beta priors worth %g recipients each%s; the chain is "
            "simulated to hop %d." % (
                config.referral_prior_recipients,
                ", updated by the observed hops" if referral.observed else "",
                int(config.referral_max_depth)),
        ],
    }
