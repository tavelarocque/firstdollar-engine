"""Experience weighting: the person's track record, scored per product.

Every experience entry j gets a score for every product p:

    E_jp = R_jp x S x f(t) x D(a) x V x O

    R  relevance of the entry to the product's topic (judged, stored in the profile)
    S  seniority from the O*NET Job Zone
    f  tenure, concave in years
    D  recency, 1.0 for a current role
    V  verification (claimed, linked, verified)
    O  outcome evidence, from the number of quantified outcomes

and the entries are combined with a saturating sum, E_p = 1 - exp(-sum_j E_jp).

E_p is one evidence item for the expertise and credibility factors. The other
is the interview score of the same factor, when the profile has one. Items are
combined by precision weighting with a weak prior (``combine_evidence``).

The two factors then move the product's fit score, by an amount that depends
on how much the format leans on expertise (coarse tiers):

    fit_after = fit + loading x shift x (factor - 0.5) / 0.5

The fit shrinkage runs after this step and stays the one deliberate shrink.
Sources and assumptions for every number are in priors.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import date
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .priors import DEFAULT_CONFIG, ModelConfig
from .profile import CandidateProduct, ExperienceEntry, Outcome, Profile, normalise_segment


def seniority(job_zone: float, config: ModelConfig = DEFAULT_CONFIG) -> float:
    """S = base + step x (job_zone - 1), with the job zone held inside 1 to 5."""
    zone = min(max(float(job_zone), 1.0), 5.0)
    return config.seniority_base + config.seniority_step * (zone - 1.0)


def tenure_factor(years: float, config: ModelConfig = DEFAULT_CONFIG) -> float:
    """f(t) = (1 - exp(-t / scale)) / (1 - exp(-cap / scale)), capped at 1."""
    years = max(float(years), 0.0)
    scale, cap = config.tenure_scale_years, config.tenure_cap_years
    return min(1.0, (1.0 - math.exp(-years / scale)) / (1.0 - math.exp(-cap / scale)))


def recency_factor(years_since: float, config: ModelConfig = DEFAULT_CONFIG) -> float:
    """D(a) = exp(-a x ln 2 / half-life). 1.0 for a current role."""
    return math.exp(-max(float(years_since), 0.0) * math.log(2.0) / config.recency_half_life_years)


def outcome_factor(n_outcomes: float, config: ModelConfig = DEFAULT_CONFIG) -> float:
    """O = min(cap, 1 + slope x ln(1 + n))."""
    return min(config.outcome_cap, 1.0 + config.outcome_slope * math.log1p(max(float(n_outcomes), 0.0)))


@dataclass(frozen=True)
class Career:
    """Consecutive or overlapping entries in the same field, merged into one.

    ``title`` is the latest role's title and ``roles`` lists every member,
    earliest first. ``tenure_years`` is the union of the members' years up to
    the as-of year, so overlaps count once and gaps not at all.
    """

    title: str
    roles: Tuple[str, ...]
    topic: str
    start_year: float
    end_year: Optional[float]
    tenure_years: float
    job_zone: int
    verification: str
    outcomes: Tuple[Outcome, ...]

    @property
    def outcome_count(self) -> float:
        """n, the number of quantified outcomes: the sum of their counts."""
        return float(sum(outcome.count for outcome in self.outcomes))


def _interval(entry: ExperienceEntry, as_of_year: float) -> Tuple[float, float]:
    """The entry's years as (start, end), with a current role ending at the as-of year."""
    end = as_of_year if entry.end_year is None else min(entry.end_year, as_of_year)
    return float(entry.start_year), max(float(end), float(entry.start_year))


def _union_years(intervals: Sequence[Tuple[float, float]]) -> float:
    """Total length of a set of year intervals, overlaps counted once."""
    total, current_start, current_end = 0.0, None, None
    for start, end in sorted(intervals):
        if current_end is None or start > current_end:
            if current_end is not None:
                total += current_end - current_start
            current_start, current_end = start, end
        else:
            current_end = max(current_end, end)
    if current_end is not None:
        total += current_end - current_start
    return total


def _pool_outcomes(entries: Sequence[ExperienceEntry]) -> Tuple[Outcome, ...]:
    """Outcomes of several entries. Counted outcomes with the same text add up."""
    pooled: List[Outcome] = []
    index: Dict[str, int] = {}
    for entry in entries:
        for outcome in entry.outcomes:
            key = " ".join(outcome.text.lower().split())
            if outcome.counted and key in index:
                old = pooled[index[key]]
                pooled[index[key]] = Outcome(text=old.text, count=old.count + outcome.count, counted=True)
            else:
                if outcome.counted:
                    index[key] = len(pooled)
                pooled.append(outcome)
    return tuple(pooled)


def _career(members: Sequence[ExperienceEntry], as_of_year: float, config: ModelConfig) -> Career:
    """Build one career from its member entries."""
    members = sorted(members, key=lambda e: e.start_year)
    latest = max(members, key=lambda e: (math.inf if e.end_year is None else e.end_year, e.start_year))
    current = any(e.end_year is None for e in members)
    best = max(members, key=lambda e: config.verification_weight[e.verification])
    return Career(
        title=latest.title,
        roles=tuple(e.title for e in members),
        topic=latest.topic,
        start_year=float(members[0].start_year),
        end_year=None if current else float(max(e.end_year for e in members)),
        tenure_years=_union_years([_interval(e, as_of_year) for e in members]),
        job_zone=latest.job_zone,
        verification=best.verification,
        outcomes=_pool_outcomes(members),
    )


def merge_careers(
    entries: Sequence[ExperienceEntry], as_of_year: float, config: ModelConfig = DEFAULT_CONFIG
) -> List[Career]:
    """Merge consecutive or overlapping entries with the same topic into careers.

    Two entries chain when the later one starts no more than
    ``career_merge_gap_years`` after the earlier one ends. Entries with no
    topic, or with merging switched off, stay careers of their own.
    """
    groups: Dict[str, List[ExperienceEntry]] = {}
    singles: List[List[ExperienceEntry]] = []
    for entry in entries:
        key = normalise_segment(entry.topic)
        if config.merge_careers and key:
            groups.setdefault(key, []).append(entry)
        else:
            singles.append([entry])
    chains: List[List[ExperienceEntry]] = list(singles)
    for members in groups.values():
        members = sorted(members, key=lambda e: e.start_year)
        chain = [members[0]]
        chain_end = _interval(members[0], as_of_year)[1]
        for entry in members[1:]:
            start, end = _interval(entry, as_of_year)
            if start <= chain_end + config.career_merge_gap_years:
                chain.append(entry)
                chain_end = max(chain_end, end)
            else:
                chains.append(chain)
                chain, chain_end = [entry], end
        chains.append(chain)
    order = {entry.title: i for i, entry in enumerate(entries)}
    chains.sort(key=lambda chain: min(order[e.title] for e in chain))
    return [_career(chain, as_of_year, config) for chain in chains]


@dataclass(frozen=True)
class EntryScore:
    """One career (or one entry) scored for one product, with every component.

    ``roles`` lists the entries behind it. For an individual entry shown for
    transparency, ``counted_in`` names the career it is counted under.
    """

    title: str
    roles: Tuple[str, ...]
    relevance_level: str
    relevance_reason: str
    relevance_judged: bool
    relevance: float
    seniority: float
    tenure_years: float
    tenure: float
    years_since: float
    recency: float
    verification_level: str
    verification: float
    sd: float
    outcomes: Tuple[str, ...]
    outcome_count: float
    outcome: float
    score: float
    counted_in: Optional[str] = None


def _relevance(product: CandidateProduct, roles: Sequence[str], config: ModelConfig) -> Tuple[str, str, bool]:
    """The best judged relevance among the roles, with its reason."""
    best = None
    for role in roles:
        judgement = product.experience_relevance.get(normalise_segment(role))
        if judgement is None:
            continue
        if best is None or config.experience_relevance[judgement.level] > config.experience_relevance[best.level]:
            best = judgement
    if best is None:
        return config.experience_relevance_default, "Not judged for this product.", False
    return best.level, best.reason, True


def score_career(
    career: Career,
    product: CandidateProduct,
    as_of_year: float,
    config: ModelConfig = DEFAULT_CONFIG,
    counted_in: Optional[str] = None,
) -> EntryScore:
    """E for one career (or a single entry) and one product."""
    level, reason, judged = _relevance(product, career.roles, config)
    years_since = 0.0 if career.end_year is None else max(as_of_year - career.end_year, 0.0)
    parts = (
        config.experience_relevance[level],
        seniority(career.job_zone, config),
        tenure_factor(career.tenure_years, config),
        recency_factor(years_since, config),
        config.verification_weight[career.verification],
        outcome_factor(career.outcome_count, config),
    )
    score = 1.0
    for part in parts:
        score *= part
    return EntryScore(
        title=career.title,
        roles=career.roles,
        relevance_level=level,
        relevance_reason=reason,
        relevance_judged=judged,
        relevance=parts[0],
        seniority=parts[1],
        tenure_years=career.tenure_years,
        tenure=parts[2],
        years_since=years_since,
        recency=parts[3],
        verification_level=career.verification,
        verification=parts[4],
        sd=config.verification_sd[career.verification],
        outcomes=tuple(str(o) for o in career.outcomes),
        outcome_count=career.outcome_count,
        outcome=parts[5],
        score=score,
        counted_in=counted_in,
    )


def score_entry(
    entry: ExperienceEntry,
    product: CandidateProduct,
    as_of_year: float,
    config: ModelConfig = DEFAULT_CONFIG,
    counted_in: Optional[str] = None,
) -> EntryScore:
    """E for one entry on its own: a career of one."""
    return score_career(_career([entry], as_of_year, config), product, as_of_year, config, counted_in)


@dataclass(frozen=True)
class EvidenceItem:
    """One piece of evidence for a factor: a value x with a standard deviation.

    ``r`` is how relevant or reliable the item is for the factor (0 to 1) and
    ``decay`` how much its age discounts it (0 to 1). Items that share a
    ``group`` come from the same underlying data and count once.
    """

    label: str
    x: float
    sigma: float
    r: float = 1.0
    decay: float = 1.0
    group: Optional[str] = None


def group_evidence(items: Sequence[EvidenceItem]) -> List[EvidenceItem]:
    """Merge items that share a group into one item.

    Several metrics computed from the same posts are not independent, so they
    must not each add precision. The merged item takes the mean value and the
    mean sigma of its members (averaging does not shrink the sigma) and the
    largest r and decay among them.
    """
    merged: List[EvidenceItem] = []
    groups: Dict[str, List[EvidenceItem]] = {}
    for item in items:
        if item.group is None:
            merged.append(item)
        else:
            groups.setdefault(item.group, []).append(item)
    for name, members in groups.items():
        n = len(members)
        merged.append(
            EvidenceItem(
                label=name,
                x=sum(m.x for m in members) / n,
                sigma=sum(m.sigma for m in members) / n,
                r=max(m.r for m in members),
                decay=max(m.decay for m in members),
                group=name,
            )
        )
    return merged


def combine_evidence(
    items: Sequence[EvidenceItem], config: ModelConfig = DEFAULT_CONFIG
) -> Tuple[float, float]:
    """Precision-weighted factor score and its standard deviation.

    w_i = r_i x decay_i / sigma_i^2
    score = (mu0 / tau0^2 + sum w_i x_i) / (1 / tau0^2 + sum w_i)
    sd = (1 / tau0^2 + sum w_i) ^ (-1/2)

    Correlated items are grouped first. With no items the result is the prior.
    """
    mu0, tau0 = config.factor_prior_mean, config.factor_prior_sd
    precision = 1.0 / tau0**2
    weighted = mu0 * precision
    for item in group_evidence(items):
        if item.sigma <= 0:
            continue
        weight = item.r * item.decay / item.sigma**2
        precision += weight
        weighted += weight * item.x
    return weighted / precision, precision**-0.5


@dataclass(frozen=True)
class ProductExperience:
    """Experience evidence for one product and what it does to the fit score.

    ``careers`` are the merged units that count. ``entries`` are the
    individual entries scored on their own, for transparency only.
    """

    product: str
    careers: Tuple[EntryScore, ...]
    entries: Tuple[EntryScore, ...]
    score: float
    sd: float
    loading: float
    expertise: Tuple[float, float]
    credibility: Tuple[float, float]
    factor: float
    fit_before: float
    fit_after: float
    applied: bool

    @property
    def top_careers(self) -> List[EntryScore]:
        """Careers by contribution, largest first."""
        return sorted(self.careers, key=lambda e: -e.score)


def _interview_item(profile: Profile, name: str) -> Optional[EvidenceItem]:
    """The interview score of a factor as an evidence item, if the profile has one."""
    factors = profile.factors
    if not isinstance(factors, dict) or not isinstance(factors.get(name), dict):
        return None
    mean, sd = factors[name].get("mean"), factors[name].get("sd")
    if not isinstance(mean, (int, float)) or isinstance(mean, bool) or not 0 <= mean <= 1:
        return None
    if not isinstance(sd, (int, float)) or isinstance(sd, bool) or sd <= 0:
        sd = DEFAULT_CONFIG.fit_sd_default
    return EvidenceItem(label="interview score for " + name, x=float(mean), sigma=float(sd))


def as_of_year(profile: Profile) -> float:
    """The year tenure and recency are counted to: the profile's ``as_of``, else this year."""
    return float(profile.as_of_year) if profile.as_of_year is not None else float(date.today().year)


def product_experience(
    profile: Profile, product: CandidateProduct, config: ModelConfig = DEFAULT_CONFIG
) -> ProductExperience:
    """Score the profile's experience for one product and adjust its fit."""
    year = as_of_year(profile)
    merged = merge_careers(profile.experience, year, config)
    careers = tuple(score_career(career, product, year, config) for career in merged)
    home = {role: career.title for career in merged for role in career.roles}
    entries = tuple(
        score_entry(entry, product, year, config, counted_in=home[entry.title])
        for entry in profile.experience
    )
    total = sum(career.score for career in careers)
    score = 1.0 - math.exp(-total)
    # The item's sd: the careers' verification sds, weighted by contribution.
    sd = (
        sum(career.score * career.sd for career in careers) / total
        if total > 0
        else max(config.verification_sd.values())
    )
    applied = bool(config.experience and careers)
    loading = float(config.expertise_loading.get(product.type, 0.0))
    scores = {}
    for name in ("expertise_depth", "credibility"):
        items = [EvidenceItem(label="experience", x=score, sigma=sd)] if careers else []
        interview = _interview_item(profile, name)
        if interview is not None:
            items.append(interview)
        scores[name] = combine_evidence(items, config)
    factor = 0.5 * (scores["expertise_depth"][0] + scores["credibility"][0])
    fit_after = product.fit_score
    if applied:
        shift = loading * config.experience_fit_shift * (factor - 0.5) / 0.5
        fit_after = min(max(product.fit_score + shift, 0.0), 1.0)
    return ProductExperience(
        product=product.name,
        careers=careers,
        entries=entries,
        score=score,
        sd=sd,
        loading=loading,
        expertise=scores["expertise_depth"],
        credibility=scores["credibility"],
        factor=factor,
        fit_before=product.fit_score,
        fit_after=fit_after,
        applied=applied,
    )


def experience_fit_after(profile: Profile, config: ModelConfig = DEFAULT_CONFIG) -> Dict[str, float]:
    """Each candidate's experience-adjusted fit score, and nothing else.

    The same result as ``product_experience(...).fit_after``, built with the
    same helpers but without the per-entry transparency detail, and with the
    careers merged once for all products. The rank stability check calls it
    thousands of times.
    """
    year = as_of_year(profile)
    merged = merge_careers(profile.experience, year, config)
    out: Dict[str, float] = {}
    for product in profile.candidates:
        if not (config.experience and merged):
            out[product.name] = product.fit_score
            continue
        total = 0.0
        weighted_sd = 0.0
        for career in merged:
            level, _, _ = _relevance(product, career.roles, config)
            years_since = 0.0 if career.end_year is None else max(year - career.end_year, 0.0)
            score = (
                config.experience_relevance[level]
                * seniority(career.job_zone, config)
                * tenure_factor(career.tenure_years, config)
                * recency_factor(years_since, config)
                * config.verification_weight[career.verification]
                * outcome_factor(career.outcome_count, config)
            )
            total += score
            weighted_sd += score * config.verification_sd[career.verification]
        experience = 1.0 - math.exp(-total)
        sd = weighted_sd / total if total > 0 else max(config.verification_sd.values())
        factor = 0.0
        for name in ("expertise_depth", "credibility"):
            items = [EvidenceItem(label="experience", x=experience, sigma=sd)]
            interview = _interview_item(profile, name)
            if interview is not None:
                items.append(interview)
            factor += 0.5 * combine_evidence(items, config)[0]
        loading = float(config.expertise_loading.get(product.type, 0.0))
        shift = loading * config.experience_fit_shift * (factor - 0.5) / 0.5
        out[product.name] = min(max(product.fit_score + shift, 0.0), 1.0)
    return out


def experience_adjusted(
    profile: Profile, config: ModelConfig = DEFAULT_CONFIG
) -> Tuple[List[CandidateProduct], Dict[str, ProductExperience]]:
    """The candidates with experience-adjusted fit scores, and the detail per product."""
    detail = {c.name: product_experience(profile, c, config) for c in profile.candidates}
    adjusted = [replace(c, fit_score=detail[c.name].fit_after) for c in profile.candidates]
    return adjusted, detail


def _spread(values: Sequence[float]) -> Optional[float]:
    """Sample standard deviation, or None with fewer than two values."""
    n = len(values)
    if n < 2:
        return None
    mean = sum(values) / n
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))


FIT_SPREAD_FINAL_WARNING = (
    "Judged fit scores are too uncertain to separate products much; ranking is driven mainly by "
    "format, price, segment and budget."
)


def fit_spread(
    judged: Sequence[float],
    after_experience: Sequence[float],
    after_shrinkage: Sequence[float],
    config: ModelConfig = DEFAULT_CONFIG,
) -> Dict[str, Any]:
    """Spread of fit scores across the products at each stage, with warnings.

    Two checks against ``fit_spread_warning`` (0.05):

    - the final spread, after the fit shrinkage. Below it, the fit scores
      barely move the ranking (``warning``, worded for the report);
    - the experience step on its own. If it flattened products that were
      apart, the shrinkage after it would be a second shrink
      (``experience_warning``).
    """
    before, after, final = _spread(judged), _spread(after_experience), _spread(after_shrinkage)
    threshold = config.fit_spread_warning
    collapsed = after is not None and before is not None and after < threshold <= before
    experience_warning = None
    if collapsed:
        experience_warning = (
            "The spread of fit scores across products fell from %.3f to %.3f after the experience "
            "step, below %.2f: the products are being flattened before the fit shrinkage runs."
            % (before, after, threshold)
        )
    final_low = final is not None and final < threshold
    return {
        "judged": before,
        "after_experience": after,
        "after_shrinkage": final,
        "threshold": threshold,
        "final_below_threshold": bool(final_low),
        "collapsed": bool(collapsed),
        "warning": FIT_SPREAD_FINAL_WARNING if final_low else None,
        "experience_warning": experience_warning,
    }
