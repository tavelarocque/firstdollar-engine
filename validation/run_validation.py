"""Validation of the engine's reach assumption against public data.

Test B (headline): views per subscriber against audience size, YouNiverse
(EPFL, ICWSM 2021), English YouTube channels, calendar year 2019.
Test A (secondary): list price against enrolment, Udemy courses.

Usage:
    python run_validation.py [--data DIR] [--out DIR]

Reads the datasets from validation/data/ (never committed) and writes
results.json and reach_check.svg next to this file. numpy and pandas only;
the chart is a hand-written SVG. The engine in ../model is imported read-only.

Channel names are never read: only channel IDs, categories and counts.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from model import priors  # noqa: E402  (read-only import of the engine)
from model.conversion import typical_views_per_post  # noqa: E402

YEAR = "2019"
CHUNK_ROWS = 2_000_000
TS_COLUMNS = ["channel", "category", "datetime", "delta_views", "subs", "delta_videos"]

# Subscriber bins, matched to the engine's Stan tiers where possible. The
# engine's top tier is "100K+"; it is split here at 1M to show the open end.
BINS: List[Tuple[str, float, float]] = [
    ("Under 1K", 0.0, 1e3),
    ("1K to 10K", 1e3, 1e4),
    ("10K to 100K", 1e4, 1e5),
    ("100K to 1M", 1e5, 1e6),
    ("1M+", 1e6, math.inf),
]
MIN_CHANNELS_PER_BIN = 30
MIN_CHANNELS_PER_CATEGORY = 100
MIN_WEEKS = 26  # a channel must be present for at least half of 2019

UDEMY_NOTE = (
    "Udemy's price field is the list price, not the selling price. Udemy runs "
    "near-permanent discounts, so most buyers pay far less than list and the "
    "gap grows with list price. A flat or positive slope is therefore expected "
    "and does not by itself refute the engine's price multiplier."
)


# ---------------------------------------------------------------------------
# Engine side (read-only)
# ---------------------------------------------------------------------------

def engine_views_per_follower(followers: np.ndarray) -> np.ndarray:
    """Engine's typical views per post per follower, read from the engine's
    typical_views_per_post() (the reach its conversion is calibrated against)."""
    f = np.asarray(followers, dtype=float)
    return typical_views_per_post(f, priors.DEFAULT_CONFIG) / f


def engine_calibration_view_rate() -> Dict[str, float]:
    """The median views-per-post-per-follower used by the calibration
    population, by tier (drawn only where it differs from the main curve)."""
    return dict(priors.CALIBRATION_VIEW_RATE)


def _engine_slope_between(lo: float, hi: float) -> float:
    """Slope of log(views per post) on log(followers) between two sizes."""
    v = engine_views_per_follower(np.array([lo, hi])) * np.array([lo, hi])
    return float((math.log(v[1]) - math.log(v[0])) / (math.log(hi) - math.log(lo)))


def engine_slopes() -> Dict[str, float]:
    """Slope of log(views per post) on log(followers) implied by the engine,
    measured on its curve (not hard-coded), between tier midpoints and above."""
    mids = priors.TIER_LOG10_MIDPOINTS
    keys = [t[0] for t in priors.TIERS]
    out = {}
    for a, b in zip(keys[:-1], keys[1:]):
        out["{} to {}".format(a, b)] = _engine_slope_between(10 ** mids[a], 10 ** mids[b])
    out["across all midpoints (316 to 316K)"] = _engine_slope_between(10 ** mids[keys[0]], 10 ** mids[keys[-1]])
    out["316K to 31.6M"] = _engine_slope_between(10 ** mids[keys[-1]], 10 ** (mids[keys[-1]] + 2))
    return out


# ---------------------------------------------------------------------------
# Test B: YouNiverse
# ---------------------------------------------------------------------------

def load_channel_year(ts_path: Path) -> pd.DataFrame:
    """Aggregate the 2019 weekly rows to one row per channel, in chunks."""
    parts = []
    reader = pd.read_csv(
        ts_path,
        sep="\t",
        usecols=TS_COLUMNS,
        dtype={"channel": str, "category": str, "datetime": str},
        chunksize=CHUNK_ROWS,
        compression="gzip",
    )
    for chunk in reader:
        chunk = chunk[chunk["datetime"].str.startswith(YEAR)]
        if chunk.empty:
            continue
        g = chunk.groupby("channel", sort=False).agg(
            category=("category", "first"),
            views=("delta_views", "sum"),
            videos=("delta_videos", "sum"),
            subs_sum=("subs", "sum"),
            weeks=("subs", "size"),
        )
        parts.append(g)
    allp = pd.concat(parts)
    agg = allp.groupby(level=0).agg(
        category=("category", "first"),
        views=("views", "sum"),
        videos=("videos", "sum"),
        subs_sum=("subs_sum", "sum"),
        weeks=("weeks", "sum"),
    )
    agg["subs"] = agg["subs_sum"] / agg["weeks"]
    return agg.drop(columns="subs_sum")


def per_channel_metric(agg: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Views per new video (2019 views / 2019 uploads), per subscriber."""
    counts = {"channels_with_2019_rows": int(len(agg))}
    d = agg[agg["weeks"] >= MIN_WEEKS]
    counts["after_min_weeks"] = int(len(d))
    d = d[d["videos"] > 0]
    counts["after_dropping_no_uploads"] = int(len(d))
    d = d[(d["views"] > 0) & (d["subs"] > 0)]
    counts["after_dropping_nonpositive_views_or_subs"] = int(len(d))
    d = d.copy()
    d["views_per_video"] = d["views"] / d["videos"]
    d["vpv_per_sub"] = d["views_per_video"] / d["subs"]
    return d, counts


def ols(y: np.ndarray, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """OLS coefficients and HC1 robust standard errors."""
    n, k = X.shape
    # numpy 2.0 on macOS Accelerate raises false floating-point warnings in
    # matmul on clean data; silence them and check the result is finite.
    with np.errstate(all="ignore"):
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        xtx_inv = np.linalg.pinv(X.T @ X)
        meat = (X * resid[:, None] ** 2).T @ X
        cov = xtx_inv @ meat @ xtx_inv * n / max(n - k, 1)
        se = np.sqrt(np.diag(cov))
    if not (np.all(np.isfinite(beta)) and np.all(np.isfinite(se))):
        raise FloatingPointError("OLS produced non-finite values")
    return beta, se


def fit_slope(subs: np.ndarray, vpv: np.ndarray) -> Dict[str, float]:
    x = np.log(subs)
    y = np.log(vpv)
    X = np.column_stack([np.ones_like(x), x])
    beta, se = ols(y, X)
    with np.errstate(all="ignore"):
        r2 = 1.0 - np.sum((y - X @ beta) ** 2) / np.sum((y - y.mean()) ** 2)
    return {
        "a": float(beta[0]),
        "b": float(beta[1]),
        "b_se_hc1": float(se[1]),
        "b_ci95": [float(beta[1] - 1.96 * se[1]), float(beta[1] + 1.96 * se[1])],
        "r2": float(r2),
        "n": int(len(x)),
    }


def bin_table(d: pd.DataFrame) -> List[Dict]:
    rows = []
    for label, lo, hi in BINS:
        s = d[(d["subs"] >= lo) & (d["subs"] < hi)]
        row: Dict = {"bin": label, "min_subs": lo, "max_subs": None if math.isinf(hi) else hi, "n": int(len(s))}
        if len(s) >= MIN_CHANNELS_PER_BIN:
            v = s["vpv_per_sub"].to_numpy()
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            med_subs = float(np.median(s["subs"]))
            eng = float(engine_views_per_follower(np.array([med_subs]))[0])
            row.update(
                {
                    "median_subs": med_subs,
                    "views_per_sub_median": float(med),
                    "views_per_sub_q1": float(q1),
                    "views_per_sub_q3": float(q3),
                    "engine_views_per_follower_at_median_subs": eng,
                    "engine_inside_iqr": bool(q1 <= eng <= q3),
                    "engine_over_real_median": float(eng / med),
                }
            )
        else:
            row["note"] = "fewer than {} channels: YouNiverse only samples channels with 10K+ subscribers".format(
                MIN_CHANNELS_PER_BIN
            )
        rows.append(row)
    return rows


# Size ranges for the piecewise check, cut at the engine's tier midpoints
# (32K and 316K). An engine with tier-pinned reach can bend at these points.
SEGMENTS: List[Tuple[str, float, float]] = [
    ("10K to 32K", 1e4, 10 ** 4.5),
    ("32K to 316K", 10 ** 4.5, 10 ** 5.5),
    ("above 316K", 10 ** 5.5, math.inf),
]


def piecewise_slopes(d: pd.DataFrame) -> List[Dict]:
    """Real slope inside each segment of the engine's curve, next to the engine's."""
    rows = []
    for label, lo, hi in SEGMENTS:
        s = d[(d["subs"] >= lo) & (d["subs"] < hi)]
        f = fit_slope(s["subs"].to_numpy(), s["views_per_video"].to_numpy())
        rows.append({"segment": label, "n": f["n"], "real_b": f["b"], "real_b_ci95": f["b_ci95"],
                     "engine_b": engine_slope_on_sample(s["subs"].to_numpy())})
    return rows


def engine_slope_on_sample(subs: np.ndarray) -> float:
    """Slope the engine's curve would show if fitted on the same channels."""
    per_post = engine_views_per_follower(subs) * subs
    return fit_slope(subs, per_post)["b"]


def by_category(d: pd.DataFrame) -> Dict:
    rows = []
    for cat, s in d.groupby("category"):
        if len(s) < MIN_CHANNELS_PER_CATEGORY:
            continue
        f = fit_slope(s["subs"].to_numpy(), s["views_per_video"].to_numpy())
        rows.append({"category": cat, "n": f["n"], "b": f["b"], "b_ci95": f["b_ci95"],
                     "median_views_per_sub": float(s["vpv_per_sub"].median())})
    rows.sort(key=lambda r: r["b"])
    bs = np.array([r["b"] for r in rows])
    meds = np.array([r["median_views_per_sub"] for r in rows])
    return {
        "min_channels_per_category": MIN_CHANNELS_PER_CATEGORY,
        "categories": rows,
        "b_min": float(bs.min()),
        "b_max": float(bs.max()),
        "b_sd": float(bs.std(ddof=1)),
        "b_iqr": [float(np.percentile(bs, 25)), float(np.percentile(bs, 75))],
        "median_views_per_sub_range": [float(meds.min()), float(meds.max())],
    }


# ---------------------------------------------------------------------------
# Test A: Udemy
# ---------------------------------------------------------------------------

def udemy_test(csv_path: Path) -> Dict:
    df = pd.read_csv(csv_path)
    df = df.drop_duplicates("course_id")
    df["is_paid"] = df["is_paid"].astype(str).str.lower().isin(["true", "1"])
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["year"] = df["published_timestamp"].astype(str).str[:4]

    out: Dict = {"n_courses": int(len(df)), "note": UDEMY_NOTE}

    free = df[~df["is_paid"]]
    paid = df[df["is_paid"] & (df["price"] > 0)]
    out["free_to_paid_median_subscriber_ratio"] = {
        "all": float(free["num_subscribers"].median() / paid["num_subscribers"].median()),
        "n_free": int(len(free)),
        "n_paid": int(len(paid)),
        "by_subject": {
            subj: float(
                free.loc[free["subject"] == subj, "num_subscribers"].median()
                / paid.loc[paid["subject"] == subj, "num_subscribers"].median()
            )
            for subj in sorted(df["subject"].unique())
        },
    }

    p = paid[paid["content_duration"] > 0].copy()
    p["ly"] = np.log(p["num_subscribers"] + 1.0)
    p["lp"] = np.log(p["price"])
    p["ld"] = np.log(p["content_duration"])

    def design(s: pd.DataFrame, subject_fe: bool) -> Tuple[np.ndarray, np.ndarray]:
        cols = [np.ones(len(s)), s["lp"].to_numpy(), s["ld"].to_numpy()]
        dummies = [pd.get_dummies(s["level"], drop_first=True), pd.get_dummies(s["year"], drop_first=True)]
        if subject_fe:
            dummies.append(pd.get_dummies(s["subject"], drop_first=True))
        X = np.column_stack(cols + [dm.to_numpy(dtype=float) for dm in dummies])
        return s["ly"].to_numpy(), X

    per_subject = []
    for subj, s in p.groupby("subject"):
        y, X = design(s, subject_fe=False)
        beta, se = ols(y, X)
        per_subject.append({
            "subject": subj, "n": int(len(s)), "elasticity": float(beta[1]),
            "ci95": [float(beta[1] - 1.96 * se[1]), float(beta[1] + 1.96 * se[1])],
        })
    y, X = design(p, subject_fe=True)
    beta, se = ols(y, X)
    out["paid_price_elasticity"] = {
        "model": "log(num_subscribers+1) ~ log(price) + log(content_duration) + level + publication year, HC1 SEs",
        "pooled_with_subject_fixed_effects": {
            "n": int(len(p)), "elasticity": float(beta[1]),
            "ci95": [float(beta[1] - 1.96 * se[1]), float(beta[1] + 1.96 * se[1])],
        },
        "within_subject": per_subject,
        "engine_price_elasticity_of_conversion": -priors.PRICE_ELASTICITY,
    }
    return out


# ---------------------------------------------------------------------------
# Chart: self-contained SVG
# ---------------------------------------------------------------------------

def _fmt_count(v: float) -> str:
    if v >= 1e6:
        return "{:g}M".format(v / 1e6)
    if v >= 1e3:
        return "{:g}K".format(v / 1e3)
    return "{:g}".format(v)


def _fmt_pct(v: float) -> str:
    return "{:g}%".format(round(v * 100, 3)) if v < 1 else "{:g}x".format(round(v, 2))


def write_svg(path: Path, bins: List[Dict], fit: Dict, pieces: List[Dict],
              cat: Dict, n_channels: int) -> None:
    W, H = 960, 600
    L, R, T, B = 90, 290, 78, 92
    pw, ph = W - L - R, H - T - B
    x_lo, x_hi = 2.0, 7.0  # log10 subscribers
    y_lo, y_hi = -2.0, 2.0  # log10 views per subscriber

    def X(lf: float) -> float:
        return L + (lf - x_lo) / (x_hi - x_lo) * pw

    def Y(lv: float) -> float:
        lv = min(max(lv, y_lo), y_hi)
        return T + (y_hi - lv) / (y_hi - y_lo) * ph

    ink, muted, grid = "#1f2328", "#6e7781", "#e6e8eb"
    c_real, c_band, c_eng, c_cal, c_fit = "#1f6feb", "#9ec5fe", "#cf4f1b", "#cf4f1b", "#1f6feb"
    o: List[str] = []
    o.append('<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
             'font-family="-apple-system, Helvetica, Arial, sans-serif" font-size="12" fill="{ink}">'.format(W=W, H=H, ink=ink))
    o.append('<rect width="100%" height="100%" fill="#ffffff"/>')
    o.append('<text x="{}" y="30" font-size="18" font-weight="600">Views per subscriber per new video, by channel size</text>'.format(L))
    o.append('<text x="{}" y="52" fill="{}">{:,} English YouTube channels, 2019 (YouNiverse, CC BY 4.0) against the engine\'s assumed reach</text>'.format(L, muted, n_channels))

    # grid and axes
    for k in range(int(x_lo), int(x_hi) + 1):
        o.append('<line x1="{0:.1f}" x2="{0:.1f}" y1="{1}" y2="{2}" stroke="{3}"/>'.format(X(k), T, T + ph, grid))
        o.append('<text x="{:.1f}" y="{}" text-anchor="middle" fill="{}">{}</text>'.format(X(k), T + ph + 18, muted, _fmt_count(10 ** k)))
    for k in range(int(y_lo), int(y_hi) + 1):
        o.append('<line x1="{}" x2="{}" y1="{:.1f}" y2="{:.1f}" stroke="{}"/>'.format(L, L + pw, Y(k), Y(k), grid))
        o.append('<text x="{}" y="{:.1f}" text-anchor="end" dominant-baseline="middle" fill="{}">{}</text>'.format(L - 8, Y(k), muted, _fmt_pct(10 ** k)))
    o.append('<text x="{:.1f}" y="{}" text-anchor="middle" fill="{}">Subscribers / followers (log scale)</text>'.format(L + pw / 2, T + ph + 40, muted))
    o.append('<text transform="translate(24 {:.1f}) rotate(-90)" text-anchor="middle" fill="{}">Views per new video / subscribers (log scale)</text>'.format(T + ph / 2, muted))

    # region the dataset does not cover (channels were sampled at 10K+ subscribers
    # in 2019, so only fast growers appear between 1K and 10K and none below 1K)
    o.append('<rect x="{:.1f}" y="{}" width="{:.1f}" height="{}" fill="#f6f8fa"/>'.format(X(x_lo), T, X(3) - X(x_lo), ph))
    o.append('<text x="{:.1f}" y="{}" text-anchor="middle" fill="{}">no data</text>'.format((X(x_lo) + X(3)) / 2, T + ph - 30, muted))
    o.append('<text x="{:.1f}" y="{}" text-anchor="middle" fill="{}">under 1K</text>'.format((X(x_lo) + X(3)) / 2, T + ph - 15, muted))

    # real data: IQR bars and medians per bin
    bw = 26
    for b in bins:
        if "views_per_sub_median" not in b:
            continue
        cx = X(math.log10(b["median_subs"]))
        y1, y3 = Y(math.log10(b["views_per_sub_q3"])), Y(math.log10(b["views_per_sub_q1"]))
        o.append('<rect x="{:.1f}" y="{:.1f}" width="{}" height="{:.1f}" fill="{}" fill-opacity="0.55" rx="3"/>'.format(cx - bw / 2, y1, bw, y3 - y1, c_band))
        ym = Y(math.log10(b["views_per_sub_median"]))
        o.append('<line x1="{:.1f}" x2="{:.1f}" y1="{:.1f}" y2="{:.1f}" stroke="{}" stroke-width="3"/>'.format(cx - bw / 2, cx + bw / 2, ym, ym, c_real))
        if b["bin"] == "1K to 10K":  # label above the box, so it clears its neighbour
            o.append('<text x="{:.1f}" y="{:.1f}" text-anchor="middle" fill="{}">{}, n={:,}</text>'.format(cx, y1 - 22, muted, b["bin"], b["n"]))
            o.append('<text x="{:.1f}" y="{:.1f}" text-anchor="middle" fill="{}">(fast growers only)</text>'.format(cx, y1 - 8, muted))
        else:
            o.append('<text x="{:.1f}" y="{:.1f}" text-anchor="middle" fill="{}">{}</text>'.format(cx, y3 + 15, muted, b["bin"]))
            o.append('<text x="{:.1f}" y="{:.1f}" text-anchor="middle" fill="{}">n={:,}</text>'.format(cx, y3 + 29, muted, b["n"]))

    # fitted line from the real data
    xs = np.linspace(3.5, x_hi, 50)
    ys = (fit["a"] + fit["b"] * xs * math.log(10)) / math.log(10) - xs
    pts = " ".join("{:.1f},{:.1f}".format(X(a), Y(c)) for a, c in zip(xs, ys))
    o.append('<polyline points="{}" fill="none" stroke="{}" stroke-width="1.5" stroke-dasharray="5 4"/>'.format(pts, c_fit))

    # engine curve
    xs = np.linspace(x_lo, x_hi, 200)
    ys = np.log10(engine_views_per_follower(10 ** xs))
    keep = ys >= y_lo  # stop the line at the bottom edge rather than drawing a false floor
    xs, ys = xs[keep], ys[keep]
    pts = " ".join("{:.1f},{:.1f}".format(X(a), Y(c)) for a, c in zip(xs, ys))
    o.append('<polyline points="{}" fill="none" stroke="{}" stroke-width="2.5"/>'.format(pts, c_eng))
    # engine calibration view-rate points at tier midpoints
    cal = {k: r for k, r in engine_calibration_view_rate().items()
           if abs(r / engine_views_per_follower(np.array([10 ** priors.TIER_LOG10_MIDPOINTS[k]]))[0] - 1) > 0.01}
    for key, rate in cal.items():
        lx = priors.TIER_LOG10_MIDPOINTS[key]
        o.append('<circle cx="{:.1f}" cy="{:.1f}" r="4.5" fill="#ffffff" stroke="{}" stroke-width="2"/>'.format(X(lx), Y(math.log10(rate)), c_cal))

    # legend and numbers
    lx, ly = L + pw + 22, T + 6
    o.append('<rect x="{}" y="{}" width="26" height="12" fill="{}" fill-opacity="0.55" rx="2"/>'.format(lx, ly, c_band))
    o.append('<line x1="{}" x2="{}" y1="{}" y2="{}" stroke="{}" stroke-width="3"/>'.format(lx, lx + 26, ly + 6, ly + 6, c_real))
    o.append('<text x="{}" y="{}">Real channels: median</text>'.format(lx + 34, ly + 6))
    o.append('<text x="{}" y="{}">and middle 50%</text>'.format(lx + 34, ly + 20))
    ly += 40
    o.append('<line x1="{}" x2="{}" y1="{}" y2="{}" stroke="{}" stroke-width="1.5" stroke-dasharray="5 4"/>'.format(lx, lx + 26, ly, ly, c_fit))
    o.append('<text x="{}" y="{}" dominant-baseline="middle">Fit to real channels</text>'.format(lx + 34, ly))
    ly += 26
    o.append('<line x1="{}" x2="{}" y1="{}" y2="{}" stroke="{}" stroke-width="2.5"/>'.format(lx, lx + 26, ly, ly, c_eng))
    o.append('<text x="{}" y="{}" dominant-baseline="middle">Engine typical reach</text>'.format(lx + 34, ly))
    o.append('<text x="{}" y="{}" dominant-baseline="middle" fill="{}">per post, per follower</text>'.format(lx + 34, ly + 14, muted))
    ly += 38
    if cal:
        o.append('<circle cx="{}" cy="{}" r="4.5" fill="#fff" stroke="{}" stroke-width="2"/>'.format(lx + 13, ly, c_cal))
        o.append('<text x="{}" y="{}" dominant-baseline="middle">Engine calibration</text>'.format(lx + 34, ly))
        o.append('<text x="{}" y="{}" dominant-baseline="middle" fill="{}">view rate by tier</text>'.format(lx + 34, ly + 14, muted))
    else:
        ly -= 38

    ly += 50
    lo95, hi95 = fit["b_ci95"]
    engine_b_all = engine_slopes()["across all midpoints (316 to 316K)"]
    engine_from_fit = getattr(priors, "REACH_FOLLOWER_ELASTICITY", None) is not None
    lines = [
        ("Slope b of log views per video", True),
        ("on log subscribers", True),
        ("Real: {:.2f} (95% CI {:.2f} to {:.2f})".format(fit["b"], lo95, hi95), False),
        ("Engine: {:.2f}{}".format(engine_b_all, " (set from this fit)" if engine_from_fit else ""), False),
        ("", False),
        ("By range of subscribers", True),
    ] + [
        ("{}: real {:.2f}, engine {:.2f}".format(short, pc["real_b"], pc["engine_b"]), False)
        for short, pc in zip(["10K to 32K", "32K to 316K", "316K+"], pieces)
    ] + [
        ("", False),
        ("Across {} categories".format(len(cat["categories"])), True),
        ("b ranges {:.2f} to {:.2f}".format(cat["b_min"], cat["b_max"]), False),
    ]
    for text, bold in lines:
        o.append('<text x="{}" y="{}"{}>{}</text>'.format(lx, ly, ' font-weight="600"' if bold else "", text))
        ly += 17

    o.append('<text x="{}" y="{}" fill="{}" font-size="11">Views per new video = 2019 views / 2019 uploads; it includes views on older videos. YouTube subscribers are not Instagram or TikTok followers.</text>'.format(L, H - 30, muted))
    o.append('<text x="{}" y="{}" fill="{}" font-size="11">Data: Ribeiro and West, YouNiverse (ICWSM 2021), zenodo.org/records/4650046, CC BY 4.0. Engine values read from model/priors.py and model/conversion.py.</text>'.format(L, H - 14, muted))
    o.append("</svg>")
    path.write_text("\n".join(o), encoding="utf-8")


# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=HERE / "data")
    ap.add_argument("--out", type=Path, default=HERE)
    ap.add_argument("--skip-udemy", action="store_true")
    args = ap.parse_args(argv)

    ts_path = args.data / "df_timeseries_en.tsv.gz"
    agg = load_channel_year(ts_path)
    d, counts = per_channel_metric(agg)
    fit = fit_slope(d["subs"].to_numpy(), d["views_per_video"].to_numpy())
    bins = bin_table(d)
    eng_b = engine_slopes()
    b_eng_sample = engine_slope_on_sample(d["subs"].to_numpy())
    cat = by_category(d)
    pieces = piecewise_slopes(d)

    results: Dict = {
        "test_b_reach": {
            "dataset": "YouNiverse, df_timeseries_en.tsv.gz (Ribeiro and West, ICWSM 2021), CC BY 4.0",
            "window": "calendar year {} (weekly rows)".format(YEAR),
            "metric": "views per new video = sum of weekly delta_views / sum of weekly delta_videos; divided by mean 2019 subscribers",
            "filters": {"min_weeks_present": MIN_WEEKS, **counts},
            "bins": bins,
            "fit_log_views_per_video_on_log_subs": fit,
            "engine_implied_slope": eng_b,
            "engine_slope_fitted_on_same_channels": b_eng_sample,
            "piecewise_slopes": pieces,
            "by_category": cat,
            "engine_curve": {
                "definition": "typical_views_per_post(f) / f, from model/conversion.py",
                "reach_follower_elasticity": getattr(priors, "REACH_FOLLOWER_ELASTICITY", None),
                "reach_ref_followers": getattr(priors, "REACH_REF_FOLLOWERS", None),
                "reach_ref_views_per_follower": getattr(priors, "REACH_REF_VIEWS_PER_FOLLOWER", None),
                "note": "The engine's slope was set from this test's pooled b, so slope agreement is calibration, not an independent check.",
                "points": {_fmt_count(f): float(engine_views_per_follower(np.array([f]))[0])
                           for f in [316.0, 3162.0, 31623.0, 316228.0, 3e6, 3e7]},
                "calibration_view_rate": engine_calibration_view_rate(),
            },
        }
    }
    if not args.skip_udemy:
        results["test_a_price"] = udemy_test(args.data / "udemy" / "udemy_courses.csv")

    (args.out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_svg(args.out / "reach_check.svg", bins, fit, pieces, cat, len(d))
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
