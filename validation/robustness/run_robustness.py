"""Robustness checks on the engine: seed noise (part A) and property checks (part B).

Read-only on the engine: it imports model/ and runs it, and changes nothing there.

    .venv/bin/python validation/robustness/run_robustness.py

By default it imports the engine from this repo. To test a committed version
while the working tree is mid-edit, export it and point ENGINE_ROOT at it:

    git archive HEAD model | tar -x -C /some/dir
    ENGINE_ROOT=/some/dir ENGINE_COMMIT=$(git rev-parse --short HEAD) .venv/bin/python validation/robustness/run_robustness.py

Writes validation/robustness/results.json and, for any property violation,
the smallest failing profile under validation/robustness/failures/.
"""

import copy
import json
import os
import math
import sys
import time
from collections import Counter
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ENGINE = Path(os.environ.get("ENGINE_ROOT", REPO))
sys.path.insert(0, str(ENGINE))

from model import priors  # noqa: E402
from model.conversion import typical_views_per_post  # noqa: E402
from model.profile import ProfileError, parse_profile  # noqa: E402
from model.report import run_model  # noqa: E402

EXAMPLES = {
    "marcus_banker_bb": ENGINE / "model" / "examples" / "marcus_banker_bb.json",
    "zero_audience": ENGINE / "model" / "examples" / "zero_audience.json",
}
SEEDS = range(1, 51)
N_SYNTHETIC = 300
SYNTH_SEED = 2026
RUN_SEED = 42
# A decrease or increase smaller than this is counted as strict but not
# material: products keep their own random streams between the two runs, but
# a changed Beta shape still moves the gamma draws a little.
MATERIAL_P = 0.01  # 1 percentage point of P(first sale)
MATERIAL_SALES = 0.01  # 1% of expected sales

# One-line causes, written after reading the failing cases (see README.md).
CAUSES = {
    "p1": "Conversion per view is the tier's revenue anchor over the typical reach for the follower count; "
          "with views per post held fixed, doubling followers raises the typical reach faster than the "
          "anchor, so conversion per view falls and P drops. With views moving along the typical curve "
          "(property 1 on the curve) there are no violations.",
}

# Part A: the shipped config, minus the rank stability check, which is
# reported separately and does not change the tickets (checked: identical
# tickets with it on and off at seed 42).
CONFIG_A = replace(priors.DEFAULT_CONFIG, stability=False)
# Part B: also no winner's-curse re-simulation, so every product's figures
# come from its own random stream in both runs of a pair. With it on, a change
# that reshuffles the top 3 would swap which stream a product is shown from.
CONFIG_B = replace(priors.DEFAULT_CONFIG, stability=False, resimulate_top_n=0)


def load(name):
    return json.loads(EXAMPLES[name].read_text(encoding="utf-8"))


def run(data, config, seed):
    """Run the engine on a profile dict. Returns (report, None) or (None, error text)."""
    try:
        profile = parse_profile(copy.deepcopy(data))
    except ProfileError as exc:
        return None, "ProfileError: " + "; ".join(exc.problems)
    return run_model(profile, config, seed=seed), None


# ---------------------------------------------------------------------------
# Part A: seed noise
# ---------------------------------------------------------------------------


def _seed_job(args):
    name, ai, seed = args
    config = replace(CONFIG_A, ai_assisted=ai)
    report, err = run(load(name), config, seed)
    if err:
        return {"seed": seed, "error": err}
    t = report["tickets"]
    return {
        "seed": seed,
        "order": [x["name"] for x in t],
        "p": {x["name"]: x["p_at_least_one_sale"] for x in t},
        "ev": {x["name"]: x["revenue"]["mean"] for x in t},
        "in_budget": {x["name"]: x["within_time_budget"] for x in t},
        "near_tie": report["ranking_near_tie"],
        "n_draws": report["n_draws"],
        "bad_numbers": check_numbers(report),
    }


def summarise_seeds(name, ai, runs):
    runs = [r for r in runs if "error" not in r]
    tops = Counter(r["order"][0] for r in runs)
    modal_top, modal_count = tops.most_common(1)[0]
    # The top 3 at the demo seed, tracked by name across seeds.
    demo = run(load(name), replace(CONFIG_A, ai_assisted=ai), RUN_SEED)[0]
    top3 = [x["name"] for x in demo["tickets"][:3]]
    n = runs[0]["n_draws"]
    stats = []
    for prod in top3:
        ps = np.array([r["p"][prod] for r in runs])
        evs = np.array([r["ev"][prod] for r in runs])
        pm = float(ps.mean())
        stats.append({
            "product": prod,
            "rank_at_seed_42": top3.index(prod) + 1,
            "p_first_sale": {"mean": round(pm, 4), "sd": round(float(ps.std(ddof=1)), 4),
                             "min": round(float(ps.min()), 4), "max": round(float(ps.max()), 4)},
            "mc_standard_error_p": round(math.sqrt(pm * (1 - pm) / n), 4),
            "expected_revenue": {"mean": round(float(evs.mean()), 2), "sd": round(float(evs.std(ddof=1)), 2),
                                 "min": round(float(evs.min()), 2), "max": round(float(evs.max()), 2)},
            "rank_counts": dict(Counter(r["order"].index(prod) + 1 for r in runs)),
        })
    a, b = top3[0], top3[1]
    gaps = np.array([r["p"][a] - r["p"][b] for r in runs])
    near = runs[0]["near_tie"]
    raw_flips = int(sum(1 for g in gaps if g < 0))  # seeds where #2 has the higher P
    within_tie = int(sum(1 for g in gaps if abs(g) < near))
    a_above_b = int(sum(1 for r in runs if r["order"].index(a) < r["order"].index(b)))
    return {
        "example": name,
        "ai_assisted": ai,
        "seeds": len(runs),
        "n_draws": n,
        "top1_counts": dict(tops),
        "top1_same_share": round(modal_count / len(runs), 4),
        "modal_top1": modal_top,
        "top3_at_seed_42": stats,
        "top2_gap": {
            "products": [a, b],
            "p_gap_mean_points": round(100 * float(gaps.mean()), 2),
            "p_gap_sd_points": round(100 * float(gaps.std(ddof=1)), 2),
            "seeds_where_2nd_has_higher_p": raw_flips,
            "seeds_within_near_tie": within_tie,
            "near_tie_points": round(100 * near, 2) if near else None,
            "seeds_first_ranked_above_second": a_above_b,
        },
        "ev_ratio_first_over_second": round(stats[0]["expected_revenue"]["mean"] / stats[1]["expected_revenue"]["mean"], 2),
        "bad_numbers": sum(len(r["bad_numbers"]) for r in runs),
    }


# ---------------------------------------------------------------------------
# Number checks (property 4)
# ---------------------------------------------------------------------------

PROB_KEYS = {
    "warm_share", "flip_share", "p_top_unchanged", "share_with_a_sale", "weight_on_own_data",
    "segment_share", "known_personally_share", "warm_share_of_expected_sales", "segment_share_used",
}
QUANTILE_ORDER = ("p10", "p25", "median", "p50", "p75", "p90")


def check_numbers(doc):
    """Problems in an output: NaN or infinity, a probability outside [0, 1], unordered quantiles."""
    out = []

    def walk(v, path, parent_key=""):
        if isinstance(v, float):
            if not math.isfinite(v):
                out.append("%s is %r" % (path, v))
        elif isinstance(v, dict):
            for k, x in v.items():
                p = "%s.%s" % (path, k)
                if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x)):
                    is_prob = (k.startswith("p_") and k not in ("p_sale_swing_points",)) or k in PROB_KEYS \
                        or (parent_key == "p_sale" and k in ("low", "base", "high"))
                    if is_prob and not (0.0 <= x <= 1.0):
                        out.append("%s = %r outside [0, 1]" % (p, x))
                walk(x, p, k)
            qs = [(k, v[k]) for k in QUANTILE_ORDER if isinstance(v.get(k), (int, float))]
            for (k1, a), (k2, b) in zip(qs, qs[1:]):
                if a > b + 1e-9:
                    out.append("%s: %s %r > %s %r" % (path, k1, a, k2, b))
            if all(isinstance(v.get(k), list) for k in ("p10", "p50", "p90")):
                for i, (a, m, b) in enumerate(zip(v["p10"], v["p50"], v["p90"])):
                    if not (a <= m + 1e-9 and m <= b + 1e-9):
                        out.append("%s day %d: p10 %r, p50 %r, p90 %r" % (path, i, a, m, b))
        elif isinstance(v, list):
            for i, x in enumerate(v):
                walk(x, "%s[%d]" % (path, i), parent_key)

    walk(doc, "$")
    return out


# ---------------------------------------------------------------------------
# Part B: synthetic profiles and property checks
# ---------------------------------------------------------------------------


def _fit_shift(fit, d):
    clip = lambda x: float(min(0.95, max(0.05, x)))
    if isinstance(fit, dict):
        f = dict(fit)
        f["mean"] = clip(f["mean"] + d)
        return f
    if isinstance(fit, list):
        return [clip(x + d) for x in fit]
    return clip(fit + d)


def synthesise(i, rng):
    """One perturbed copy of Marcus (even i) or the zero-audience example (odd i)."""
    base = "marcus_banker_bb" if i % 2 == 0 else "zero_audience"
    p = load(base)
    a = p["audience"]
    if rng.random() < 0.1:
        followers = 0
    else:
        followers = int(round(math.exp(rng.uniform(math.log(10), math.log(500_000)))))
    a["followers"] = followers
    reach_mode = "posts"
    if base == "zero_audience" or rng.random() < 0.5:
        # No posts: views per post sit on the engine's own typical-views
        # curve for the follower count, or are absent with 0 followers.
        a["posts"] = []
        a["avg_views_per_post"] = curve_views(followers)
        a["std_views_per_post"] = None
        reach_mode = "curve" if followers > 0 else "none"
    p["constraints"]["hours_per_week"] = int(rng.integers(1, 21))
    contacts = int(rng.integers(0, 201))
    wn = p.get("warm_network") or {"known_personally_share": 0.1, "source": "synthetic"}
    old = max(1, wn.get("reachable_contacts") or 1)
    wn["reachable_contacts"] = contacts
    for k in ("close_contacts", "acquaintance_contacts"):
        if k in wn:
            wn[k] = int(wn[k] * contacts / old)
    p["warm_network"] = wn
    for prod in p["candidate_products"]:
        if prod.get("price"):
            prod["price"] = round(prod["price"] * float(rng.uniform(0.5, 2.0)), 2)
        prod["fit_score"] = _fit_shift(prod["fit_score"], float(rng.uniform(-0.15, 0.15)))
    p["note"] = "synthetic profile %d from %s" % (i, base)
    return {"id": i, "base": base, "reach_mode": reach_mode, "profile": p}


def curve_views(followers):
    """Typical views per post for a follower count (engine curve); None for 0 followers."""
    if followers <= 0:
        return None
    return round(float(typical_views_per_post(float(followers), priors.DEFAULT_CONFIG)), 1)


def more_followers(p):
    """Followers doubled (0 -> 1,000), every other input unchanged (views stay as given)."""
    q = copy.deepcopy(p)
    f = q["audience"]["followers"]
    q["audience"]["followers"] = f * 2 if f > 0 else 1000
    if q["audience"].get("avg_views_per_post") is None and not q["audience"].get("posts"):
        # 0 -> 1,000 followers needs some views to be a valid profile.
        q["audience"]["avg_views_per_post"] = curve_views(1000)
    return q


def more_followers_on_curve(p):
    """Followers doubled and views per post moved along the typical curve with them."""
    q = more_followers(p)
    if not q["audience"].get("posts"):
        q["audience"]["avg_views_per_post"] = curve_views(q["audience"]["followers"])
    return q


def higher_price(p):
    q = copy.deepcopy(p)
    for prod in q["candidate_products"]:
        if prod.get("price"):
            prod["price"] = round(prod["price"] * 1.25, 2)
    return q


def more_contacts(p):
    q = copy.deepcopy(p)
    q["warm_network"]["reachable_contacts"] += 20
    return q


def zero_audience_version(p):
    q = copy.deepcopy(p)
    a = q["audience"]
    a["followers"], a["posts"], a["avg_views_per_post"], a["std_views_per_post"] = 0, [], None, None
    return q


def no_audience_no_contacts(p):
    q = copy.deepcopy(p)
    a = q["audience"]
    a["followers"], a["posts"], a["avg_views_per_post"], a["std_views_per_post"] = 0, [], None, None
    wn = q["warm_network"]
    wn["reachable_contacts"] = 0
    for k in ("close_contacts", "acquaintance_contacts"):
        if k in wn:
            wn[k] = 0
    return q


def by_name(report, key):
    out = {}
    for t in report["tickets"]:
        if key == "p":
            out[t["name"]] = t["p_at_least_one_sale"]
        else:
            out[t["name"]] = t["expected_sales"]
    return out


def compare(before, after, key, direction):
    """Products where `after` moved the wrong way. direction -1: must not fall; +1: must not rise."""
    b, a = by_name(before, key), by_name(after, key)
    out = []
    for name in b:
        d = a[name] - b[name]
        wrong = d < -1e-12 if direction < 0 else d > 1e-12
        if not wrong:
            continue
        size = abs(d)
        material = size > MATERIAL_P if key == "p" else size > MATERIAL_SALES * max(b[name], 1e-9)
        out.append({"product": name, "before": b[name], "after": a[name], "material": bool(material)})
    return out


def budget_order(report):
    """Feasible over-budget tickets ranked above a feasible in-budget one."""
    t = [x for x in report["tickets"] if x["feasible"]]
    out = []
    for i, hi in enumerate(t):
        if hi["within_time_budget"]:
            continue
        for lo in t[i + 1:]:
            if lo["within_time_budget"]:
                out.append({"over_budget": hi["name"], "ranked_above_in_budget": lo["name"]})
    return out


def _synth_job(item):
    p, res = item["profile"], {"id": item["id"], "base": item["base"], "reach_mode": item["reach_mode"],
                                "followers": item["profile"]["audience"]["followers"]}
    base, err = run(p, CONFIG_B, RUN_SEED)
    if err:
        res["error"] = err
        return res
    res["p3"] = budget_order(base)
    res["p4"] = check_numbers(base)
    after, err = run(more_followers(p), CONFIG_B, RUN_SEED)
    res["p1"] = compare(base, after, "p", -1) if not err else [{"error": err}]
    if not p["audience"].get("posts"):
        after, err = run(more_followers_on_curve(p), CONFIG_B, RUN_SEED)
        res["p1_curve"] = compare(base, after, "p", -1) if not err else [{"error": err}]
    after, err = run(higher_price(p), CONFIG_B, RUN_SEED)
    res["p2"] = compare(base, after, "sales", +1) if not err else [{"error": err}]
    z, err = run(no_audience_no_contacts(p), CONFIG_B, RUN_SEED)
    if err:
        res["p5"] = {"error": err, "ok": True}
    else:
        pos = [(t["name"], t["p_at_least_one_sale"], t["expected_sales"]) for t in z["tickets"]
               if t["p_at_least_one_sale"] > 0 or t["expected_sales"] > 0]
        res["p5"] = {"ok": not pos, "positive": pos}
    # Property 6 on a zero-audience version of every profile (its own contacts).
    zp = zero_audience_version(p)
    zb, err = run(zp, CONFIG_B, RUN_SEED)
    if err:
        res["p6"] = [{"error": err}]
    else:
        after, err = run(more_contacts(zp), CONFIG_B, RUN_SEED)
        res["p6"] = compare(zb, after, "p", -1) if not err else [{"error": err}]
    return res


def shrink(item, prop, product):
    """Keep only the failing product, if the violation still shows; return the saved case."""
    change = {"p1": more_followers, "p1_curve": more_followers_on_curve, "p2": higher_price, "p6": more_contacts}[prop]
    key, direction = ("sales", +1) if prop == "p2" else ("p", -1)
    p = copy.deepcopy(item["profile"])
    if prop == "p6":
        p = zero_audience_version(p)
    single = copy.deepcopy(p)
    single["candidate_products"] = [c for c in p["candidate_products"] if c["name"] == product]
    for cand in (single, p):
        b, _ = run(cand, CONFIG_B, RUN_SEED)
        a, _ = run(change(cand), CONFIG_B, RUN_SEED)
        if b and a:
            v = [x for x in compare(b, a, key, direction) if x["product"] == product]
            if v:
                return {"property": prop, "cause": CAUSES.get(prop, "not diagnosed"), "change": change.__name__, "seed": RUN_SEED,
                        "config": "default, stability=False, resimulate_top_n=0",
                        "product": product, "before": v[0]["before"], "after": v[0]["after"],
                        "products_kept": len(cand["candidate_products"]), "profile": cand}
    return None


def main():
    t0 = time.time()
    results = {"generated_by": "validation/robustness/run_robustness.py",
               "model_version": getattr(priors, "MODEL_VERSION", "unknown"),
               "engine_commit": os.environ.get("ENGINE_COMMIT", "working tree")}
    with Pool() as pool:
        # Part A
        part_a = []
        for name in EXAMPLES:
            for ai in (False, True):
                runs = pool.map(_seed_job, [(name, ai, s) for s in SEEDS])
                part_a.append(summarise_seeds(name, ai, runs))
        results["part_a"] = part_a
        t_a = time.time() - t0

        # Part B
        rng = np.random.default_rng(SYNTH_SEED)
        items = [synthesise(i, rng) for i in range(N_SYNTHETIC)]
        rows = pool.map(_synth_job, items, chunksize=4)
    t_b = time.time() - t0 - t_a

    errors = [r for r in rows if "error" in r]
    ok = [r for r in rows if "error" not in r]
    fail_dir = HERE / "failures"
    if fail_dir.exists():
        for f in fail_dir.glob("*.json"):
            f.unlink()
    saved = []
    summary = {}
    for prop in ("p1", "p1_curve", "p2", "p6"):
        checked = [r for r in ok if prop in r]
        viol = [(r, v) for r in checked for v in r[prop] if "error" not in v]
        mat = [(r, v) for r, v in viol if v["material"]]
        summary[prop] = {
            "profiles_checked": len(checked),
            "profiles_with_any_violation": len({r["id"] for r, _ in viol}),
            "violations_strict": len(viol),
            "violations_material": len(mat),
            "errors": sum(1 for r in checked for v in r[prop] if "error" in v),
            "by_reach_mode": dict(Counter(r["reach_mode"] for r, _ in mat)),
        }
        # Save the smallest material case (fewest products after shrinking).
        cases = []
        for r, v in mat[:15]:
            item = next(it for it in items if it["id"] == r["id"])
            c = shrink(item, prop, v["product"])
            if c:
                cases.append((c["products_kept"], len(json.dumps(c["profile"])), c))
        if cases:
            cases.sort(key=lambda x: (x[0], x[1]))
            path = fail_dir / ("%s_%s.json" % (prop, {"p1": "followers", "p1_curve": "followers_on_curve", "p2": "price", "p6": "contacts"}[prop]))
            fail_dir.mkdir(exist_ok=True)
            path.write_text(json.dumps(cases[0][2], indent=1) + "\n", encoding="utf-8")
            saved.append(str(path.relative_to(REPO)))
            summary[prop]["saved_case"] = str(path.relative_to(REPO))
        # Largest wrong-way move, to show whether strict cases are noise.
        if viol:
            r, v = max(viol, key=lambda rv: abs(rv[1]["after"] - rv[1]["before"]))
            summary[prop]["largest"] = {"profile_id": r["id"], **v}
    summary["p3"] = {"profiles_checked": len(ok), "violations": sum(len(r["p3"]) for r in ok),
                     "profiles_with_any_violation": sum(1 for r in ok if r["p3"])}
    summary["p4"] = {"profiles_checked": len(ok), "violations": sum(len(r["p4"]) for r in ok),
                     "examples": [x for r in ok for x in r["p4"]][:10],
                     "part_a_runs_checked": 50 * len(results["part_a"]),
                     "part_a_violations": sum(x["bad_numbers"] for x in results["part_a"])}
    p5 = [r["p5"] for r in ok]
    summary["p5"] = {"profiles_checked": len(p5), "violations": sum(1 for x in p5 if not x["ok"]),
                     "refused_with_error": sum(1 for x in p5 if x.get("error")),
                     "ran_with_zero_sales": sum(1 for x in p5 if x["ok"] and not x.get("error")),
                     "examples": [x for x in p5 if not x["ok"]][:3],
                     "error_text": next((x["error"] for x in p5 if x.get("error")), None)}
    results["part_b"] = {
        "profiles": N_SYNTHETIC,
        "profile_errors": len(errors),
        "error_examples": [e["error"] for e in errors[:3]],
        "bases": dict(Counter(r["base"] for r in rows)),
        "reach_modes": dict(Counter(r["reach_mode"] for r in rows)),
        "draws": priors.DEFAULT_CONFIG.n_draws,
        "config": "default with stability=False and resimulate_top_n=0; seed %d" % RUN_SEED,
        "material_thresholds": {"p_first_sale_points": 100 * MATERIAL_P, "expected_sales_relative": MATERIAL_SALES},
        "properties": summary,
        "saved_cases": saved,
        "rows": rows,
    }
    results["runtime_seconds"] = {"part_a": round(t_a, 1), "part_b": round(t_b, 1), "total": round(time.time() - t0, 1)}
    (HERE / "results.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in results.items() if k != "part_b"}, indent=1))
    print(json.dumps({k: v for k, v in results["part_b"].items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
