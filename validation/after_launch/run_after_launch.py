"""Is the after-launch keep or pivot verdict right? A simulation study with a known truth.

Read-only on the engine: it imports model/ and runs it, and changes nothing there.

One command, from the repo root:

    .venv/bin/python validation/after_launch/run_after_launch.py

By default it exports the committed engine at HEAD (git archive HEAD model) to
a temporary folder and tests that, so an engine edit in progress in the
working tree does not leak in. Options: --rev <commit> to test another
commit, --working-tree to test the working tree as it is, --worlds, --draws,
--workers. Writes validation/after_launch/results.json.

Each world:
1. Draws a true conversion for every candidate from the engine's own prior
   (fit draw, Beta draw) and one creator multiplier H shared by all of them,
   so the launched product's true rate per view is c x H, as in the engine.
2. Draws launch-week views (log-uniform, 1,000 to 200,000) and sales,
   Poisson(views x true rate), and runs the engine's after_launch on them.
3. Scores the truth: each option's chance of a first sale in the next 30 days
   with its conversion fixed at the true value (reach and the Poisson step
   still random), and ranks the options with the engine's own rule. Pivot is
   right when continuing does not rank first among the options that fit.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TEMPLATES = ("marcus_after_launch_flop.json", "marcus_after_launch_good.json")
RUN_SEED = 42  # the seed the app uses for /run
TRUTH_SEED = 2027  # the engine's prior draws for the true conversions
WORLD_SEED = 2028  # views and sales
TRUTH_RUN = "validation-truth"
VIEWS_RANGE = (1_000.0, 200_000.0)
# Launch-view bands for the split: the tertiles of the log-uniform range, rounded.
VIEW_BANDS = (("low", 0.0, 6_000.0), ("medium", 6_000.0, 35_000.0), ("high", 35_000.0, math.inf))
REACH_DRAWS = 4_000  # reach draws per option when scoring the truth
CAL_BINS = 10
# Weekly hours to test. The template's own 4 hours leave 4 hours after the
# Banker Program's 12-hour build, so no other product fits and the only
# possible verdict is keep. At 5 hours (8 left) two products fit; this is the
# main study, and the same setup the API type test uses to reach a pivot.
# At 10 hours (28 left) three fit.
HOURS = (5, 4, 10)
MAIN_HOURS = 5
SHARES = (0.2, 0.55, 0.8, 1.0)  # creator shares for the sensitivity runs

# Filled in by the worker initializer.
E = {}


def export_engine(rev):
    """git archive <rev> model into a fresh temp folder; returns (folder, short hash)."""
    commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", rev], text=True).strip()
    target = Path(tempfile.mkdtemp(prefix="engine-%s-" % commit))
    archive = subprocess.Popen(["git", "-C", str(REPO), "archive", rev, "model"], stdout=subprocess.PIPE)
    subprocess.check_call(["tar", "-x", "-C", str(target)], stdin=archive.stdout)
    archive.wait()
    return target, commit


def load_engine(root):
    sys.path.insert(0, str(root))
    from model import after_launch as al
    from model import priors
    from model.conversion import creator_multiplier
    from model.profile import parse_profile
    from model.simulate import _rank_by_metric, lognormal_reach, rank_shown, simulate_product, simulate_profile
    from model.warm import outreach_expected_sales

    return dict(
        al=al, priors=priors, creator_multiplier=creator_multiplier, parse_profile=parse_profile,
        rank=_rank_by_metric, lognormal_reach=lognormal_reach, rank_shown=rank_shown,
        simulate_product=simulate_product, simulate_profile=simulate_profile,
        outreach_expected_sales=outreach_expected_sales,
    )


def template(root):
    data = json.loads((root / "model" / "examples" / TEMPLATES[0]).read_text(encoding="utf-8"))
    launched = data["launch_results"][0]["product"]
    days = int(data["launch_results"][0]["days"])
    base = json.loads(json.dumps(data))
    base["launch_results"] = None
    return data, base, launched, days


def init_worker(root, draws, hours, creator_share=None):
    E.update(load_engine(root))
    E["root"] = root
    config = replace(E["priors"].DEFAULT_CONFIG, stability=False)
    if draws:
        config = replace(config, n_draws=int(draws))
    if creator_share is not None:
        config = replace(config, after_launch_creator_share=float(creator_share))
    E["config"] = config
    _, base, launched, days = template(root)
    base["constraints"]["hours_per_week"] = hours
    E["base_data"], E["launched"], E["days"], E["hours"] = base, launched, days, hours
    profile = E["parse_profile"](json.loads(json.dumps(base)))
    selection = E["simulate_profile"](profile, config, RUN_SEED)
    E["sims"], _ = E["rank_shown"](profile, selection, config, RUN_SEED)
    E["profile"] = profile


class Option:
    """What the engine's ranking rule reads from a simulation, for the truth's figures."""

    def __init__(self, name, p_sale, ev, hours):
        self.product = type("P", (), {"name": name})()
        self.p_sale, self.expected_revenue = p_sale, ev
        self.revenue_per_hour = ev / max(hours, 1e-9)


def mechanics(block, config):
    """The 30-day setup the truth uses for continuing and for the others.

    The committed engine re-simulates continuing on fresh reach with all of its
    outreach. When the engine reports reach_factor on its rows (the pending
    warm-channel fix), the truth follows the fix's world instead: continuing
    reaches the same audience again at after_launch_repeat_reach, its contacts
    were all messaged for the launch (no warm_sent is given here), and another
    product asks them again at after_launch_reask_factor.
    """
    if "reach_factor" not in block["continue"]:
        return "committed", (1.0, 1.0), (1.0, 1.0)
    return (
        "fix",
        (float(config.after_launch_repeat_reach), 0.0),
        (1.0, float(config.after_launch_reask_factor)),
    )


def truth(world, block):
    """True P and EV for each option that fits, ranked by the engine's rule; returns (keep, options)."""
    config, sims = E["config"], {s.product.name: s for s in E["sims"]}
    kind, cont, other = mechanics(block, config)
    rows = [block["continue"]] + [row for row in block["alternatives"] if row["fits_remaining_hours"]]
    options = []
    for row in rows:
        name = row["product"]
        if not row["feasible"] or name not in world["c"]:
            continue
        sim = sims[name]
        reach_factor, warm_factor = cont if name == E["launched"] else other
        rate = world["c"][name] * world["h"]
        z = np.random.default_rng([TRUTH_SEED, world["i"], len(options)]).standard_normal(REACH_DRAWS)
        reach = E["lognormal_reach"](sim.reach_centre, sim.reach_sigma, z) * reach_factor
        outreach = E["outreach_expected_sales"](E["profile"], config, row["price"], sim.product.type)
        outreach *= sim.outreach_scale * world["h_warm"] * warm_factor
        lam = reach * rate + outreach
        p = float(1.0 - np.mean(np.exp(-lam)))
        ev = float(row["price"] * np.mean(lam))
        options.append(Option(name, p, ev, max(row["build_hours"], 1.0)))
    order = E["rank"](options, replace(config, ranking_metric="p_sale"))
    keep = order[0].product.name == E["launched"]
    best_alt = next((o for o in order if o.product.name != E["launched"]), None)
    return kind, keep, order, best_alt


def run_world(world):
    data = json.loads(json.dumps(E["base_data"]))
    data["launch_results"] = [
        {"product": E["launched"], "days": E["days"], "views": world["views"], "sales": world["sales"]}
    ]
    profile = E["parse_profile"](data)
    block = E["al"].after_launch(profile, E["sims"], E["config"], RUN_SEED)
    kind, keep, order, best_alt = truth(world, block)
    cont = next(o for o in order if o.product.name == E["launched"])
    launched = block["launched"][0]
    verdict = block["verdict"]
    # Regret: true P given up by following the verdict, against the option with the highest true P.
    chosen = None
    if verdict == "keep":
        chosen = cont
    elif verdict in ("pivot", "next_product"):
        chosen = next((o for o in order if o.product.name == block["switch_to"]), None)
    # Four labels: when continuing loses, pivot if the true rate is below the
    # prediction (the product underperformed), next_product if it is not.
    true_rate = world["c"][E["launched"]] * world["h"]
    if keep:
        label = "keep"
    elif true_rate < launched["predicted_rate"]:
        label = "pivot"
    else:
        label = "next_product"
    top_p = max(o.p_sale for o in order)
    regret = None if chosen is None else top_p - chosen.p_sale
    return {
        "i": world["i"],
        "views": world["views"],
        "sales": world["sales"],
        "true_rate": world["c"][E["launched"]] * world["h"],
        "h": world["h"],
        "predicted_rate": launched["predicted_rate"],
        "p_rate_at_least_predicted": launched["p_rate_at_least_predicted"],
        "weight": launched["weight_on_observed"],
        "verdict": verdict,
        "switch_to": block["switch_to"],
        "truth": label,
        "truth_best": order[0].product.name,
        "true_p_continue": cont.p_sale,
        "true_p_best_alternative": None if best_alt is None else best_alt.p_sale,
        "model_p_continue": block["continue"]["p_first_sale_next_30"],
        "regret_points": None if regret is None else 100 * regret,
        "mechanics": kind,
    }


def draw_worlds(n):
    """Worlds: true conversions from the engine's prior, then launch views and sales."""
    config = replace(E["config"], n_draws=n)
    truth_c = {}
    h = h_warm = None
    for sim in E["sims"]:
        if not sim.feasible:
            continue
        draw = E["simulate_product"](E["profile"], sim.product, config, TRUTH_SEED, run=TRUTH_RUN)
        truth_c[sim.product.name] = draw.post_sales_rate / np.maximum(draw.reach, 1e-12)
        if h is None:
            # The creator draw z sits on a stream keyed by the run only: the same creator for every product.
            h = E["creator_multiplier"](draw.creator_z, draw.creator_sigma)
            h_warm = E["creator_multiplier"](draw.creator_z, draw.creator_sigma_warm)
    rng = np.random.default_rng(WORLD_SEED)
    log_lo, log_hi = (math.log(v) for v in VIEWS_RANGE)
    views = np.round(np.exp(rng.uniform(log_lo, log_hi, n)))
    rate = truth_c[E["launched"]] * h
    sales = rng.poisson(views * rate)
    return [
        {
            "i": i,
            "c": {name: float(c[i]) for name, c in truth_c.items()},
            "h": float(h[i]),
            "h_warm": float(h_warm[i]),
            "views": float(views[i]),
            "sales": float(sales[i]),
        }
        for i in range(n)
    ], {
        "creator_sigma_h": float(draw.creator_sigma),
        "creator_sigma_warm": float(draw.creator_sigma_warm),
        # How the launched product's true log rate splits between the creator (H) and the product (c).
        "var_log_h": round(float(np.var(np.log(h))), 4),
        "var_log_c_launched": round(float(np.var(np.log(truth_c[E["launched"]]))), 4),
        "creator_share_of_log_rate_variance": round(float(
            np.var(np.log(h)) / (np.var(np.log(h)) + np.var(np.log(truth_c[E["launched"]])))), 4),
        "corr_log_c_launched_vs_others": {
            name: round(float(np.corrcoef(np.log(truth_c[E["launched"]]), np.log(c))[0, 1]), 4)
            for name, c in truth_c.items() if name != E["launched"]},
    }


def rates(rows):
    n = len(rows)
    decided = [r for r in rows if r["verdict"] != "too_early"]
    count = Counter((r["verdict"], r["truth"]) for r in rows)
    right = sum(v for (said, true), v in count.items() if said == true)
    regrets = [r["regret_points"] for r in decided]
    return {
        "worlds": n,
        "truth_pivot_share": round(sum(r["truth"] == "pivot" for r in rows) / n, 4) if n else None,
        "verdicts": {v: sum(r["verdict"] == v for r in rows) for v in ("keep", "pivot", "next_product", "too_early")},
        "truth_labels": {v: sum(r["truth"] == v for r in rows) for v in ("keep", "pivot", "next_product")},
        "confusion": {"%s_said_%s_true" % k: v for k, v in sorted(count.items())},
        "too_early_rate": round(sum(r["verdict"] == "too_early" for r in rows) / n, 4) if n else None,
        "false_pivot_rate": round(count[("pivot", "keep")] / n, 4) if n else None,
        "missed_flop_rate": round(count[("keep", "pivot")] / n, 4) if n else None,
        "accuracy_all_worlds": round(right / n, 4) if n else None,
        "accuracy_when_decided": round(right / len(decided), 4) if decided else None,
        "false_pivot_share_of_pivots": round(count[("pivot", "keep")] / max(1, count[("pivot", "keep")] + count[("pivot", "pivot")]), 4),
        "missed_flop_share_of_keeps": round(count[("keep", "pivot")] / max(1, count[("keep", "keep")] + count[("keep", "pivot")]), 4),
        "too_early_truth_pivot_share": round(
            sum(r["truth"] == "pivot" for r in rows if r["verdict"] == "too_early")
            / max(1, sum(r["verdict"] == "too_early" for r in rows)), 4),
        "always_keep_accuracy_when_decided": round(
            sum(r["truth"] == "keep" for r in decided) / len(decided), 4) if decided else None,
        "mean_regret_points_when_decided": round(float(np.mean(regrets)), 3) if regrets else None,
        "max_regret_points": round(float(np.max(regrets)), 3) if regrets else None,
    }


def calibration(rows):
    out = []
    for b in range(CAL_BINS):
        lo, hi = b / CAL_BINS, (b + 1) / CAL_BINS
        inside = [r for r in rows if lo <= r["p_rate_at_least_predicted"] < hi or (b == CAL_BINS - 1 and r["p_rate_at_least_predicted"] == 1.0)]
        if not inside:
            out.append({"bin": [lo, hi], "n": 0})
            continue
        out.append({
            "bin": [lo, hi],
            "n": len(inside),
            "mean_reported": round(float(np.mean([r["p_rate_at_least_predicted"] for r in inside])), 4),
            "share_true_rate_at_least_predicted": round(
                float(np.mean([r["true_rate"] >= r["predicted_rate"] for r in inside])), 4),
        })
    reported = np.array([r["p_rate_at_least_predicted"] for r in rows])
    actual = np.array([float(r["true_rate"] >= r["predicted_rate"]) for r in rows])
    return {
        "bins": out,
        "brier": round(float(np.mean((reported - actual) ** 2)), 4),
        "mean_reported": round(float(reported.mean()), 4),
        "share_true_rate_at_least_predicted": round(float(actual.mean()), 4),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rev", default="HEAD", help="engine commit to export and test (default HEAD)")
    parser.add_argument("--working-tree", action="store_true", help="test the engine in the working tree instead")
    parser.add_argument("--worlds", type=int, default=1000)
    parser.add_argument("--draws", type=int, default=0, help="engine draws per simulation (default: the engine's)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--out", default=str(HERE / "results.json"))
    args = parser.parse_args()

    started = time.time()
    if args.working_tree:
        root = REPO
        commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain", "model"], text=True).strip())
        commit += "+working-tree" if dirty else ""
    else:
        root, commit = export_engine(args.rev)
    result = {
        "engine_commit": commit,
        "engine_source": "working tree" if args.working_tree else "git archive %s" % args.rev,
        "main_hours_per_week": MAIN_HOURS,
        "scenarios": {},
    }
    for hours in HOURS:
        result["scenarios"]["%d_hours_a_week" % hours] = scenario(root, args, hours, keep_worlds=hours == MAIN_HOURS)
    # Sensitivity at the main budget: the verdict with other creator shares
    # (config only, engine unchanged). The engine's stated range is 0.20 to 0.55.
    result["creator_share_sensitivity"] = {}
    for share in SHARES:
        sc = scenario(root, args, MAIN_HOURS, share, keep_worlds=False)
        result["creator_share_sensitivity"]["%g" % share] = {
            "overall": sc["overall"], "by_launch_views": sc["by_launch_views"]}
        o = sc["overall"]
        print("creator share %g: accuracy when decided %s, false pivot %s, missed flop %s, pivots %s" % (
            share, o["accuracy_when_decided"], o["false_pivot_rate"], o["missed_flop_rate"], o["verdicts"]["pivot"]))
    result["model_version"] = getattr(E["priors"], "MODEL_VERSION", None)
    result["runtime_seconds"] = round(time.time() - started, 1)
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print("engine %s, %d worlds per scenario, %.0f s in all" % (commit, args.worlds, result["runtime_seconds"]))
    for key, sc in result["scenarios"].items():
        o = sc["overall"]
        print("%s (%s hours left, %s): verdicts %s; truth says pivot in %.1f%%" % (
            key, sc["remaining_hours"], sc["mechanics"], o["verdicts"], 100 * o["truth_pivot_share"]))
        print("  accuracy %.1f%% of all worlds, %s when decided; false pivot %.1f%%, missed flop %.1f%%, too early %.1f%%" % (
            100 * o["accuracy_all_worlds"], o["accuracy_when_decided"], 100 * o["false_pivot_rate"],
            100 * o["missed_flop_rate"], 100 * o["too_early_rate"]))
        for label, b in sc["by_launch_views"].items():
            print("  %-6s n=%d acc(all)=%s acc(decided)=%s too_early=%s false_pivot=%s missed_flop=%s" % (
                label, b["worlds"], b["accuracy_all_worlds"], b["accuracy_when_decided"], b["too_early_rate"],
                b["false_pivot_rate"], b["missed_flop_rate"]))
        for b in sc["calibration"]["bins"]:
            if b["n"]:
                print("  cal %.1f-%.1f n=%d reported %.3f actual %.3f" % (
                    b["bin"][0], b["bin"][1], b["n"], b["mean_reported"], b["share_true_rate_at_least_predicted"]))


def scenario(root, args, hours, creator_share=None, keep_worlds=True):
    """All worlds at one weekly-hours budget (and, for the sensitivity runs, one creator share)."""
    init_worker(root, args.draws, hours, creator_share)
    worlds, spread = draw_worlds(args.worlds)

    # The two templates as given (at this budget), for reference.
    reference = {}
    remaining = None
    for name in TEMPLATES:
        data = json.loads((root / "model" / "examples" / name).read_text(encoding="utf-8"))
        data["constraints"]["hours_per_week"] = hours
        block = E["al"].after_launch(E["parse_profile"](data), E["sims"], E["config"], RUN_SEED)
        remaining = block["remaining_hours"]
        reference[name] = {
            "views": data["launch_results"][0]["views"],
            "sales": data["launch_results"][0]["sales"],
            "verdict": block["verdict"],
            "switch_to": block["switch_to"],
            "p_rate_at_least_predicted": block["launched"][0]["p_rate_at_least_predicted"],
            "continue_p": block["continue"]["p_first_sale_next_30"],
            "alternatives_that_fit": [a["product"] for a in block["alternatives"] if a["fits_remaining_hours"]],
        }

    with Pool(args.workers, initializer=init_worker, initargs=(root, args.draws, hours, creator_share)) as pool:
        rows = pool.map(run_world, worlds, chunksize=4)

    bands = {}
    for label, lo, hi in VIEW_BANDS:
        bands[label] = dict(rates([r for r in rows if lo <= r["views"] < hi]), views=[lo, None if hi == math.inf else hi])
    return {
        "hours_per_week": hours,
        "remaining_hours": remaining,
        "mechanics": rows[0]["mechanics"],
        "settings": {
            "template": TEMPLATES[0],
            "launched_product": E["launched"],
            "launch_days": E["days"],
            "worlds": args.worlds,
            "engine_draws_per_simulation": int(E["config"].n_draws),
            "after_launch_posterior_draws": int(E["config"].after_launch_posterior_draws),
            "run_seed": RUN_SEED,
            "truth_seed": TRUTH_SEED,
            "world_seed": WORLD_SEED,
            "views_log_uniform": list(VIEWS_RANGE),
            "truth_reach_draws_per_option": REACH_DRAWS,
            "min_weight": float(E["config"].after_launch_min_weight),
            "creator_share": float(E["config"].after_launch_creator_share),
            **spread,
        },
        "templates": reference,
        "overall": rates(rows),
        "by_launch_views": bands,
        "calibration": calibration(rows),
        "calibration_when_decided": calibration([r for r in rows if r["verdict"] != "too_early"]),
        "worlds": rows if keep_worlds else None,
    }

if __name__ == "__main__":
    main()
