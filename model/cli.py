"""Command line interface.

    python -m model run PROFILE.json [--seed N] [--rank-by METRIC] [--json] [--out FILE]
    python -m model calibrate [--suggest]

``run`` prints the plain-text summary by default. With ``--json`` it prints only
the full JSON document: tickets with their drivers and fan chart data, the
best pair, the winner's curse check, the calibration summary and the text
summary. Nothing else goes to stdout, so the report and the platform can shell
out and parse it.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from typing import List, Optional

from .calibration import calibrate, format_calibration_table, suggest_conversion_adjustment
from .priors import DEFAULT_CONFIG, RANKING_METRICS, REACH_SOURCES, ModelConfig
from .profile import ProfileError, load_profile
from .report import run_model


def _config_from_args(args: argparse.Namespace) -> ModelConfig:
    """Apply command line overrides to the default config."""
    overrides = {}
    for arg_name, field_name in (
        ("draws", "n_draws"),
        ("promotions", "planned_promotions"),
        ("overlap", "overlap_discount"),
        ("pseudo_sales", "prior_pseudo_sales"),
        ("elasticity", "price_elasticity"),
        ("rank_by", "ranking_metric"),
        ("reach_source", "reach_source"),
    ):
        value = getattr(args, arg_name, None)
        if value is not None:
            overrides[field_name] = value
    if getattr(args, "ai_assisted", False):
        overrides["ai_assisted"] = True
    if getattr(args, "cart_close", False):
        overrides["launch_cart_close"] = True
    if getattr(args, "no_surface", False):
        overrides["surface"] = False
    return replace(DEFAULT_CONFIG, **overrides)


def build_parser() -> argparse.ArgumentParser:
    """Argument parser for ``python -m model``."""
    parser = argparse.ArgumentParser(
        prog="python -m model",
        description="Pick the first product a creator should sell, with revenue ranges.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="simulate the candidate products in a profile")
    run.add_argument("profile", help="path to a profile JSON file (see model/schema.md)")
    run.add_argument("--seed", type=int, default=None, help="fixed seed for reproducible output")
    run.add_argument(
        "--json",
        action="store_true",
        help="print the full output as JSON (tickets with drivers and fan chart data, "
        "best pair, winner's curse check, calibration summary) instead of the text summary",
    )
    run.add_argument("--out", default=None, help="also write the JSON document to this file")
    run.add_argument("--draws", type=int, default=None, help="Monte Carlo draws per product")
    run.add_argument("--promotions", type=float, default=None, help="planned promotion posts")
    run.add_argument("--overlap", type=float, default=None, help="overlap discount, 0 to 1")
    run.add_argument("--pseudo-sales", type=float, default=None, help="prior strength in pseudo-sales")
    run.add_argument("--elasticity", type=float, default=None, help="price elasticity")
    run.add_argument(
        "--rank-by",
        choices=RANKING_METRICS,
        default=None,
        help="ranking metric (default p_sale: chance of at least one sale)",
    )

    run.add_argument(
        "--reach-source",
        choices=REACH_SOURCES,
        default=None,
        help="where reach comes from (default auto: the profile's own posts when it lists "
        "enough, else its average views; tier ignores the person's own view numbers)",
    )

    run.add_argument(
        "--ai-assisted",
        action="store_true",
        help="cut the writing and graphics share of creation hours by 30%% (an assumption); "
        "recording and live delivery are never cut",
    )

    run.add_argument(
        "--cart-close",
        action="store_true",
        help="close the cart on day 7 of the launch: about 40%% of launch sales move into the last two days",
    )
    run.add_argument(
        "--no-surface",
        action="store_true",
        help="skip the decision surface (P(first sale) and expected revenue over price x reach for #1)",
    )

    cal = sub.add_parser("calibrate", help="compare synthetic creators with Stan tier means")
    cal.add_argument("--seed", type=int, default=0)
    cal.add_argument("--n", type=int, default=None, help="synthetic creators per tier")
    cal.add_argument(
        "--suggest",
        action="store_true",
        help="also print tuned TIER_CONVERSION_ADJUSTMENT values to paste into priors.py",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point. Returns a process exit code."""
    args = build_parser().parse_args(argv)

    if args.command == "run":
        try:
            profile = load_profile(args.profile)
        except ProfileError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        report = run_model(
            profile,
            _config_from_args(args),
            seed=args.seed,
            include_calibration=bool(args.json or args.out),
        )
        document = json.dumps(report, indent=2)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as handle:
                handle.write(document + "\n")
        print(document if args.json else report["summary"])
        return 0

    if args.command == "calibrate":
        rows = calibrate(DEFAULT_CONFIG, n_per_tier=args.n, seed=args.seed)
        print(format_calibration_table(rows))
        if args.suggest:
            tuned = suggest_conversion_adjustment(DEFAULT_CONFIG, seed=args.seed)
            print("")
            print("Suggested TIER_CONVERSION_ADJUSTMENT (paste into model/priors.py):")
            for tier, value in tuned.items():
                print('    "%s": %.3f,' % (tier, value))
        return 0 if all(row.within_tolerance for row in rows) else 1

    return 2
