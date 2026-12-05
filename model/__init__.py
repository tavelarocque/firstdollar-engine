"""Quantitative model engine: which product to sell first, to whom, at what price.

Typical use as a library::

    from model import load_profile, run_model

    report = run_model(load_profile("model/examples/tiny_account.json"), seed=42)
    report["tickets"][0]      # best trade ticket (by chance of a first sale)
    report["summary"]         # plain-text summary

Or from a shell::

    python -m model run model/examples/tiny_account.json --seed 42 --json

Every assumption lives in model/priors.py.
"""

from .calibration import (
    calibrate,
    calibration_summary,
    format_calibration_table,
    suggest_conversion_adjustment,
)
from .experience import combine_evidence, experience_adjusted, product_experience
from .conversion import ConversionPosterior, conversion_posterior, shrinkage_weight
from .portfolio import PairResult, best_pair, evaluate_pair, kelly_time_split, rank_pairs, simulate_pair
from .priors import DEFAULT_CONFIG, MODEL_VERSION, ModelConfig
from .profile import Profile, ProfileError, load_profile, parse_profile
from .report import format_summary, run_model
from .signals import audience_signals, fit_post_views, purchasing_power, resolve_reach
from .simulate import ProductSimulation, simulate_product, simulate_profile
from .stability import kendall_tau, rank_stability
from .thompson import Arm, ThompsonSampler

__version__ = MODEL_VERSION

__all__ = [
    "Arm",
    "ConversionPosterior",
    "DEFAULT_CONFIG",
    "ModelConfig",
    "PairResult",
    "ProductSimulation",
    "Profile",
    "ProfileError",
    "ThompsonSampler",
    "audience_signals",
    "best_pair",
    "calibrate",
    "calibration_summary",
    "combine_evidence",
    "conversion_posterior",
    "evaluate_pair",
    "experience_adjusted",
    "fit_post_views",
    "format_calibration_table",
    "format_summary",
    "kelly_time_split",
    "load_profile",
    "parse_profile",
    "product_experience",
    "purchasing_power",
    "rank_pairs",
    "resolve_reach",
    "run_model",
    "shrinkage_weight",
    "simulate_pair",
    "simulate_product",
    "rank_stability",
    "kendall_tau",
    "simulate_profile",
    "suggest_conversion_adjustment",
]
