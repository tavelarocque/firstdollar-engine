#!/usr/bin/env python3
"""Turn the model's JSON output into one self-contained HTML tear sheet.

    python3 model_report/make_report.py REPORT.json [--profile PROFILE.json] [-o OUT.html]
    python3 model_report/make_report.py --run PROFILE.json [--seed 42] [-o OUT.html]
    ... | python3 model_report/make_report.py - [-o OUT.html]

The page has inline CSS, inline JS and inline SVG only. It loads nothing from
the network, so it opens from disk with no connection.

Standard library only. Works on Python 3.8 and later.
"""

import argparse
import datetime
import html
import json
import math
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
DEFAULT_OUT = os.path.join(HERE, "report.html")

FACTOR_KEYS = ("factors", "factor_loadings", "factor_sheet", "person_factors")
SCORE_KEYS = ("score", "value", "median", "mean", "loading")
SAMPLE_KEYS = ("samples", "scores", "draws")
RANGE_KEY_PAIRS = (("low", "high"), ("lo", "hi"), ("p10", "p90"), ("min", "max"))
RANGE_LIST_KEYS = ("range", "ci", "interval", "error_bar")
SPREAD_KEYS = ("error", "err", "spread", "std", "sd", "plus_minus")
QUOTE_KEYS = ("quotes", "evidence_quotes", "evidence_quote", "quote", "evidence")
NAME_KEYS = ("name", "label", "factor", "key", "id")


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def esc(value):
    """HTML-escape any value, including quotes, for text and attributes."""
    return html.escape("" if value is None else str(value), quote=True)


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def dig(obj, *path):
    """Nested lookup that returns None instead of raising."""
    for key in path:
        if not isinstance(obj, dict):
            return None
        obj = obj.get(key)
    return obj


def fmt_int(value):
    if not is_number(value):
        return "n/a"
    return "{:,.0f}".format(value)


def fmt_count(value):
    """Follower style count: full digits below a million, compact above."""
    if not is_number(value):
        return "n/a"
    if abs(value) >= 1e6:
        return "{:.2f}".format(value / 1e6).rstrip("0").rstrip(".") + "M"
    return "{:,.0f}".format(value)


def fmt_money(value):
    """Whole dollars, for revenue figures."""
    if not is_number(value):
        return "n/a"
    rounded = round(value)
    return ("-$" if rounded < 0 else "$") + "{:,.0f}".format(abs(rounded))


def fmt_price(value):
    """A price: cents only when the price is not a whole dollar amount."""
    if not is_number(value):
        return "n/a"
    if abs(value - round(value)) < 0.005:
        return "$" + "{:,.0f}".format(value)
    return "$" + "{:,.2f}".format(value)


def fmt_pct(value):
    if not is_number(value):
        return "n/a"
    return "{:.0f}%".format(100.0 * value)


def fmt_prob(value):
    """A probability as a percentage that never claims certainty.

    The engine rounds to four decimals, so it can print 1.0 for a chance that
    is only very close to 1. The page shows that as >99%, and the mirror case
    as <1%.
    """
    if not is_number(value):
        return "n/a"
    if value >= 0.995:
        return "&gt;99%"
    if value < 0.005:
        return "&lt;1%"
    return fmt_pct(value)


def fmt_axis(value, axis_top):
    """Axis tick label: full dollars on a small axis, compact once it reaches 10,000."""
    if axis_top >= 1e6:
        return "$" + ("%.2f" % (value / 1e6)).rstrip("0").rstrip(".") + "M" if value else "$0"
    if axis_top >= 1e4:
        return "$" + ("%.1f" % (value / 1e3)).rstrip("0").rstrip(".") + "K" if value else "$0"
    return fmt_money(value)


def fmt_rate(value):
    """A per-viewer conversion rate as sales per 1,000 viewers, three significant figures."""
    if not is_number(value):
        return "n/a"
    per_thousand = value * 1000.0
    if per_thousand == 0:
        return "0"
    digits = 2 - int(math.floor(math.log10(abs(per_thousand))))
    return "{:,.{d}f}".format(per_thousand, d=max(0, min(digits, 6)))


def prettify(key):
    """snake_case or kebab-case key to a readable label."""
    text = str(key).replace("_", " ").replace("-", " ").strip()
    return text[:1].upper() + text[1:] if text else text


def nice_ceiling(value, target_ticks=4):
    """Return (axis maximum, tick step) with round tick values."""
    if not is_number(value) or value <= 0:
        return 100.0, 25.0
    raw = value / float(target_ticks)
    power = 10.0 ** math.floor(math.log10(raw))
    step = power * 10.0
    for mult in (1.0, 2.0, 2.5, 5.0, 10.0):
        if mult * power >= raw:
            step = mult * power
            break
    top = math.ceil(value / step - 1e-9) * step
    return top, step


# --------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------

class InputError(Exception):
    pass


def load_json_file(path, what):
    try:
        if path == "-":
            return json.load(sys.stdin)
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        raise InputError("%s not found: %s" % (what, path))
    except json.JSONDecodeError as exc:
        raise InputError("%s is not valid JSON (%s): %s" % (what, exc, path))


def run_engine(profile_path, seed, python=None, ai_assisted=False, root=None):
    """Shell out to the model engine and parse the JSON it prints. root: the folder holding the engine
    package (default: this repository; a checkout of a committed engine works too)."""
    venv_python = os.path.join(REPO_ROOT, ".venv", "bin", "python")
    interpreter = python or (venv_python if os.path.exists(venv_python) else sys.executable)
    command = [interpreter, "-m", "model", "run", os.path.abspath(profile_path), "--json"]
    if seed is not None:
        command += ["--seed", str(seed)]
    if ai_assisted:
        command.append("--ai-assisted")
    try:
        done = subprocess.run(
            command, cwd=root or REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            universal_newlines=True, timeout=300,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise InputError("could not run the engine (%s)" % exc)
    if done.returncode != 0:
        lines = [line for line in done.stderr.strip().splitlines() if line.strip()]
        last = lines[-1] if lines else "no error text"
        raise InputError(
            "the engine exited with code %d: %s\n"
            "Fix the engine, or build from a saved JSON file instead:\n"
            "  python3 model_report/make_report.py SAVED_REPORT.json --profile %s"
            % (done.returncode, last, profile_path)
        )
    try:
        return json.loads(done.stdout)
    except json.JSONDecodeError as exc:
        raise InputError("the engine did not print valid JSON (%s)" % exc)


def check_report(report):
    if not isinstance(report, dict):
        raise InputError("the report JSON must be an object at the top level")
    if "tickets" not in report:
        if "candidate_products" in report:
            raise InputError(
                "this looks like a profile, not the engine's output. "
                "Use --run PROFILE.json to run the engine on it first."
            )
        raise InputError("the report JSON has no 'tickets' list")
    if not isinstance(report["tickets"], list):
        raise InputError("'tickets' must be a list")
    report["tickets"] = [ticket for ticket in report["tickets"] if isinstance(ticket, dict)]


# --------------------------------------------------------------------------
# Extraction: header fields and factors
# --------------------------------------------------------------------------

def find_niche(report, profile):
    """Niche text and whether it was found in the input."""
    for source in (report, profile or {}):
        for path in (("niche",), ("creator", "niche"), ("audience", "niche")):
            value = dig(source, *path)
            if isinstance(value, str) and value.strip():
                return value.strip()
            if isinstance(value, list) and value:
                return ", ".join(str(v) for v in value)
        interests = source.get("interests") if isinstance(source, dict) else None
        if isinstance(interests, list) and interests:
            return ", ".join(str(v) for v in interests)
        if isinstance(interests, str) and interests.strip():
            return interests.strip()
    return None


def _as_quotes(value):
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        return [str(v) for v in value if isinstance(v, str) and v.strip()]
    return []


def _clamp01(value):
    return max(0.0, min(1.0, float(value)))


def _from_samples(values):
    """Repeated scores for one factor: (median, lowest, highest), or None."""
    numbers = sorted(v for v in values if is_number(v)) if isinstance(values, (list, tuple)) else []
    if not numbers:
        return None
    middle = len(numbers) // 2
    median = numbers[middle] if len(numbers) % 2 else (numbers[middle - 1] + numbers[middle]) / 2.0
    if len(numbers) == 1:
        return median, None, None
    return median, numbers[0], numbers[-1]


def _parse_factor(name, raw):
    """One factor in any accepted shape to a plain dict, or None."""
    score = low = high = None
    quotes = []
    insufficient = False
    basis = ""
    if is_number(raw):
        score = raw
    elif isinstance(raw, (list, tuple)):
        sampled = _from_samples(raw)
        if sampled:
            score, low, high = sampled
    elif isinstance(raw, dict):
        for key in SCORE_KEYS:
            if is_number(raw.get(key)):
                score = raw[key]
                break
        for key in SAMPLE_KEYS:
            sampled = _from_samples(raw.get(key))
            if sampled:
                if score is None:
                    score = sampled[0]
                low, high = sampled[1], sampled[2]
                break
        # An explicit range wins over a spread, which wins over the range of the samples.
        stated = None
        for lo_key, hi_key in RANGE_KEY_PAIRS:
            if is_number(raw.get(lo_key)) and is_number(raw.get(hi_key)):
                stated = (raw[lo_key], raw[hi_key])
                break
        if stated is None:
            for key in RANGE_LIST_KEYS:
                pair = raw.get(key)
                if isinstance(pair, (list, tuple)) and len(pair) == 2 and all(is_number(v) for v in pair):
                    stated = (pair[0], pair[1])
                    break
        if stated is None and score is not None:
            for key in SPREAD_KEYS:
                if is_number(raw.get(key)):
                    stated = (score - abs(raw[key]), score + abs(raw[key]))
                    break
        if stated is not None:
            low, high = stated
        for key in QUOTE_KEYS:
            quotes = _as_quotes(raw.get(key))
            if quotes:
                break
        insufficient = bool(raw.get("insufficient_evidence"))
        for key in ("basis", "rationale", "reason"):
            if isinstance(raw.get(key), str) and raw[key].strip():
                basis = raw[key].strip()
                break
        for key in ("display_name", "title"):
            if isinstance(raw.get(key), str) and raw[key].strip():
                name = raw[key].strip()
    if score is None:
        return None
    factor = {
        "name": prettify(name),
        "score": _clamp01(score),
        "low": None,
        "high": None,
        "quotes": quotes,
        "insufficient": insufficient,
        "basis": basis,
    }
    if low is not None and high is not None:
        low, high = sorted((_clamp01(low), _clamp01(high)))
        factor["low"], factor["high"] = low, high
    return factor


def find_factors(report, profile):
    """Factor loadings from the report or the profile, in input order."""
    places = []
    for source in (report, profile or {}):
        places.append(source)
        for sub in ("creator", "profile", "person"):
            if isinstance(dig(source, sub), dict):
                places.append(source[sub])
    for place in places:
        for key in FACTOR_KEYS:
            raw = place.get(key)
            factors = []
            if isinstance(raw, dict):
                for name, value in raw.items():
                    parsed = _parse_factor(name, value)
                    if parsed:
                        factors.append(parsed)
            elif isinstance(raw, list):
                for index, item in enumerate(raw):
                    if not isinstance(item, dict):
                        continue
                    name = next((item[k] for k in NAME_KEYS if isinstance(item.get(k), str)), "Factor %d" % (index + 1))
                    parsed = _parse_factor(name, item)
                    if parsed:
                        factors.append(parsed)
            if factors:
                return factors
    return []


# --------------------------------------------------------------------------
# Extraction: sales history and calibration
# --------------------------------------------------------------------------

PRIOR_ONLY_TEXT = "Conversion is prior-only until your first launch."
CALIBRATION_SOURCE = "Stan State of the Creator Economy 2026"


def is_prior_only(report, profile):
    """True when the estimate uses no sales history, None when the input does not say.

    The engine's own weight on the creator's data is the first choice, because
    it is what the simulation actually used. The profile is the fallback.
    """
    basis = report.get("conversion_basis")
    if isinstance(basis, str):
        return basis == "prior_only"
    tickets = [t for t in report.get("tickets") or [] if isinstance(t, dict)]
    feasible = [t for t in tickets if t.get("feasible", True)] or tickets
    weights = [dig(t, "conversion", "weight_on_own_data") for t in feasible]
    weights = [w for w in weights if is_number(w)]
    if weights:
        return all(w == 0 for w in weights)
    if isinstance(profile, dict):
        sales = profile.get("past_sales")
        if not isinstance(sales, dict):
            return True
        count, viewers = sales.get("count"), sales.get("viewers")
        return not (is_number(count) and is_number(viewers) and viewers > 0)
    return None


def calibration_summary(report):
    """Worst tier error and the tolerance from the engine's calibration block, or None."""
    cal = report.get("calibration")
    if not isinstance(cal, dict):
        return None
    tiers = [t for t in cal.get("tiers") or [] if isinstance(t, dict) and is_number(t.get("ratio"))]
    if not tiers:
        return None
    worst = max(tiers, key=lambda t: abs(t["ratio"] - 1.0))
    worst_error = abs(worst["ratio"] - 1.0)
    tolerance = cal.get("tolerance") if is_number(cal.get("tolerance")) else None
    within = cal.get("all_within_tolerance")
    if not isinstance(within, bool):
        within = tolerance is None or worst_error <= tolerance
    return {
        "worst_error": worst_error,
        "worst_label": worst.get("label") or worst.get("tier") or "one tier",
        "tolerance": tolerance,
        "within": within,
        "n_tiers": len(tiers),
        "creators_per_tier": cal.get("creators_per_tier"),
        "note": cal.get("note") if isinstance(cal.get("note"), str) else None,
    }


def render_flags(report, profile):
    """The note and badge row under the header stats."""
    flags = []
    if is_prior_only(report, profile):
        flags.append(
            '<div class="flag flag-prior"><span class="tag tag-amber">prior only</span>'
            '<span class="flag-text">%s</span></div>' % esc(PRIOR_ONLY_TEXT)
        )
    cal = calibration_summary(report)
    if cal:
        details = ["%d follower tiers" % cal["n_tiers"]]
        if cal["tolerance"] is not None:
            details.append("tolerance %s" % fmt_pct(cal["tolerance"]))
        details.append("checks the wiring only")
        if cal["within"]:
            tone, tag = "ok", "calibrated"
            text = "Calibrated to %s: within %.1f%%" % (CALIBRATION_SOURCE, 100.0 * cal["worst_error"])
        else:
            tone, tag = "bad", "calibration off"
            text = "Not calibrated to %s: the %s tier is %.1f%% off" % (
                CALIBRATION_SOURCE, cal["worst_label"], 100.0 * cal["worst_error"])
        flags.append(
            '<div class="flag flag-cal %s" title="%s"><span class="tag tag-%s">%s</span>'
            '<span class="flag-text">%s</span><span class="flag-detail">%s</span></div>' % (
                tone, esc(cal["note"] or ""), tone, tag, esc(text), esc(", ".join(details)))
        )
    return '<div class="flags">%s</div>' % "".join(flags) if flags else ""


# --------------------------------------------------------------------------
# Rendering: header
# --------------------------------------------------------------------------

def render_tile(label, value, extra_class="", note=None):
    note_html = '<div class="tile-note">%s</div>' % esc(note) if note else ""
    return (
        '<div class="tile %s"><div class="tile-label">%s</div>'
        '<div class="tile-value">%s</div>%s</div>'
    ) % (extra_class, esc(label), value, note_html)


def is_fictional(report, profile):
    """True when the input marks the creator as a fictional demo persona."""
    for source in (report, profile):
        if isinstance(source, dict):
            if source.get("fictional") is True or dig(source, "creator", "fictional") is True:
                return True
    return False


def persona_note(report, profile):
    """The profile's one-line `note` (the engine's label for an invented persona), or None."""
    for source in (report, profile):
        if isinstance(source, dict) and isinstance(source.get("note"), str) and source["note"].strip():
            return source["note"].strip()
    return None


def budget_text(constraints):
    """'4 hrs/week, no calls' from the constraints block, or None."""
    bits = []
    hours = constraints.get("hours_per_week")
    if is_number(hours):
        bits.append("%g %s/week" % (hours, "hr" if hours == 1 else "hrs"))
    calls = constraints.get("calls")
    if isinstance(calls, bool):
        bits.append("calls OK" if calls else "no calls")
    return ", ".join(bits) or None


def render_factor(factor):
    score = factor["score"]
    whisker = range_text = ""
    title = "%s: %.2f" % (factor["name"], score)
    if factor["low"] is not None:
        left = 100.0 * factor["low"]
        width = max(0.0, 100.0 * (factor["high"] - factor["low"]))
        whisker = '<span class="whisker" style="left:%.2f%%;width:%.2f%%"></span>' % (left, width)
        title = "%s: %.2f, range %.2f to %.2f" % (factor["name"], score, factor["low"], factor["high"])
        range_text = '<span class="f-range">%.2f to %.2f</span>' % (factor["low"], factor["high"])
    flag = '<span class="f-flag">thin evidence</span>' if factor["insufficient"] else ""
    quote = ""
    if factor["quotes"]:
        extra = len(factor["quotes"]) - 1
        more = '<span class="f-more">+%d more</span>' % extra if extra else ""
        quote = '<div class="f-quote" title="%s"><q>%s</q>%s</div>' % (
            esc(" / ".join(factor["quotes"])), esc(factor["quotes"][0]), more)
    basis = ' title="%s"' % esc(factor["basis"]) if factor.get("basis") else ""
    return (
        '<div class="factor"><div class="f-row">'
        '<span class="f-name"%s>%s%s</span>'
        '<span class="f-track" data-tip="%s"><span class="f-fill" style="width:%.2f%%"></span>%s</span>'
        '<span class="f-val"><b>%.2f</b>%s</span>'
        '</div>%s</div>'
    ) % (basis, esc(factor["name"]), flag, esc(title), 100.0 * score, whisker, score, range_text, quote)


def render_factors(factors):
    """The factor sheet block, or nothing when the input has no factors."""
    if not factors:
        return ""
    hint_bits = ["each factor is scored 0 to 1"]
    if any(f["low"] is not None for f in factors):
        hint_bits.append("the line under a bar is its error bar")
    if any(f["quotes"] for f in factors):
        hint_bits.append("the quote is the evidence behind the score")
    return (
        '<section class="block factors-block">'
        '<div class="strip"><span>Factor sheet</span><span>%s</span></div>'
        '<div class="factors%s">%s</div></section>'
    ) % (esc(", ".join(hint_bits)), " fit" if len(factors) <= 8 else "", "".join(render_factor(f) for f in factors))


def render_header(report, profile, niche):
    profile = profile if isinstance(profile, dict) else {}
    creator = dict(dig(profile, "creator") or {})
    creator.update(report.get("creator") or {})
    audience = dict(dig(profile, "audience") or {})
    audience.update(report.get("audience") or {})
    constraints = dict(dig(profile, "constraints") or {})
    constraints.update(report.get("constraints") or {})
    handle = creator.get("handle") or creator.get("name") or "Creator"
    name = creator.get("name") if creator.get("handle") else None

    meta_bits = []
    if report.get("model_version"):
        meta_bits.append("MODEL " + esc(report["model_version"]))
    if report.get("seed") is not None:
        meta_bits.append("SEED " + esc(report["seed"]))
    if is_number(report.get("n_draws")):
        meta_bits.append(fmt_int(report["n_draws"]) + " DRAWS")
    if is_number(report.get("horizon_days")):
        meta_bits.append("%s DAYS" % fmt_int(report["horizon_days"]))

    name_bits = []
    if name:
        name_bits.append(esc(name))
    if is_fictional(report, profile):
        note = persona_note(report, profile)
        name_bits.append('<span class="tag tag-quiet"%s>Fictional demo persona</span>' % (
            ' title="%s"' % esc(note) if note else ""))
    name_html = '<div class="realname">%s</div>' % "".join(name_bits) if name_bits else ""
    about = [esc(creator[key].strip()) for key in ("occupation", "location")
             if isinstance(creator.get(key), str) and creator[key].strip()]
    if about:
        name_html += '<div class="about">%s</div>' % " &middot; ".join(about)

    platform = audience.get("platform")
    tiles = [render_tile(
        "Followers",
        esc(fmt_count(audience.get("followers"))),
        "tile-hero",
        note=("on " + str(platform)) if platform else None,
    )]
    if niche:
        tiles.append(render_tile("Niche", esc(niche), "tile-text tile-wide"))
    else:
        tiles.append(render_tile("Niche", "not in the input", "tile-text tile-missing"))
    budget = budget_text(constraints)
    budget_html = ""
    if budget:
        budget_html = (
            '<div class="budget"><span class="tile-label">Budget</span>'
            '<span class="budget-value">%s</span></div>'
        ) % esc(budget)

    stats = []
    if is_number(audience.get("avg_views_per_post")):
        stats.append(render_tile("Avg views per post", esc(fmt_count(audience["avg_views_per_post"]))))
    if audience.get("tier_label"):
        note = None
        if is_number(audience.get("stan_tier_mean_monthly_revenue")):
            note = "tier mean %s a month" % fmt_money(audience["stan_tier_mean_monthly_revenue"])
        stats.append(render_tile("Follower tier", esc(audience["tier_label"]), note=note))
    if is_number(constraints.get("income_target")):
        stats.append(render_tile("Month 1 target", esc(fmt_money(constraints["income_target"]))))
    if is_number(report.get("hours_budget_30_days")):
        stats.append(render_tile("Time budget", esc("%g h" % report["hours_budget_30_days"]), note="over 30 days"))

    return (
        '<header class="tear">'
        '<div class="strip"><span>Tear sheet</span><span>%s</span></div>'
        '<div class="tear-main">'
        '<div class="ident"><div class="handle">%s</div>%s%s</div>'
        '%s'
        '</div>%s%s</header>'
    ) % (
        " &middot; ".join(meta_bits),
        esc(handle),
        name_html,
        budget_html,
        "".join(tiles),
        '<div class="stats secondary">%s</div>' % "".join(stats) if stats else "",
        render_flags(report, profile),
    )


# --------------------------------------------------------------------------
# Rendering: audience panel ("the asset")
# --------------------------------------------------------------------------

LABEL_KEYS = ("label", "name", "country", "code", "band", "gender", "language", "key")
SHARE_KEYS = ("share", "value", "pct", "percent", "percentage", "fraction")
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
SPONSORED_NOTE = "excluded from reach fit"

PS_W, PS_H = 760.0, 300.0
PS_LEFT, PS_RIGHT, PS_TOP, PS_BOTTOM = 80.0, 132.0, 18.0, 42.0


def parse_shares(raw):
    """[(label, share 0 to 1)] from a list of {label, share} items or a {label: share} map.

    Shares may be fractions or percentages; if any value is above 1 the whole
    block is read as percentages.
    """
    pairs = []
    if isinstance(raw, dict):
        for label, value in raw.items():
            if isinstance(value, dict):
                value = next((value[k] for k in SHARE_KEYS if is_number(value.get(k))), None)
            if is_number(value):
                pairs.append((str(label), float(value)))
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                label = next((item[k] for k in LABEL_KEYS if isinstance(item.get(k), str) and item[k].strip()), None)
                value = next((item[k] for k in SHARE_KEYS if is_number(item.get(k))), None)
                if label is not None and value is not None:
                    pairs.append((label.strip(), float(value)))
            elif isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[0], str) and is_number(item[1]):
                pairs.append((item[0], float(item[1])))
    pairs = [(label, value) for label, value in pairs if value > 0]
    if any(value > 1.0 for _label, value in pairs):
        pairs = [(label, value / 100.0) for label, value in pairs]
    out = []
    for label, value in pairs:
        text = label.replace("_", " ")
        if text.islower():
            text = text[:1].upper() + text[1:]
        out.append((text, min(value, 1.0)))
    return out


def parse_date(value):
    try:
        return datetime.date.fromisoformat(str(value)[:10])
    except (TypeError, ValueError):
        return None


def parse_posts(audience):
    """Posts with a numeric view count, oldest first when every post is dated."""
    raw_posts = audience.get("posts")
    if not isinstance(raw_posts, list):
        return []
    posts = []
    for raw in raw_posts:
        if not isinstance(raw, dict) or not is_number(raw.get("views")):
            continue
        post = {
            "date": parse_date(raw.get("date")),
            "date_text": str(raw["date"]) if raw.get("date") else "",
            "label": raw["label"].strip() if isinstance(raw.get("label"), str) else "",
            "views": float(raw["views"]),
            "sponsored": raw.get("sponsored") is True,
        }
        for key in ("likes", "comments", "reposts", "shares"):
            post[key] = float(raw[key]) if is_number(raw.get(key)) else None
        posts.append(post)
    if posts and all(post["date"] for post in posts):
        posts.sort(key=lambda post: post["date"])
    return posts


def median(values):
    ordered = sorted(values)
    if not ordered:
        return None
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2.0


def fmt_compact(value):
    """1,240 as 1.2K, 15,300 as 15.3K, 2,400,000 as 2.4M."""
    if not is_number(value):
        return "n/a"
    size = abs(value)
    if size >= 1e6:
        return ("%.1f" % (value / 1e6)).rstrip("0").rstrip(".") + "M"
    if size >= 1e5:
        return "%.0fK" % (value / 1e3)
    if size >= 1e3:
        return ("%.1f" % (value / 1e3)).rstrip("0").rstrip(".") + "K"
    return "%.0f" % value


def fmt_small_pct(value):
    """A rate that is usually well under 10%, with enough digits to read."""
    if not is_number(value):
        return "n/a"
    pct = 100.0 * value
    if pct >= 10:
        return "%.0f%%" % pct
    if pct >= 1:
        return "%.1f%%" % pct
    return "%.2f%%" % pct


def fmt_day(date):
    return "%s %d" % (MONTHS[date.month - 1], date.day)


def _floor_125(value):
    power = 10.0 ** math.floor(math.log10(value))
    for mult in (5.0, 2.0, 1.0):
        if mult * power <= value * (1 + 1e-9):
            return mult * power
    return power


def _ceil_125(value):
    power = 10.0 ** math.floor(math.log10(value))
    for mult in (1.0, 2.0, 5.0, 10.0):
        if mult * power >= value * (1 - 1e-9):
            return mult * power
    return 10.0 * power


def log_ticks(lo, hi):
    """Round tick values (1, 2, 5 times a power of ten) between lo and hi."""
    ticks = []
    exponent = int(math.floor(math.log10(lo)))
    while 10.0 ** exponent <= hi * 1.0001:
        for mult in (1, 2, 5):
            value = mult * 10.0 ** exponent
            if lo * 0.9999 <= value <= hi * 1.0001:
                ticks.append((mult, value))
        exponent += 1
    for keep in ((1, 2, 5), (1, 5), (1,)):
        chosen = [value for mult, value in ticks if mult in keep]
        if len(chosen) <= 6:
            return chosen
    return chosen


def mark_excluded(posts, signals):
    """Set post["excluded"] to the reason a post is left out of the reach fit, or None.

    The engine lists the posts it left out (signals.reach.posts_excluded); that
    list is used when present. Otherwise a sponsored post counts as left out.
    """
    listed = dig(signals, "reach", "posts_excluded")
    reasons = None
    if isinstance(listed, list):
        reasons = {}
        for item in listed:
            if isinstance(item, dict):
                key = (item.get("label") or "", str(item.get("date") or "")[:10], item.get("views"))
                reasons[key] = str(item.get("reason") or "excluded")
    for post in posts:
        if reasons is not None:
            post["excluded"] = reasons.get((post["label"], post["date_text"][:10], post["views"]))
        else:
            post["excluded"] = "sponsored" if post["sponsored"] else None
    return posts


def post_readout(post):
    bits = []
    if post["date"]:
        bits.append(fmt_day(post["date"]))
    elif post["date_text"]:
        bits.append(post["date_text"])
    if post["label"]:
        bits.append(post["label"])
    bits.append("%s views" % fmt_int(post["views"]))
    if post.get("excluded"):
        bits.append("%s, %s" % (post["excluded"], SPONSORED_NOTE))
    elif post["sponsored"]:
        bits.append("sponsored")
    return " · ".join(bits)


def source_note(sources, *paths):
    """The stated source for the first of these field paths, as a small note, or ''.

    A path with no entry of its own falls back to its parent, so
    "audience.posts" uses sources["audience"] when only that is given. The
    value "missing" marks data the creator does not have and is not shown.
    """
    if not isinstance(sources, dict):
        return ""
    for path in paths:
        parts = path.split(".")
        for cut in range(len(parts), 0, -1):
            value = sources.get(".".join(parts[:cut]))
            if isinstance(value, str) and value.strip():
                if value.strip().lower() == "missing":
                    break
                return '<div class="card-note">source: %s</div>' % esc(value.strip())
    return ""


def render_post_strip(posts, signals=None, sources=None):
    """Card with one dot per post on a log scale of views. Returns '' if nothing can be drawn."""
    plotted = [post for post in posts if post["views"] > 0]
    if not plotted:
        return ""
    organic = [post for post in plotted if not post.get("excluded")]
    left_out = [post for post in plotted if post.get("excluded")]
    mid = dig(signals, "reach", "post_fit", "median")
    if not (is_number(mid) and mid > 0):
        mid = median([post["views"] for post in organic])

    views = [post["views"] for post in plotted]
    lo, hi = _floor_125(min(views) * 0.9), _ceil_125(max(views) * 1.1)
    if hi <= lo:
        lo, hi = _floor_125(lo / 2.0), _ceil_125(hi * 2.0)
    plot_w = PS_W - PS_LEFT - PS_RIGHT
    plot_h = PS_H - PS_TOP - PS_BOTTOM
    base_y = PS_H - PS_BOTTOM
    log_lo, log_hi = math.log10(lo), math.log10(hi)

    def sy(value):
        return base_y - (math.log10(value) - log_lo) / (log_hi - log_lo) * plot_h

    dated = all(post["date"] for post in plotted)
    span = (plotted[-1]["date"] - plotted[0]["date"]).days if dated else 0
    pad = 14.0

    def sx(index):
        if dated and span > 0:
            done = (plotted[index]["date"] - plotted[0]["date"]).days / float(span)
            return PS_LEFT + pad + done * (plot_w - 2 * pad)
        return PS_LEFT + (index + 0.5) / len(plotted) * plot_w

    parts = []
    for value in log_ticks(lo, hi):
        y = sy(value)
        parts.append('<line class="grid" x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (PS_LEFT, y, PS_W - PS_RIGHT, y))
        parts.append('<text class="tick" x="%.1f" y="%.1f" text-anchor="end">%s</text>' % (PS_LEFT - 12, y + 6, fmt_compact(value)))
    parts.append('<line class="axis" x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (PS_LEFT, base_y, PS_W - PS_RIGHT, base_y))
    if dated and span > 0:
        left_label, right_label = fmt_day(plotted[0]["date"]), fmt_day(plotted[-1]["date"])
    else:
        left_label, right_label = "first listed", "last listed"
    if len(plotted) > 1:
        parts.append('<text class="tick" x="%.1f" y="%.1f">%s</text>' % (PS_LEFT, PS_H - 10, esc(left_label)))
        parts.append('<text class="tick" x="%.1f" y="%.1f" text-anchor="end">%s</text>' % (PS_W - PS_RIGHT, PS_H - 10, esc(right_label)))
    if mid is not None:
        y = sy(mid)
        parts.append('<line class="med" x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (PS_LEFT, y, PS_W - PS_RIGHT + 8, y))
        parts.append('<text class="med-cap" x="%.1f" y="%.1f">MEDIAN</text>' % (PS_W - PS_RIGHT + 16, y - 6))
        parts.append('<text class="med-val" x="%.1f" y="%.1f">%s</text>' % (PS_W - PS_RIGHT + 16, y + 20, fmt_compact(mid)))
    readouts = []
    hits = []
    for index, post in enumerate(plotted):
        x, y = sx(index), sy(post["views"])
        text = post_readout(post)
        readouts.append(text)
        kind = "spon" if post.get("excluded") else "org"
        parts.append('<circle class="pd %s" cx="%.1f" cy="%.1f" r="7"><title>%s</title></circle>' % (kind, x, y, esc(text)))
        hits.append('<circle class="phit" cx="%.1f" cy="%.1f" r="16"/>' % (x, y))
    parts.extend(hits)

    reasons = []
    for post in left_out:
        if post["excluded"] not in reasons:
            reasons.append(post["excluded"])
    summary = "%d post%s" % (len(plotted), "" if len(plotted) == 1 else "s")
    if left_out:
        summary += ", %d %s (%s)" % (len(left_out), " or ".join(reasons), SPONSORED_NOTE)
    if mid is not None:
        summary += ", median %s views" % fmt_int(mid)
    legend = []
    if organic:
        legend.append('<span><i class="k-org"></i>organic post</span>')
    if left_out:
        legend.append('<span><i class="k-spon"></i>%s: %s</span>' % (esc(" or ".join(reasons)), esc(SPONSORED_NOTE)))
    if mid is not None:
        legend.append('<span><i class="k-med"></i>median of the posts in the fit</span>')
    engine_note = dig(signals, "reach", "note")
    say = '<div class="card-say">%s</div>' % esc(engine_note) if isinstance(engine_note, str) and engine_note else ""
    return (
        '<div class="card posts-card"><div class="card-title">Views per post<span>log scale, one dot per post</span></div>'
        '<svg class="post-svg" viewBox="0 0 %d %d" role="img" tabindex="0" aria-label="%s" data-posts="%s">%s</svg>'
        '<div class="post-legend">%s</div>'
        '<div class="post-read" data-role="post-read">%s</div>%s%s</div>'
    ) % (
        PS_W, PS_H, esc("Views per post on a log scale: " + summary),
        esc(json.dumps(readouts, separators=(",", ":"))), "".join(parts),
        "".join(legend), esc(summary), say, source_note(sources, "audience.posts", "audience"),
    )


def render_demographics(audience, top_countries=5):
    """Thin bars for gender, age and top countries; only the groups the input carries."""
    groups = []
    gender = parse_shares(audience.get("gender"))
    if gender:
        groups.append(("Gender", gender))
    age = parse_shares(audience.get("age_bands") or audience.get("age"))
    if age:
        groups.append(("Age", age))
    countries = parse_shares(audience.get("countries"))
    title = "Top countries"
    if not countries:
        countries, title = parse_shares(audience.get("locations")), "Top locations"
    if countries:
        groups.append((title, sorted(countries, key=lambda pair: -pair[1])[:top_countries]))
    if not groups:
        return ""
    top = max(share for _title, pairs in groups for _label, share in pairs)
    blocks = []
    for group_title, pairs in groups:
        rows = "".join(
            '<div class="drow" data-tip="%s: %s"><span class="d-label">%s</span>'
            '<span class="d-track"><span class="d-fill" style="width:%.1f%%"></span></span>'
            '<span class="d-val">%s</span></div>' % (
                esc(label), fmt_pct(share), esc(label), 100.0 * share / top, fmt_pct(share))
            for label, share in pairs
        )
        blocks.append('<div class="dgroup"><div class="dg-title">%s</div>%s</div>' % (esc(group_title), rows))
    return '<div class="card demo-card"><div class="card-title">Who follows</div>%s</div>' % "".join(blocks)


def growth_rows(audience, signals=None):
    """Retention per growth window: (days, net, gross, net over gross).

    The engine's own windows (signals.momentum.windows) are used when present,
    otherwise audience.growth from the profile.
    """
    rows = []
    growth = dig(signals, "momentum", "windows")
    if not isinstance(growth, list) or not growth:
        growth = audience.get("growth")
    for window in growth if isinstance(growth, list) else []:
        if not isinstance(window, dict):
            continue
        days, net, gross = window.get("days"), window.get("net_followers"), window.get("gross_follows")
        if is_number(days) and is_number(net) and is_number(gross) and gross > 0:
            kept = window.get("retention")
            rows.append((days, net, gross, kept if is_number(kept) else net / float(gross)))
    return sorted(rows, key=lambda row: row[0])


def engagement_rates(posts, signals=None):
    """(share rate, comment rate, note). Each rate is per view over organic posts, None if unknown.

    The engine's figures (signals.intent) are used when present; they weight
    recent posts more. Otherwise the rates are pooled here: total shares or
    comments over total views of the organic posts.
    """
    intent = dig(signals, "intent")
    if isinstance(intent, dict) and (is_number(intent.get("share_rate")) or is_number(intent.get("comment_rate"))):
        bits = []
        if is_number(intent.get("posts_used")):
            bits.append("%d organic posts" % intent["posts_used"])
        if is_number(intent.get("half_life_days")):
            bits.append("recent posts weigh more (half-life %g days)" % intent["half_life_days"])
        share = intent.get("share_rate") if is_number(intent.get("share_rate")) else None
        comment = intent.get("comment_rate") if is_number(intent.get("comment_rate")) else None
        return share, comment, ", ".join(bits)
    out = []
    counted = 0
    for key in ("shares", "comments"):
        usable = [post for post in posts if not post["sponsored"] and post["views"] > 0 and post[key] is not None]
        total_views = sum(post["views"] for post in usable)
        out.append(sum(post[key] for post in usable) / total_views if total_views > 0 else None)
        counted = max(counted, len(usable))
    return out[0], out[1], "pooled over %d organic post%s" % (counted, "" if counted == 1 else "s")


def render_growth(audience, posts, signals=None, sources=None):
    rows = growth_rows(audience, signals)
    share_rate, comment_rate, rate_note = engagement_rates(posts, signals)
    parts = []
    for days, net, gross, kept in rows:
        if net >= 0:
            text = 'kept <b>%s</b> of new followers' % fmt_pct(kept)
        else:
            text = '<b class="bad">net loss</b> despite new follows'
        parts.append(
            '<div class="ret-row"><span class="ret-win">%gd</span><span class="ret-text">%s</span>'
            '<span class="ret-sub">%s%s net of %s new follows</span></div>' % (
                days, text, "+" if net >= 0 else "-", fmt_int(abs(net)), fmt_int(gross))
        )
    tiles = []
    if share_rate is not None:
        tiles.append(render_tile("Share rate", fmt_small_pct(share_rate), note="shares per view"))
    if comment_rate is not None:
        tiles.append(render_tile("Comment rate", fmt_small_pct(comment_rate), note="comments per view"))
    if not parts and not tiles:
        return ""
    if parts and tiles:
        title = "Retention and engagement"
    else:
        title = "Retention" if parts else "Engagement"
    note = '<div class="card-note">rates: %s</div>' % esc(rate_note) if tiles and rate_note else ""
    return '<div class="card growth-card"><div class="card-title">%s</div>%s%s%s%s</div>' % (
        title,
        '<div class="ret">%s</div>' % "".join(parts) if parts else "",
        '<div class="mini-stats">%s</div>' % "".join(tiles) if tiles else "",
        note,
        source_note(sources, "audience.growth") if parts else "",
    )


def _count(value):
    return value if is_number(value) and value >= 0 else None


def warm_network_of(report, profile):
    """Contacts the creator can message, from the output then the profile, or None.

    Returns {contacts, close, acquaintances, ties, rates}. close and acquaintances
    are counts (None when the input gives no split), ties the engine's tie
    multipliers, rates its outreach rate schedule (None when absent)."""
    found = {}
    for source in (dig(profile or {}, "warm_network"), report.get("warm_network")):
        if isinstance(source, dict):
            found.update(dict((k, v) for k, v in source.items() if v is not None))
    contacts = _count(found.get("reachable_contacts"))
    close = _count(found.get("close_contacts"))
    acquaintances = _count(found.get("acquaintance_contacts"))
    if contacts is None and (close or acquaintances):
        contacts = (close or 0) + (acquaintances or 0)
    if not contacts:
        return None
    if not (close or acquaintances):
        close = acquaintances = None
    ties = found.get("tie_multiplier") if isinstance(found.get("tie_multiplier"), dict) else {}
    rates = found.get("outreach_rates") if isinstance(found.get("outreach_rates"), dict) else None
    if rates is not None and not all(is_number(rates.get(k)) and rates.get(k) > 0
                                     for k in ("up_to_low_price", "from_high_price", "low_price", "high_price")):
        rates = None
    flat = found.get("outreach_purchase_rate")
    return {"contacts": contacts, "close": close, "acquaintances": acquaintances, "ties": ties,
            "rates": rates, "flat": flat if is_number(flat) and flat > 0 else None}


def outreach_rate_at(rates, price, product_type=None):
    """The engine's assumed purchase rate per contact at this price: flat below the low price and above
    the high price, log-linear in price between, the call rate for calls."""
    if product_type == "meeting" and is_number(rates.get("call")):
        return rates["call"]
    low, high = rates["low_price"], rates["high_price"]
    if price <= low or high <= low:
        return rates["up_to_low_price"]
    if price >= high:
        return rates["from_high_price"]
    t = (math.log(price) - math.log(low)) / (math.log(high) - math.log(low))
    return math.exp(math.log(rates["up_to_low_price"]) * (1 - t) + math.log(rates["from_high_price"]) * t)


def zero_audience(report, profile):
    """True when the creator has 0 followers."""
    followers = dig(report, "audience", "followers")
    if not is_number(followers):
        followers = dig(profile or {}, "audience", "followers")
    if is_number(followers):
        return followers <= 0
    return False


def channel_sales(ticket):
    """(warm, social) expected sales for one ticket, or None when the engine does not split them."""
    channels = ticket.get("channels")
    if not isinstance(channels, dict):
        return None
    warm, social = channels.get("warm_expected_sales"), channels.get("social_expected_sales")
    if not is_number(warm) or not is_number(social) or warm < 0 or social < 0:
        return None
    return warm, social


def render_warm_cards(report, profile, zero):
    """Warm network: who can be messaged, and the purchase rate per contact by price. [] when absent."""
    warm = warm_network_of(report, profile)
    if not warm:
        return []
    contacts = warm["contacts"]
    split = ""
    if warm["close"] is not None or warm["acquaintances"] is not None:
        close, acquaintances = warm["close"] or 0, warm["acquaintances"] or 0
        groups = [("Close", close, "close"), ("Acquaintances", acquaintances, "acquaintance"),
                  ("Other contacts", max(contacts - close - acquaintances, 0), "unspecified")]
        rows = []
        for label, value, key in groups:
            if not value:
                continue
            weight = warm["ties"].get(key)
            tag = ' <i>%sx</i>' % ("%g" % weight) if is_number(weight) else ""
            rows.append(
                ('<div class="drow" data-tip="%s: %s contacts">' % (label, fmt_int(value))) +
                '<span class="d-label">%s%s</span>'
                '<span class="d-track"><span class="d-fill" style="width:%.1f%%"></span></span>'
                '<span class="d-val">%s</span></div>' % (label, tag, 100.0 * value / max(contacts, 1), fmt_int(value)))
        split = '<div class="dgroup warm-split">%s</div>' % "".join(rows)
    say = ('<div class="warm-say">No audience yet: every sale here comes from people you already know.</div>'
           if zero else "")
    rates = warm["rates"]
    if rates:
        call = (", %s for calls" % fmt_pct_fine(rates["call"])) if is_number(rates.get("call")) else ""
        note = ('<div class="card-note">assumption: %s of contacts buy at %s or less, %s at %s or more%s</div>' % (
            fmt_pct_fine(rates["up_to_low_price"]), fmt_price(rates["low_price"]),
            fmt_pct_fine(rates["from_high_price"]), fmt_price(rates["high_price"]), call))
    elif warm["flat"]:
        note = ('<div class="card-note">assumption: %s of contacts buy an average product; '
                'the rate moves with price and fit</div>' % fmt_pct_fine(warm["flat"]))
    else:
        note = ""
    people = (
        '<div class="card warm-card"><div class="card-title">Warm network<span>people the creator can message '
        'directly</span></div><div class="warm-big"><b>%s</b> contacts you can message</div>%s%s%s</div>'
    ) % (fmt_int(contacts), split, say, note)

    # Purchase rate per contact, by price: the engine's schedule at each product's price, else the
    # engine's warm-channel sales for the product over the contacts.
    priced = []
    feasible, _out = split_tickets(report.get("tickets") or [])
    for ticket in feasible:
        price = ticket.get("price")
        if not is_number(price) or price <= 0:
            continue
        sales = channel_sales(ticket)
        warm_sales = sales[0] if sales else ticket.get("outreach_expected_sales")
        if rates:
            rate = outreach_rate_at(rates, price, ticket.get("type"))
        elif is_number(warm_sales):
            rate = warm_sales / contacts
        else:
            continue
        priced.append((price, ticket.get("name") or "", rate, warm_sales if is_number(warm_sales) else None))
    priced.sort(key=lambda row: (row[0], row[1]))
    cards = [(people, "minmax(0,1fr)")]
    if priced:
        top = max(row[2] for row in priced) or 1.0
        rows = "".join(
            '<div class="drow warm-rate" data-tip="%s"><span class="d-label">%s <i>%s</i></span>'
            '<span class="d-track"><span class="d-fill" style="width:%.1f%%"></span></span>'
            '<span class="d-val">%s</span><span class="warm-sales">%s</span></div>' % (
                esc("%s at %s: %s of contacts buy" % (name, fmt_price(price), fmt_pct_fine(rate))),
                fmt_price(price), esc(name), 100.0 * rate / top, fmt_pct_fine(rate),
                ("%s sales" % fmt_sales(sales)) if sales is not None else "")
            for price, name, rate, sales in priced[:6])
        cards.append((
            '<div class="card warm-rates"><div class="card-title">Purchase rate per contact, by price'
            '<span>%s</span></div>%s</div>' % (
                "the assumed rate at each price, and the expected sales from outreach" if rates
                else "expected sales from outreach over the contacts", rows),
            "minmax(0,1.4fr)"))
    return cards


def fmt_pct_fine(value):
    """A small share with one decimal below 10%: 2.6%, 0.8%."""
    if not is_number(value):
        return "n/a"
    return ("%.1f%%" % (100 * value)) if value < 0.1 else fmt_pct(value)


def render_asset(report, profile, present=False):
    """The audience panel. Every card is optional; with no data the whole section is left out.

    With no audience (0 followers) the panel is the warm network instead: the people the
    creator can message, and what each product is expected to sell to them."""
    audience = dict(report.get("audience") or {})
    if isinstance(profile, dict) and isinstance(profile.get("audience"), dict):
        audience.update(profile["audience"])
    signals = report.get("signals") if isinstance(report.get("signals"), dict) else None
    sources = report.get("sources") if isinstance(report.get("sources"), dict) else dig(profile, "sources")
    zero = zero_audience(report, profile)
    if zero:
        cards = render_warm_cards(report, profile, True)
        if not cards:
            return ""
        title, hint = "The asset: warm network", "no audience yet, so the people the creator knows"
    else:
        posts = mark_excluded(parse_posts(audience), signals)
        post_card = render_post_strip(posts, signals, sources)
        first = [(post_card, "minmax(0,1.55fr)")] if post_card else render_warm_cards(report, profile, False)[:1]
        cards = first + [
            (render_demographics(audience, 3 if present else 5), "minmax(0,1fr)"),
            (render_growth(audience, posts, signals, sources), "minmax(0,1fr)"),
        ]
        title, hint = "The asset: audience", "the creator's own analytics, platform aggregates only"
    cards = [(card, width) for card, width in cards if card]
    if not cards:
        return ""
    return (
        '<section class="block asset">'
        '<div class="strip"><span>%s</span><span>%s</span></div>'
        '<div class="asset-grid" style="grid-template-columns:%s">%s</div></section>'
    ) % (esc(title), esc(hint), " ".join(width for _card, width in cards), "".join(card for card, _width in cards))


# --------------------------------------------------------------------------
# Rendering: trade ticket table
# --------------------------------------------------------------------------

RANK_LABELS = {
    "p_sale": "chance of a first sale",
    "ev": "expected revenue",
    "ev_per_hour": "expected revenue per creator-hour",
    "sharpe": "Sharpe-like ratio",
}


def fmt_per_hour(value):
    """Dollars per creator-hour: cents below $100, whole dollars above."""
    if not is_number(value):
        return "n/a"
    return "$%.2f" % value if abs(value) < 100 else fmt_money(value)


P_CERTAIN = 0.95   # at or above this, a chance of a first sale no longer separates products
SANITY_KEYS = ("sanity", "sanity_band", "plausibility")
SANITY_VALUE_KEYS = ("purchases_per_1000", "purchases_per_1000_impressions", "per_1000", "implied", "value")
SANITY_LOW_KEYS = ("cold_traffic", "cold", "low", "lower", "floor")
SANITY_HIGH_KEYS = ("warm_email", "warm_list", "warm", "high", "upper", "ceiling")
SANITY_DEFAULT_BOUNDS = (0.01, 186.0)   # cold traffic, warm email list: purchases per 1,000 impressions


def split_tickets(tickets):
    """Feasible tickets in the engine's order, then the ones the constraints rule out."""
    feasible = [t for t in tickets if t.get("feasible", True)]
    ruled_out = [t for t in tickets if not t.get("feasible", True)]
    return feasible, ruled_out


def group_tickets(tickets):
    """(in budget, over the time budget, ruled out), each in the engine's order."""
    feasible, ruled_out = split_tickets(tickets)
    in_budget = [t for t in feasible if t.get("within_time_budget") is not False]
    over = [t for t in feasible if t.get("within_time_budget") is False]
    return in_budget, over, ruled_out


def p_sale_saturated(in_budget):
    """True when every in-budget ticket is near certain to sell once, so P(sale) cannot rank them."""
    values = [t.get("p_at_least_one_sale") for t in in_budget]
    values = [v for v in values if is_number(v)]
    return bool(values) and all(v >= P_CERTAIN for v in values)


def _first_number(obj, keys):
    for key in keys:
        if is_number(obj.get(key)):
            return float(obj[key])
    return None


def sanity_of(ticket, report):
    """(value, low, high) in purchases per 1,000 promotion impressions, or None."""
    raw = None
    for key in SANITY_KEYS:
        if isinstance(ticket.get(key), dict):
            raw = ticket[key]
            break
    if raw is None:
        return None
    value = _first_number(raw, SANITY_VALUE_KEYS)
    if value is None or value <= 0:
        return None
    shared = report.get("sanity_bounds") if isinstance(report.get("sanity_bounds"), dict) else {}
    bounds = raw.get("bounds") if isinstance(raw.get("bounds"), dict) else {}
    low = _first_number(raw, SANITY_LOW_KEYS) or _first_number(bounds, SANITY_LOW_KEYS) \
        or _first_number(shared, SANITY_LOW_KEYS) or SANITY_DEFAULT_BOUNDS[0]
    high = _first_number(raw, SANITY_HIGH_KEYS) or _first_number(bounds, SANITY_HIGH_KEYS) \
        or _first_number(shared, SANITY_HIGH_KEYS) or SANITY_DEFAULT_BOUNDS[1]
    if not (0 < low < high):
        low, high = SANITY_DEFAULT_BOUNDS
    return value, low, high


def fmt_rate_short(value):
    """A purchases-per-1,000 figure in two or three significant digits."""
    if value >= 100:
        return fmt_int(value)
    if value >= 10:
        return "%.0f" % value
    if value >= 1:
        return "%.1f" % value
    return ("%.2g" % value)


def render_sanity(found):
    """Tiny log-scale band: the two reference bounds and a dot for this ticket."""
    value, low, high = found
    lo_d, hi_d = math.log10(low) - 0.5, math.log10(high) + 0.5
    lo_d, hi_d = min(lo_d, math.log10(value) - 0.2), max(hi_d, math.log10(value) + 0.2)

    def pos(v):
        return 100.0 * (math.log10(v) - lo_d) / (hi_d - lo_d)

    inside = low <= value <= high
    return (
        '<div class="num san-val%s">%s</div>'
        '<div class="san" data-tip="%s per 1,000 promotion impressions. Reference: cold traffic %s, warm email list %s.">'
        '<span class="san-band" style="left:%.1f%%;width:%.1f%%"></span>'
        '<span class="san-dot" style="left:%.1f%%"></span></div>'
        '%s'
    ) % (
        "" if inside else " bad", fmt_rate_short(value),
        fmt_rate_short(value), fmt_rate_short(low), fmt_rate_short(high),
        pos(low), pos(high) - pos(low), pos(value),
        "" if inside else '<div class="hrs"><span class="over">outside the bounds</span></div>',
    )


def table_notes(report):
    """Warnings about the run itself (the fit spread ones), shown under the ticket table."""
    notes = []
    for text in (dig(report, "fit_spread", "warning"), dig(report, "fit_spread", "experience_warning")):
        if isinstance(text, str) and text.strip():
            notes.append(text.strip())
    for text in report.get("model_warnings") or []:
        if isinstance(text, str) and text.strip():
            notes.append(text.strip())
    seen, out = set(), []
    for text in notes:
        if text not in seen:
            seen.add(text)
            out.append(text)
    return out


RISK_MAX_CHARS = 60   # about two lines in the key risk column on a projector
GENERIC_RISK_MARKERS = ("platform prior", "more likely than not to make zero sales")


def _hours_text(value):
    try:
        return "%g" % round(float(value), 1)
    except (TypeError, ValueError):
        return str(value)


def over_budget_text(ticket):
    """'Over budget: needs 23 h, 16 h available', from the engine's flag or its key risk, or None."""
    risk = ticket.get("key_risk") if isinstance(ticket.get("key_risk"), str) else ""
    found = re.search(r"needs about ([\d.]+) creator-hours.*?more than the ([\d.]+) available", risk, re.I)
    if not found:
        flag = ticket.get("budget_flag") if isinstance(ticket.get("budget_flag"), str) else ""
        found = re.search(r"needs ([\d.]+) h\w*, you have ([\d.]+)", flag, re.I)
        if not found:
            return "Over budget" if (flag.strip() or ticket.get("within_time_budget") is False) else None
    # No-break spaces keep each number with its unit when the cell wraps.
    return "Over budget: needs %s\u00a0h, %s\u00a0h available" % (_hours_text(found.group(1)), _hours_text(found.group(2)))


def abbreviate_risk(text):
    """A risk short enough for two lines: the first clause when the whole is too long. Never an ellipsis."""
    text = " ".join(text.split())
    if len(text) <= RISK_MAX_CHARS:
        return text
    for mark in ("; ", ": ", " (", ", "):
        head = text.split(mark, 1)[0].rstrip(" .,;:")
        if 12 <= len(head) <= RISK_MAX_CHARS:
            return head + "."
    words, out = text.split(), ""
    for word in words:
        if len(out) + len(word) + 1 > RISK_MAX_CHARS:
            break
        out = (out + " " + word).strip()
    return out.rstrip(" .,;:") + "."


def specific_risks(ticket):
    """The product-specific risks for the table, as (short, full) pairs.

    Kept: a risk the profile gave for this product (compliance notes, for example), and being over
    the time budget. Left out: the engine's generic caveats (platform prior, more likely than not to
    sell nothing), which are the same for every product and are said once under the table."""
    out = []
    risk = ticket.get("key_risk") if isinstance(ticket.get("key_risk"), str) else ""
    risk = risk.strip()
    source = ticket.get("key_risk_source")
    over = over_budget_text(ticket) if ticket.get("feasible", True) else None
    is_budget_risk = bool(re.search(r"creator-hours", risk, re.I))
    if risk and not is_budget_risk:
        generic = any(m in risk.lower() for m in GENERIC_RISK_MARKERS)
        if source == "product" or (source is None and not generic):
            out.append((abbreviate_risk(risk), risk))
    if over:
        full = risk if is_budget_risk else (ticket.get("budget_flag") or over)
        out.append((over, full))
    return out


def prior_footer(tickets):
    """One line for under the table: how much of each conversion estimate is platform prior."""
    weights = [dig(t, "conversion", "weight_on_own_data") for t in tickets
               if isinstance(t, dict) and t.get("feasible", True)]
    weights = [w for w in weights if is_number(w)]
    if not weights:
        if any("platform prior" in str(t.get("key_risk") or "").lower() for t in tickets if isinstance(t, dict)):
            return ("The conversion estimates are platform prior: there is little own sales data yet, "
                    "so the ranges are wide.")
        return ""
    top = max(weights)
    if top <= 0:
        return ("Every conversion estimate is 100% platform prior: there is no own sales data yet, "
                "so the ranges are wide.")
    if top < 0.5:
        return ("Own sales data carries at most %s of the weight in any conversion estimate; the rest is "
                "platform prior, so the ranges are wide.") % fmt_pct(top)
    return ""


def hours_ai_assisted(report):
    """True when the engine says the creation hours were cut for AI-assisted writing."""
    if dig(report, "assumptions", "ai_assisted") is True:
        return True
    return any(isinstance(t, dict) and dig(t, "hours", "ai_assisted") is True for t in report.get("tickets") or [])


def ideas_label(report, profile):
    """'Ideas: Stanley (Stan AI)' when the products carry a source, from the output or the profile."""
    by_name = {}
    for product in (profile or {}).get("candidate_products") or []:
        if isinstance(product, dict) and isinstance(product.get("name"), str):
            by_name[product["name"]] = product.get("source")
    found, missing = [], 0
    for ticket in report.get("tickets") or []:
        source = ticket.get("source") or by_name.get(ticket.get("name"))
        if not isinstance(source, str) or not source.strip():
            missing += 1
            continue
        # Drop a trailing date such as ", Dec 5 2026" or ", 2026-12-05".
        source = re.sub(r",\s*([A-Z][a-z]{2,8}\.? \d{1,2},? \d{4}|\d{4}-\d{2}-\d{2})\s*$", "", source.strip())
        if source not in found:
            found.append(source)
    if not found:
        return ""
    text = "Ideas: " + ", ".join(found)
    if missing:
        text += " (%d of %d products)" % (len(report["tickets"]) - missing, len(report["tickets"]))
    return text


def render_table(report, charted_names, profile=None, rows_shown=None):
    in_budget, over, ruled_out = group_tickets(report["tickets"])
    hidden = []
    if isinstance(rows_shown, int) and rows_shown >= 0 and len(in_budget) + len(over) > rows_shown:
        listed = (in_budget + over)[:rows_shown]
        hidden = (in_budget + over)[rows_shown:]
        in_budget = [t for t in in_budget if any(t is x for x in listed)]
        over = [t for t in over if any(t is x for x in listed)]
    feasible_tickets = in_budget + over
    saturated = p_sale_saturated(in_budget)
    p90s = [dig(t, "revenue", "p90") for t in feasible_tickets]
    scale_max = max([v for v in p90s if is_number(v)] or [0.0])
    per_hour = [t.get("revenue_per_creator_hour") for t in feasible_tickets]
    per_hour_max = max([v for v in per_hour if is_number(v)] or [0.0])
    has_per_hour = any(is_number(v) for v in per_hour)
    sanity = dict((id(t), sanity_of(t, report)) for t in feasible_tickets)
    has_sanity = any(sanity.values())
    columns = 9 + int(has_per_hour) + int(has_sanity)

    def separator(text):
        return '<tr class="sep"><td colspan="%d">%s</td></tr>' % (columns, text)

    rows = []
    groups = (("in", in_budget, None),
              ("over", over, "Over your time budget"),
              ("out", ruled_out, "Considered and ruled out by the constraints"))
    index = 0
    for group, tickets, heading in groups:
        if tickets and heading:
            rows.append(separator(heading))
        for ticket in tickets:
            index += 1
            rows.append(_ticket_row(ticket, index, group, charted_names, saturated, scale_max,
                                    per_hour_max, has_per_hour, sanity.get(id(ticket)), has_sanity))
        if group == "over" and hidden:
            rows.append(_more_row(hidden, columns))

    rule = report.get("ranking_rule")
    rule = rule.strip() if isinstance(rule, str) else ""
    ideas = ideas_label(report, profile)
    metric = report.get("ranking_metric")
    ranked_by = RANK_LABELS.get(metric, metric)
    hint_bits = []
    if ranked_by:
        hint_bits.append("ranked by %s" % ranked_by)
    if (over or any(t.get("within_time_budget") is False for t in hidden)) and report.get("budget_binds") is not False:
        hint_bits.append("products that fit the time budget first")
    horizon = report.get("horizon_days") or 30

    p_head = '<th class="c-num c-p%s">P(first sale)</th>' % (" c-p-small" if saturated else "")
    rev_head = '<th class="c-num c-rev">Expected %sd rev</th>' % esc(horizon)
    rph_head = '<th class="c-num c-rph">$ per hour</th>' if has_per_hour else ""
    lead = (rev_head + rph_head + p_head) if saturated else (p_head + rev_head + rph_head)
    sanity_head = ('<th class="c-num c-san" title="Implied purchases per 1,000 promotion impressions, '
                   'on a log scale between cold traffic and a warm email list">Sales per 1k views</th>'
                   if has_sanity else "")

    notes = table_notes(report)
    notes_html = "".join('<p class="table-note">%s</p>' % esc(text) for text in notes)
    saturated_html = ""
    if saturated:
        saturated_html = (
            '<p class="table-note quiet">Every product that fits the budget is %s or more likely to make a '
            'first sale, so that column is shown small: compare on expected revenue%s.</p>'
        ) % (fmt_pct(P_CERTAIN), " and $ per hour" if has_per_hour else "")
    if any(channel_sales(t) and min(channel_sales(t)) > 0 for t in feasible_tickets):
        saturated_html += (
            '<p class="table-note quiet chan-legend"><span class="sw c1"></span>social posts'
            '<span class="sw c2"></span>warm network: where the expected sales come from</p>')
    if hours_ai_assisted(report):
        cut = dig(report, "assumptions", "ai_writing_cut")
        saturated_html += (
            '<p class="table-note quiet">Hours assume AI-assisted writing and graphics%s; '
            'recording and live delivery are not cut.</p>'
        ) % ((" (%s less on those parts)" % fmt_pct(cut)) if is_number(cut) and 0 < cut < 1 else "")
    prior = prior_footer(report["tickets"])
    if prior:
        saturated_html += '<p class="table-note quiet prior-foot">%s</p>' % esc(prior)
    return (
        '<section class="block">'
        '<div class="strip"><span>Trade tickets%s</span><span%s>%s</span></div>'
        '<div class="table-wrap"><table class="tickets%s">'
        '<thead><tr>'
        '<th class="c-rank">#</th><th class="c-prod">Product</th><th class="c-fmt">Format</th>'
        '<th class="c-num">Price</th>%s<th class="c-num c-med">Median</th>'
        '<th class="c-num">P10 to P90</th>%s<th class="c-risk">Key risk</th>'
        '</tr></thead><tbody>%s</tbody></table></div>%s%s'
        '</section>'
    ) % (
        ' <span class="ideas">%s</span>' % esc(ideas) if ideas else "",
        ' title="%s"' % esc(rule) if rule else "",
        esc(", ".join(hint_bits)), " saturated" if saturated else "",
        lead, sanity_head, "".join(rows), notes_html,
        '<div class="table-foot">%s</div>' % saturated_html if saturated_html else "",
    )


def render_channels(ticket):
    """Warm vs social expected sales under the revenue figure: a split bar, or one label when one side is zero."""
    sales = channel_sales(ticket)
    if not sales:
        return ""
    warm, social = sales
    if warm <= 0 and social <= 0:
        return ""
    if social <= 0:
        return ('<div class="chan only warm" data-tip="Every expected sale comes from people the creator messages">'
                'warm network</div>')
    if warm <= 0:
        return '<div class="chan only" data-tip="Every expected sale comes from the creator\'s posts">social posts</div>'
    share = warm / (warm + social)
    return (
        '<div class="chan" data-tip="Expected sales: %s from your posts, %s from people you message">'
        '<span class="chan-bar"><i class="cs"></i><i class="cw" style="width:%.1f%%"></i></span>'
        '<span class="chan-text"><span class="chan-w"><b>%s</b> warm</span><span class="chan-dot"> &middot; </span>'
        '<span class="chan-s"><b>%s</b> social</span></span>'
        '<span class="chan-share"><b>%s</b> warm</span></div>'
    ) % (fmt_sales(social), fmt_sales(warm), 100.0 * share, fmt_sales(warm), fmt_sales(social), fmt_pct(share))


def _more_row(hidden, columns):
    """One row naming the feasible products the table leaves out, with their chance of a first sale."""
    parts = []
    for ticket in hidden:
        bit = esc(ticket.get("name") or "unnamed")
        p_sale = ticket.get("p_at_least_one_sale")
        if is_number(p_sale):
            bit += ' <b>%s</b>' % fmt_prob(p_sale)
        if ticket.get("within_time_budget") is False:
            bit += ' <i>over budget</i>'
        parts.append('<span class="more-item">%s</span>' % bit)
    return ('<tr class="more"><td colspan="%d"><span class="more-label">%d more considered:</span> %s</td></tr>'
            % (columns, len(hidden), " &middot; ".join(parts)))


def _ticket_row(ticket, index, group, charted_names, saturated, scale_max, per_hour_max,
                has_per_hour, sanity, has_sanity):
    feasible = group != "out"
    revenue = ticket.get("revenue") or {}
    p_sale = ticket.get("p_at_least_one_sale")
    rank = ticket.get("rank", index)
    name = ticket.get("name", "Product %d" % index)

    classes = []
    if group == "out":
        classes.append("infeasible")
    if group == "over":
        classes.append("over-budget")
    if name in charted_names:
        classes.append("charted")

    kind = esc(ticket.get("type", "n/a"))
    segment = ticket.get("target_segment")
    seg_html = '<div class="seg"><span class="tag fmt-inline">%s</span><span class="seg-text">%s</span></div>' % (
        kind, "for %s" % esc(segment) if segment else "")
    tag_html = '' if feasible else '<span class="tag tag-bad">ruled out</span>'

    if feasible and is_number(p_sale):
        tone = "good" if p_sale >= 0.5 else "bad"
        size = "big" if (not saturated or p_sale < P_CERTAIN) else "small"
        p_html = (
            '<div class="num %s %s">%s</div>'
            '<div class="meter"><span class="meter-fill %s" style="width:%.1f%%"></span>'
            '<span class="meter-half"></span></div>'
        ) % (size, tone, fmt_prob(p_sale), tone, 100.0 * max(0.0, min(1.0, p_sale)))
    else:
        p_html = '<div class="num muted">n/a</div>'
    p_cell = '<td class="c-num c-p"%s>%s</td>' % (
        (' data-tip="%s: P(first sale) %s"' % (esc(name), fmt_prob(p_sale))) if feasible and is_number(p_sale) else "",
        p_html)

    rph_cell = ""
    if has_per_hour:
        rph = ticket.get("revenue_per_creator_hour")
        hours = ticket.get("creator_hours")
        if feasible and is_number(rph):
            width = 100.0 * max(0.0, rph) / per_hour_max if per_hour_max > 0 else 0.0
            hours_bits = []
            flag = ticket.get("budget_flag")
            if group == "over" and isinstance(flag, str) and flag.strip():
                text = flag.strip()
                if text.lower().startswith("over budget:"):
                    text = text.split(":", 1)[1].strip()
                hours_bits.append('<span class="over">%s</span>' % esc(text))
            else:
                if is_number(hours):
                    hours_bits.append("<span>%g h of work</span>" % round(hours, 1))
                if group == "over":
                    hours_bits.append('<span class="over">over budget</span>')
            rph_html = (
                '<div class="num rph">%s</div>'
                '<div class="meter"><span class="meter-fill" style="width:%.1f%%"></span></div>%s'
            ) % (fmt_per_hour(rph), width,
                 '<div class="hrs">%s</div>' % "".join(hours_bits) if hours_bits else "")
        else:
            rph_html = '<div class="num muted">n/a</div>'
        rph_tip = ""
        if feasible and is_number(rph):
            rph_tip = ' data-tip="%s per creator-hour%s"' % (
                fmt_per_hour(rph), (", %g h of work" % round(hours, 1)) if is_number(hours) else "")
        rph_cell = '<td class="c-num c-rph"%s>%s</td>' % (rph_tip, rph_html)

    if feasible:
        mean_html = '<div class="num big">%s</div>' % fmt_money(revenue.get("mean"))
        median_html = '<div class="num">%s</div>' % fmt_money(revenue.get("median"))
        p10, p90, mid = revenue.get("p10"), revenue.get("p90"), revenue.get("median")
        bar = ""
        if scale_max > 0 and is_number(p10) and is_number(p90):
            left = 100.0 * max(0.0, p10) / scale_max
            width = max(0.6, 100.0 * (p90 - p10) / scale_max)
            tick = ""
            if is_number(mid):
                tick = '<span class="range-med" style="left:%.2f%%"></span>' % (
                    100.0 * max(0.0, min(scale_max, mid)) / scale_max)
            bar = (
                '<div class="range">'
                '<span class="range-seg" style="left:%.2f%%;width:%.2f%%"></span>%s</div>'
            ) % (left, min(width, 100.0 - left), tick)
        range_html = (
            '<div class="num range-text">%s<span class="to">to</span>%s</div>%s'
        ) % (fmt_money(p10), fmt_money(p90), bar)
        risks = specific_risks(ticket)
        if risks:
            risk_html = "".join(
                '<div class="risk-text" data-tip="%s">%s</div>' % (esc(full), esc(short)) for short, full in risks)
        else:
            risk_html = '<div class="risk-text none">No specific risk</div>'
    else:
        mean_html = median_html = range_html = '<div class="num muted">n/a</div>'
        reason = ticket.get("key_risk") or "Not feasible under the stated constraints."
        short = re.sub(r"^not feasible:\s*", "", reason.strip(), flags=re.I)
        short = abbreviate_risk(short[:1].upper() + short[1:])
        risk_html = '<span class="out-label">Why not</span><div class="risk-text" data-tip="%s">%s</div>' % (
            esc(reason), esc(short))
    rev_cell = '<td class="c-num c-rev"%s>%s%s</td>' % (
        (' data-tip="Expected revenue %s, median %s"' % (fmt_money(revenue.get("mean")), fmt_money(revenue.get("median"))))
        if feasible else "", mean_html, render_channels(ticket) if feasible else "")
    lead = (rev_cell + rph_cell + p_cell) if saturated else (p_cell + rev_cell + rph_cell)

    sanity_cell = ""
    if has_sanity:
        sanity_cell = '<td class="c-num c-san">%s</td>' % (
            render_sanity(sanity) if (feasible and sanity) else '<div class="num muted">n/a</div>')

    return (
        '<tr class="%s">'
        '<td class="c-rank"><span class="rank">%s</span></td>'
        '<td class="c-prod"><div class="prod">%s%s</div>%s</td>'
        '<td class="c-fmt"><span class="tag">%s</span></td>'
        '<td class="c-num"><div class="num">%s</div></td>'
        '%s'
        '<td class="c-num c-med">%s</td>'
        '<td class="c-num c-range"%s>%s</td>'
        '%s'
        '<td class="c-risk">%s</td>'
        '</tr>'
    ) % (
        " ".join(classes), esc("#%s" % rank),
        esc(name), tag_html, seg_html, kind,
        fmt_price(ticket.get("price")),
        lead, median_html,
        (' data-tip="P10 %s, median %s, P90 %s; bar on a shared scale"' % (
            fmt_money(revenue.get("p10")), fmt_money(revenue.get("median")), fmt_money(revenue.get("p90"))))
        if feasible else "",
        range_html, sanity_cell, risk_html,
    )


# --------------------------------------------------------------------------
# Rendering: drivers ("why this product")
# --------------------------------------------------------------------------

CHECK_TOLERANCE = 5e-4  # relative; the engine's figures are unrounded, so this is generous


def valid_drivers(ticket):
    """The ticket's drivers block if it has what the table needs, else None."""
    drivers = ticket.get("drivers")
    if not isinstance(drivers, dict) or not is_number(drivers.get("base_rate")) or drivers["base_rate"] <= 0:
        return None
    steps = drivers.get("steps")
    if not isinstance(steps, list) or not steps:
        return None
    if not all(isinstance(step, dict) and is_number(step.get("value")) for step in steps):
        return None
    return drivers


def pick_driver_ticket(tickets):
    """The top-ranked feasible ticket, if it carries a drivers breakdown."""
    for ticket in tickets:
        if isinstance(ticket, dict) and ticket.get("feasible", True):
            return ticket if valid_drivers(ticket) else None
    return None


def _close(a, b):
    return abs(a - b) <= CHECK_TOLERANCE * max(abs(a), abs(b), 1e-300)


STABILITY_P_KEYS = ("p_top_unchanged", "p_rank1_unchanged", "p_top1_unchanged", "p_first_unchanged",
                    "p_number_one_unchanged", "top_holds", "p_unchanged")
STABILITY_N_KEYS = ("runs", "n_perturbations", "perturbations", "n_runs", "n")
STABILITY_TAU_KEYS = ("mean_kendall_tau", "kendall_tau_mean", "kendall_tau", "mean_tau")
STABILITY_PARAM_KEYS = ("most_flipping_parameter", "most_sensitive", "most_sensitive_param", "most_sensitive_parameter", "top_flip_param",
                        "flips_most", "sensitive_to")


def stability_summary(report):
    """The engine's ranking stability check as plain values, or None when absent."""
    raw = report.get("stability")
    if not isinstance(raw, dict):
        return None
    share = _first_number(raw, STABILITY_P_KEYS)
    if share is None:
        return None
    if share > 1.0:
        share = share / 100.0
    count = _first_number(raw, STABILITY_N_KEYS)
    tau = _first_number(raw, STABILITY_TAU_KEYS)
    param = None
    for key in STABILITY_PARAM_KEYS:
        value = raw.get(key)
        if isinstance(value, dict):
            value = value.get("parameter") or value.get("label") or value.get("name") or value.get("param") or value.get("key")
        if isinstance(value, str) and value.strip():
            param = value.strip()
            break
    if param is None:
        # The engine's one-at-a-time sweep: the parameter whose range flips #1 most often.
        best = 0.0
        sweep = raw.get("one_at_a_time")
        for row in sweep if isinstance(sweep, list) else []:
            if not isinstance(row, dict) or not isinstance(row.get("parameter"), str):
                continue
            flips = row.get("flip_share")
            if is_number(flips) and flips > best:
                best, param = flips, row["parameter"].strip()
    return {"share": max(0.0, min(1.0, share)), "count": count, "tau": tau, "param": param}


def render_stability(report, ticket):
    """One line: how often #1 stays #1 when the weights are perturbed. '' when absent."""
    found = stability_summary(report)
    if not found or ticket.get("rank", 1) != 1:
        return ""
    share = found["share"]
    tone = "ok" if share >= 0.8 else ("mid" if share >= 0.5 else "bad")
    if found["count"]:
        what = "of %s weight perturbations" % fmt_int(found["count"])
    else:
        what = "of the weight perturbations"
    shown = fmt_pct(share)
    if share < 1.0 and shown == "100%":
        shown = ">99%"
    text = "#1 holds in %s %s" % (shown, what)
    if found["param"]:
        head, _, tail = found["param"].partition(".")
        name = prettify(head).lower() + (" (%s)" % prettify(tail).lower() if tail else "")
        text += "; most sensitive to: %s" % name
    elif share >= 1.0:
        text += "; no single parameter flips it"
    tau = ""
    if found["tau"] is not None:
        tau = '<span class="stab-tau">mean Kendall tau %.2f</span>' % found["tau"]
    return '<p class="stab %s"><span class="stab-text">%s</span>%s</p>' % (tone, esc(text), tau)


RATE_UNIT = "sales per 1,000 promo views"


def warm_rate_tile(report, profile, ticket):
    """With no promo views at all, the warm channel's own rate: expected warm sales per 100 contacts."""
    sales = channel_sales(ticket)
    impressions = dig(ticket, "channels", "promo_impressions")
    if not sales or not (is_number(impressions) and impressions <= 0) or sales[0] <= 0:
        return None
    warm = warm_network_of(report, profile)
    if not warm:
        return None
    return 100.0 * sales[0] / warm["contacts"], warm["contacts"], sales[0]


def render_drivers(report, profile=None, whatif=None, whatif_start=None):
    """The Why this product screen. whatif: the What if data from what_if_runs, drawn beside the waterfall;
    whatif_start: (hours, ai) to start the panel at other than the build's settings (for tests)."""
    ticket = pick_driver_ticket(report["tickets"])
    if ticket is None:
        return ""
    drivers = valid_drivers(ticket)
    base = float(drivers["base_rate"])
    steps = drivers["steps"]

    # Recompute the running rate here, so the check below is independent of the engine's own column.
    running = base
    rows = []
    row_mismatch = None
    for step in steps:
        before = running
        running = running * float(step["value"])
        stated = step.get("rate_after")
        if is_number(stated) and row_mismatch is None and not _close(stated, running):
            row_mismatch = step.get("label") or step.get("key") or "a step"
        rows.append((step, before, stated if is_number(stated) else running))
    product = running
    final = drivers.get("final_rate")
    has_final = is_number(final)
    scale = max([base, product] + [after for _s, _b, after in rows] + ([final] if has_final else []))

    def pos(rate):
        return 100.0 * max(0.0, rate) / scale

    def why_cell(text):
        text = esc(text or "")
        return '<div class="why-text" title="%s">%s</div>' % (text, text)

    def bar(kind, start, end, run_in=None, run_out=None):
        """One waterfall bar, plus the running-rate line: it enters at the rate before the step and
        leaves at the rate after, so the rows join into one step line."""
        left, right = sorted((pos(start), pos(end)))
        runs = ""
        if run_in is not None:
            runs += '<span class="wf-run in" style="--f:%.4f"></span>' % (pos(run_in) / 100.0)
        if run_out is not None:
            runs += '<span class="wf-run out" style="--f:%.4f"></span>' % (pos(run_out) / 100.0)
        return (
            '<div class="wf"><span class="wf-seg %s" style="left:%.2f%%;width:%.2f%%"></span></div>%s'
        ) % (kind, left, right - left, runs)

    body = [
        '<tr class="wf-total" data-tip="Base rate %s">' % fmt_rate(base) +
        '<td class="d-step">Base rate</td>'
        '<td class="d-mult"><span class="num muted">start</span></td>'
        '<td class="d-bar">%s</td><td class="d-rate"><span class="num big">%s</span></td>'
        '<td class="d-why">%s</td></tr>' % (
            bar("base", 0.0, base, None, base), fmt_rate(base), why_cell(drivers.get("base_reason")))
    ]
    for step, before, after in rows:
        value = float(step["value"])
        if abs(value - 1.0) < 5e-4:
            tone, arrow = "flat", ""
        elif value > 1.0:
            tone, arrow = "up", '<span class="arrow">&#9650;</span>'
        else:
            tone, arrow = "down", '<span class="arrow">&#9660;</span>'
        label = step.get("label") or prettify(step.get("key") or "Step")
        body.append(
            '<tr class="wf-step %s" data-tip="%s"><td class="d-step">%s</td>'
            '<td class="d-mult"><span class="num big mult">%s&times;%.3f</span></td>'
            '<td class="d-bar">%s</td><td class="d-rate"><span class="num">%s</span></td>'
            '<td class="d-why">%s</td></tr>' % (
                tone, esc("%s: x%.3f, %s to %s" % (label, value, fmt_rate(before), fmt_rate(after))),
                esc(label), arrow, value,
                bar(tone, before, after, before, after),
                fmt_rate(after), why_cell(step.get("reason")))
        )
    shown_final = final if has_final else product
    body.append(
        '<tr class="wf-total wf-final" data-tip="Final rate %s">' % fmt_rate(shown_final) +
        '<td class="d-step">Final rate</td>'
        '<td class="d-mult"><span class="num mult-all">&times;%.3f overall</span></td>'
        '<td class="d-bar">%s</td><td class="d-rate"><span class="num big">%s</span></td>'
        '<td class="d-why">The conversion rate the simulation is centred on.</td></tr>' % (
            product / base, bar("final", 0.0, shown_final, running, None), fmt_rate(shown_final))
    )

    chain = " &times; ".join([fmt_rate(base)] + ["%.3f" % float(step["value"]) for step in steps])
    if not has_final:
        check_class, check_tag = "bad", "check"
        check_text = "The input has no final rate to check against. The steps multiply to %s." % fmt_rate(product)
    elif _close(product, final) and row_mismatch is None:
        check_class, check_tag = "ok", "check passed"
        check_text = (
            '%s = %s<span class="check-unit"> %s</span>. '
            "The steps multiply back to the final rate"
            '<span class="check-fine"> (checked on the unrounded values)</span>.'
        ) % (chain, fmt_rate(product), RATE_UNIT)
    elif not _close(product, final):
        check_class, check_tag = "bad", "check failed"
        check_text = "%s = %s, but the engine reports a final rate of %s." % (
            chain, fmt_rate(product), fmt_rate(final))
    else:
        check_class, check_tag = "bad", "check failed"
        check_text = "The running rate printed for %s does not equal the rate before it times its multiplier." % (
            esc(row_mismatch))

    facts = [esc(ticket.get("type", "")), fmt_price(ticket.get("price"))]
    if ticket.get("target_segment"):
        facts.append("for " + esc(ticket["target_segment"]))
    clipped = '<span class="tag tag-amber">multiplier clipped</span>' if drivers.get("clipped") else ""
    thesis = ticket.get("thesis")
    unit = drivers.get("unit") or "purchases per viewer"
    unit_short, th_unit = RATE_UNIT, "per 1,000 promo views"
    hint = "how the conversion rate is built, in " + RATE_UNIT
    warm_html = ""
    warm_rate = warm_rate_tile(report, profile, ticket)
    if warm_rate:
        per100, contacts, sales = warm_rate
        hint = "no promo views yet: the same multipliers scale the warm-network rate"
        warm_html = (
            '<div class="tile tile-warm" data-tip="%s expected sales from %s contacts messaged">'
            '<div class="tile-label">Warm channel</div><div class="tile-value hi">%s</div>'
            '<div class="tile-unit">sales per 100 contacts</div></div>'
        ) % (fmt_sales(sales), fmt_int(contacts), fmt_rate_short(per100))
    wi_open = wi_close = ""
    if whatif:
        start = whatif_start or (None, None)
        wi_open = '<div class="why-grid"><div class="why-main">'
        wi_close = '</div>%s</div>' % render_what_if(whatif, start[0], start[1])
    changed = bool(whatif and whatif_start and (
        _wi_num(whatif_start[0]) != whatif["default"]["h"] or bool(whatif_start[1]) != whatif["default"]["ai"]))
    return (
        '<section class="block why%s">'
        '<div class="strip"><span>Why this product</span>'
        '<span>%s</span></div>'
        '<div class="why-top"><div class="why-head"><div class="why-title"><span class="rank">%s</span><h2>%s</h2>%s</div>'
        '<div class="fan-facts">%s</div>%s</div>'
        '<div class="why-sum">'
        '<div class="tile"><div class="tile-label">Base rate</div><div class="tile-value">%s</div>'
        '<div class="tile-unit">%s</div></div>'
        '<div class="why-arrow">&times;%.2f</div>'
        '<div class="tile"><div class="tile-label">Final rate</div><div class="tile-value hi">%s</div>'
        '<div class="tile-unit">%s</div></div>%s'
        '<div class="why-unit"><span>engine unit: %s</span></div>'
        '</div></div>'
        '%s<div class="table-wrap"><table class="drivers">'
        '<thead><tr><th class="d-step">Step</th><th class="d-mult">Multiplier</th>'
        '<th class="d-bar">Waterfall<span class="wf-legend"><span class="wf-key up"></span>raises'
        '<span class="wf-key down"></span>lowers<span class="wf-key run"></span>running rate</span></th>'
        '<th class="d-rate">Rate after<span class="th-unit">%s</span></th><th class="d-why">Reason</th></tr></thead>'
        '<tbody>%s</tbody></table></div>'
        '<div class="why-foot">%s'
        '<p class="check %s"><span class="tag tag-%s">%s</span><span class="check-text">%s</span></p></div>'
        '%s</section>'
    ) % (
        " wi-changed" if changed else "", esc(hint), esc("#%s" % ticket.get("rank", 1)), esc(ticket.get("name", "")), clipped,
        " &middot; ".join(f for f in facts if f),
        '<p class="thesis">%s</p>' % esc(thesis) if thesis else "",
        fmt_rate(base), unit_short, shown_final / base, fmt_rate(shown_final), unit_short, warm_html, esc(unit),
        wi_open, th_unit, "".join(body), render_stability(report, ticket), check_class, check_class, check_tag, check_text,
        wi_close,
    )


# --------------------------------------------------------------------------
# Rendering: fan charts (inline SVG)
# --------------------------------------------------------------------------

SVG_W, SVG_H = 960.0, 470.0
M_LEFT, M_RIGHT, M_TOP, M_BOTTOM = 96.0, 150.0, 44.0, 70.0
SERIES = (("p90", "P90", "s-p90"), ("p50", "P50", "s-p50"), ("p10", "P10", "s-p10"))
INNER_KEYS = ("p25", "p75")   # drawn as a darker inner band when the engine sends them


def valid_fan(ticket):
    fan = ticket.get("fan_chart")
    if not isinstance(fan, dict):
        return None
    days = fan.get("day")
    if not isinstance(days, list) or len(days) < 2:
        return None
    for key in ("p10", "p50", "p90"):
        series = fan.get(key)
        if not isinstance(series, list) or len(series) != len(days):
            return None
        if not all(is_number(v) for v in series):
            return None
    if not all(is_number(d) for d in days) or days[-1] <= days[0]:
        return None
    return fan


def has_inner_band(fan):
    """True when the fan carries p25 and p75 series of the right length."""
    return all(isinstance(fan.get(k), list) and len(fan[k]) == len(fan["day"]) and
               all(is_number(v) for v in fan[k]) for k in INNER_KEYS)


def pick_charted(tickets, count):
    picked = []
    for ticket in tickets:
        if len(picked) >= count:
            break
        if ticket.get("feasible", True) and valid_fan(ticket):
            picked.append(ticket)
    return picked


def spread_labels(positions, gap, lo, hi):
    """Push label y positions apart so none sit closer than gap."""
    order = sorted(range(len(positions)), key=lambda i: positions[i])
    out = list(positions)
    previous = None
    for i in order:
        y = max(out[i], lo)
        if previous is not None and y - previous < gap:
            y = previous + gap
        out[i] = y
        previous = y
    overflow = (previous or 0) - hi
    if overflow > 0:
        following = None
        for i in reversed(order):
            y = out[i] - overflow if following is None else min(out[i], following - gap)
            out[i] = y
            following = y
    return out


def render_fan_svg(ticket, fan, y_max, y_step, chart_id):
    days = fan["day"]
    d0, d1 = float(days[0]), float(days[-1])
    plot_w = SVG_W - M_LEFT - M_RIGHT
    plot_h = SVG_H - M_TOP - M_BOTTOM
    base_y = SVG_H - M_BOTTOM

    def sx(day):
        return M_LEFT + (float(day) - d0) / (d1 - d0) * plot_w

    def sy(value):
        return base_y - (float(value) / y_max) * plot_h

    parts = []
    # Gridlines and y tick labels.
    ticks = int(round(y_max / y_step))
    for i in range(ticks + 1):
        value = i * y_step
        y = sy(value)
        cls = "axis" if i == 0 else "grid"
        parts.append('<line class="%s" x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (cls, M_LEFT, y, SVG_W - M_RIGHT, y))
        parts.append('<text class="tick" x="%.1f" y="%.1f" text-anchor="end">%s</text>' % (M_LEFT - 14, y + 7, fmt_axis(value, y_max)))
    # X ticks every 5 days, plus the final day.
    span = d1 - d0
    step = 5 if span <= 45 else int(math.ceil(span / 6.0 / 5.0)) * 5
    marks = [d for d in range(int(d0), int(d1) + 1, step)]
    if marks[-1] != int(d1):
        if d1 - marks[-1] < step * 0.6:
            marks[-1] = int(d1)
        else:
            marks.append(int(d1))
    for day in marks:
        x = sx(day)
        parts.append('<line class="axis" x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (x, base_y, x, base_y + 7))
        parts.append('<text class="tick" x="%.1f" y="%.1f" text-anchor="middle">%d</text>' % (x, base_y + 31, day))
    parts.append('<text class="axis-title" x="%.1f" y="%.1f" text-anchor="middle">Days since launch</text>' % (
        M_LEFT + plot_w / 2.0, SVG_H - 8))
    parts.append('<text class="axis-title" x="%.1f" y="%.1f" text-anchor="start">Cumulative revenue ($)</text>' % (
        M_LEFT - 60, M_TOP - 18))

    def points(key):
        return ["%.1f,%.1f" % (sx(d), sy(min(v, y_max))) for d, v in zip(days, fan[key])]

    upper, lower = points("p90"), points("p10")
    parts.append('<polygon class="band b-outer" points="%s"/>' % " ".join(upper + lower[::-1]))
    if has_inner_band(fan):
        parts.append('<polygon class="band b-inner" points="%s"/>' % " ".join(points("p75") + points("p25")[::-1]))
    parts.append('<polyline class="line s-p50" points="%s"/>' % " ".join(points("p50")))

    # Direct labels at the right edge, spread apart when the series end close together.
    end_x = sx(d1)
    true_y = [sy(min(fan[key][-1], y_max)) for key, _l, _c in SERIES]
    label_y = spread_labels(true_y, 28.0, M_TOP + 4, base_y)
    for (key, label, cls), ty, ly in zip(SERIES, true_y, label_y):
        if abs(ty - ly) > 6.0:
            parts.append('<line class="leader" x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (end_x + 4, ty, end_x + 12, ly))
        if key == "p50":
            parts.append('<circle class="end %s" cx="%.1f" cy="%.1f" r="5"/>' % (cls, end_x, ty))
        parts.append('<text class="end-label %s" x="%.1f" y="%.1f">%s %s</text>' % (
            cls, end_x + 14, ly + 7, label, fmt_money(fan[key][-1])))

    # Hover layer: crosshair, one dot per line, and a hit area over the whole plot.
    parts.append('<g class="hover" visibility="hidden">')
    parts.append('<line class="cross" x1="0" y1="%.1f" x2="0" y2="%.1f"/>' % (M_TOP, base_y))
    for _key, _label, cls in SERIES:
        parts.append('<circle class="dot %s" cx="0" cy="0" r="7"/>' % cls)
    parts.append('</g>')
    parts.append('<rect class="hit" x="%.1f" y="0" width="%.1f" height="%.1f"/>' % (M_LEFT - 20, plot_w + 40, SVG_H))

    data = {
        "day": days, "p10": fan["p10"], "p50": fan["p50"], "p90": fan["p90"],
        "x0": M_LEFT, "x1": SVG_W - M_RIGHT, "y0": base_y, "y1": M_TOP,
        "ymax": y_max, "w": SVG_W, "h": SVG_H,
    }
    if has_inner_band(fan):
        data["p25"], data["p75"] = fan["p25"], fan["p75"]
    title = "Cumulative revenue for %s, day %d to %d: median line, 10th to 90th percentile band" % (
        ticket.get("name", "product"), int(d0), int(d1))
    return (
        '<svg id="%s" class="fan-svg" viewBox="0 0 %d %d" role="img" tabindex="0" '
        'aria-label="%s" data-fan="%s">%s</svg>'
    ) % (chart_id, SVG_W, SVG_H, esc(title), esc(json.dumps(data, separators=(",", ":"))), "".join(parts))


def render_fan_table(fan):
    days = fan["day"]
    last = len(days) - 1
    picks = [i for i in range(len(days)) if i % 5 == 0]
    if picks[-1] != last:
        picks.append(last)
    keys = ["p10", "p25", "p50", "p75", "p90"] if has_inner_band(fan) else ["p10", "p50", "p90"]
    rows = "".join(
        "<tr><td>%d</td>%s</tr>" % (days[i], "".join("<td>%s</td>" % fmt_money(fan[k][i]) for k in keys))
        for i in picks
    )
    return (
        '<details class="fan-data"><summary>Values as a table</summary>'
        '<table><thead><tr><th>Day</th>%s</tr></thead>'
        '<tbody>%s</tbody></table></details>'
    ) % ("".join("<th>%s</th>" % k.upper() for k in keys), rows)


LAUNCH_KEYS = ("launch_timeline", "launch_week", "launch")
LAUNCH_DAY_KEYS = ("days", "day")
LAUNCH_VALUE_KEYS = ("expected_sales", "expected_daily_sales", "daily_sales", "sales", "mean")


def launch_timeline(report):
    """(ticket, days, expected sales per day, cart-close day or None) for the launch chart, or None."""
    tickets = [t for t in report.get("tickets") or [] if t.get("feasible", True)]
    sources = [(report, tickets[0] if tickets else None)] + [(t, t) for t in tickets]
    for holder, ticket in sources:
        raw = None
        for key in LAUNCH_KEYS:
            if isinstance(holder.get(key), dict):
                raw = holder[key]
                break
        if raw is None:
            continue
        values = None
        for key in LAUNCH_VALUE_KEYS:
            if isinstance(raw.get(key), list):
                values = raw[key]
                break
        if not values or not all(is_number(v) and v >= 0 for v in values):
            continue
        days = None
        for key in LAUNCH_DAY_KEYS:
            if isinstance(raw.get(key), list) and len(raw[key]) == len(values) and all(is_number(d) for d in raw[key]):
                days = raw[key]
                break
        if days is None:
            days = list(range(1, len(values) + 1))
        close = raw.get("cart_close_day")
        if not is_number(close):
            close = days[-1] if (raw.get("cart_close") is True or raw.get("shape") == "cart_close") else None
        named = raw.get("product") or raw.get("name")
        if isinstance(named, str):
            match = [t for t in tickets if t.get("name") == named]
            ticket = match[0] if match else ticket
        return ticket, [int(d) if float(d).is_integer() else d for d in days], [float(v) for v in values], close
    return None


def fmt_sales(value, fine=False):
    """Expected sales: one decimal below 10, two when `fine` (a week where no day reaches one sale)."""
    if fine and value < 1:
        return "%.2f" % value
    return "%.1f" % value if value < 10 else fmt_int(value)


def render_launch(report):
    """Small bar chart: expected sales per day over the launch week for #1. '' when absent."""
    found = launch_timeline(report)
    if not found:
        return ""
    ticket, days, values, close = found
    width, height = 960.0, 270.0
    left, right, top, bottom = 20.0, 20.0, 34.0, 66.0
    plot_w, plot_h = width - left - right, height - top - bottom
    peak = max(values) or 1.0
    fine = peak < 1.0
    slot = plot_w / len(values)
    bar_w = min(86.0, slot * 0.62)
    bar_w = min(bar_w, 56.0)
    base = top + plot_h
    parts = []
    hits = []
    peak_i = values.index(max(values))
    for i, (day, value) in enumerate(zip(days, values)):
        cx = left + slot * (i + 0.5)
        h = max(plot_h * value / peak, 1.0)
        is_close = close is not None and day == close
        parts.append('<path class="lbar%s" d="%s"/>' % (" close" if is_close else "", bar_path_up(cx - bar_w / 2, base, bar_w, h)))
        hits.append('<rect class="lhit" x="%.1f" y="%.1f" width="%.1f" height="%.1f" data-tip="Day %s: %s expected sales"/>' % (
            left + slot * i, top - 20, slot, plot_h + 40, day, fmt_sales(value, fine)))
        if i == peak_i or is_close:
            parts.append('<text class="lval" x="%.1f" y="%.1f" text-anchor="middle">%s</text>' % (
                cx, base - h - 9, fmt_sales(value, fine)))
        parts.append('<text class="tick" x="%.1f" y="%.1f" text-anchor="middle">Day %s</text>' % (
            cx, height - 36, esc(day)))
        if close is not None and day == close:
            last = i == len(values) - 1
            parts.append('<text class="tick close" x="%.1f" y="%.1f" text-anchor="%s">cart closes</text>' % (
                width - 2 if last else cx, height - 10, "end" if last else "middle"))
    parts.append('<line class="axis" x1="%.1f" x2="%.1f" y1="%.1f" y2="%.1f"/>' % (left, width - right, base, base))
    parts.extend(hits)
    total = sum(values)
    first = values[0] / total if total > 0 else 0.0
    name = (ticket or {}).get("name") or "the top product"
    rank = (ticket or {}).get("rank", 1)
    summary = "%s expected sales over %d days, %s of them on day %s" % (
        fmt_sales(total), len(values), fmt_pct(first), days[0])
    return (
        '<article class="fan launch"><div class="launch-text">'
        '<div class="fan-head"><span class="rank">%s</span><h3>Launch week: %s</h3></div>'
        '<div class="fan-facts">expected sales per day &middot; %s</div>%s</div>'
        '<svg class="launch-svg" viewBox="0 0 %d %d" role="img" aria-label="%s">%s</svg>'
        '</article>'
    ) % (esc("#%s" % rank), esc(name), esc(summary),
         '<details class="fan-data"><summary>Values as a table</summary><table><thead><tr><th>Day</th>'
         '<th>Expected sales</th></tr></thead><tbody>%s</tbody></table></details>' % "".join(
             "<tr><td>%s</td><td>%s</td></tr>" % (esc(d), fmt_sales(v, fine)) for d, v in zip(days, values)),
         width, height, esc(summary), "".join(parts))


def bar_path_up(x, base, w, h, r=4.0):
    """A vertical bar standing on the baseline, rounded only at its top (data) end."""
    r = min(r, h, w / 2.0)
    top = base - h
    return "M%.1f %.1fV%.1fQ%.1f %.1f %.1f %.1fH%.1fQ%.1f %.1f %.1f %.1fV%.1fZ" % (
        x, base, top + r, x, top, x + r, top, x + w - r, x + w, top, x + w, top + r, base)


EMPTY_FAN_TEXT = "No sales in at least 90% of simulated launches."


def fan_is_empty(fan):
    """True when the 90th percentile stays at $0 for the whole horizon: there is no fan to draw."""
    return max(fan["p90"]) <= 0


def render_empty_fan(ticket, fan, index):
    """A fan card whose plot is replaced by one line, for a product that sells nothing in 9 of 10 runs."""
    facts = [esc(ticket.get("type", "")), fmt_price(ticket.get("price"))]
    if is_number(ticket.get("p_at_least_one_sale")):
        facts.append("P(first sale) " + fmt_prob(ticket["p_at_least_one_sale"]))
    days = fan["day"]
    return (
        '<article class="fan fan-blank">'
        '<div class="fan-head"><span class="rank">%s</span><h3>%s</h3></div>'
        '<div class="fan-facts">%s</div>'
        '<div class="fan-empty" role="img" aria-label="%s"><p>%s</p>'
        '<span>P10, P50 and P90 are all $0 from day %s to day %s</span></div>'
        '</article>'
    ) % (esc("#%s" % ticket.get("rank", index + 1)), esc(ticket.get("name", "")),
         " &middot; ".join(f for f in facts if f), esc(EMPTY_FAN_TEXT), esc(EMPTY_FAN_TEXT),
         esc(days[0]), esc(days[-1]))


def render_charts(report, charted, free_y):
    if not charted:
        return (
            '<section class="block"><div class="strip"><span>Fan charts</span><span></span></div>'
            '<p class="empty">No feasible product in the input carries fan chart data.</p></section>'
        )
    fans = [valid_fan(t) for t in charted]
    shared_top = max(max(f["p90"]) for f in fans)
    cards = []
    for index, (ticket, fan) in enumerate(zip(charted, fans)):
        last = len(fan["day"]) - 1
        if fan_is_empty(fan):
            cards.append(render_empty_fan(ticket, fan, index))
            continue
        top = max(fan["p90"]) if free_y else shared_top
        y_max, y_step = nice_ceiling(top)
        legend = [
            '<span class="lg-day">DAY <b data-role="day">%d</b></span>' % fan["day"][last],
            '<span class="lg-item"><i class="key k-line"></i><span class="lg-name">P50, median</span>'
            '<b data-role="p50">%s</b></span>' % fmt_money(fan["p50"][last]),
        ]
        if has_inner_band(fan):
            legend.append(
                '<span class="lg-item lg-band"><i class="key k-inner"></i><span class="lg-name">P25 to P75</span>'
                '<b><span data-role="p25">%s</span> to <span data-role="p75">%s</span></b></span>' % (
                    fmt_money(fan["p25"][last]), fmt_money(fan["p75"][last])))
        legend.append(
            '<span class="lg-item lg-band"><i class="key k-outer"></i><span class="lg-name">P10 to P90</span>'
            '<b><span data-role="p10">%s</span> to <span data-role="p90">%s</span></b></span>' % (
                fmt_money(fan["p10"][last]), fmt_money(fan["p90"][last])))
        facts = [esc(ticket.get("type", "")), fmt_price(ticket.get("price"))]
        if is_number(ticket.get("p_at_least_one_sale")):
            facts.append("P(first sale) " + fmt_prob(ticket["p_at_least_one_sale"]))
        if ticket.get("target_segment"):
            facts.append("for " + esc(ticket["target_segment"]))
        thesis = ticket.get("thesis")
        cards.append(
            '<article class="fan">'
            '<div class="fan-head"><span class="rank">%s</span><h3>%s</h3></div>'
            '<div class="fan-facts">%s</div>'
            '<div class="legend" aria-live="off">%s</div>'
            '%s%s%s%s'
            '</article>' % (
                esc("#%s" % ticket.get("rank", index + 1)),
                esc(ticket.get("name", "")),
                " &middot; ".join(f for f in facts if f),
                "".join(legend),
                render_fan_svg(ticket, fan, y_max, y_step, "fan-%d" % (index + 1)),
                "" if has_inner_band(fan) else
                '<p class="fan-note">The engine sends the 10th, 50th and 90th percentiles only, '
                'so the darker 25th to 75th band is not drawn.</p>',
                '<p class="thesis">%s</p>' % esc(thesis) if thesis else "",
                render_fan_table(fan),
            )
        )
    scale_note = "each chart has its own dollar scale" if free_y else "same dollar scale on every chart"
    if len(charted) == 1:
        scale_note = ""
    hint = "cumulative revenue: median line, 10th to 90th percentile band"
    if scale_note:
        hint += ", " + scale_note
    return (
        '<section class="block">'
        '<div class="strip"><span>Fan charts: top %d</span><span>%s</span></div>'
        '<div class="charts charts-%d">%s</div>%s'
        '</section>'
    ) % (len(charted), esc(hint), min(len(charted), 3), "".join(cards), render_launch(report))


# --------------------------------------------------------------------------
# Rendering: price and reach surface (P(first sale) for #1, everything else held fixed)
# --------------------------------------------------------------------------

SEQ_STEPS = 10                      # sequential blue steps, one per 10 points of probability
SURF_W, SURF_H = 1120.0, 660.0      # 3D view box; the right gutter keeps a free spot for the pill at any angle
SURF_CX, SURF_CY, SURF_S = 500.0, 302.0, 232.0
SURF_ZH = 1.15                      # box height, in half-widths of the floor
SURF_YAW, SURF_PITCH = -35.0, 26.0  # default view, degrees
SURF_PITCH_MIN, SURF_PITCH_MAX = 8.0, 66.0   # never from below, never flat on top
Z_TICKS = (0.0, 0.25, 0.5, 0.75, 1.0)
PRICE_TICKS = (1, 2, 5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 100, 150, 200, 250, 300, 400, 500, 750, 1000)
REACH_TICKS = (0.1, 0.25, 0.5, 1, 2, 4, 8, 10)
HEAT_W, HEAT_H = 1000.0, 640.0
H_LEFT, H_RIGHT, H_TOP, H_BOTTOM = 120.0, 24.0, 92.0, 96.0   # the top band holds the "You are here" pill


def seq_bin(p):
    """Sequential step for a probability: 0 for 0-10%, ..., 9 for 90-100%."""
    return max(0, min(SEQ_STEPS - 1, int(p * SEQ_STEPS)))


def fmt_mult(value):
    """A reach multiplier: 0.25x, 1.1x, 4x."""
    return ("%.2g" % value) + "x"


def _increasing(values):
    return all(b >= a for a, b in zip(values, values[1:])) and values[-1] > values[0]


def _grid(raw, rows, cols):
    if not isinstance(raw, list) or len(raw) != rows:
        return None
    for row in raw:
        if not isinstance(row, list) or len(row) != cols or not all(is_number(v) for v in row):
            return None
    return [[float(v) for v in row] for row in raw]


def frac_index(values, value):
    """Fractional grid index of value on a log axis; None outside the grid."""
    logs = [math.log(v) for v in values]
    lv = math.log(value)
    if lv < logs[0] - 1e-9 or lv > logs[-1] + 1e-9:
        return None
    for k in range(len(logs) - 1):
        if logs[k] - 1e-9 <= lv <= logs[k + 1] + 1e-9:
            span = logs[k + 1] - logs[k]
            return float(k) if span <= 0 else k + max(0.0, min(1.0, (lv - logs[k]) / span))
    return float(len(values) - 1)


def _pick_ticks(values, candidates, gap=0.24):
    """Round values inside the grid, at least `gap` apart in log10, as (fractional index, value)."""
    out = []
    for c in candidates:
        f = frac_index(values, c)
        if f is None:
            continue
        if out and math.log10(c) - math.log10(out[-1][1]) < gap:
            continue
        out.append((f, c))
    return out


def valid_surface(report):
    """The engine's surface block, checked and tidied, or None."""
    raw = report.get("surface")
    if not isinstance(raw, dict):
        return None
    x, y = raw.get("x"), raw.get("y")
    if not isinstance(x, dict) or not isinstance(y, dict):
        return None
    xs, ys = x.get("values"), y.get("values")
    if not isinstance(xs, list) or not isinstance(ys, list) or len(xs) < 2 or len(ys) < 2:
        return None
    if not all(is_number(v) and v > 0 for v in xs + ys) or not _increasing(xs) or not _increasing(ys):
        return None
    p = _grid(raw.get("p_sale"), len(ys), len(xs))
    if p is None:
        return None
    p = [[max(0.0, min(1.0, v)) for v in row] for row in p]
    # Only P(first sale) is drawn: the block's expected revenue grid stays out of the page.
    current = None
    cur = raw.get("current")
    if isinstance(cur, dict) and all(is_number(cur.get(k)) for k in ("x", "y", "p_sale")) and cur["x"] > 0 and cur["y"] > 0:
        fx, fy = frac_index(xs, cur["x"]), frac_index(ys, cur["y"])
        if fx is not None and fy is not None:
            current = {"x": float(cur["x"]), "y": float(cur["y"]), "p": max(0.0, min(1.0, float(cur["p_sale"]))),
                       "fx": fx, "fy": fy, "e": None}
    xl = x.get("label") if isinstance(x.get("label"), str) and x["label"].strip() else "Price ($)"
    yl = y.get("label") if isinstance(y.get("label"), str) and y["label"].strip() else "Reach (x current)"
    return {
        "x": [float(v) for v in xs], "y": [float(v) for v in ys], "p": p, "cur": current,
        "xl": xl.strip(), "yl": yl.strip(),
        "xt": _pick_ticks(xs, PRICE_TICKS), "yt": _pick_ticks(ys, REACH_TICKS, 0.2),
        "product": raw.get("product") if isinstance(raw.get("product"), str) else None,
        "draws": raw.get("draws_per_point") if is_number(raw.get("draws_per_point")) else None,
        "axis": raw.get("axis") if isinstance(raw.get("axis"), str) else None,
    }


def here_label(sd):
    cur = sd["cur"]
    return "You are here: %s, %s reach, %s" % (fmt_price(cur["x"]), fmt_mult(cur["y"]), fmt_prob(cur["p"]))


def here_lines(sd):
    """The two lines of the 'You are here' pill."""
    cur = sd["cur"]
    return ["You are here", "%s, %s reach, %s" % (fmt_price(cur["x"]), fmt_mult(cur["y"]), fmt_prob(cur["p"]))]


# The pill: a solid label off the mesh with a short leader to the dot. The page script
# places it the same way on every redraw, so these numbers are mirrored there.
PILL_FS, PILL_LINE, PILL_PAD_X, PILL_PAD_Y, PILL_CHAR = 21.0, 26.0, 14.0, 9.0, 0.62
PILL_STEP, PILL_EDGE, PILL_CLEAR = 10.0, 6.0, 10.0
TEXT_CHAR = 0.6   # estimated glyph width, in ems, for the axis text the pill must avoid


def pill_size(lines):
    width = max(len(t) for t in lines) * PILL_FS * PILL_CHAR + 2 * PILL_PAD_X
    height = PILL_FS + (len(lines) - 1) * PILL_LINE + 2 * PILL_PAD_Y + 4
    return width, height


def text_box(x, y, anchor, size, body):
    """Estimated box (x0, y0, x1, y1) of one line of SVG text at baseline y."""
    width = len(body) * size * TEXT_CHAR
    x0 = x - width if anchor == "end" else (x - width / 2.0 if anchor == "middle" else x)
    return (x0, y - size * 0.8, x0 + width, y + size * 0.25)


def convex_hull(points):
    """Monotone chain hull of (x, y) points, counter-clockwise in screen space."""
    pts = sorted(set((round(p[0], 6), round(p[1], 6)) for p in points))
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def rect_hits_hull(box, hull):
    """True when the box (x0, y0, x1, y1) overlaps the convex polygon (separating axis test)."""
    x0, y0, x1, y1 = box
    xs, ys = [p[0] for p in hull], [p[1] for p in hull]
    if max(xs) < x0 or min(xs) > x1 or max(ys) < y0 or min(ys) > y1:
        return False
    rect = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    n = len(hull)
    for k in range(n):
        ax, ay = hull[k]
        bx, by = hull[(k + 1) % n]
        nx, ny = by - ay, ax - bx
        hp = [nx * p[0] + ny * p[1] for p in hull]
        rp = [nx * p[0] + ny * p[1] for p in rect]
        if max(rp) < min(hp) or min(rp) > max(hp):
            return False
    return True


def boxes_hit(a, b):
    return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])


def place_pill(size, dot, hull, blocks, width, height):
    """Top-left corner for the pill: the free spot nearest the dot, off the mesh and the axis text."""
    pw, ph = size
    best, best_d = None, None
    y = PILL_EDGE
    while y <= height - ph - PILL_EDGE + 1e-9:
        x = PILL_EDGE
        while x <= width - pw - PILL_EDGE + 1e-9:
            cx, cy = min(max(dot[0], x), x + pw), min(max(dot[1], y), y + ph)
            dist = (cx - dot[0]) ** 2 + (cy - dot[1]) ** 2
            if best_d is None or dist < best_d:
                grown = (x - PILL_CLEAR, y - PILL_CLEAR, x + pw + PILL_CLEAR, y + ph + PILL_CLEAR)
                if not rect_hits_hull(grown, hull) and not any(boxes_hit(grown, b) for b in blocks):
                    best, best_d = (x, y), dist
            x += PILL_STEP
        y += PILL_STEP
    if best is None:   # nowhere free inside the view: sit above the mesh
        top = min(p[1] for p in hull)
        best = (min(max(dot[0] - pw / 2.0, PILL_EDGE), width - pw - PILL_EDGE), top - ph - PILL_CLEAR)
    return best


def pill_markup(lines, corner, size, dot, radius):
    """Leader (with a surface halo), then the pill on top: surface fill, 1px border, text colour."""
    x, y = corner
    pw, ph = size
    nx, ny = min(max(dot[0], x), x + pw), min(max(dot[1], y), y + ph)
    dx, dy = dot[0] - nx, dot[1] - ny
    dist = math.hypot(dx, dy) or 1.0
    ex, ey = dot[0] - dx / dist * (radius + 3), dot[1] - dy / dist * (radius + 3)
    seg = 'x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"' % (nx, ny, ex, ey)
    out = ['<g class="s-pill-g">',
           '<line class="s-lead-halo" %s/><line class="s-lead" %s/>' % (seg, seg),
           '<rect class="s-pill" x="%.1f" y="%.1f" width="%.1f" height="%.1f" rx="6"/>' % (x, y, pw, ph)]
    for k, body in enumerate(lines):
        out.append('<text class="%s" x="%.1f" y="%.1f">%s</text>' % (
            "s-pill-t" if k == 0 else "s-pill-s", x + PILL_PAD_X, y + PILL_PAD_Y + PILL_FS * 0.8 + k * PILL_LINE,
            esc(body)))
    out.append("</g>")
    return "".join(out)


def _surf_projector(yaw, pitch):
    a, e = math.radians(yaw), math.radians(pitch)
    ca, sa, ce, se = math.cos(a), math.sin(a), math.cos(e), math.sin(e)

    def proj(u, v, p):
        z = (p - 0.5) * SURF_ZH
        x1 = u * ca - v * sa
        y1 = u * sa + v * ca
        return SURF_CX + SURF_S * x1, SURF_CY - SURF_S * (z * ce + y1 * se), y1 * ce - z * se
    return proj


def surface_markup(sd, yaw=SURF_YAW, pitch=SURF_PITCH):
    """The 3D view's SVG content at one view angle. The page script redraws the same thing on drag."""
    proj = _surf_projector(yaw, pitch)
    nx, ny, grid = len(sd["x"]), len(sd["y"]), sd["p"]

    def U(j):
        return 2.0 * j / (nx - 1) - 1.0

    def V(i):
        return 2.0 * i / (ny - 1) - 1.0

    def pt(q):
        return "%.1f,%.1f" % (q[0], q[1])

    def line(a, b, cls):
        return '<line class="%s" x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (cls, a[0], a[1], b[0], b[1])

    blocks = []

    def text(x, y, anchor, cls, body):
        blocks.append(text_box(x, y, anchor, 18.0, body))
        return '<text class="%s" x="%.1f" y="%.1f" text-anchor="%s">%s</text>' % (cls, x, y, anchor, esc(body))

    out = []
    corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
    near = min(corners, key=lambda c: proj(c[0], c[1], 0.0)[2])
    far = max(corners, key=lambda c: proj(c[0], c[1], 0.0)[2])
    centre = proj(0.0, 0.0, 0.0)
    # Floor, its grid at the tick values, and the two back walls with the z gridlines.
    out.append('<polygon class="s-floor" points="%s"/>' % " ".join(pt(proj(c[0], c[1], 0.0)) for c in corners))
    for f, _v in sd["xt"]:
        out.append(line(proj(U(f), -1.0, 0.0), proj(U(f), 1.0, 0.0), "s-grid"))
    for f, _v in sd["yt"]:
        out.append(line(proj(-1.0, V(f), 0.0), proj(1.0, V(f), 0.0), "s-grid"))
    fu, fv = far
    for p in Z_TICKS[1:]:
        out.append(line(proj(-1.0, fv, p), proj(1.0, fv, p), "s-grid"))
        out.append(line(proj(fu, -1.0, p), proj(fu, 1.0, p), "s-grid"))
    out.append(line(proj(fu, fv, 0.0), proj(fu, fv, 1.0), "s-grid"))
    # Faces, far to near, shaded by height on the sequential ramp.
    faces = []
    for i in range(ny - 1):
        for j in range(nx - 1):
            ps = (grid[i][j], grid[i][j + 1], grid[i + 1][j + 1], grid[i + 1][j])
            qs = (proj(U(j), V(i), ps[0]), proj(U(j + 1), V(i), ps[1]),
                  proj(U(j + 1), V(i + 1), ps[2]), proj(U(j), V(i + 1), ps[3]))
            faces.append((sum(q[2] for q in qs) / 4.0, i, j, qs, sum(ps) / 4.0))
    faces.sort(key=lambda f: (-f[0], f[1], f[2]))
    for _d, _i, _j, qs, avg in faces:
        out.append('<polygon class="s-face q%d" points="%s"/>' % (seq_bin(avg), " ".join(pt(q) for q in qs)))

    # Ticks on the two floor edges that meet at the corner nearest the viewer.
    left = min(corners, key=lambda c: proj(c[0], c[1], 0.0)[0])
    zc = proj(left[0], left[1], 0.0)

    def edge_ticks(ticks, fixed_v, label_of, title, along_u):
        if along_u:
            a, b = proj(-1.0, fixed_v, 0.0), proj(1.0, fixed_v, 0.0)
        else:
            a, b = proj(fixed_v, -1.0, 0.0), proj(fixed_v, 1.0, 0.0)
        mx, my = (a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0
        dx, dy = mx - centre[0], my - centre[1]
        n = math.hypot(dx, dy) or 1.0
        dx, dy = dx / n, dy / n
        anchor = "end" if dx < -0.35 else ("start" if dx > 0.35 else "middle")
        for f, value in ticks:
            q = proj(U(f), fixed_v, 0.0) if along_u else proj(fixed_v, V(f), 0.0)
            if math.hypot(q[0] - zc[0], q[1] - zc[1]) < 34:
                continue   # the P(first sale) axis labels this corner
            out.append(line(q, (q[0] + dx * 9, q[1] + dy * 9), "s-axis"))
            out.append(text(q[0] + dx * 26, q[1] + dy * 26 + 6, anchor, "s-tick", label_of(value)))
        out.append(text(mx + dx * 68, my + dy * 68 + 6, anchor, "s-title", title))

    edge_ticks(sd["xt"], near[1], fmt_price, sd["xl"], True)
    edge_ticks(sd["yt"], near[0], fmt_mult, sd["yl"], False)
    # P(first sale) axis on the left-most corner.
    bottom, top = proj(left[0], left[1], 0.0), proj(left[0], left[1], 1.0)
    out.append(line(bottom, top, "s-axis"))
    for p in Z_TICKS:
        q = proj(left[0], left[1], p)
        out.append(line(q, (q[0] - 9, q[1]), "s-axis"))
        out.append(text(q[0] - 15, q[1] + 6, "end", "s-tick", "%d%%" % round(100 * p)))
    out.append(text(top[0], top[1] - 22, "middle", "s-title", "P(first sale)"))
    # The current point: a dot on the surface, a dashed drop to the floor, and its label.
    cur = sd["cur"]
    if cur:
        u, v = U(cur["fx"]), V(cur["fy"])
        q, q0 = proj(u, v, cur["p"]), proj(u, v, 0.0)
        out.append(line(q0, q, "s-drop"))
        hull = convex_hull([proj(c[0], c[1], h)[:2] for c in corners for h in (0.0, 1.0)])
        lines = here_lines(sd)
        size = pill_size(lines)
        corner = place_pill(size, q, hull, blocks, SURF_W, SURF_H)
        out.append(pill_markup(lines, corner, size, q, 8.0))
        out.append('<circle class="s-here" cx="%.1f" cy="%.1f" r="8"/>' % (q[0], q[1]))
    out.append('<g class="s-hover" visibility="hidden"><circle class="s-ring" cx="0" cy="0" r="11"/></g>')
    return "".join(out)


def surface_tip(sd, i, j):
    """Readout for grid point (reach row i, price column j)."""
    return "Price %s, reach %s: P(first sale) %s" % (fmt_price(sd["x"][j]), fmt_mult(sd["y"][i]), fmt_prob(sd["p"][i][j]))


def render_heatmap(sd):
    """The same grid as flat cells: price across, reach up, 2px gaps."""
    nx, ny = len(sd["x"]), len(sd["y"])
    top = H_TOP if sd["cur"] else 16.0
    plot_w, plot_h = HEAT_W - H_LEFT - H_RIGHT, HEAT_H - top - H_BOTTOM
    cw, ch = plot_w / nx, plot_h / ny
    parts = []
    for i in range(ny):
        for j in range(nx):
            parts.append('<rect class="hm-cell q%d" x="%.1f" y="%.1f" width="%.1f" height="%.1f" data-tip="%s"/>' % (
                seq_bin(sd["p"][i][j]), H_LEFT + j * cw, top + (ny - 1 - i) * ch, cw, ch, esc(surface_tip(sd, i, j))))
    base = top + plot_h
    for f, value in sd["xt"]:
        x = H_LEFT + (f + 0.5) * cw
        parts.append('<text class="s-tick" x="%.1f" y="%.1f" text-anchor="middle">%s</text>' % (x, base + 30, fmt_price(value)))
    for f, value in sd["yt"]:
        y = top + (ny - 1 - f + 0.5) * ch
        parts.append('<text class="s-tick" x="%.1f" y="%.1f" text-anchor="end">%s</text>' % (H_LEFT - 12, y + 6, fmt_mult(value)))
    parts.append('<text class="s-title" x="%.1f" y="%.1f" text-anchor="middle">%s</text>' % (
        H_LEFT + plot_w / 2.0, HEAT_H - 16, esc(sd["xl"] + ", log scale")))
    parts.append('<text class="s-title" x="%.1f" y="%.1f" text-anchor="middle" transform="rotate(-90 %.1f %.1f)">%s</text>' % (
        28.0, top + plot_h / 2.0, 28.0, top + plot_h / 2.0, esc(sd["yl"] + ", log scale")))
    cur = sd["cur"]
    if cur:
        x, y = H_LEFT + (cur["fx"] + 0.5) * cw, top + (ny - 1 - cur["fy"] + 0.5) * ch
        lines = here_lines(sd)
        size = pill_size(lines)
        # The band above the cells holds the pill, centred over the dot's column where it fits.
        corner = (min(max(x - size[0] / 2.0, H_LEFT), HEAT_W - H_RIGHT - size[0]), (top - size[1]) / 2.0)
        parts.append(pill_markup(lines, corner, size, (x, y), 12.0))
        parts.append('<circle class="s-here-ring" cx="%.1f" cy="%.1f" r="12"/>' % (x, y))
        parts.append('<circle class="s-here" cx="%.1f" cy="%.1f" r="12"/>' % (x, y))
    return (
        '<svg class="heat-svg" viewBox="0 0 %d %d" role="img" aria-label="%s">%s</svg>'
    ) % (HEAT_W, HEAT_H, esc("Heatmap of P(first sale) over price and reach"), "".join(parts))


def render_surface_table(sd):
    nx, ny = len(sd["x"]), len(sd["y"])
    near = None
    if sd["cur"]:
        near = (int(round(sd["cur"]["fy"])), int(round(sd["cur"]["fx"])))
    head = "".join("<th>%s</th>" % fmt_money(v) for v in sd["x"])
    rows = []
    for i in reversed(range(ny)):
        cells = "".join(
            '<td%s>%s</td>' % (' class="here"' if near == (i, j) else "", fmt_prob(sd["p"][i][j])) for j in range(nx))
        rows.append("<tr><th>%s</th>%s</tr>" % (fmt_mult(sd["y"][i]), cells))
    return (
        '<div class="table-wrap"><table class="surf-table"><thead><tr><th class="corner">Reach \\ price</th>%s</tr></thead>'
        '<tbody>%s</tbody></table></div>'
    ) % (head, "".join(rows))


def render_surface(report):
    """The price and reach section: 3D surface, heatmap and table of the same grid. '' when absent."""
    sd = valid_surface(report)
    if sd is None:
        return ""
    tickets = report.get("tickets") or []
    ticket = tickets[0] if tickets and isinstance(tickets[0], dict) else {}
    name = sd["product"] or ticket.get("name") or "the top product"
    rank = ticket.get("rank", 1) if ticket.get("name") == name else 1
    # The dot and its figures are the ticket's own (P(first sale), expected revenue), not the grid's.
    if sd["cur"] and ticket.get("name") == name:
        if is_number(ticket.get("p_at_least_one_sale")):
            sd["cur"]["p"] = max(0.0, min(1.0, float(ticket["p_at_least_one_sale"])))
        mean = dig(ticket, "revenue", "mean")
        sd["cur"]["e"] = mean if is_number(mean) else None
    nx, ny = len(sd["x"]), len(sd["y"])
    data = {
        "x": sd["x"], "y": sd["y"], "p": sd["p"],
        "xt": [[f, fmt_price(v)] for f, v in sd["xt"]], "yt": [[f, fmt_mult(v)] for f, v in sd["yt"]],
        "xl": sd["xl"], "yl": sd["yl"],
        "xs": [fmt_price(v) for v in sd["x"]], "ys": [fmt_mult(v) for v in sd["y"]],
        "yaw": SURF_YAW, "pitch": SURF_PITCH, "pmin": SURF_PITCH_MIN, "pmax": SURF_PITCH_MAX,
        "cx": SURF_CX, "cy": SURF_CY, "s": SURF_S, "zh": SURF_ZH, "w": SURF_W, "h": SURF_H,
    }
    if sd["cur"]:
        data["cur"] = {"fx": sd["cur"]["fx"], "fy": sd["cur"]["fy"], "p": sd["cur"]["p"], "label": here_label(sd),
                       "lines": here_lines(sd)}
    side = []
    cur = sd["cur"]
    if cur:
        side.append(render_tile("You are here", "%s &middot; %s reach" % (esc(fmt_price(cur["x"])), esc(fmt_mult(cur["y"]))),
                                "", None).replace('class="tile-value"', 'class="tile-value sm"'))
        side.append(render_tile("P(first sale)", esc(fmt_prob(cur["p"])), "").replace(
            'class="tile-value"', 'class="tile-value big"'))
        if cur["e"] is not None:
            side.append(render_tile("Expected %sd revenue" % esc(report.get("horizon_days") or 30), esc(fmt_money(cur["e"])),
                                    "", "the ticket's figure").replace('class="tile-value"', 'class="tile-value sm"'))
    ramp = "".join('<i class="q%d" style="background:var(--seq-%d)"></i>' % (k, k) for k in range(SEQ_STEPS))
    notes = []
    if sd["axis"] == "warm_contacts":
        notes.append("Reach scales the warm contacts only: no audience yet.")
    elif sd["axis"] == "promo_impressions":
        notes.append("Reach scales the promotion impressions only; warm outreach is held fixed.")
    if sd["draws"]:
        notes.append("%s draws per grid point." % fmt_int(sd["draws"]))
    notes.append("%d prices x %d reach levels, both on log scales." % (nx, ny))
    return (
        '<section class="block surf">'
        '<div class="strip"><span>Price and reach</span><span>P(first sale) for %s %s, everything else held fixed</span></div>'
        '<div class="surf-wrap"><div class="surf-main">'
        '<div class="surf-bar" role="group" aria-label="View">'
        '<button type="button" data-view="3d" aria-pressed="true">3D surface</button>'
        '<button type="button" data-view="heat" aria-pressed="false">Heatmap</button>'
        '<button type="button" data-view="table" aria-pressed="false">Table</button>'
        '<span class="surf-hint">drag to rotate</span>'
        '<button type="button" class="surf-reset">Reset view</button></div>'
        '<div class="surf-view" data-view="3d">'
        '<svg class="surf-svg" viewBox="0 0 %d %d" role="img" tabindex="0" aria-label="%s" data-surface="%s">%s</svg></div>'
        '<div class="surf-view" data-view="heat" hidden>%s</div>'
        '<div class="surf-view" data-view="table" hidden>%s</div>'
        '<p class="surf-caption">Chance of a first sale across price and reach. Everything else held fixed.</p>'
        '</div><aside class="surf-side">%s'
        '<div class="surf-legend"><div class="tile-label">P(first sale)</div><div class="ramp">%s</div>'
        '<div class="ramp-ticks"><span>0%%</span><span>50%%</span><span>100%%</span></div></div>'
        '<div class="surf-read" data-role="surf-read">Hover the surface for the price, reach and P(first sale) '
        'at the nearest grid point.</div>'
        '<div class="surf-notes">%s</div></aside></div>'
        '</section>'
    ) % (
        esc("#%s" % rank), esc(name),
        SURF_W, SURF_H, esc("3D surface of P(first sale) over price and reach for %s" % name),
        esc(json.dumps(data, separators=(",", ":"))), surface_markup(sd),
        render_heatmap(sd), render_surface_table(sd),
        "".join(side), ramp, esc(" ".join(notes)),
    )


# --------------------------------------------------------------------------
# Rendering: footer and page
# --------------------------------------------------------------------------

# ---------------------------------------------------------------- what if (hours per week, AI drafting)

WHATIF_HOURS = tuple(range(1, 11))


def wi_key(hours, ai):
    return "%s|%d" % (_wi_num(hours), 1 if ai else 0)


def _wi_num(value):
    """Hours as the key and the label use them: 4, 2.5."""
    return ("%.2f" % float(value)).rstrip("0").rstrip(".")


def wi_compact(report):
    """What the What if panel needs from one engine run: the ranked tickets and the stability of #1."""
    stab = report.get("stability") if isinstance(report.get("stability"), dict) else {}
    rows = []
    for t in report.get("tickets") or []:
        if not isinstance(t, dict):
            continue
        p = t.get("p_at_least_one_sale")
        ev = dig(t, "revenue", "mean")
        hours = t.get("creator_hours")
        rows.append([t.get("name") or "", round(p, 4) if is_number(p) else 0.0, round(ev, 2) if is_number(ev) else 0.0,
                     round(hours, 2) if is_number(hours) else 0.0, t.get("within_time_budget") is not False,
                     t.get("feasible") is not False])
    budget = report.get("hours_budget_30_days")
    return {
        "budget": round(budget, 2) if is_number(budget) else None,
        "stab": stab.get("p_top_unchanged") if is_number(stab.get("p_top_unchanged")) else None,
        "runs": stab.get("runs") if is_number(stab.get("runs")) else None,
        "t": rows,
    }


def what_if_runs(report, profile, profile_path, seed, python, ai_default, engine_root=None):
    """Run the engine for hours_per_week 1 to 10 (plus the profile's own value) with AI drafting off and on.

    Same profile and seed otherwise. The build's own report fills the default position, so it shows
    exactly the numbers of the rest of the page; the engine's run at the default is kept to check that.
    """
    import concurrent.futures
    import tempfile
    base_hours = dig(profile, "constraints", "hours_per_week")
    if not is_number(base_hours):
        raise InputError("--what-if needs constraints.hours_per_week in the profile")
    hours = sorted(set(float(h) for h in WHATIF_HOURS) | {float(base_hours)})
    jobs = [(h, ai) for ai in (False, True) for h in hours]
    tmp = tempfile.mkdtemp(prefix="whatif_")

    def one(job):
        h, ai = job
        changed = json.loads(json.dumps(profile))
        changed["constraints"]["hours_per_week"] = h
        path = os.path.join(tmp, "profile_%s_%d.json" % (_wi_num(h), ai))
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(changed, handle)
        return job, wi_compact(run_engine(path, seed, python, ai, root=engine_root))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = dict(pool.map(one, jobs))
    runs = {wi_key(h, ai): run for (h, ai), run in results.items()}
    default_key = wi_key(base_hours, ai_default)
    own = wi_compact(report)
    agrees = runs.get(default_key) == own
    runs[default_key] = own
    return {
        "hours": [_wi_num(h) for h in hours],
        "default": {"h": _wi_num(base_hours), "ai": bool(ai_default)},
        "seed": seed,
        "agrees": agrees,
        "runs": runs,
    }


def _wi_pct(p):
    # Rounded as the page script rounds (floor of x + 0.5), so both print the same digits.
    return "%.1f%%" % (math.floor(p * 1000 + 0.5) / 10.0)


def _wi_money(v):
    return "$" + "{:,}".format(int(math.floor(v + 0.5)))


def _wi_h(v):
    text = "%.1f" % (math.floor(v * 10 + 0.5) / 10.0)
    return text[:-2] if text.endswith(".0") else text


def _wi_join(names):
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " and " + names[-1]


def wi_explain(data, hours, ai):
    """One line on what changed against the build's settings. The page script builds the same text."""
    d = data["default"]
    run, base = data["runs"][wi_key(hours, ai)], data["runs"][wi_key(d["h"], d["ai"])]
    top = run["t"][0][0] if run["t"] else ""
    if _wi_num(hours) == d["h"] and bool(ai) == d["ai"]:
        return "Build settings: %s hour%s a week, AI drafting %s. %s is #1." % (
            d["h"], "" if d["h"] == "1" else "s", "on" if d["ai"] else "off", top)
    lead = "At %s hour%s a week" % (_wi_num(hours), "" if _wi_num(hours) == "1" else "s")
    if bool(ai) != d["ai"]:
        lead += " with AI drafting" if ai else " without AI drafting"

    def fits(r):
        return [row[0] for row in r["t"] if row[4] and row[5]]
    now, before = fits(run), fits(base)
    hours_of = {row[0]: row[3] for row in run["t"]}
    lost = [n for n in before if n not in now]
    gained = [n for n in now if n not in before]
    clauses = []
    if lost:
        clauses.append(_wi_join(["%s (%s h)" % (n, _wi_h(hours_of.get(n, 0.0))) for n in lost]) +
                       (" no longer fits" if len(lost) == 1 else " no longer fit"))
    if gained:
        clauses.append(_wi_join(["%s (%s h)" % (n, _wi_h(hours_of.get(n, 0.0))) for n in gained]) +
                       (" now fits" if len(gained) == 1 else " now fit"))
    if not lost and not gained:
        clauses.append("the same products fit")
    if not now:
        clauses.append("nothing fits the %s h available" % _wi_h(run["budget"] or 0.0))
    elif top != base["t"][0][0]:
        clauses.append("%s moves to #1" % top)
    else:
        clauses.append("%s stays #1" % top)
    return lead + ", " + "; ".join(clauses) + "."


def wi_out_html(data, hours, ai):
    """The part of the panel that changes: the explanation, the #1 card and the ranking.
    The page script renders the same markup for the other settings."""
    run = data["runs"][wi_key(hours, ai)]
    rows = run["t"]
    parts = ['<p class="wi-explain">%s</p>' % esc(wi_explain(data, hours, ai))]
    if rows:
        name, p, ev, hrs, within, feasible = rows[0]
        fit = within and feasible
        stab = ""
        if is_number(run["stab"]):
            stab = '<div class="wi-stab">#1 holds in <b>%s</b> of %s weight perturbations</div>' % (
                _wi_pct(run["stab"]), "{:,}".format(int(run["runs"])) if is_number(run["runs"]) else "the")
        parts.append(
            '<div class="wi-top%s"><div class="wi-top-rank">#1</div><div class="wi-top-name">%s</div>'
            '<div class="wi-top-nums"><div><span class="tile-label">P(first sale)</span><b class="num">%s</b></div>'
            '<div><span class="tile-label">Expected 30d rev</span><b class="num">%s</b></div>'
            '<div><span class="tile-label">Hours</span><b class="num">%s</b></div></div>%s</div>' % (
                "" if fit else " wi-top-over", esc(name), _wi_pct(p), _wi_money(ev),
                "%s h" % _wi_h(hrs) if fit else "needs %s h" % _wi_h(hrs), stab))
    items = []
    for i, (name, p, ev, hrs, within, feasible) in enumerate(rows):
        if not feasible:
            cls, hours_text, p_text, ev_text = " wi-ruled", "ruled out", "n/a", "n/a"
        elif not within:
            cls, hours_text, p_text, ev_text = " wi-over", '<span class="over">needs %s h</span>' % _wi_h(hrs), _wi_pct(p), _wi_money(ev)
        else:
            cls, hours_text, p_text, ev_text = "", "%s h" % _wi_h(hrs), _wi_pct(p), _wi_money(ev)
        items.append(
            '<li class="wi-row%s" data-name="%s"><span class="wi-rank">#%d</span><span class="wi-name">%s</span>'
            '<span class="wi-p num">%s</span><span class="wi-ev num">%s</span><span class="wi-hrs hrs">%s</span></li>' % (
                cls, esc(name), i + 1, esc(name), p_text, ev_text, hours_text))
    budget = run["budget"]
    parts.append(
        '<div class="wi-listhead"><span>Ranking</span><span>%s</span></div><ol class="wi-list">%s</ol>' % (
            "%s h available over 30 days" % _wi_h(budget) if is_number(budget) else "", "".join(items)))
    return "".join(parts)


def render_what_if(data, hours=None, ai=None):
    """The What if panel. Starts at the build's settings unless hours and ai are given."""
    d = data["default"]
    hours = d["h"] if hours is None else _wi_num(hours)
    ai = d["ai"] if ai is None else bool(ai)
    index = data["hours"].index(hours)
    changed = not (hours == d["h"] and ai == d["ai"])
    return (
        '<aside class="whatif" data-whatif="%s">'
        '<div class="wi-head"><span>What if</span><button type="button" class="wi-reset"%s>Back to the build settings</button></div>'
        '<div class="wi-controls">'
        '<label class="wi-hours"><span class="wi-label">Hours per week <b class="wi-hval num">%s</b></span>'
        '<input type="range" class="wi-slider" min="0" max="%d" step="1" value="%d" aria-valuetext="%s hours a week"></label>'
        '<button type="button" class="wi-switch" role="switch" aria-checked="%s"><span class="wi-track"><span class="wi-knob"></span></span>'
        '<span class="wi-switch-label">AI drafting</span></button></div>'
        '<div class="wi-out" aria-live="polite">%s</div>'
        '<p class="wi-note"%s>Everything on the left is for the build settings: %s hour%s a week, AI drafting %s.</p>'
        '</aside>'
    ) % (esc(json.dumps(data, separators=(",", ":"))), "" if changed else " hidden", hours, len(data["hours"]) - 1, index,
         hours, "true" if ai else "false", wi_out_html(data, hours, ai), "" if changed else " hidden",
         d["h"], "" if d["h"] == "1" else "s", "on" if d["ai"] else "off")


# ---------------------------------------------------------------- after launch

VERDICTS = {
    "keep": ("Keep", "v-keep"),
    "pivot": ("Pivot", "v-pivot"),
    "too_early": ("Too early", "v-early"),
    # The launched product sold about as predicted and keeps selling; the next hours go into launching switch_to.
    "next_product": ("Next product", "v-next"),
}
AFTER_ALTS_SHOWN = 4


def valid_after_launch(report):
    """The engine's after_launch block when it can be drawn, else None (the screen is then left out)."""
    block = report.get("after_launch")
    if not isinstance(block, dict):
        return None
    if block.get("verdict") not in VERDICTS:
        return None
    if not isinstance(block.get("launched"), list) or not block["launched"]:
        return None
    return block


def split_reason(text):
    """(what happened, what to do): the decision sentence starts with Keep going, Switching or Too early."""
    text = (text or "").strip()
    found = re.search(r"(?:^|(?<=[.!?])\s+)((?:Keep going|Switching|Too early)\b.*)$", text, re.S)
    if not found:
        return "", text
    return text[:found.start(1)].strip(), found.group(1).strip()


def _pair_rows(rows, top):
    """Horizontal paired bars: rows of (label, value, text, class), one shared scale from 0 to top."""
    out = []
    for label, value, text, cls in rows:
        width = 0.0 if not is_number(value) or top <= 0 else max(0.0, min(100.0, 100.0 * value / top))
        out.append(
            '<div class="pair-row %s" data-tip="%s: %s"><span class="pair-label">%s</span>'
            '<span class="pair-track"><span class="pair-fill" style="width:%.2f%%"></span></span>'
            '<span class="pair-val num">%s</span></div>' % (cls, esc(label), esc(text), esc(label), width, esc(text)))
    return "".join(out)


def render_launch_result(item):
    """One launched product: predicted vs observed sales, then the posterior rate against the prediction."""
    observed = item.get("observed") or {}
    name = item.get("product") or "Launched product"
    predicted_sales = observed.get("expected_sales")
    sales = observed.get("sales")
    groups = []
    top = max([v for v in (predicted_sales, sales) if is_number(v)] or [0.0])
    days = observed.get("days")
    views = observed.get("views")
    head = "%s views over %s days" % (fmt_count(views), fmt_int(days)) if is_number(views) and is_number(days) else ""
    groups.append(
        '<div class="pair-group"><div class="pair-title">Sales from posts<span>%s</span></div>%s</div>' % (
            esc(head), _pair_rows([
                ("Predicted", predicted_sales, fmt_sales(predicted_sales) if is_number(predicted_sales) else "n/a", "p-pred"),
                ("Observed", sales, fmt_int(sales), "p-obs"),
            ], top)))
    warm = item.get("warm")
    if isinstance(warm, dict) and is_number(warm.get("sales")) and is_number(warm.get("expected_sales")):
        wtop = max(warm["expected_sales"], warm["sales"])
        sent = "%s contacts messaged%s" % (fmt_int(warm.get("sent")), " (assumed)" if warm.get("sent_assumed") else "")
        groups.append(
            '<div class="pair-group"><div class="pair-title">Sales from messages<span>%s</span></div>%s</div>' % (
                esc(sent), _pair_rows([
                    ("Predicted", warm["expected_sales"], fmt_sales(warm["expected_sales"]), "p-pred"),
                    ("Observed", warm["sales"], fmt_int(warm["sales"]), "p-obs"),
                ], wtop)))

    rate = ""
    post = item.get("posterior") or {}
    interval = post.get("interval")
    pred = item.get("predicted_rate")
    mean = post.get("mean")
    if (isinstance(interval, list) and len(interval) == 2 and all(is_number(v) for v in interval)
            and is_number(mean) and is_number(pred)):
        low, high = sorted(interval)
        axis_top = max(high, pred, mean) * 1.15 or 1.0

        def at(v):
            return 100.0 * max(0.0, min(v, axis_top)) / axis_top
        level = post.get("interval_level")
        level_text = "%s%%" % fmt_int(100 * level) if is_number(level) else "80%"
        chance = item.get("p_rate_at_least_predicted")
        weight = item.get("weight_on_observed")
        facts = []
        if is_number(chance):
            facts.append("chance the rate is at least the prediction: <b>%s</b>" % fmt_prob(chance))
        if is_number(weight):
            facts.append("launch data carries %s of the weight" % fmt_pct(weight))
        rate = (
            '<div class="rate-block"><div class="pair-title">Conversion rate<span>sales per 1,000 promo views</span></div>'
            '<div class="rate-read"><div><span class="rate-key k-post"></span>After launch <b class="num">%s</b>'
            '<span class="rate-ci">%s interval %s to %s</span></div>'
            '<div><span class="rate-key k-pred"></span>Predicted <b class="num">%s</b></div></div>'
            '<div class="rate-axis" data-tip="After launch %s (%s interval %s to %s); predicted %s per 1,000 promo views">'
            '<span class="rate-band" style="left:%.2f%%;width:%.2f%%"></span>'
            '<span class="rate-pred" style="left:%.2f%%"></span>'
            '<span class="rate-dot" style="left:%.2f%%"></span></div>'
            '<div class="rate-ticks"><span>0</span><span>%s</span></div>'
            '<div class="rate-facts">%s</div></div>'
        ) % (
            fmt_rate(mean), level_text, fmt_rate(low), fmt_rate(high), fmt_rate(pred),
            fmt_rate(mean), level_text, fmt_rate(low), fmt_rate(high), fmt_rate(pred),
            at(low), max(at(high) - at(low), 0.4), at(pred), at(mean), fmt_rate(axis_top),
            " &middot; ".join(facts))
    price = observed.get("price")
    sub = "launched at %s" % fmt_price(price) if is_number(price) else "launched"
    return (
        '<article class="al-launch"><div class="al-name">%s<span>%s</span></div>%s%s</article>'
    ) % (esc(name), esc(sub), "".join(groups), rate)


def _option_row(row, kind, switch_to, remaining, verdict=None):
    name = row.get("product") or "n/a"
    p = row.get("p_first_sale_next_30")
    feasible = row.get("feasible") is not False
    fits = row.get("fits_remaining_hours") is not False
    classes = ["opt-" + kind]
    tags = []
    if kind == "continue":
        tags.append('<span class="tag">%s</span>' % ("keeps selling" if verdict == "next_product" else "continue"))
    if switch_to and name == switch_to:
        classes.append("opt-switch")
        tags.append('<span class="tag tag-switch">%s</span>' % ("launch next" if verdict == "next_product" else "switch to"))
    if not feasible:
        classes.append("opt-out")
        hours = '<span class="muted">ruled out</span>'
        p_cell = '<span class="num muted">n/a</span>'
        ev_cell = '<span class="num muted">n/a</span>'
    else:
        p_cell = (
            '<span class="num">%s</span><div class="meter"><div class="meter-fill" style="width:%.1f%%"></div>'
            '<div class="meter-half"></div></div>' % (fmt_prob(p), 100.0 * p if is_number(p) else 0.0))
        ev_cell = '<span class="num">%s</span>' % fmt_money(row.get("ev"))
        build = row.get("build_hours")
        if kind == "continue" or (is_number(build) and build <= 0):
            hours = '<span class="hrs-ok">no new build</span>'
        elif not fits:
            classes.append("opt-over")
            # The hours left are in the table's title line.
            hours = '<span class="over">needs %s\u00a0h</span>' % _hours_text(build)
        else:
            hours = '<span class="hrs-ok">%s h build</span>' % _hours_text(build)
    return (
        '<tr class="%s"><td class="o-name"><div class="o-prod">%s</div>%s</td>'
        '<td class="o-p">%s</td><td class="o-ev">%s</td><td class="o-hrs hrs">%s</td></tr>'
    ) % (" ".join(classes), esc(name), '<div class="o-tags">%s</div>' % "".join(tags) if tags else "",
         p_cell, ev_cell, hours)


def render_next30(block):
    cont = block.get("continue")
    alts = [a for a in block.get("alternatives") or [] if isinstance(a, dict)]
    switch_to = block.get("switch_to")
    remaining = block.get("remaining_hours")
    shown = alts[:AFTER_ALTS_SHOWN]
    # The product to switch to is always on the table, even past the cut.
    if switch_to and not any(a.get("product") == switch_to for a in shown):
        shown += [a for a in alts if a.get("product") == switch_to][:1]
    hidden = len(alts) - len(shown)
    rows = []
    if isinstance(cont, dict):
        rows.append(_option_row(cont, "continue", switch_to, remaining, block.get("verdict")))
    rows.extend(_option_row(a, "alt", switch_to, remaining, block.get("verdict")) for a in shown)
    more = ('<tr class="more"><td colspan="4">+%d more alternative%s not shown</td></tr>' % (
        hidden, "" if hidden == 1 else "s")) if hidden > 0 else ""
    left = "%s build hours left this month" % _hours_text(remaining) if is_number(remaining) else ""
    return (
        '<div class="next30"><div class="pair-title">Next 30 days<span>%s</span></div>'
        '<table class="opts"><thead><tr><th class="o-name">Option</th><th class="o-p">P(first sale)</th>'
        '<th class="o-ev">Expected rev</th><th class="o-hrs">Hours</th></tr></thead><tbody>%s%s</tbody></table></div>'
    ) % (esc(left), "".join(rows), more)


def render_pivot_brief(brief):
    if not isinstance(brief, dict) or not isinstance(brief.get("brief"), str) or not brief["brief"].strip():
        return ""
    text = brief["brief"].strip()
    lead, rest = "Next idea", text
    if text.lower().startswith("next idea:"):
        rest = text[len("next idea:"):].strip()
    facts = []
    if is_number(brief.get("remaining_hours")):
        facts.append(("Build hours", "under %s" % _hours_text(brief["remaining_hours"])))
    ceiling = brief.get("max_price_for_50pct")
    if is_number(ceiling):
        top = brief.get("max_price_searched")
        facts.append(("Price for a 50% chance", "any up to %s" % fmt_price(top) if is_number(top) and ceiling >= top
                      else "%s or less" % fmt_price(ceiling)))
    elif "max_price_for_50pct" in brief:
        facts.append(("Price for a 50% chance", "none reaches it"))
    differ = brief.get("must_differ_from")
    if isinstance(differ, dict):
        parts = [str(differ[k]) if k != "price" else fmt_price(differ[k])
                 for k in ("type", "price", "target_segment") if differ.get(k) not in (None, "")]
        if parts:
            facts.append(("Change one of", " · ".join(parts)))
    return (
        '<aside class="brief"><div class="brief-head">%s</div><p class="brief-text">%s</p>%s</aside>'
    ) % (esc(lead), esc(rest), '<div class="brief-facts">%s</div>' % "".join(
        '<div><span class="tile-label">%s</span><b>%s</b></div>' % (esc(k), esc(v)) for k, v in facts) if facts else "")


def render_after_launch(report):
    """The After launch screen: verdict, predicted vs observed, the next 30 days. '' without the block."""
    block = valid_after_launch(report)
    if block is None:
        return ""
    verdict = block["verdict"]
    word, cls = VERDICTS[verdict]
    switch_to = block.get("switch_to")
    if verdict == "next_product":
        # Our own headline; the engine's reason, whole, underneath. The headline names the product, so the badge does not.
        decision = "It worked. Next: %s" % switch_to if switch_to else "It worked."
        happened = (block.get("reason") or "").strip()
        badge_to = ""
    else:
        happened, decision = split_reason(block.get("reason"))
        badge_to = '<span class="v-to">%s</span>' % esc(switch_to) if switch_to else ""
    launches = "".join(render_launch_result(item) for item in block["launched"] if isinstance(item, dict))
    assumptions = [a for a in block.get("assumptions") or [] if isinstance(a, str)]
    notes = ('<details class="al-notes"><summary>Assumptions</summary><ul>%s</ul></details>' % "".join(
        "<li>%s</li>" % esc(a) for a in assumptions)) if assumptions else ""
    return (
        '<section class="block after">'
        '<div class="strip"><span>After launch</span><span>launch week against the prediction, and what to do next</span></div>'
        '<div class="verdict-row"><div class="verdict %s" role="status"><span class="v-word">%s</span>%s</div>'
        '<div class="v-reason"><p class="v-decision">%s</p>%s</div></div>'
        '%s'
        '<div class="al-grid"><div class="al-left">%s</div><div class="al-right">%s</div></div>%s'
        '</section>'
    ) % (cls, esc(word), badge_to,
         esc(decision), '<p class="v-happened">%s</p>' % esc(happened) if happened else "",
         # The next-idea card is for a pivot only.
         render_pivot_brief(block.get("pivot_brief")) if verdict == "pivot" else "",
         launches, render_next30(block), notes)


# ---------------------------------------------------------------- sharing chain (referral)

def _band(raw, low, high):
    p10, p90 = raw.get(low), raw.get(high)
    return (float(p10), float(p90)) if is_number(p10) and is_number(p90) and p90 >= p10 else None


def _hop_row(raw):
    """One by_hop entry as (hop, recipients, buyers, people band, buyers band); None when a required number
    is missing. The engine sends recipients_p10/p90 and buyers_p10/p90; a bare p10/p90 is read as the people band."""
    if not isinstance(raw, dict):
        return None
    if not all(is_number(raw.get(k)) for k in ("hop", "recipients", "buyers")):
        return None
    people = _band(raw, "recipients_p10", "recipients_p90") or _band(raw, "p10", "p90")
    return int(raw["hop"]), float(raw["recipients"]), float(raw["buyers"]), people, _band(raw, "buyers_p10", "buyers_p90")


def _prob_1dp(value):
    """A probability with one decimal (88.2%), so a small lift from sharing stays visible."""
    if not is_number(value) or value >= 0.9995 or value < 0.0005:
        return fmt_prob(value)
    return "%.1f%%" % (100.0 * value)


def observed_hops(block):
    """The observed block's hops, by hop number: {hop: {sent, opened, bought, reshared}} with the numbers it has.
    A hop needs sent and bought to be drawn."""
    observed = block.get("observed")
    if not isinstance(observed, dict) or not isinstance(observed.get("by_hop"), list):
        return {}
    out = {}
    for raw in observed["by_hop"]:
        if isinstance(raw, dict) and all(is_number(raw.get(k)) for k in ("hop", "sent", "bought")):
            out[int(raw["hop"])] = {k: float(raw[k]) for k in ("sent", "opened", "bought", "reshared") if is_number(raw.get(k))}
    return out


def _share(value):
    """A share as a whole percentage, or one decimal under 10%."""
    pct = 100.0 * value
    return ("%.1f%%" % pct) if pct < 10 else ("%d%%" % int(pct + 0.5))


def observed_rates_sentence(block):
    """The open and reshare rates the engine estimates after the observed hops, in words."""
    observed = block.get("observed")
    if not isinstance(observed, dict):
        return ""
    parts = []
    for key, what in (("open_rate", "of recipients open it"), ("reshare_p", "of those who open pass it on")):
        rate = observed.get(key)
        if isinstance(rate, dict) and is_number(rate.get("mean")):
            text = "%s %s" % (_share(rate["mean"]), what)
            if is_number(rate.get("p10")) and is_number(rate.get("p90")):
                text += " (%s to %s)" % (_share(rate["p10"]), _share(rate["p90"]))
            parts.append(text)
    return ("After the observed hops: %s." % "; ".join(parts)) if parts else ""


def valid_referral(report):
    """The engine's referral block when it can be drawn, else None (the panel is then left out).

    Shape: r, r_interval, by_hop [{hop, recipients, buyers, p10, p90}], extra_buyers,
    per_ticket [{name, p_first_sale_without, p_first_sale_with}], drops_off_at_hop,
    observed (optional), assumptions.
    """
    block = report.get("referral")
    if not isinstance(block, dict) or not isinstance(block.get("by_hop"), list):
        return None
    hops = [row for row in (_hop_row(raw) for raw in block["by_hop"]) if row is not None]
    if not hops:
        return None
    return block, sorted(hops)


def _r_text(value):
    return "%.2g" % value


def r_sentence(r, interval):
    """r in words: how many new sharers each sharer brings, and what that means for the chain."""
    if r < 1:
        fate = "so the chain fades"
    elif r < 1.05:
        fate = "so the chain about holds steady"
    else:
        fate = "so the chain keeps growing"
    text = "Each sharer leads to about %s new sharers, %s." % (_r_text(r), fate)
    if isinstance(interval, list) and len(interval) == 2 and all(is_number(v) for v in interval):
        low, high = sorted(interval)
        text += " Range %s to %s." % (_r_text(low), _r_text(high))
    return text


def render_referral(report):
    """Sharing chain: r, people reached and buyers by hop with their p10 to p90, the drop-off hop,
    and the top ticket's chance of a first sale with and without sharing."""
    found = valid_referral(report)
    if found is None:
        return ""
    block, hops = found
    drop = block.get("drops_off_at_hop")
    drop = int(drop) if is_number(drop) else None
    seen = observed_hops(block)
    top = max([r for _, r, _, _, _ in hops] + [band[1] for _, _, _, band, _ in hops if band]
              + [o["sent"] for o in seen.values()]) or 1.0

    def at(v):
        return 100.0 * max(0.0, min(v, top)) / top
    def rng(band):
        # A thin p10 to p90 line; left out when the band is a single value (hop 1's fixed recipients).
        if not band or band[1] <= band[0]:
            return ""
        return '<span class="hop-range" style="left:%.2f%%;width:%.2f%%"></span>' % (
            at(band[0]), max(at(band[1]) - at(band[0]), 0.3))

    def count(v, fine=False):
        # Simulated p10 and p90 are whole counts: print them without decimals.
        return fmt_int(v) if float(v).is_integer() else fmt_sales(v, fine)

    def band_text(band, fine=False):
        if not band or band[1] <= band[0]:
            return ""
        return '<span class="hop-band">%s to %s</span>' % (count(band[0], fine), count(band[1], fine))

    def band_tip(band, fine=False):
        return " (p10 %s to p90 %s)" % (count(band[0], fine), count(band[1], fine)) if band and band[1] > band[0] else ""
    rows = []
    for number, recipients, buyers, band, buy_band in hops:
        state = ""
        if drop is not None:
            state = " hop-drop" if number == drop else (" hop-after" if number > drop else "")
        tip = "Hop %d, model estimate: %s people reached%s, %s buyers%s" % (
            number, fmt_sales(recipients), band_tip(band), fmt_sales(buyers, True), band_tip(buy_band, True))
        rows.append(
            '<div class="hop%s" data-tip="%s"><span class="hop-n">Hop %d%s</span>'
            '<span class="hop-bars"><span class="pair-track hop-track"><span class="pair-fill hop-reach" style="width:%.2f%%"></span>%s</span>'
            '<span class="pair-track hop-track-b"><span class="pair-fill hop-buy" style="width:%.2f%%"></span>%s</span></span>'
            '<span class="hop-val num">%s%s</span><span class="hop-val num">%s%s</span></div>' % (
                state, esc(tip), number, ' <span class="tag tag-drop">drops off</span>' if state == " hop-drop" else "",
                at(recipients), rng(band), at(buyers), rng(buy_band),
                fmt_sales(recipients), band_text(band), fmt_sales(buyers, True), band_text(buy_band, True)))
        obs = seen.get(number)
        if obs:
            extra = ", ".join("%s %s" % (fmt_int(obs[k]), word) for k, word in (("opened", "opened"), ("reshared", "reshared"))
                              if k in obs)
            tip = "Hop %d, what actually happened: %s sent, %s bought%s" % (
                number, fmt_int(obs["sent"]), fmt_int(obs["bought"]), (", " + extra) if extra else "")
            rows.append(
                '<div class="hop hop-obs" data-tip="%s"><span class="hop-n">Observed%s</span>'
                '<span class="hop-bars"><span class="pair-track hop-track"><span class="pair-fill hop-sent" style="width:%.2f%%"></span></span>'
                '<span class="pair-track hop-track-b"><span class="pair-fill hop-bought" style="width:%.2f%%"></span></span></span>'
                '<span class="hop-val num">%s<span class="hop-band">sent</span></span>'
                '<span class="hop-val num">%s<span class="hop-band">bought</span></span></div>' % (
                    esc(tip), '<span class="hop-band">%s</span>' % esc(extra) if extra else "", at(obs["sent"]), at(obs["bought"]), fmt_int(obs["sent"]), fmt_int(obs["bought"])))
    # The top ticket: the engine's first ticket, matched by name in per_ticket.
    tickets = report.get("tickets") or []
    top_name = tickets[0].get("name") if tickets and isinstance(tickets[0], dict) else None
    entry = next((t for t in block.get("per_ticket") or []
                  if isinstance(t, dict) and top_name and t.get("name") == top_name), None)
    tiles = []
    if entry is not None:
        if is_number(entry.get("p_first_sale_without")):
            tiles.append(render_tile("P(first sale) without sharing", _prob_1dp(entry["p_first_sale_without"])))
        if is_number(entry.get("p_first_sale_with")):
            tiles.append(render_tile("P(first sale) with sharing", _prob_1dp(entry["p_first_sale_with"]), "tile-hero"))
    if is_number(block.get("extra_buyers")):
        tiles.append(render_tile("Extra buyers from sharing", fmt_sales(block["extra_buyers"], True)))
    lines = []
    if is_number(block.get("r")):
        lines.append('<p class="ref-r">%s</p>' % esc(r_sentence(block["r"], block.get("r_interval"))))
    if drop is not None:
        lines.append('<p class="hop-note">The chain drops off at hop %d.</p>' % drop)
    rates = observed_rates_sentence(block)
    if rates and seen:
        lines.append('<p class="ref-obs">%s</p>' % esc(rates))
    label = "Model estimate. Observed counts are from a fictional launch." if seen else "Model estimate."
    assumptions = [a for a in block.get("assumptions") or [] if isinstance(a, str)]
    notes = ('<details class="al-notes"><summary>Assumptions</summary><ul>%s</ul></details>' % "".join(
        "<li>%s</li>" % esc(a) for a in assumptions)) if assumptions else ""
    return (
        '<section class="block referral">'
        '<div class="strip"><span>Sharing chain</span><span>%s: who passes it on, hop by hop</span></div>'
        '<p class="ref-label">%s</p>'
        '<div class="ref-top"><div class="tiles">%s</div><div class="ref-lines">%s</div></div>'
        '<div class="hops"><div class="hop hop-head"><span>Hop</span>'
        '<span class="hop-legend"><span class="lg-key k-reach"></span>people reached'
        '<span class="lg-key k-buy"></span>buyers%s<span class="lg-note">p10 to p90 as a line</span></span>'
        '<span class="hop-val">People</span><span class="hop-val">Buyers</span></div>%s</div>%s</section>'
    ) % (esc(top_name or "the top product"), esc(label), "".join(tiles), "".join(lines),
         '<span class="lg-key k-obs"></span>observed' if seen else "", "".join(rows), notes)


def render_footer(report, profile=None, screens=5):
    items = []
    note = persona_note(report, profile)
    if note:
        items.append("<li>%s</li>" % esc(note))
    for text in report.get("warnings") or []:
        items.append('<li class="warn"><span class="tag tag-bad">warning</span>%s</li>' % esc(text))
    for text in report.get("caveats") or []:
        items.append("<li>%s</li>" % esc(text))
    for key, label in (("reach_note", "Reach"), ("conversion_note", "Conversion")):
        if isinstance(report.get(key), str) and report[key].strip():
            items.append("<li>%s: %s</li>" % (label, esc(report[key].strip())))
    cal = calibration_summary(report)
    if cal and cal["note"]:
        items.append("<li>Calibration: %s</li>" % esc(cal["note"]))
    notes = '<ul class="caveats">%s</ul>' % "".join(items) if items else ""
    return (
        '<footer class="foot">'
        '<div class="strip"><span>Read this with the numbers</span>'
        '<span>%s</span></div>'
        '%s'
        '<p class="keys">Hover or use the arrow keys on a chart for daily values. '
        'Press 1 to %d to jump to a section, n and p for next and previous. '
        'Press + or - to change the text size, 0 to reset, t to switch between the light and dark theme.</p>'
        '</footer>'
    ) % ("model beliefs before launch; only the After launch section uses results"
         if valid_after_launch(report) else "model beliefs before launch, not results", notes, screens)


CSS = r"""
/* Roles. Both themes are chosen step by step, not inverted. */
:root{
  --mono:ui-monospace,"SF Mono",SFMono-Regular,Menlo,Consolas,"Liberation Mono","DejaVu Sans Mono",monospace;
  --sans:system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
  --scale:1;
}
html,html[data-theme="light"]{
  color-scheme:light;
  --surface:#ffffff; --surface-2:#f6f6f6; --surface-3:#e9e9e9;
  --text:#191919; --text-2:#666666; --text-3:#949494;
  --grid:#ededed; --axis:#c9c9c9; --rule:#e4e4e4; --rule-strong:#191919;
  --c1:#257de0; --c2:#f47230; --c3:#00b894; --c4:#f2a600;
  --pos:var(--c1); --neg:var(--c2);
  --band-outer:#cce3fd; --band-inner:#84b9f3; --fan-line:#257de0;
  --warn:#c98a00; --crit:#dc3c3d; --good:#0a8a62; --next:#0a7d99;
  --mesh:rgba(255,255,255,.72);
  --seq-0:#cce3fd; --seq-1:#b6d5f8; --seq-2:#9dc8f7; --seq-3:#84b9f3; --seq-4:#6aabf1;
  --seq-5:#519ced; --seq-6:#338ced; --seq-7:#2370cd; --seq-8:#1757ac; --seq-9:#0e3d7e;
}
html[data-theme="dark"]{
  color-scheme:dark;
  --surface:#191919; --surface-2:#202020; --surface-3:#2f2f2f;
  --text:#efefef; --text-2:#9c9c9c; --text-3:#6f6f6f;
  --grid:#262626; --axis:#444444; --rule:#2c2c2c; --rule-strong:#efefef;
  --c1:#338ced; --c2:#e76624; --c3:#00a888; --c4:#d28e05;
  /* Fan: a clearly visible outer band, a darker inner band of the same hue, a light median. */
  --band-outer:#3a6aa3; --band-inner:#24538a; --fan-line:#cce3fd;
  --warn:#fbb315; --crit:#eb6263; --good:#2fbf8f; --next:#3cb4d0;
  --mesh:rgba(25,25,25,.7);
  /* Dark ramp runs the other way: low values recede into the dark surface. */
  --seq-0:#0e3d7e; --seq-1:#1757ac; --seq-2:#2370cd; --seq-3:#338ced; --seq-4:#519ced;
  --seq-5:#6aabf1; --seq-6:#84b9f3; --seq-7:#9dc8f7; --seq-8:#b6d5f8; --seq-9:#cce3fd;
}
*{box-sizing:border-box}
html{font-size:calc(clamp(15px,1.22vw,34px)*var(--scale));background:var(--surface)}
body{margin:0 auto;max-width:2400px;padding:1.1rem 1.6rem 2rem;background:var(--surface);color:var(--text);
  font-family:var(--sans);line-height:1.35;-webkit-font-smoothing:antialiased}
b{font-weight:600}
.num,.tile-value,.f-val,.d-val,.budget-value,.rank,.fan-facts,.tile-note,.flag-detail,.stab-tau,.hrs,.chan,
.warm-sales,.ret-sub,.check,.lg-day b,.lg-item b,.fan-data table,.surf-table,.post-read,.surf-read,.card-note{
  font-variant-numeric:tabular-nums}
.strip{display:flex;justify-content:space-between;gap:1.5rem;align-items:baseline;
  font-size:.74rem;font-weight:700;letter-spacing:.09em;text-transform:uppercase;
  color:var(--text);border-bottom:1px solid var(--rule-strong);padding-bottom:.35rem;margin-bottom:.9rem}
.strip span:last-child{color:var(--text-2);font-weight:400;letter-spacing:.02em;text-transform:none;text-align:right;
  font-size:.82rem}
.block{margin-top:2.2rem}

/* Status: warnings only, always an icon and a label */
.st-warn::before,.tag-bad::before,.tag-amber::before,.hrs .over::before,.tickets tr.more i::before,
.ret-text b.bad::before,.stab.mid .stab-text::before,.stab.bad .stab-text::before,.flag-prior .flag-text::before,
.flag-cal.bad .flag-text::before,.san-val.bad::before,.table-note:not(.quiet)::before{
  content:"\26A0\FE0E";display:inline-block;margin-right:.4em;color:var(--warn);font-family:var(--sans);
  font-weight:700;letter-spacing:0;text-transform:none}
.tag-bad::before,.check.bad .tag::before{content:"\2716\FE0E";color:var(--crit)}
.tag-ok::before{content:"\2713\FE0E";display:inline-block;margin-right:.4em;font-weight:700}

/* Tear sheet header */
.tear-main{display:flex;flex-wrap:wrap;gap:1.1rem 3.2rem;align-items:flex-start}
.tear-main .tile-wide{flex:1 1 18rem}
.ident{min-width:0}
.handle{font-weight:700;font-size:3.2rem;line-height:1.05;letter-spacing:-.02em;overflow-wrap:anywhere;margin-top:.95rem}
.realname{color:var(--text-2);font-size:1rem;margin-top:.35rem;display:flex;flex-wrap:wrap;align-items:center;gap:.3rem .8rem}
.tag-quiet{color:var(--text-2);border-color:var(--axis);font-size:.6rem}
.about{color:var(--text-2);font-size:.9rem;margin-top:.3rem}
.budget{display:flex;flex-wrap:wrap;align-items:baseline;gap:.2rem 1rem;margin-top:.85rem}
.budget-value{font-family:var(--mono);font-size:1.5rem;font-weight:600;white-space:nowrap}
.tiles{display:flex;flex-wrap:wrap;gap:1rem 2.6rem;align-items:flex-start;flex:1 1 30rem}
.tile-label{font-size:.68rem;font-weight:600;letter-spacing:.08em;text-transform:uppercase;color:var(--text-2)}
.tile-value{font-family:var(--mono);font-size:1.7rem;font-weight:600;line-height:1.15;margin-top:.15rem}
.tile-hero .tile-value{font-size:3.2rem;font-weight:700;line-height:1.05}
.tile-text .tile-value{font-family:var(--sans);font-size:1.5rem;line-height:1.25;max-width:26em;padding-top:.3rem}
.stats{display:flex;flex-wrap:wrap;gap:.8rem 3.2rem;align-items:flex-start;margin-top:1.3rem;padding-top:.9rem;
  border-top:1px solid var(--rule)}
.stats .tile-value{font-size:1.45rem}
.tile-missing .tile-value{color:var(--text-3);font-size:1.1rem;font-weight:400}
.tile-note{font-family:var(--mono);font-size:.7rem;color:var(--text-2);margin-top:.15rem}

/* Header notes: prior-only and calibration */
.flags{display:flex;flex-wrap:wrap;gap:.7rem 1.4rem;align-items:stretch;margin-top:1.2rem}
.flag{display:flex;flex-wrap:wrap;align-items:center;gap:.4rem .9rem;padding:.5rem .9rem;border:1px solid var(--rule);
  background:var(--surface-2)}
.flag-text{font-size:1.1rem;font-weight:600}
.flag-detail{font-family:var(--mono);font-size:.7rem;color:var(--text-2)}
.flag-prior{box-shadow:inset 3px 0 0 var(--warn)}
.flag-prior .flag-text{font-size:1.25rem}
.flag-cal.bad{box-shadow:inset 3px 0 0 var(--warn)}

/* Factor bars */
.factors{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.2rem 3rem}
.f-row{display:grid;grid-template-columns:minmax(9em,15em) minmax(6em,1fr) 9.6rem;gap:1rem;align-items:center;
  padding:.34rem 0 .2rem}
.f-name{font-size:1rem;font-weight:500}
.f-flag{display:inline-block;margin-left:.6em;font-size:.6rem;font-weight:600;letter-spacing:.06em;
  text-transform:uppercase;color:var(--text-2);border:1px solid var(--axis);padding:.05em .45em;vertical-align:middle}
.f-track{position:relative;height:1.12rem;display:block}
.f-track::before{content:"";position:absolute;left:0;right:0;top:0;height:.5rem;background:var(--surface-3);border-radius:0 4px 4px 0}
.f-fill{position:absolute;left:0;top:0;height:.5rem;background:var(--c1);border-radius:0 4px 4px 0}
.whisker{position:absolute;bottom:.12rem;height:2px;background:var(--text)}
.whisker::before,.whisker::after{content:"";position:absolute;top:-.16rem;bottom:-.16rem;width:2px;background:var(--text)}
.whisker::before{left:0}.whisker::after{right:0}
.f-val{font-family:var(--mono);white-space:nowrap;text-align:right}
.f-val b{font-size:1.2rem}
.f-range{color:var(--text-2);font-size:.72rem;margin-left:.8em}
.f-quote{color:var(--text-2);font-size:.8rem;line-height:1.3;margin:0 0 .4rem;padding-left:.7rem;
  border-left:2px solid var(--rule);display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
.f-quote q{quotes:"\201C" "\201D"}
.f-more{font-family:var(--mono);font-size:.62rem;color:var(--text-2);margin-left:.8em}

/* Audience panel */
.asset-grid{display:grid;gap:1.2rem 2.4rem;align-items:stretch}
.card{border-top:1px solid var(--rule);padding:.7rem 0 .6rem;min-width:0}
.card-title{font-size:.7rem;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:var(--text);
  margin-bottom:.5rem}
.card-title span{margin-left:1.1em;font-weight:400;letter-spacing:0;text-transform:none;color:var(--text-2)}
.card-note{font-size:.7rem;color:var(--text-2);margin-top:.5rem}
.card-say{font-size:.8rem;line-height:1.35;color:var(--text-2);margin-top:.5rem}
.post-svg{display:block;width:100%;height:auto;outline:none}
.post-svg:focus-visible,.fan-svg:focus-visible,.surf-svg:focus-visible{outline:2px solid var(--c1);outline-offset:2px}
.post-svg text{font-family:var(--mono);fill:var(--text-2)}
.post-svg .tick{font-size:19px}
.post-svg .grid{stroke:var(--grid);stroke-width:1}
.post-svg .axis{stroke:var(--axis);stroke-width:1}
.post-svg .med{stroke:var(--text-2);stroke-width:2;stroke-dasharray:7 6}
.post-svg .med-cap{font-family:var(--sans);font-size:16px;font-weight:600;letter-spacing:.08em;fill:var(--text-2)}
.post-svg .med-val{font-size:23px;font-weight:700;fill:var(--text)}
.post-svg .pd.org{fill:var(--c1);stroke:var(--surface);stroke-width:2}
.post-svg .pd.spon{fill:var(--surface);stroke:var(--c2);stroke-width:2.5}
.post-svg .pd.on{stroke:var(--text);stroke-width:3}
.post-svg .phit{fill:transparent;cursor:pointer}
.post-legend{display:flex;flex-wrap:wrap;gap:.2rem 1.5rem;font-size:.74rem;color:var(--text-2);margin-top:.35rem}
.post-legend i{display:inline-block;vertical-align:middle;margin-right:.55em}
.k-org{width:.7rem;height:.7rem;border-radius:50%;background:var(--c1)}
.k-spon{width:.7rem;height:.7rem;border-radius:50%;border:2px solid var(--c2)}
.k-med{width:1.3rem;height:0;border-top:2px dashed var(--text-2)}
.post-read{font-family:var(--mono);font-size:.74rem;color:var(--text);margin-top:.45rem;min-height:1.3em}
.dgroup+.dgroup{margin-top:.75rem}
.dg-title{font-size:.64rem;font-weight:600;letter-spacing:.08em;text-transform:uppercase;color:var(--text-2);
  margin-bottom:.15rem}
.drow{display:grid;grid-template-columns:minmax(4.5em,8em) minmax(3em,1fr) 3em;gap:.7rem;align-items:center;
  padding:.13rem 0}
.d-label{font-size:.9rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.d-track{position:relative;height:.42rem;background:var(--surface-3);border-radius:0 4px 4px 0}
.d-fill{position:absolute;left:0;top:0;bottom:0;background:var(--c1);border-radius:0 4px 4px 0}
.d-val{font-family:var(--mono);font-size:.95rem;text-align:right}
.ret-row{display:grid;grid-template-columns:3.4em minmax(0,1fr);gap:0 .8rem;align-items:baseline;padding:.4rem 0;
  border-bottom:1px solid var(--rule)}
.ret-win{font-family:var(--mono);font-weight:700;color:var(--text);font-size:1.05rem}
.ret-text{font-size:1.02rem}
.ret-text b{font-family:var(--mono);font-size:1.35rem}
.ret-text b.bad{font-family:var(--sans);font-size:1.1rem}
.ret-sub{grid-column:2;font-family:var(--mono);font-size:.68rem;color:var(--text-2)}
.mini-stats{display:flex;flex-wrap:wrap;gap:.6rem 2.2rem;margin-top:.8rem}
.mini-stats .tile-value{font-size:1.5rem}

/* Trade tickets */
.table-wrap{overflow-x:auto}
table.tickets{width:100%;border-collapse:collapse}
.tickets th{font-size:.68rem;font-weight:600;letter-spacing:.06em;text-transform:uppercase;
  color:var(--text-2);text-align:left;padding:0 .6rem .5rem;border-bottom:1px solid var(--axis);white-space:nowrap;
  vertical-align:bottom}
.tickets td{padding:.7rem .6rem;border-bottom:1px solid var(--rule);vertical-align:middle}
.tickets .c-num{text-align:right;width:1%;white-space:nowrap}
.tickets th.c-num{white-space:normal}
.tickets .c-rank,.tickets .c-fmt{width:1%}
.tickets .c-prod{min-width:11em}
.tickets th.c-rank,.tickets td.c-rank{padding-left:.3rem;padding-right:.2rem}
.tickets tr.charted td.c-rank{box-shadow:inset 2px 0 0 var(--text)}
.rank{font-family:var(--mono);font-weight:700;color:var(--text);font-size:1.15rem;padding-left:.5rem}
.prod{font-size:1.2rem;font-weight:600;line-height:1.2}
.seg{color:var(--text-2);font-size:.82rem;margin-top:.15rem}
.tag{display:inline-block;font-size:.66rem;font-weight:600;letter-spacing:.06em;text-transform:uppercase;
  color:var(--text);border:1px solid var(--axis);padding:.12em .55em;white-space:nowrap}
.tag-bad{margin:0 .7em 0 0}
.prod .tag-bad{margin:0 0 0 .7em;vertical-align:middle}
.check .tag-bad{margin:0}
.num{font-family:var(--mono);font-size:1.15rem;white-space:nowrap}
.num.big{font-size:1.5rem;font-weight:700}
.muted{color:var(--text-3)}
.meter{position:relative;height:.34rem;width:6.5rem;background:var(--surface-3);margin:.3rem 0 0 auto;border-radius:0 4px 4px 0}
.meter-fill{position:absolute;left:0;top:0;bottom:0;border-radius:0 4px 4px 0;background:var(--c1)}
.meter-half{position:absolute;left:50%;top:-.14rem;bottom:-.14rem;width:1px;background:var(--text-2)}
.range-text .to{color:var(--text-2);font-family:var(--sans);font-size:.8em;margin:0 .45em}
.range{position:relative;height:.34rem;width:100%;min-width:8rem;background:var(--surface-3);margin-top:.3rem}
.range-seg{position:absolute;top:0;bottom:0;background:var(--band-inner);border-radius:4px}
.range-med{position:absolute;top:-.16rem;bottom:-.16rem;width:2px;margin-left:-1px;background:var(--c1);
  box-shadow:0 0 0 2px var(--surface)}
.c-risk{color:var(--text-2);font-size:.92rem;min-width:9em;width:21%}
.risk-text{color:var(--text)}
.risk-text+.risk-text{margin-top:.25rem}
.risk-text.none{color:var(--text-3)}
.tickets th.c-rph{color:var(--text);font-weight:700}
.tickets tr td.c-rph{background:var(--surface-2)}
.num.rph{font-size:1.6rem;font-weight:700}
.hrs{font-family:var(--mono);font-size:.68rem;color:var(--text-2);margin-top:.3rem;white-space:nowrap}
.hrs span{display:block}
.hrs .over{color:var(--text);font-family:var(--sans);font-size:.72rem}
.fmt-inline{display:none;margin-right:.7em}
.tickets tr.sep td{padding:1.3rem .75rem .45rem;font-size:.7rem;font-weight:700;letter-spacing:.08em;
  text-transform:uppercase;color:var(--text-2);border-bottom:1px solid var(--axis)}
.tickets tr.over-budget td{opacity:.86}
.tickets tr.over-budget td.c-rph{opacity:1}
.tickets .num.small{font-size:.95rem;font-weight:500;color:var(--text-2)}
.tickets.saturated th.c-p{color:var(--text-3)}
.tickets.saturated .c-p .meter{width:4rem;opacity:.6}
.table-note{margin:.7rem 0 0;padding:.45rem .8rem;font-size:.92rem;color:var(--text);background:var(--surface-2);
  border-left:3px solid var(--warn)}
.table-note.quiet{background:none;border:0;color:var(--text-2);font-size:.82rem;padding:.2rem 0 0}
.table-foot{display:flex;flex-wrap:wrap;align-items:baseline;column-gap:2.4rem}
.c-san{min-width:6rem}
.san-val{font-size:1.05rem}
.san-val.bad{color:var(--text)}
.san{position:relative;height:.7rem;width:7rem;margin:.35rem 0 0 auto}
.san::before{content:"";position:absolute;left:0;right:0;top:.3rem;height:1px;background:var(--axis)}
.san-band{position:absolute;top:.15rem;height:.4rem;background:var(--surface-3);border-left:1px solid var(--text-3);
  border-right:1px solid var(--text-3)}
.san-dot{position:absolute;top:.05rem;width:.6rem;height:.6rem;margin-left:-.3rem;border-radius:50%;background:var(--c1);
  box-shadow:0 0 0 2px var(--surface)}
.strip span.ideas{margin-left:1.2em;padding:.1em .6em;border:1px solid var(--axis);color:var(--text-2);font-weight:600;
  letter-spacing:.04em}
.tickets tr.more td{padding:.55rem .75rem;color:var(--text-2);font-size:.86rem;border-bottom:1px solid var(--rule)}
.tickets tr.more .more-label{font-size:.68rem;font-weight:700;letter-spacing:.08em;text-transform:uppercase;
  color:var(--text-2);margin-right:.6em}
.tickets tr.more .more-item{white-space:nowrap}
.tickets tr.more b{font-family:var(--mono);font-weight:500;color:var(--text);margin-left:.3em}
.tickets tr.more i{font-style:normal;color:var(--text);font-size:.85em;margin-left:.3em}
.chan{margin-top:.3rem;font-family:var(--mono);font-size:.66rem;color:var(--text-2);white-space:nowrap}
.chan-bar{display:flex;gap:2px;position:relative;height:.3rem;width:6.5rem;margin:0 0 .2rem auto}
.chan-bar i{display:block;height:100%}
.chan-bar .cs{background:var(--c1);border-radius:0 4px 4px 0;flex:1 1 0}
.chan-bar .cw{background:var(--c2)}
.chan b{font-weight:500;color:var(--text)}
.chan-share{display:none}
.chan.only.warm{color:var(--text-2);font-family:var(--sans);font-size:.72rem}
.sw{display:inline-block;width:.7rem;height:.45rem;margin:0 .35em 0 .9em;vertical-align:.08em}
.sw:first-child{margin-left:0}
.sw.c1{background:var(--c1)}.sw.c2{background:var(--c2)}
.warm-big{font-size:1.1rem;margin:.4rem 0 .6rem}
.warm-big b{font-family:var(--mono);font-size:2.4rem;font-weight:700;margin-right:.3em}
.warm-say{margin-top:.8rem;padding:.45rem .7rem;border-left:3px solid var(--text);background:var(--surface-2);font-size:.95rem}
.warm-rates .drow{grid-template-columns:minmax(8em,20em) minmax(3em,1fr) 3.6em 6em}
.warm-sales{font-family:var(--mono);font-size:.75rem;color:var(--text-2);text-align:right;white-space:nowrap}
.warm-split .d-label i{font-style:normal;font-family:var(--mono);font-size:.75em;color:var(--text-2);margin-left:.4em}
.warm-rate .d-label i{font-style:normal;color:var(--text-2);margin-left:.4em}
.tickets tr.infeasible td{opacity:.6}
.tickets tr.infeasible td.c-risk{color:var(--text);opacity:1}
.tickets tr.infeasible td.c-rph{background:none}
.out-label{display:block;font-size:.64rem;font-weight:700;letter-spacing:.08em;text-transform:uppercase;
  color:var(--text-2);margin-bottom:.15rem}

/* Why this product: horizontal waterfall */
.why-title{display:flex;flex-wrap:wrap;align-items:baseline;gap:.4rem .9rem}
.why-foot{display:flex;flex-direction:column;align-items:flex-start}
.stab{display:inline-flex;flex-wrap:wrap;align-items:baseline;gap:.2rem .9rem;margin:.55rem 0 0;padding:.3rem .75rem;
  border:1px solid var(--rule);background:var(--surface-2);font-size:1rem;font-weight:600}
.stab.mid,.stab.bad{box-shadow:inset 3px 0 0 var(--warn)}
.stab-tau{font-family:var(--mono);font-size:.72rem;font-weight:400;color:var(--text-2)}
.drivers td.d-why{width:46%;max-width:0}
.drivers .why-text{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.drivers tr.open .why-text{white-space:normal;overflow:visible}
.drivers tr.wf-step,.drivers tr.wf-total{cursor:pointer}
.why-title .rank{padding-left:0;font-size:1.6rem}
.why h2{margin:0;font-size:1.9rem;font-weight:700;line-height:1.15}
.why .thesis{font-size:1.05rem;margin:.5rem 0 0}
.why-sum{display:flex;flex-wrap:wrap;align-items:flex-end;gap:.6rem 2rem;margin:1.2rem 0 1.1rem}
.why-sum .tile-value{font-size:2.6rem;font-weight:500;line-height:1.05}
.why-sum .tile-value.hi{font-weight:700}
.why-arrow{font-family:var(--mono);font-size:1.5rem;font-weight:600;color:var(--text-2);padding-bottom:.25rem}
.why-arrow::before{content:"\2192";margin-right:.5em;color:var(--text-3)}
.why-arrow::after{content:"\2192";margin-left:.5em;color:var(--text-3)}
.why-unit{font-size:1rem;color:var(--text);padding-bottom:.35rem}
.why-unit span{display:block;font-family:var(--mono);font-size:.68rem;color:var(--text-2);margin-top:.15rem}
.tile-unit{font-size:.74rem;color:var(--text-2);margin-top:.2rem}
.drivers th .th-unit{display:block;font-weight:400;letter-spacing:0;text-transform:none;margin-top:.1rem}
table.drivers{width:100%;border-collapse:collapse}
.drivers th{font-size:.68rem;font-weight:600;letter-spacing:.06em;text-transform:uppercase;
  color:var(--text-2);text-align:left;padding:0 .9rem .5rem;border-bottom:1px solid var(--axis);white-space:nowrap}
.drivers th.d-mult,.drivers th.d-rate{text-align:right}
.drivers td{padding:.72rem .9rem;border-bottom:1px solid var(--rule);vertical-align:middle}
.drivers .d-mult,.drivers .d-rate{text-align:right;white-space:nowrap}
.drivers th.d-step,.drivers td.d-step{padding-left:.9rem}
.drivers td.d-step{font-size:1.2rem;font-weight:600;white-space:nowrap}
.drivers .d-bar{width:24%;min-width:11rem}
.drivers td.d-bar{position:relative}
.drivers td.d-why{color:var(--text-2);font-size:.95rem}
.drivers tr.wf-total td{background:var(--surface-2)}
.drivers tr.wf-final td{border-bottom-color:var(--axis)}
.drivers tr.wf-final td.d-rate .num{font-weight:700}
.drivers .arrow{font-size:.62em;margin-right:.45em;vertical-align:.12em;color:var(--text-2)}
.drivers .mult{color:var(--text)}
.drivers tr.flat .mult{color:var(--text-3);font-weight:500}
.drivers .mult-all{color:var(--text-2);font-size:.95rem}
.drivers td.d-rate .num{font-size:1.5rem}
.wf{position:relative;height:1rem}
.wf-seg{position:absolute;top:.22rem;bottom:.22rem;min-width:2px}
.wf-seg.base{background:var(--text-2);border-radius:0 4px 4px 0}
.wf-seg.final{background:var(--text);border-radius:0 4px 4px 0}
.wf-seg.up{background:var(--pos);border-radius:0 4px 4px 0}
.wf-seg.down{background:var(--neg);border-radius:4px 0 0 4px}
.wf-seg.flat{background:var(--text-3);margin-left:-1px}
.wf-run{position:absolute;width:0;border-left:1px solid var(--text-2);margin-left:-.5px;
  left:calc(.9rem + (100% - 1.8rem) * var(--f))}
.wf-run.in{top:0;height:50%}
.wf-run.out{top:50%;bottom:0}
.wf-key{display:inline-block;width:.9rem;height:.45rem;margin:0 .3em 0 .9em;vertical-align:.05em}
.wf-key.up{background:var(--pos);border-radius:0 3px 3px 0}
.wf-key.down{background:var(--neg);border-radius:3px 0 0 3px}
.wf-key.run{width:0;height:.8rem;border-left:1px solid var(--text-2);vertical-align:-.1em}
.drivers th .wf-legend{font-weight:400;letter-spacing:0;text-transform:none;color:var(--text-2)}
.check{display:flex;flex-wrap:wrap;align-items:baseline;gap:.4rem .9rem;margin:1rem 0 0;font-family:var(--mono);
  font-size:.95rem;line-height:1.5;color:var(--text)}
.check .tag{flex:none;font-family:var(--sans)}

/* Fan charts and launch week */
.charts{display:grid;gap:1.4rem 2.4rem;grid-template-columns:repeat(2,minmax(0,1fr))}
.charts-1{grid-template-columns:minmax(0,1fr)}
.launch{margin-top:1.2rem;max-width:58rem}
.launch-svg{display:block;width:100%;height:auto;margin-top:.5rem}
.launch-svg text{font-family:var(--mono);fill:var(--text-2)}
.launch-svg .tick{font-size:19px}
.launch-svg .lval{font-size:22px;font-weight:700;fill:var(--text)}
.launch-svg .axis{stroke:var(--axis);stroke-width:1}
.launch-svg .lbar{fill:var(--c1)}
.launch-svg .lhit{fill:transparent}
.launch-svg .tick.close{font-family:var(--sans);font-size:17px;fill:var(--text-2)}
.charts-3{grid-template-columns:repeat(3,minmax(0,1fr))}
.fan{border-top:1px solid var(--rule);padding:.8rem 0 .6rem;min-width:0}
.fan-head{display:flex;align-items:baseline;gap:.8rem}
.fan-head .rank{padding-left:0;font-size:1.3rem}
.fan h3{margin:0;font-size:1.4rem;font-weight:700;line-height:1.2}
.fan-facts{font-family:var(--mono);font-size:.78rem;color:var(--text-2);margin-top:.3rem}
.legend{display:flex;flex-wrap:wrap;gap:.3rem 2.2rem;align-items:flex-end;margin:.8rem 0 .3rem}
.lg-day{color:var(--text-2);font-size:.74rem;font-weight:600;letter-spacing:.08em;min-width:3.4em}
.lg-day b{display:block;font-family:var(--mono);color:var(--text);font-size:1.45rem;font-weight:700;letter-spacing:0;line-height:1.25}
.lg-item{display:inline-grid;grid-template-columns:auto 1fr;column-gap:.5rem;align-items:center;white-space:nowrap}
.lg-item b{grid-column:1 / -1;font-family:var(--mono);font-size:1.45rem;font-weight:700;min-width:4em;line-height:1.25}
.lg-item.lg-band b{font-weight:500}
.lg-name{color:var(--text-2);font-size:.78rem}
.key{display:inline-block;width:1.5rem}
.key.k-line{height:0;border-top:2px solid var(--fan-line)}
.key.k-outer{height:.7rem;background:var(--band-outer)}
.key.k-inner{height:.7rem;background:var(--band-inner)}
.fan-svg{display:block;width:100%;height:auto;outline:none;touch-action:pan-y}
.fan-svg text{font-family:var(--mono);fill:var(--text-2)}
.fan-svg .tick{font-size:20px}
.fan-svg .axis-title{font-family:var(--sans);font-size:17px;fill:var(--text-2)}
.fan-svg .end-label{font-size:20px;fill:var(--text-2)}
.fan-svg .end-label.s-p50{font-weight:700;fill:var(--text)}
.fan-svg .grid{stroke:var(--grid);stroke-width:1}
.fan-svg .axis{stroke:var(--axis);stroke-width:1}
.fan-svg .band.b-outer{fill:var(--band-outer)}
.fan-svg .band.b-inner{fill:var(--band-inner)}
.fan-svg .line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.fan-svg .line.s-p50{stroke:var(--fan-line);stroke-width:2}
.fan-svg .end.s-p50,.fan-svg .dot.s-p50{fill:var(--fan-line);stroke:var(--surface);stroke-width:2}
.fan-svg .dot.s-p90,.fan-svg .dot.s-p10{fill:var(--surface);stroke:var(--fan-line);stroke-width:2}
.fan-svg .leader{stroke:var(--text-3);stroke-width:1}
.fan-svg .cross{stroke:var(--text-2);stroke-width:1}
.fan-svg .hit{fill:transparent;cursor:crosshair}
.thesis{color:var(--text-2);font-size:.92rem;margin:.5rem 0 .2rem;max-width:60em}
.fan-data{margin-top:.5rem;font-size:.74rem;color:var(--text-2)}
.fan-data summary{cursor:pointer;font-weight:600;letter-spacing:.06em;text-transform:uppercase;color:var(--text-2)}
.fan-data summary:hover{color:var(--text)}
.fan-data table{border-collapse:collapse;margin-top:.5rem;font-family:var(--mono);font-size:.9rem}
.fan-data th,.fan-data td{text-align:right;padding:.2rem 1.4rem .2rem 0;border-bottom:1px solid var(--rule)}
.fan-data th{font-family:var(--sans);font-weight:600;color:var(--text-2)}
.fan-data td{color:var(--text)}
.fan-note{font-size:.74rem;color:var(--text-2);margin:.35rem 0 0}
.empty{color:var(--text-2)}
.fan-empty{display:flex;flex-direction:column;justify-content:center;align-items:flex-start;gap:.4rem;aspect-ratio:960/470;margin-top:.8rem;padding:0 2rem;border:1px dashed var(--axis);background:var(--surface-2)}
.fan-empty p{margin:0;font-size:1.3rem;font-weight:600;color:var(--text)}
.fan-empty span{font-family:var(--mono);font-size:.78rem;color:var(--text-2)}

/* Decision surface */
.surf-wrap{display:grid;grid-template-columns:minmax(0,1fr) minmax(16rem,22rem);gap:1rem 2.4rem;align-items:start}
.surf-bar{display:flex;flex-wrap:wrap;align-items:center;gap:.5rem 1rem;margin-bottom:.4rem}
.surf-bar button{font:inherit;font-size:.78rem;font-weight:600;color:var(--text-2);background:none;
  border:1px solid var(--axis);padding:.25rem .8rem;cursor:pointer}
.surf-bar button[aria-pressed="true"]{color:var(--surface);background:var(--text);border-color:var(--text)}
.surf-bar .surf-reset{margin-left:auto;font-weight:400}
.surf-bar .surf-hint{font-size:.74rem;color:var(--text-2)}
.surf-view[hidden]{display:none}
.surf-svg{display:block;width:100%;height:auto;outline:none;cursor:grab;touch-action:none;overflow:visible}
.surf-svg.dragging{cursor:grabbing}
.surf-svg text,.heat-svg text{font-family:var(--mono);fill:var(--text-2)}
.surf-svg .s-tick,.heat-svg .s-tick{font-size:18px}
.surf-svg .s-title,.heat-svg .s-title{font-family:var(--sans);font-size:18px;fill:var(--text-2)}
.surf-svg .s-floor{fill:none;stroke:var(--axis);stroke-width:1}
.surf-svg .s-grid{stroke:var(--grid);stroke-width:1}
.surf-svg .s-axis{stroke:var(--axis);stroke-width:1}
.surf-svg .s-face{stroke:var(--mesh);stroke-width:1}
.surf-svg .s-drop{stroke:var(--text);stroke-width:1.5;stroke-dasharray:5 4}
.surf-svg .s-here,.heat-svg .s-here{fill:var(--text);stroke:var(--surface);stroke-width:2.5}
.s-pill{fill:var(--surface);stroke:var(--text-2);stroke-width:1px;vector-effect:non-scaling-stroke}
.surf-svg .s-pill-t,.heat-svg .s-pill-t{font-family:var(--sans);font-size:21px;font-weight:700;fill:var(--text)}
.surf-svg .s-pill-s,.heat-svg .s-pill-s{font-family:var(--mono);font-size:21px;font-weight:500;fill:var(--text)}
.s-lead-halo{stroke:var(--surface);stroke-width:5;stroke-linecap:round}
.s-lead{stroke:var(--text);stroke-width:1.5}
.surf-svg .s-ring{fill:none;stroke:var(--text);stroke-width:2}
.surf-svg .s-hit{fill:transparent}
.q0{fill:var(--seq-0)}.q1{fill:var(--seq-1)}.q2{fill:var(--seq-2)}.q3{fill:var(--seq-3)}.q4{fill:var(--seq-4)}
.q5{fill:var(--seq-5)}.q6{fill:var(--seq-6)}.q7{fill:var(--seq-7)}.q8{fill:var(--seq-8)}.q9{fill:var(--seq-9)}
.heat-svg{display:block;width:100%;height:auto}
.heat-svg .hm-cell{stroke:var(--surface);stroke-width:2}
.heat-svg .s-here{fill:none;stroke:var(--text);stroke-width:3}
.heat-svg .s-here-ring{fill:none;stroke:var(--surface);stroke-width:7}
.ramp{display:flex;gap:2px;margin:.3rem 0 .15rem}
.ramp i{flex:1 1 0;height:.7rem}
.ramp-ticks{display:flex;justify-content:space-between;font-family:var(--mono);font-size:.72rem;color:var(--text-2)}
.surf-main{min-width:0}
.surf-side .tile+.tile{margin-top:.9rem}
.surf-side .tile-value.big{font-size:2.6rem;font-weight:700}
.surf-side .tile-value.sm{font-size:1.15rem;font-weight:500}
.surf-legend{margin-top:1.2rem}
.surf-read{margin-top:1rem;padding-top:.6rem;border-top:1px solid var(--rule);font-family:var(--mono);font-size:.82rem;
  color:var(--text);min-height:3.4em}
.surf-notes{margin-top:.8rem;font-size:.76rem;color:var(--text-2)}
.surf-caption{margin:.4rem 0 0;font-size:.95rem;color:var(--text-2)}
.surf-table{border-collapse:collapse;font-family:var(--mono);font-size:.82rem;margin-top:.3rem}
.surf-table th,.surf-table td{text-align:right;padding:.22rem .4rem;border-bottom:1px solid var(--rule);white-space:nowrap}
.surf-table th{font-weight:500;color:var(--text-2)}
.surf-table thead th{border-bottom-color:var(--axis)}
.surf-table th.corner{font-family:var(--sans);text-align:left;font-weight:600}
.surf-table td.here{font-weight:700;box-shadow:inset 0 0 0 2px var(--text)}

/* Tooltip */
.tip{position:fixed;z-index:10;pointer-events:none;max-width:26rem;padding:.35rem .6rem;background:var(--surface);
  color:var(--text);border:1px solid var(--axis);font-family:var(--mono);font-size:.78rem;line-height:1.35}
.tip[hidden]{display:none}

/* Footer */
.foot{margin-top:2.4rem}
.caveats{margin:0;padding:0;list-style:none;color:var(--text-2);font-size:.86rem;display:grid;
  grid-template-columns:repeat(2,minmax(0,1fr));gap:.45rem 3rem}
.caveats li{padding-left:1.1em;position:relative}
.caveats li::before{content:"";position:absolute;left:0;top:.55em;width:.35em;height:.35em;background:var(--text-3)}
.caveats li.warn{color:var(--text)}
.caveats li.warn .tag{margin-right:.6em}
.keys{font-size:.7rem;color:var(--text-2);margin:1rem 0 0}

/* Screens: one per stop of the walkthrough */
.screen+.screen{margin-top:0}
/* The root never drops under 24px in present mode, so the smallest text (.6rem) stays at 14px or more
   on any laptop or projector; a screen that no longer fits scrolls instead of shrinking its type. */
html.present{font-size:max(24px,calc(clamp(16px,1.36vw,40px)*var(--scale)));scroll-snap-type:y proximity}
.present body{padding-top:0;padding-bottom:0}
.present .screen{min-height:100vh;padding:1.1rem 0 1.3rem;scroll-snap-align:start}
.present .screen>.block:first-child{margin-top:0}
.present .block{margin-top:1.5rem}
.present .foot{margin-top:0;padding:1.5rem 0 2rem}
.present .secondary,.present .flag-detail,.present .fan-data,.present .fan .thesis,.present .keys,
.present .why-unit span,.present .card-note,.present .card-say,.present .tickets .c-fmt,
.present .f-range,.present .fan-note{display:none}
.present .asset{margin-top:.7rem}
.present .tile-text .tile-value{font-size:1.25rem;display:-webkit-box;-webkit-box-orient:vertical;-webkit-line-clamp:2;
  overflow:hidden}
.present .handle{font-size:2.8rem;margin-top:.6rem}
.present .tile-hero .tile-value{font-size:2.8rem}
.present .about{display:none}
.present .budget{margin-top:.5rem}
.present .tickets .c-med{display:none}
.present .tickets th,.present .tickets td{padding-left:.6rem;padding-right:.6rem}
.present .tickets .seg{display:grid;grid-template-columns:auto minmax(0,1fr);align-items:center}
.present .seg-text{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.present .tickets tr.sep td{padding-top:.55rem;padding-bottom:.3rem}
.present .fmt-inline{display:inline-block;flex:none}
.present .flags{margin-top:.6rem}
.present .flag .tag{display:none}
.present .flag-text,.present .flag-prior .flag-text{font-size:1.05rem}
.present .tear-main{gap:.9rem 3rem}
.present .f-row{grid-template-columns:minmax(9em,15em) minmax(6em,1fr) 3.4rem;padding-top:.6rem}
.present .f-quote{font-size:.9rem;margin-bottom:.7rem}
.present .f-name{font-size:1.15rem}
/* Up to 8 factors: scale the sheet up to fill the screen */
.present .factors.fit{gap:.6rem 3.6rem;margin-top:1.4rem}
.present .factors.fit .f-row{grid-template-columns:minmax(9em,13em) minmax(6em,1fr) 4.6rem;gap:1.3rem;padding-top:1.1rem}
.present .factors.fit .f-name{font-size:1.5rem;font-weight:600}
.present .factors.fit .f-track{height:1.7rem}
.present .factors.fit .f-track::before,.present .factors.fit .f-fill{height:.9rem}
.present .factors.fit .whisker{bottom:.18rem;height:3px}
.present .factors.fit .whisker::before,.present .factors.fit .whisker::after{top:-.24rem;bottom:-.24rem;width:3px}
.present .factors.fit .f-val b{font-size:1.75rem}
.present .factors.fit .f-quote{font-size:1.08rem;line-height:1.35;margin:.35rem 0 .9rem;border-left-width:3px}
.present .factors.fit .f-flag{font-size:.7rem}
.present .drow{padding:.08rem 0}
.present .why .thesis{display:none}
.present .why-top{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-end;gap:.4rem 2.5rem;
  margin-bottom:.7rem}
.present .why-sum{margin:0;column-gap:1.6rem}
.present .why-unit,.present .check-fine,.present .check-unit{display:none}
.present .drivers tr.flat td{padding-top:.12rem;padding-bottom:.12rem}
.present .drivers tr.flat td.d-step{font-size:.95rem;font-weight:500;color:var(--text-2)}
.present .drivers tr.flat .num{font-size:1rem}
.present .check{display:block;font-size:.7rem}
.present .check .tag{margin-right:.9rem}
.present .drivers td{padding-top:.2rem;padding-bottom:.2rem}
.present .drivers .d-bar{width:17%;min-width:9rem}
.present .drivers td.d-why{font-size:.84rem;width:46%}
.present .check{margin-top:.6rem}
.present .chan-text{display:none}
.present .chan-share{display:inline}
.present .chan-bar{width:5rem}
.present .why-foot{flex-direction:row;flex-wrap:wrap;align-items:center;gap:0 1.6rem}
.present .why-foot .stab{font-size:.92rem;padding:.2rem .7rem}
.present .launch{max-width:none;margin-top:1rem;display:flex;align-items:center;gap:2.5rem;
  padding-top:.6rem;padding-bottom:.6rem}
.present .launch-text{flex:1 1 0;min-width:0}
.present .launch-svg{flex:none;height:8rem;width:auto;margin:0}
.present .tickets td{padding-top:.3rem;padding-bottom:.3rem}
.present .prod{font-size:1.05rem}
.present .tickets .c-prod{min-width:14em}
.present .tickets .range{min-width:6rem}
.present .launch-svg .tick,.present .launch-svg .tick.close{font-size:25px}
.present .launch-svg .lval{font-size:27px}
.present .tickets .num.big{font-size:1.3rem}
.present .tickets .num.rph{font-size:1.4rem}
.present .tickets td.c-risk{font-size:.8rem}
.present .tickets .c-risk{width:18%;min-width:8em}
.present .san{width:5rem}
.present .c-san{min-width:5.5rem}
.present .table-note{padding:.3rem .8rem;font-size:.85rem;margin-top:.5rem}
.present .table-note.quiet{font-size:.75rem;padding:.15rem 0 0;margin-top:.3rem}
.present .drivers td.d-step{font-size:1.05rem}
.present .drivers .num{font-size:1.1rem}
.present .drivers td.d-rate .num{font-size:1.15rem}
.present .card{padding:.6rem 0 .5rem}
.present .surf-wrap{grid-template-columns:minmax(0,1fr) 21rem}
.present .surf-svg{max-height:41rem}
.present .heat-svg{max-height:40rem}

/* After launch: verdict, predicted against observed, the next 30 days */
.verdict-row{display:flex;flex-wrap:wrap;align-items:center;gap:1rem 2.4rem}
.verdict{--v:var(--text-2);display:inline-flex;flex-direction:column;align-items:flex-start;flex:none;
  padding:.45rem 1.3rem .55rem 1.1rem;border:2px solid var(--v);box-shadow:inset 6px 0 0 var(--v);background:var(--surface-2)}
.verdict.v-keep{--v:var(--good)}
.verdict.v-pivot{--v:var(--warn)}
.verdict.v-next{--v:var(--next)}
.v-word{font-size:2.6rem;font-weight:800;letter-spacing:.05em;text-transform:uppercase;line-height:1.05;padding-left:.35rem}
.v-word::before{display:inline-block;margin-right:.35em;color:var(--v);font-weight:700}
.v-keep .v-word::before{content:"\2713\FE0E"}
.v-pivot .v-word::before{content:"\21AA\FE0E"}
.v-early .v-word::before{content:"\25D4\FE0E"}
.v-next .v-word::before{content:"\2295\FE0E"}
.v-to{font-size:.95rem;font-weight:600;padding-left:.4rem;margin-top:.15rem;max-width:20em}
.v-to::before{content:"to ";font-weight:400;color:var(--text-2)}
.v-reason{flex:1 1 26rem;min-width:0}
.v-decision{margin:0;font-size:1.3rem;font-weight:600;line-height:1.3}
.v-happened{margin:.35rem 0 0;font-size:.95rem;color:var(--text-2);line-height:1.35}
.brief{display:grid;grid-template-columns:minmax(0,1fr);grid-template-areas:"head" "text" "facts";
  gap:.2rem 2.6rem;align-items:center;margin-top:1rem;padding:.6rem 1.1rem .65rem;border:1px solid var(--rule);
  background:var(--surface-2);box-shadow:inset 3px 0 0 var(--warn)}
.brief-head{grid-area:head}
.brief-text{grid-area:text}
.brief-facts{grid-area:facts}
.brief-head{font-size:.74rem;font-weight:700;letter-spacing:.09em;text-transform:uppercase}
.brief-text{margin:.3rem 0 0;font-size:1.1rem;font-weight:500;line-height:1.35}
.brief-facts{display:flex;flex-wrap:wrap;gap:.5rem 2.2rem;margin-top:.35rem}
.brief-facts b{display:block;font-size:1rem;font-weight:600;margin-top:.1rem}
.al-grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.3fr);gap:1.2rem 3.2rem;margin-top:1.5rem;align-items:start}
.al-launch+.al-launch{margin-top:1.4rem}
.al-name{font-size:1.3rem;font-weight:600;line-height:1.2;margin-bottom:.8rem}
.al-name span{display:block;font-size:.8rem;font-weight:400;color:var(--text-2);margin-top:.15rem}
.pair-title{display:flex;justify-content:space-between;align-items:baseline;gap:1rem;font-size:.7rem;font-weight:700;
  letter-spacing:.08em;text-transform:uppercase;border-bottom:1px solid var(--rule);padding-bottom:.25rem;margin-bottom:.45rem}
.pair-title span{font-weight:400;letter-spacing:0;text-transform:none;color:var(--text-2);text-align:right;font-size:.78rem}
.pair-group{margin-bottom:1.1rem}
.pair-row{display:grid;grid-template-columns:6.4rem minmax(0,1fr) 4.4rem;gap:.8rem;align-items:center;padding:.2rem 0}
.pair-label{font-size:.9rem;color:var(--text-2)}
.p-obs .pair-label{color:var(--text);font-weight:600}
.pair-track{position:relative;display:block;height:.85rem}
.pair-fill{position:absolute;left:0;top:0;bottom:0;min-width:2px;border-radius:0 4px 4px 0}
.p-pred .pair-fill{background:var(--text-3)}
.p-obs .pair-fill,.hop-reach{background:var(--c1)}
.pair-val{text-align:right}
.rate-read{font-size:.9rem;color:var(--text-2)}
.rate-read>div{display:flex;flex-wrap:wrap;align-items:center;gap:.1rem .55rem;padding:.1rem 0}
.rate-read b{color:var(--text);font-size:1.15rem}
.rate-ci{font-size:.8rem}
.rate-key{display:inline-block;flex:none;margin-right:.1rem}
.rate-key.k-post{width:.8rem;height:.8rem;border-radius:50%;background:var(--c1)}
.rate-key.k-pred{width:2px;height:1rem;background:var(--text)}
.rate-axis{position:relative;height:1.7rem;margin-top:.55rem;border-bottom:1px solid var(--axis)}
.rate-band{position:absolute;top:.45rem;height:.8rem;background:var(--band-outer);border-radius:4px}
.rate-pred{position:absolute;top:0;bottom:-.35rem;width:2px;margin-left:-1px;background:var(--text)}
.rate-dot{position:absolute;top:.85rem;width:.9rem;height:.9rem;margin:-.45rem 0 0 -.45rem;border-radius:50%;
  background:var(--c1);box-shadow:0 0 0 2px var(--surface)}
.rate-ticks{display:flex;justify-content:space-between;font-family:var(--mono);font-size:.7rem;color:var(--text-2);margin-top:.25rem}
.rate-facts{font-size:.85rem;color:var(--text-2);margin-top:.5rem}
.rate-facts b{color:var(--text)}
table.opts{width:100%;border-collapse:collapse}
.opts th{font-size:.68rem;font-weight:600;letter-spacing:.06em;text-transform:uppercase;color:var(--text-2);text-align:left;
  padding:0 .7rem .4rem;border-bottom:1px solid var(--axis);white-space:nowrap}
.opts th.o-p,.opts th.o-ev,.opts td.o-p,.opts td.o-ev{text-align:right}
.opts td{padding:.5rem .7rem;border-bottom:1px solid var(--rule);vertical-align:middle}
.o-prod{font-size:1.05rem;font-weight:600;line-height:1.2}
.o-tags{display:flex;gap:.4rem;margin-top:.25rem}
.opts td.o-hrs{white-space:nowrap;margin:0}
.opts .hrs-ok{color:var(--text-2)}
.opts tr.opt-switch td{background:var(--surface-2)}
.opts tr.opt-switch td.o-name{box-shadow:inset 3px 0 0 var(--c1)}
.tag-switch{border-color:var(--c1)}
.opts tr.opt-out .o-prod{color:var(--text-3);font-weight:500}
.opts tr.more td{font-size:.8rem;color:var(--text-2);border-bottom:0}
.al-notes{margin-top:1.2rem;font-size:.78rem;color:var(--text-2)}
.al-notes ul{margin:.4rem 0 0;padding-left:1.2rem}

/* Sharing chain (referral) */
.ref-top{display:flex;flex-wrap:wrap;align-items:flex-end;gap:1rem 3.2rem}
.hop-note{margin:0 0 .3rem;font-size:1.15rem;font-weight:600}
.ref-lines{flex:1 1 22rem;min-width:0}
.ref-r{margin:0 0 .35rem;font-size:1.1rem;line-height:1.35}
.hops{margin-top:1.4rem}
.hop{display:grid;grid-template-columns:9rem minmax(0,1fr) 8.5rem 6rem;gap:1rem;align-items:center;padding:.35rem 0;
  border-bottom:1px solid var(--rule)}
.hop-bars{display:flex;flex-direction:column;gap:3px}
.hop .hop-track{height:1rem}
.hop .hop-track-b{height:.45rem}
.hop-buy{background:var(--text)}
.hop-range{position:absolute;top:50%;height:2px;margin-top:-1px;background:var(--text)}
.hop-range::before,.hop-range::after{content:"";position:absolute;top:-.25rem;bottom:-.25rem;width:2px;background:var(--text)}
.hop-range::before{left:0}.hop-range::after{right:0}
.hop-band{display:block;font-size:.7rem;color:var(--text-2)}
.hop-legend{display:flex;flex-wrap:wrap;align-items:center;gap:.2rem .45rem;letter-spacing:0;text-transform:none;font-weight:400}
.lg-key{display:inline-block;width:.75rem;height:.75rem;border-radius:2px;flex:none}
.lg-key.k-buy{margin-left:1rem}
.k-reach{background:var(--c1)}
.k-buy{background:var(--text)}
.hop-head{font-size:.68rem;font-weight:600;letter-spacing:.06em;text-transform:uppercase;color:var(--text-2);
  border-bottom:1px solid var(--axis);padding-top:0}
.hop-n{font-size:1rem;font-weight:600;white-space:nowrap}
.hop-val{text-align:right}
.hop-after .hop-n,.hop-after .hop-val{color:var(--text-3)}
.hop-after .hop-reach{background:var(--text-3)}
.tag-drop{margin-left:.4rem;border-color:var(--warn)}
.ref-label{display:inline-block;margin:0 0 .9rem;padding:.15rem .5rem;border:1px solid var(--axis);border-radius:3px;
  font-size:.78rem;color:var(--text-2)}
.ref-obs{margin:.3rem 0 0;font-size:.85rem;color:var(--text-2)}
.lg-key.k-obs{margin-left:1rem;background:var(--c2)}
.lg-note{margin-left:1rem;color:var(--text-2)}
.hop-obs{border-bottom-style:dashed;padding:.15rem 0}
.hop-obs .hop-n{font-size:.78rem;font-weight:400;color:var(--text-2);padding-left:1rem}
.hop-sent{background:var(--c2)}
.hop-bought{background:var(--text)}
.hop-obs .hop-val{font-size:.95rem}

.present .al-notes,.present .referral .al-notes{display:none}
/* The facts repeat the brief: on stage the brief alone, on one or two lines at full width. */
.present .brief-facts{display:none}
.present .after .v-happened{font-size:.9rem}
.present .v-decision{font-size:1.15rem}
.present .al-grid{margin-top:1.1rem}

/* What if: hours per week and AI drafting, from precomputed engine runs */
.why-grid{display:grid;grid-template-columns:minmax(0,1fr) 30rem;gap:1.2rem 2.4rem;align-items:start}
.why-main,.why-top{min-width:0;transition:opacity .2s}
.why.wi-changed .why-main,.why.wi-changed .why-top{opacity:.4}
.whatif{border:1px solid var(--rule);background:var(--surface-2);padding:.8rem 1rem 1rem;min-width:0}
.wi-head{display:flex;justify-content:space-between;align-items:center;gap:1rem;font-size:.74rem;font-weight:700;
  letter-spacing:.09em;text-transform:uppercase;border-bottom:1px solid var(--rule-strong);padding-bottom:.35rem}
.wi-reset{font:inherit;font-size:.72rem;font-weight:500;letter-spacing:0;text-transform:none;color:var(--text);
  background:none;border:1px solid var(--axis);padding:.15rem .6rem;cursor:pointer}
.wi-reset[hidden]{display:none}
.wi-controls{display:flex;flex-wrap:wrap;align-items:flex-end;gap:.8rem 1.6rem;margin-top:.8rem}
.wi-hours{display:flex;flex-direction:column;gap:.3rem;flex:1 1 13rem;min-width:0}
.wi-label{font-size:.85rem;color:var(--text-2)}
.wi-label b{font-size:1.25rem;color:var(--text);margin-left:.35rem}
.wi-slider{width:100%;margin:0;accent-color:var(--c1);height:1.4rem;cursor:pointer}
.wi-switch{display:inline-flex;align-items:center;gap:.55rem;font:inherit;font-size:.9rem;color:var(--text);background:none;
  border:0;padding:.2rem 0;cursor:pointer}
.wi-track{position:relative;display:inline-block;width:2.6rem;height:1.4rem;border-radius:.7rem;background:var(--surface-3);
  border:1px solid var(--axis);transition:background .2s}
.wi-knob{position:absolute;top:.15rem;left:.15rem;width:1rem;height:1rem;border-radius:50%;background:var(--text-2);
  transition:transform .2s,background .2s}
.wi-switch[aria-checked="true"] .wi-track{background:var(--c1);border-color:var(--c1)}
.wi-switch[aria-checked="true"] .wi-knob{transform:translateX(1.2rem);background:var(--surface)}
.wi-switch:focus-visible,.wi-slider:focus-visible,.wi-reset:focus-visible{outline:2px solid var(--c1);outline-offset:3px}
.wi-explain{margin:.8rem 0 0;font-size:.95rem;line-height:1.35;min-height:2.6em}
.wi-top{margin-top:.7rem;padding:.6rem .8rem .65rem;background:var(--surface);border:1px solid var(--rule);
  box-shadow:inset 3px 0 0 var(--c1)}
.wi-top.wi-top-over{box-shadow:inset 3px 0 0 var(--warn)}
.wi-top-rank{font-family:var(--mono);font-weight:700;font-size:.9rem;color:var(--text-2)}
.wi-top-name{font-size:1.25rem;font-weight:700;line-height:1.2;margin-top:.1rem}
.wi-top-nums{display:flex;flex-wrap:wrap;gap:.3rem 1.8rem;margin-top:.45rem}
.wi-top-nums b{display:block;font-size:1.45rem;font-weight:700;margin-top:.05rem}
.wi-stab{font-size:.8rem;color:var(--text-2);margin-top:.45rem}
.wi-stab b{color:var(--text)}
.wi-listhead{display:flex;justify-content:space-between;gap:1rem;margin-top:.9rem;font-size:.68rem;font-weight:600;
  letter-spacing:.06em;text-transform:uppercase;color:var(--text-2);border-bottom:1px solid var(--axis);padding-bottom:.3rem}
.wi-listhead span:last-child{letter-spacing:0;text-transform:none;font-weight:400}
.wi-list{list-style:none;margin:0;padding:0}
.wi-row{display:grid;grid-template-columns:2.2rem minmax(0,1fr) 4rem 3.6rem 5.4rem;gap:.5rem;align-items:center;
  padding:.3rem 0;border-bottom:1px solid var(--rule);background:var(--surface-2)}
.wi-rank{font-family:var(--mono);font-weight:700;font-size:.85rem}
.wi-name{font-size:.88rem;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.wi-p,.wi-ev{text-align:right;font-size:.9rem}
.wi-row .wi-hrs{margin:0;text-align:right;white-space:nowrap}
.wi-row.wi-ruled .wi-name,.wi-row.wi-ruled .num,.wi-row.wi-ruled .wi-rank{color:var(--text-3);font-weight:500}
.wi-note{margin:.7rem 0 0;font-size:.78rem;color:var(--text-2)}
.wi-note[hidden]{display:none}
@media (prefers-reduced-motion: reduce){.why-main,.why-top,.wi-track,.wi-knob{transition:none}}
/* On stage the panel sits beside the waterfall: the reasons (hover or click on the normal page) make room. */
.present .why-grid{grid-template-columns:minmax(0,1fr) 33rem}
.present .why-grid .drivers .d-why{display:none}
.present .why-grid .drivers th,.present .why-grid .drivers td{padding-left:.45rem;padding-right:.45rem}
.present .why-grid .drivers .d-bar{width:auto;min-width:6rem}
.present .why-grid .drivers th .th-unit{display:none}
.present .why-grid .drivers th.d-bar{white-space:normal}
.present .why-grid .drivers td{padding-top:.14rem;padding-bottom:.14rem}
.present .why-grid .why-foot .stab{font-size:.85rem}
.present .whatif{padding:.6rem .9rem .75rem}
.present .wi-controls{margin-top:.5rem}
.present .wi-explain{margin-top:.55rem;font-size:.9rem}
.present .wi-top{margin-top:.5rem;padding:.45rem .75rem .5rem}
.present .wi-top-name{font-size:1.1rem}
.present .wi-top-nums{margin-top:.3rem}
.present .wi-top-nums b{font-size:1.25rem}
.present .wi-stab{margin-top:.3rem}
.present .wi-listhead{margin-top:.6rem}
.present .wi-row{padding:.16rem 0}
.present .wi-note{margin-top:.45rem}

/* Present mode under 1800px wide: the 24px root floor holds the HTML text, and the charts go to one
   column so their SVG labels are drawn at least as large as on a 1920 screen. Screens may scroll. */
@media (max-width:1799px){
  .present .charts{grid-template-columns:minmax(0,1fr)}
  .present .charts>.fan{max-width:46rem}
  .present .asset-grid{grid-template-columns:minmax(0,1fr) minmax(0,1fr) !important}
  .present .asset-grid>.card:first-child{grid-column:1 / -1}
  .present .post-svg{max-width:36rem}
  .present .surf-wrap{grid-template-columns:minmax(0,1fr)}
  .present .tickets .c-san{display:none}
  .present .tickets .c-prod{min-width:9em}
  .present .tickets th,.present .tickets td{padding-left:.4rem;padding-right:.4rem}
  .present .tickets .meter{width:4.5rem}
  .present .tickets .chan-bar{width:4rem}
  .present .tickets .range{min-width:4.5rem}
  .present .tickets .c-risk{min-width:7.5em;width:auto}
  .present .surf-side{display:grid;grid-template-columns:repeat(auto-fit,minmax(14rem,1fr));gap:.6rem 2.4rem;align-items:start}
  .present .surf-side .tile+.tile,.present .surf-legend,.present .surf-read,.present .surf-notes{margin-top:0}
  .present .drivers th,.present .drivers td{padding-left:.45rem;padding-right:.45rem}
  .present .drivers .d-bar{width:10%;min-width:6rem}
  .present .drivers td.d-why{min-width:9rem}
  .present .drivers tr.wf-final td.d-why{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  .present .al-grid{grid-template-columns:minmax(0,1fr)}
  .present .why-grid{grid-template-columns:minmax(0,1fr)}
}
@media (max-width:1100px){
  .asset-grid{grid-template-columns:minmax(0,1fr) !important}
  .charts,.charts-3{grid-template-columns:minmax(0,1fr)}
  .factors{grid-template-columns:minmax(0,1fr)}
  .caveats{grid-template-columns:minmax(0,1fr)}
  .surf-wrap{grid-template-columns:minmax(0,1fr)}
  .al-grid{grid-template-columns:minmax(0,1fr)}
  .why-grid{grid-template-columns:minmax(0,1fr)}
}
@media print{
  html,html.present{font-size:11px}
  html[data-theme]{
    color-scheme:light;
    --surface:#ffffff; --surface-2:#f6f6f6; --surface-3:#e9e9e9;
    --text:#191919; --text-2:#666666; --text-3:#949494;
    --grid:#ededed; --axis:#c9c9c9; --rule:#e4e4e4; --rule-strong:#191919;
    --c1:#257de0; --c2:#f47230; --c3:#00b894; --c4:#f2a600;
    --band-outer:#cce3fd; --band-inner:#84b9f3; --fan-line:#257de0;
    --warn:#c98a00; --crit:#dc3c3d; --good:#0a8a62; --next:#0a7d99; --mesh:rgba(255,255,255,.72);
    --seq-0:#cce3fd; --seq-1:#b6d5f8; --seq-2:#9dc8f7; --seq-3:#84b9f3; --seq-4:#6aabf1;
    --seq-5:#519ced; --seq-6:#338ced; --seq-7:#2370cd; --seq-8:#1757ac; --seq-9:#0e3d7e;
  }
  .present .screen{min-height:0}
  .keys,.surf-bar,.tip{display:none}
  .surf-view[hidden]{display:block;margin-top:1rem}
}
"""

JS = r"""
(function(){
  var root=document.documentElement,scale=1;
  document.addEventListener('keydown',function(e){
    if(e.metaKey||e.ctrlKey||e.altKey)return;
    var t=e.target;
    if(t&&t.tagName&&/^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName))return;
    if(e.key==='+'||e.key==='=')scale=Math.min(1.8,scale+0.05);
    else if(e.key==='-'||e.key==='_')scale=Math.max(0.6,scale-0.05);
    else if(e.key==='0')scale=1;
    else if(e.key==='t'){root.setAttribute('data-theme',root.getAttribute('data-theme')==='dark'?'light':'dark');return;}
    else{jump(e.key);return;}
    root.style.setProperty('--scale',String(scale));
  });
  var screens=document.querySelectorAll('.screen');
  function current(){
    var at=0;
    for(var i=0;i<screens.length;i++){
      if(screens[i].getBoundingClientRect().top<=window.innerHeight*0.4)at=i;
    }
    return at;
  }
  function jump(key){
    var to=-1;
    if(key>='1'&&key<='9')to=parseInt(key,10)-1;
    else if(key==='n')to=current()+1;
    else if(key==='p')to=current()-1;
    if(to>=0&&to<screens.length)screens[to].scrollIntoView({block:'start'});
  }
  // What if: precomputed engine runs, switched by the hours slider and the AI drafting switch.
  // The markup matches wi_out_html in make_report.py string for string.
  var wi=document.querySelector('.whatif');
  if(wi){(function(){
    var data=JSON.parse(wi.getAttribute('data-whatif'));
    var slider=wi.querySelector('.wi-slider'),sw=wi.querySelector('.wi-switch'),out=wi.querySelector('.wi-out'),
        hval=wi.querySelector('.wi-hval'),note=wi.querySelector('.wi-note'),reset=wi.querySelector('.wi-reset'),
        why=wi.closest?wi.closest('.why'):null,dflt=data['default'];
    function esc(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')
      .replace(/"/g,'&quot;').replace(/'/g,'&#x27;');}
    function commas(n){return String(n).replace(/\B(?=(\d{3})+(?!\d))/g,',');}
    function pct(p){return (Math.floor(p*1000+0.5)/10).toFixed(1)+'%';}
    function money(v){return '$'+commas(Math.floor(v+0.5));}
    function hrs(v){var t=(Math.floor(v*10+0.5)/10).toFixed(1);return t.slice(-2)==='.0'?t.slice(0,-2):t;}
    function key(h,ai){return h+'|'+(ai?1:0);}
    function join(a){return a.length===1?a[0]:a.slice(0,-1).join(', ')+' and '+a[a.length-1];}
    function fits(r){var o=[];r.t.forEach(function(x){if(x[4]&&x[5])o.push(x[0]);});return o;}
    function explain(h,ai){
      var run=data.runs[key(h,ai)],base=data.runs[key(dflt.h,dflt.ai)],top=run.t.length?run.t[0][0]:'';
      if(h===dflt.h&&ai===dflt.ai)return 'Build settings: '+dflt.h+' hour'+(dflt.h==='1'?'':'s')+' a week, AI drafting '+
        (dflt.ai?'on':'off')+'. '+top+' is #1.';
      var lead='At '+h+' hour'+(h==='1'?'':'s')+' a week';
      if(ai!==dflt.ai)lead+=ai?' with AI drafting':' without AI drafting';
      var now=fits(run),before=fits(base),hoursOf={},lost=[],gained=[],clauses=[];
      run.t.forEach(function(x){hoursOf[x[0]]=x[3];});
      before.forEach(function(n){if(now.indexOf(n)<0)lost.push(n);});
      now.forEach(function(n){if(before.indexOf(n)<0)gained.push(n);});
      function named(a){return join(a.map(function(n){return n+' ('+hrs(hoursOf[n]||0)+' h)';}));}
      if(lost.length)clauses.push(named(lost)+(lost.length===1?' no longer fits':' no longer fit'));
      if(gained.length)clauses.push(named(gained)+(gained.length===1?' now fits':' now fit'));
      if(!lost.length&&!gained.length)clauses.push('the same products fit');
      if(!now.length)clauses.push('nothing fits the '+hrs(run.budget||0)+' h available');
      else if(top!==base.t[0][0])clauses.push(top+' moves to #1');
      else clauses.push(top+' stays #1');
      return lead+', '+clauses.join('; ')+'.';
    }
    function render(h,ai){
      var run=data.runs[key(h,ai)],rows=run.t,parts=['<p class="wi-explain">'+esc(explain(h,ai))+'</p>'];
      if(rows.length){
        var r=rows[0],fit=r[4]&&r[5],stab='';
        if(typeof run.stab==='number')stab='<div class="wi-stab">#1 holds in <b>'+pct(run.stab)+'</b> of '+
          (typeof run.runs==='number'?commas(Math.floor(run.runs)):'the')+' weight perturbations</div>';
        parts.push('<div class="wi-top'+(fit?'':' wi-top-over')+'"><div class="wi-top-rank">#1</div><div class="wi-top-name">'+
          esc(r[0])+'</div><div class="wi-top-nums"><div><span class="tile-label">P(first sale)</span><b class="num">'+pct(r[1])+
          '</b></div><div><span class="tile-label">Expected 30d rev</span><b class="num">'+money(r[2])+
          '</b></div><div><span class="tile-label">Hours</span><b class="num">'+(fit?hrs(r[3])+' h':'needs '+hrs(r[3])+' h')+
          '</b></div></div>'+stab+'</div>');
      }
      var items=rows.map(function(x,i){
        var cls='',ht=hrs(x[3])+' h',pt=pct(x[1]),et=money(x[2]);
        if(!x[5]){cls=' wi-ruled';ht='ruled out';pt='n/a';et='n/a';}
        else if(!x[4]){cls=' wi-over';ht='<span class="over">needs '+hrs(x[3])+' h</span>';}
        return '<li class="wi-row'+cls+'" data-name="'+esc(x[0])+'"><span class="wi-rank">#'+(i+1)+'</span><span class="wi-name">'+
          esc(x[0])+'</span><span class="wi-p num">'+pt+'</span><span class="wi-ev num">'+et+'</span><span class="wi-hrs hrs">'+ht+'</span></li>';
      });
      parts.push('<div class="wi-listhead"><span>Ranking</span><span>'+(typeof run.budget==='number'?hrs(run.budget)+
        ' h available over 30 days':'')+'</span></div><ol class="wi-list">'+items.join('')+'</ol>');
      return parts.join('');
    }
    function still(){return window.matchMedia&&window.matchMedia('(prefers-reduced-motion: reduce)').matches;}
    function update(animate){
      var h=data.hours[+slider.value],ai=sw.getAttribute('aria-checked')==='true',before={};
      Array.prototype.forEach.call(out.querySelectorAll('.wi-row'),function(r){
        before[r.getAttribute('data-name')]=r.getBoundingClientRect().top;});
      out.innerHTML=render(h,ai);
      hval.textContent=h;
      slider.setAttribute('aria-valuetext',h+(h==='1'?' hour':' hours')+' a week');
      var changed=!(h===dflt.h&&ai===dflt.ai);
      note.hidden=!changed;reset.hidden=!changed;
      if(why)why.classList.toggle('wi-changed',changed);
      if(!animate||still())return;
      // FLIP: each row starts where it was and slides to its new place.
      Array.prototype.forEach.call(out.querySelectorAll('.wi-row'),function(r){
        var was=before[r.getAttribute('data-name')];
        if(was===undefined)return;
        var dy=was-r.getBoundingClientRect().top;
        if(!dy)return;
        r.style.transition='none';r.style.transform='translateY('+dy+'px)';
        void r.offsetHeight;
        r.style.transition='transform .35s ease';r.style.transform='';
      });
    }
    slider.addEventListener('input',function(){update(true);});
    sw.addEventListener('click',function(){
      sw.setAttribute('aria-checked',sw.getAttribute('aria-checked')==='true'?'false':'true');update(true);});
    reset.addEventListener('click',function(){
      slider.value=String(data.hours.indexOf(dflt.h));sw.setAttribute('aria-checked',dflt.ai?'true':'false');
      update(true);slider.focus();});
    wi.wiRender=render;wi.wiUpdate=update;
  })();}
  Array.prototype.forEach.call(document.querySelectorAll('.drivers tr.wf-step,.drivers tr.wf-total'),function(row){
    row.addEventListener('click',function(){row.classList.toggle('open');});
  });

  /* One tooltip for the page: marks carry data-tip; the charts place it themselves. */
  var tip=document.querySelector('.tip');
  function showTip(text,x,y){
    if(!tip)return;
    tip.textContent=text;
    tip.hidden=false;
    var w=tip.offsetWidth||240,h=tip.offsetHeight||30,vw=window.innerWidth||1920,vh=window.innerHeight||1080;
    var left=x+16,top=y+18;
    if(left+w>vw-8)left=x-16-w;
    if(top+h>vh-8)top=y-18-h;
    tip.style.left=Math.max(4,left)+'px';
    tip.style.top=Math.max(4,top)+'px';
  }
  function hideTip(){if(tip)tip.hidden=true;}
  function within(el,sel){return !!(el&&el.closest&&el.closest(sel));}
  document.addEventListener('pointermove',function(e){
    var t=e.target,el=t&&t.closest?t.closest('[data-tip]'):null;
    if(el)showTip(el.getAttribute('data-tip'),e.clientX,e.clientY);
    else if(!within(t,'.fan-svg,.surf-svg'))hideTip();
  });
  document.addEventListener('pointerleave',hideTip);

  var postCards=document.querySelectorAll('.posts-card');
  Array.prototype.forEach.call(postCards,function(card){
    var svg=card.querySelector('.post-svg');
    var out=card.querySelector('[data-role="post-read"]');
    if(!svg||!out)return;
    var texts;
    try{texts=JSON.parse(svg.getAttribute('data-posts'));}catch(err){return;}
    var rest=out.textContent,dots=svg.querySelectorAll('.pd'),hits=svg.querySelectorAll('.phit'),cur=-1;
    function show(i){
      if(cur>=0&&dots[cur])dots[cur].classList.remove('on');
      cur=i;
      if(i<0||!dots[i]){cur=-1;out.textContent=rest;return;}
      dots[i].classList.add('on');
      out.textContent=texts[i];
    }
    Array.prototype.forEach.call(hits,function(hit,i){
      hit.addEventListener('pointerenter',function(){show(i);});
      hit.addEventListener('pointerdown',function(){show(i);});
    });
    svg.addEventListener('pointerleave',function(){show(-1);});
    svg.addEventListener('blur',function(){show(-1);});
    svg.addEventListener('keydown',function(e){
      var n=texts.length;
      if(e.key==='ArrowRight'){show(Math.min(n-1,cur+1));e.preventDefault();}
      else if(e.key==='ArrowLeft'){show(Math.max(0,cur<0?n-1:cur-1));e.preventDefault();}
      else if(e.key==='Escape'){show(-1);}
    });
  });
  function money(v){
    var r=Math.round(v);
    return (r<0?'-$':'$')+Math.abs(r).toLocaleString('en-US');
  }
  var cards=document.querySelectorAll('.fan');
  Array.prototype.forEach.call(cards,function(card){
    var svg=card.querySelector('.fan-svg');
    if(!svg)return;
    var d;
    try{d=JSON.parse(svg.getAttribute('data-fan'));}catch(err){return;}
    var n=d.day.length,last=n-1,cur=last;
    var hover=svg.querySelector('.hover');
    var cross=svg.querySelector('.cross');
    var keys=['p90','p50','p10'];
    var dots=svg.querySelectorAll('.dot');
    var out={day:card.querySelector('[data-role="day"]')};
    ['p10','p25','p50','p75','p90'].forEach(function(k){out[k]=card.querySelector('[data-role="'+k+'"]');});
    var d0=d.day[0],d1=d.day[last];
    function sx(day){return d.x0+(day-d0)/(d1-d0)*(d.x1-d.x0);}
    function sy(v){return d.y0-(Math.min(v,d.ymax)/d.ymax)*(d.y0-d.y1);}
    function show(i,marks){
      cur=Math.max(0,Math.min(last,i));
      if(out.day)out.day.textContent=String(d.day[cur]);
      ['p10','p25','p50','p75','p90'].forEach(function(k){
        if(out[k]&&d[k])out[k].textContent=money(d[k][cur]);
      });
      keys.forEach(function(k,j){
        if(!dots[j])return;
        dots[j].setAttribute('cx',sx(d.day[cur]));
        dots[j].setAttribute('cy',sy(d[k][cur]));
      });
      cross.setAttribute('x1',sx(d.day[cur]));
      cross.setAttribute('x2',sx(d.day[cur]));
      hover.setAttribute('visibility',marks?'visible':'hidden');
      if(marks){
        var box=svg.getBoundingClientRect(),w=d.w||960,h=d.h||470;
        showTip('Day '+d.day[cur]+': P90 '+money(d.p90[cur])+', P50 '+money(d.p50[cur])+', P10 '+money(d.p10[cur]),
          box.left+sx(d.day[cur])/w*box.width,box.top+sy(d.p50[cur])/h*box.height);
      }else hideTip();
    }
    function nearest(evt){
      var box=svg.getBoundingClientRect();
      var x=(evt.clientX-box.left)/box.width*d.w;
      var day=d0+(x-d.x0)/(d.x1-d.x0)*(d1-d0);
      var best=0,gap=Infinity;
      for(var i=0;i<n;i++){
        var g=Math.abs(d.day[i]-day);
        if(g<gap){gap=g;best=i;}
      }
      return best;
    }
    svg.addEventListener('pointermove',function(e){show(nearest(e),true);});
    svg.addEventListener('pointerdown',function(e){show(nearest(e),true);});
    svg.addEventListener('pointerleave',function(){show(last,false);});
    svg.addEventListener('blur',function(){show(last,false);});
    svg.addEventListener('keydown',function(e){
      if(e.key==='ArrowLeft'){show(cur-1,true);e.preventDefault();}
      else if(e.key==='ArrowRight'){show(cur+1,true);e.preventDefault();}
      else if(e.key==='Home'){show(0,true);e.preventDefault();}
      else if(e.key==='End'){show(last,true);e.preventDefault();}
      else if(e.key==='Escape'){show(last,false);}
    });
  });

  /* Price and reach surface: the same projection as the generator, redrawn on drag. */
  Array.prototype.forEach.call(document.querySelectorAll('.surf'),function(box){
    var svg=box.querySelector('.surf-svg');
    if(!svg)return;
    var d;
    try{d=JSON.parse(svg.getAttribute('data-surface'));}catch(err){return;}
    var nx=d.x.length,ny=d.y.length,yaw=d.yaw,pitch=d.pitch,verts=[],dragging=null,frame=0;
    var read=box.querySelector('[data-role="surf-read"]'),rest=read?read.textContent:'';
    var zt=[0,0.25,0.5,0.75,1];
    function esc(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');}
    function f1(v){return v.toFixed(1);}
    function U(j){return 2*j/(nx-1)-1;}
    function V(i){return 2*i/(ny-1)-1;}
    function bin(p){return Math.max(0,Math.min(9,Math.floor(p*10)));}
    function pct(p){
      if(p>=0.995&&p<1)return '>99%';
      if(p>0&&p<0.005)return '<1%';
      return Math.round(p*100)+'%';
    }
    function projector(){
      var a=yaw*Math.PI/180,e=pitch*Math.PI/180,ca=Math.cos(a),sa=Math.sin(a),ce=Math.cos(e),se=Math.sin(e);
      return function(u,v,p){
        var z=(p-0.5)*d.zh,x1=u*ca-v*sa,y1=u*sa+v*ca;
        return [d.cx+d.s*x1,d.cy-d.s*(z*ce+y1*se),y1*ce-z*se];
      };
    }
    function pt(q){return f1(q[0])+','+f1(q[1]);}
    function line(a,b,c){return '<line class="'+c+'" x1="'+f1(a[0])+'" y1="'+f1(a[1])+'" x2="'+f1(b[0])+'" y2="'+f1(b[1])+'"/>';}
    var blocks=[];
    function text(x,y,anchor,c,body){
      blocks.push(textBox(x,y,anchor,18,String(body)));
      return '<text class="'+c+'" x="'+f1(x)+'" y="'+f1(y)+'" text-anchor="'+anchor+'">'+esc(body)+'</text>';
    }
    /* The pill: the same placement as the Python render, so the first draw matches it. */
    var PFS=21,PLINE=26,PPX=14,PPY=9,PCHAR=0.62,PSTEP=10,PEDGE=6,PCLEAR=10,TCHAR=0.6;
    function textBox(x,y,anchor,size,body){
      var w=body.length*size*TCHAR,x0=anchor==='end'?x-w:(anchor==='middle'?x-w/2:x);
      return [x0,y-size*0.8,x0+w,y+size*0.25];
    }
    function r6(v){return Math.round(v*1e6)/1e6;}
    function hullOf(points){
      var seen={},pts=[],k;
      points.forEach(function(p){var q=[r6(p[0]),r6(p[1])],key=q[0]+','+q[1];if(!seen[key]){seen[key]=1;pts.push(q);}});
      pts.sort(function(a,b){return (a[0]-b[0])||(a[1]-b[1]);});
      if(pts.length<3)return pts;
      function cross(o,a,b){return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0]);}
      var lower=[],upper=[];
      for(k=0;k<pts.length;k++){
        while(lower.length>=2&&cross(lower[lower.length-2],lower[lower.length-1],pts[k])<=0)lower.pop();
        lower.push(pts[k]);
      }
      for(k=pts.length-1;k>=0;k--){
        while(upper.length>=2&&cross(upper[upper.length-2],upper[upper.length-1],pts[k])<=0)upper.pop();
        upper.push(pts[k]);
      }
      return lower.slice(0,-1).concat(upper.slice(0,-1));
    }
    function hitsHull(b,hull){
      var xs=hull.map(function(p){return p[0];}),ys=hull.map(function(p){return p[1];});
      if(Math.max.apply(null,xs)<b[0]||Math.min.apply(null,xs)>b[2]||Math.max.apply(null,ys)<b[1]||Math.min.apply(null,ys)>b[3])return false;
      var rect=[[b[0],b[1]],[b[2],b[1]],[b[2],b[3]],[b[0],b[3]]],n=hull.length,k;
      for(k=0;k<n;k++){
        var a=hull[k],c=hull[(k+1)%n],nx=c[1]-a[1],ny=a[0]-c[0];
        var hp=hull.map(function(p){return nx*p[0]+ny*p[1];}),rp=rect.map(function(p){return nx*p[0]+ny*p[1];});
        if(Math.max.apply(null,rp)<Math.min.apply(null,hp)||Math.min.apply(null,rp)>Math.max.apply(null,hp))return false;
      }
      return true;
    }
    function boxesHit(a,b){return !(a[2]<b[0]||a[0]>b[2]||a[3]<b[1]||a[1]>b[3]);}
    function pillSize(lines){
      var m=0;lines.forEach(function(t){m=Math.max(m,t.length);});
      return [m*PFS*PCHAR+2*PPX,PFS+(lines.length-1)*PLINE+2*PPY+4];
    }
    function placePill(size,dot,hull){
      var pw=size[0],ph=size[1],best=null,bestD=null,x,y;
      for(y=PEDGE;y<=d.h-ph-PEDGE+1e-9;y+=PSTEP){
        for(x=PEDGE;x<=d.w-pw-PEDGE+1e-9;x+=PSTEP){
          var cx=Math.min(Math.max(dot[0],x),x+pw),cy=Math.min(Math.max(dot[1],y),y+ph);
          var dist=(cx-dot[0])*(cx-dot[0])+(cy-dot[1])*(cy-dot[1]);
          if(bestD===null||dist<bestD){
            var g=[x-PCLEAR,y-PCLEAR,x+pw+PCLEAR,y+ph+PCLEAR],free=!hitsHull(g,hull);
            for(var k=0;free&&k<blocks.length;k++)if(boxesHit(g,blocks[k]))free=false;
            if(free){best=[x,y];bestD=dist;}
          }
        }
      }
      if(best===null){
        var top=Math.min.apply(null,hull.map(function(p){return p[1];}));
        best=[Math.min(Math.max(dot[0]-pw/2,PEDGE),d.w-pw-PEDGE),top-ph-PCLEAR];
      }
      return best;
    }
    function pillMarkup(lines,corner,size,dot,radius){
      var x=corner[0],y=corner[1],pw=size[0],ph=size[1];
      var nx=Math.min(Math.max(dot[0],x),x+pw),ny=Math.min(Math.max(dot[1],y),y+ph);
      var dx=dot[0]-nx,dy=dot[1]-ny,dist=Math.sqrt(dx*dx+dy*dy)||1;
      var ex=dot[0]-dx/dist*(radius+3),ey=dot[1]-dy/dist*(radius+3);
      var seg='x1="'+f1(nx)+'" y1="'+f1(ny)+'" x2="'+f1(ex)+'" y2="'+f1(ey)+'"';
      var out=['<g class="s-pill-g">','<line class="s-lead-halo" '+seg+'/><line class="s-lead" '+seg+'/>',
        '<rect class="s-pill" x="'+f1(x)+'" y="'+f1(y)+'" width="'+f1(pw)+'" height="'+f1(ph)+'" rx="6"/>'];
      lines.forEach(function(body,k){
        out.push('<text class="'+(k===0?'s-pill-t':'s-pill-s')+'" x="'+f1(x+PPX)+'" y="'+f1(y+PPY+PFS*0.8+k*PLINE)+'">'+esc(body)+'</text>');
      });
      out.push('</g>');
      return out.join('');
    }
    function build(){
      var proj=projector(),out=[],i,j,k;
      blocks=[];
      var corners=[[-1,-1],[1,-1],[1,1],[-1,1]];
      function pick(fn,sign){
        var best=corners[0],bv=fn(corners[0]);
        for(k=1;k<4;k++){var v=fn(corners[k]);if(sign*v<sign*bv){best=corners[k];bv=v;}}
        return best;
      }
      var near=pick(function(c){return proj(c[0],c[1],0)[2];},1);
      var far=pick(function(c){return proj(c[0],c[1],0)[2];},-1);
      var centre=proj(0,0,0);
      out.push('<polygon class="s-floor" points="'+corners.map(function(c){return pt(proj(c[0],c[1],0));}).join(' ')+'"/>');
      d.xt.forEach(function(t){out.push(line(proj(U(t[0]),-1,0),proj(U(t[0]),1,0),'s-grid'));});
      d.yt.forEach(function(t){out.push(line(proj(-1,V(t[0]),0),proj(1,V(t[0]),0),'s-grid'));});
      var fu=far[0],fv=far[1];
      for(k=1;k<zt.length;k++){
        out.push(line(proj(-1,fv,zt[k]),proj(1,fv,zt[k]),'s-grid'));
        out.push(line(proj(fu,-1,zt[k]),proj(fu,1,zt[k]),'s-grid'));
      }
      out.push(line(proj(fu,fv,0),proj(fu,fv,1),'s-grid'));
      var faces=[];
      verts=[];
      for(i=0;i<ny;i++)for(j=0;j<nx;j++){var q=proj(U(j),V(i),d.p[i][j]);verts.push([q[0],q[1],i,j]);}
      for(i=0;i<ny-1;i++)for(j=0;j<nx-1;j++){
        var ps=[d.p[i][j],d.p[i][j+1],d.p[i+1][j+1],d.p[i+1][j]];
        var qs=[proj(U(j),V(i),ps[0]),proj(U(j+1),V(i),ps[1]),proj(U(j+1),V(i+1),ps[2]),proj(U(j),V(i+1),ps[3])];
        faces.push({d:(qs[0][2]+qs[1][2]+qs[2][2]+qs[3][2])/4,i:i,j:j,qs:qs,avg:(ps[0]+ps[1]+ps[2]+ps[3])/4});
      }
      faces.sort(function(a,b){return (b.d-a.d)||(a.i-b.i)||(a.j-b.j);});
      faces.forEach(function(f){out.push('<polygon class="s-face q'+bin(f.avg)+'" points="'+f.qs.map(pt).join(' ')+'"/>');});
      var left=pick(function(c){return proj(c[0],c[1],0)[0];},1),zc=proj(left[0],left[1],0);
      function edgeTicks(ticks,fixed,title,alongU){
        var a=alongU?proj(-1,fixed,0):proj(fixed,-1,0),b=alongU?proj(1,fixed,0):proj(fixed,1,0);
        var mx=(a[0]+b[0])/2,my=(a[1]+b[1])/2,dx=mx-centre[0],dy=my-centre[1],n=Math.sqrt(dx*dx+dy*dy)||1;
        dx/=n;dy/=n;
        var anchor=dx<-0.35?'end':(dx>0.35?'start':'middle');
        ticks.forEach(function(t){
          var q=alongU?proj(U(t[0]),fixed,0):proj(fixed,V(t[0]),0);
          if(Math.sqrt((q[0]-zc[0])*(q[0]-zc[0])+(q[1]-zc[1])*(q[1]-zc[1]))<34)return;
          out.push(line(q,[q[0]+dx*9,q[1]+dy*9],'s-axis'));
          out.push(text(q[0]+dx*26,q[1]+dy*26+6,anchor,'s-tick',t[1]));
        });
        out.push(text(mx+dx*68,my+dy*68+6,anchor,'s-title',title));
      }
      edgeTicks(d.xt,near[1],d.xl,true);
      edgeTicks(d.yt,near[0],d.yl,false);
      var bottom=proj(left[0],left[1],0),top=proj(left[0],left[1],1);
      out.push(line(bottom,top,'s-axis'));
      zt.forEach(function(p){
        var q=proj(left[0],left[1],p);
        out.push(line(q,[q[0]-9,q[1]],'s-axis'));
        out.push(text(q[0]-15,q[1]+6,'end','s-tick',Math.round(100*p)+'%'));
      });
      out.push(text(top[0],top[1]-22,'middle','s-title','P(first sale)'));
      if(d.cur){
        var u=U(d.cur.fx),v=V(d.cur.fy),h=proj(u,v,d.cur.p),h0=proj(u,v,0);
        out.push(line(h0,h,'s-drop'));
        var box=[];
        corners.forEach(function(c){box.push(proj(c[0],c[1],0));box.push(proj(c[0],c[1],1));});
        var hull=hullOf(box),size=pillSize(d.cur.lines);
        out.push(pillMarkup(d.cur.lines,placePill(size,h,hull),size,h,8));
        out.push('<circle class="s-here" cx="'+f1(h[0])+'" cy="'+f1(h[1])+'" r="8"/>');
      }
      out.push('<g class="s-hover" visibility="hidden"><circle class="s-ring" cx="0" cy="0" r="11"/></g>');
      return out.join('');
    }
    function draw(){frame=0;svg.innerHTML=build();}
    function later(){
      if(frame)return;
      frame=1;
      (window.requestAnimationFrame||function(f){return setTimeout(f,16);})(draw);
    }
    function local(e){
      var b=svg.getBoundingClientRect();
      return [(e.clientX-b.left)/b.width*d.w,(e.clientY-b.top)/b.height*d.h,b];
    }
    function readout(i,j){
      return 'Price '+d.xs[j]+', reach '+d.ys[i]+': P(first sale) '+pct(d.p[i][j]);
    }
    function hover(e){
      var p=local(e),best=null,gap=Infinity;
      for(var k=0;k<verts.length;k++){
        var dx=verts[k][0]-p[0],dy=verts[k][1]-p[1],g=dx*dx+dy*dy;
        if(g<gap){gap=g;best=verts[k];}
      }
      var g2=svg.querySelector('.s-hover'),ring=svg.querySelector('.s-ring');
      if(!best||gap>48*48){
        if(g2)g2.setAttribute('visibility','hidden');
        if(read)read.textContent=rest;
        hideTip();
        return;
      }
      if(ring){ring.setAttribute('cx',f1(best[0]));ring.setAttribute('cy',f1(best[1]));}
      if(g2)g2.setAttribute('visibility','visible');
      var text=readout(best[2],best[3]);
      if(read)read.textContent=text;
      showTip(text,p[2].left+best[0]/d.w*p[2].width,p[2].top+best[1]/d.h*p[2].height);
    }
    function clampPitch(v){return Math.max(d.pmin,Math.min(d.pmax,v));}
    svg.addEventListener('pointerdown',function(e){
      dragging={x:e.clientX,y:e.clientY,yaw:yaw,pitch:pitch};
      svg.classList.add('dragging');
      if(svg.setPointerCapture&&e.pointerId!==undefined){try{svg.setPointerCapture(e.pointerId);}catch(err){}}
      hideTip();
    });
    svg.addEventListener('pointermove',function(e){
      if(dragging){
        yaw=dragging.yaw+(e.clientX-dragging.x)*0.4;
        pitch=clampPitch(dragging.pitch+(e.clientY-dragging.y)*0.3);
        later();
      }else hover(e);
    });
    function stop(){dragging=null;svg.classList.remove('dragging');}
    svg.addEventListener('pointerup',stop);
    svg.addEventListener('pointercancel',stop);
    svg.addEventListener('pointerleave',function(){
      if(dragging)return;
      var g2=svg.querySelector('.s-hover');
      if(g2)g2.setAttribute('visibility','hidden');
      if(read)read.textContent=rest;
      hideTip();
    });
    svg.addEventListener('keydown',function(e){
      if(e.key==='ArrowLeft')yaw-=10;
      else if(e.key==='ArrowRight')yaw+=10;
      else if(e.key==='ArrowUp')pitch=clampPitch(pitch+5);
      else if(e.key==='ArrowDown')pitch=clampPitch(pitch-5);
      else return;
      e.preventDefault();
      draw();
    });
    var reset=box.querySelector('.surf-reset');
    if(reset)reset.addEventListener('click',function(){yaw=d.yaw;pitch=d.pitch;draw();});
    var buttons=box.querySelectorAll('.surf-bar [data-view]'),views=box.querySelectorAll('.surf-view');
    Array.prototype.forEach.call(buttons,function(button){
      button.addEventListener('click',function(){
        var want=button.getAttribute('data-view');
        Array.prototype.forEach.call(buttons,function(b){b.setAttribute('aria-pressed',String(b===button));});
        Array.prototype.forEach.call(views,function(v){v.hidden=v.getAttribute('data-view')!==want;});
        if(reset)reset.hidden=want!=='3d';
        hideTip();
      });
    });
    draw();
  });
})();
"""


THEMES = ("dark", "light")


def render_page(report, profile=None, charts=2, free_y=False, title=None, present=False, rows=None, theme=None,
                whatif=None, whatif_start=None):
    """Return the full HTML document as a string. theme is dark or light (default: dark when presenting)."""
    if theme not in THEMES:
        theme = "dark" if present else "light"
    check_report(report)
    profile = profile if isinstance(profile, dict) else None
    factors = find_factors(report, profile)
    niche = find_niche(report, profile)
    charted = pick_charted(report["tickets"], max(0, charts))
    charted_names = set(t.get("name") for t in charted)
    creator = report.get("creator") or dig(profile or {}, "creator") or {}
    page_title = title or ("Tear sheet: %s" % (creator.get("handle") or creator.get("name") or "creator"))
    # One "screen" per stop of the walkthrough: tear sheet (identity and audience, then the
    # factor sheet), tickets, why this product, the price and reach surface, fan charts.
    screens = [
        render_header(report, profile, niche) + render_asset(report, profile, present),
        render_factors(factors),
        render_table(report, charted_names, profile, rows),
        render_drivers(report, profile, whatif, whatif_start),
        render_surface(report),
        render_charts(report, charted, free_y) if charts > 0 else "",
        render_referral(report),
        render_after_launch(report),
    ]
    screens = [part for part in screens if part]
    body = "".join(
        '<div class="screen" id="s%d">%s</div>' % (number, part) for number, part in enumerate(screens, 1)
    ) + render_footer(report, profile, len(screens)) + '<div class="tip" role="status" hidden></div>'
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en"%s data-theme="%s">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        "<title>%s</title>\n<style>%s</style>\n</head>\n<body>\n%s\n<script>%s</script>\n</body>\n</html>\n"
    ) % (' class="present"' if present else "", theme, esc(page_title), CSS, body, JS)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="make_report.py",
        description="Build one self-contained HTML tear sheet from the model's JSON output.",
    )
    parser.add_argument("report", nargs="?", help="saved JSON output of the engine, or - for stdin")
    parser.add_argument("--run", metavar="PROFILE", help="run the engine on this profile and use its output")
    parser.add_argument("--seed", type=int, default=42, help="seed passed to the engine with --run (default 42)")
    parser.add_argument("--python", default=None, help="interpreter used for --run (default: .venv/bin/python if present)")
    parser.add_argument("--profile", default=None,
                        help="profile JSON, read for the niche, the audience panel, the factors and the fictional flag")
    parser.add_argument("--ai-assisted", action="store_true",
                        help="pass --ai-assisted to the engine with --run (shorter writing and graphics hours)")
    parser.add_argument("--present", action="store_true",
                        help="presentation mode: larger type, fewer secondary stats, one section per screen")
    parser.add_argument("-o", "--out", default=DEFAULT_OUT, help="output HTML file (default: model_report/report.html)")
    parser.add_argument("--top", type=int, default=None,
                        help="show only the first N feasible products in the ticket table; the rest go in one "
                             "'N more considered' row (default: all)")
    parser.add_argument("--charts", type=int, default=2, help="number of fan charts (default 2)")
    parser.add_argument("--free-y", action="store_true", help="give each fan chart its own dollar scale")
    parser.add_argument("--title", default=None, help="browser tab title")
    parser.add_argument("--theme", choices=THEMES, default=None,
                        help="colour theme (default: dark with --present, light otherwise); press t to switch")
    parser.add_argument("--what-if", action="store_true",
                        help="add a What if panel to Why this product: runs the engine 20 more times at build time "
                             "(hours per week 1 to 10, AI drafting off and on) and embeds the results")
    parser.add_argument("--engine-root", default=None,
                        help="folder that holds the engine package (default: this repository), for example a "
                             "checkout of a committed engine")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if bool(args.report) == bool(args.run):
        print("Give either a saved report JSON file or --run PROFILE.json (not both).", file=sys.stderr)
        return 2
    try:
        if args.run:
            report = run_engine(args.run, args.seed, args.python, args.ai_assisted, root=args.engine_root)
            profile_path = args.profile or args.run
        else:
            report = load_json_file(args.report, "report JSON")
            profile_path = args.profile
        profile = load_json_file(profile_path, "profile JSON") if profile_path else None
        if profile is not None and not isinstance(profile, dict):
            raise InputError("the profile JSON must be an object at the top level")
        whatif = None
        if args.what_if:
            engine_profile_path = args.run or args.profile
            if not engine_profile_path:
                raise InputError("--what-if needs the profile: use --run PROFILE.json, or --profile with a saved report")
            engine_profile = profile if engine_profile_path == profile_path else load_json_file(engine_profile_path, "profile JSON")
            seed = args.seed if args.run else report.get("seed", args.seed)
            ai = args.ai_assisted if args.run else any(
                dig(t, "hours", "ai_assisted") is True for t in report["tickets"] if isinstance(t, dict))
            whatif = what_if_runs(report, engine_profile, engine_profile_path, seed, args.python, ai, args.engine_root)
            if not whatif["agrees"]:
                print("note: the engine's run at the build settings differs from the report; the What if panel "
                      "shows the report's own numbers there.", file=sys.stderr)
        page = render_page(report, profile, charts=args.charts, free_y=args.free_y, title=args.title,
                           present=args.present, rows=args.top, theme=args.theme, whatif=whatif)
    except InputError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2

    out_path = os.path.abspath(args.out)
    out_dir = os.path.dirname(out_path)
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(page)

    charted = pick_charted(report["tickets"], max(0, args.charts))
    print("wrote %s (%.0f KB, %d tickets, %d fan charts)" % (
        out_path, len(page.encode("utf-8")) / 1024.0, len(report["tickets"]), len(charted)))
    if not find_niche(report, profile):
        print("note: no niche in the input. Pass --profile PROFILE.json to fill it from 'interests'.", file=sys.stderr)
    if not find_factors(report, profile):
        print("note: no factor loadings in the input, so the factor bars are left out.", file=sys.stderr)
    if not render_asset(report, profile):
        print("note: no posts, growth or demographics in the input, so the audience panel is left out.",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
