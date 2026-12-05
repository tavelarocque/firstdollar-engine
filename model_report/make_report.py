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


def run_engine(profile_path, seed, python=None, ai_assisted=False):
    """Shell out to the model engine and parse the JSON it prints."""
    venv_python = os.path.join(REPO_ROOT, ".venv", "bin", "python")
    interpreter = python or (venv_python if os.path.exists(venv_python) else sys.executable)
    command = [interpreter, "-m", "model", "run", os.path.abspath(profile_path), "--json"]
    if seed is not None:
        command += ["--seed", str(seed)]
    if ai_assisted:
        command.append("--ai-assisted")
    try:
        done = subprocess.run(
            command, cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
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
    title = "%.2f" % score
    if factor["low"] is not None:
        left = 100.0 * factor["low"]
        width = max(0.0, 100.0 * (factor["high"] - factor["low"]))
        whisker = '<span class="whisker" style="left:%.2f%%;width:%.2f%%"></span>' % (left, width)
        title = "%.2f, range %.2f to %.2f" % (score, factor["low"], factor["high"])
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
        '<span class="f-track" title="%s"><span class="f-fill" style="width:%.2f%%"></span>%s</span>'
        '<span class="f-val"><b>%.2f</b>%s</span>'
        '</div>%s</div>'
    ) % (basis, esc(factor["name"]), flag, esc(title), 100.0 * score, whisker, score, range_text, quote)


def render_factors(factors):
    """The factor sheet block, or nothing when the input has no factors."""
    if not factors:
        return ""
    hint_bits = ["each factor is scored 0 to 1"]
    if any(f["low"] is not None for f in factors):
        hint_bits.append("the white line under a bar is its error bar")
    if any(f["quotes"] for f in factors):
        hint_bits.append("the quote is the evidence behind the score")
    return (
        '<section class="block factors-block">'
        '<div class="strip"><span>Factor sheet</span><span>%s</span></div>'
        '<div class="factors">%s</div></section>'
    ) % (esc(", ".join(hint_bits)), "".join(render_factor(f) for f in factors))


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
            '<div class="drow"><span class="d-label">%s</span>'
            '<span class="d-track"><span class="d-fill" style="width:%.1f%%"></span></span>'
            '<span class="d-val">%s</span></div>' % (esc(label), 100.0 * share / top, fmt_pct(share))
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
                '<div class="drow"><span class="d-label">%s%s</span>'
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
            '<div class="drow warm-rate"><span class="d-label" title="%s">%s <i>%s</i></span>'
            '<span class="d-track"><span class="d-fill" style="width:%.1f%%"></span></span>'
            '<span class="d-val">%s</span><span class="warm-sales">%s</span></div>' % (
                esc(name), fmt_price(price), esc(name), 100.0 * rate / top, fmt_pct_fine(rate),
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
        '<div class="san" title="%s per 1,000 promotion impressions. Reference: cold traffic %s, warm email list %s.">'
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
    if hours_ai_assisted(report):
        cut = dig(report, "assumptions", "ai_writing_cut")
        saturated_html += (
            '<p class="table-note quiet">Hours assume AI-assisted writing and graphics%s; '
            'recording and live delivery are not cut.</p>'
        ) % ((" (%s less on those parts)" % fmt_pct(cut)) if is_number(cut) and 0 < cut < 1 else "")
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
        lead, sanity_head, "".join(rows), notes_html, saturated_html,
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
        return ('<div class="chan only warm" title="Every expected sale comes from people the creator messages">'
                'warm network</div>')
    if warm <= 0:
        return '<div class="chan only" title="Every expected sale comes from the creator\'s posts">social posts</div>'
    share = warm / (warm + social)
    return (
        '<div class="chan" title="Expected sales: %s from people you message, %s from your posts">'
        '<span class="chan-bar"><span class="chan-warm" style="width:%.1f%%"></span></span>'
        '<span class="chan-text"><span class="chan-w"><b>%s</b> warm</span><span class="chan-dot"> &middot; </span>'
        '<span class="chan-s"><b>%s</b> social</span></span>'
        '<span class="chan-share"><b>%s</b> warm</span></div>'
    ) % (fmt_sales(warm), fmt_sales(social), 100.0 * share, fmt_sales(warm), fmt_sales(social), fmt_pct(share))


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
    p_cell = '<td class="c-num c-p">%s</td>' % p_html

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
                '<div class="meter"><span class="meter-fill amber" style="width:%.1f%%"></span></div>%s'
            ) % (fmt_per_hour(rph), width,
                 '<div class="hrs">%s</div>' % "".join(hours_bits) if hours_bits else "")
        else:
            rph_html = '<div class="num muted">n/a</div>'
        rph_cell = '<td class="c-num c-rph">%s</td>' % rph_html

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
                '<div class="range" title="p10 to p90 on a shared scale, tick at the median">'
                '<span class="range-seg" style="left:%.2f%%;width:%.2f%%"></span>%s</div>'
            ) % (left, min(width, 100.0 - left), tick)
        range_html = (
            '<div class="num range-text"><span class="dn">&#9662;</span>%s'
            '<span class="to">to</span><span class="up">&#9652;</span>%s</div>%s'
        ) % (fmt_money(p10), fmt_money(p90), bar)
        risk_html = '<div class="risk-text">%s</div>' % esc(ticket.get("key_risk") or "")
    else:
        mean_html = median_html = range_html = '<div class="num muted">n/a</div>'
        reason = ticket.get("key_risk") or "Not feasible under the stated constraints."
        risk_html = '<span class="out-label">Why not</span>%s' % esc(reason)
    rev_cell = '<td class="c-num c-rev">%s%s</td>' % (mean_html, render_channels(ticket) if feasible else "")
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
        '<td class="c-num c-range">%s</td>'
        '%s'
        '<td class="c-risk">%s</td>'
        '</tr>'
    ) % (
        " ".join(classes), esc("#%s" % rank),
        esc(name), tag_html, seg_html, kind,
        fmt_price(ticket.get("price")),
        lead, median_html, range_html, sanity_cell, risk_html,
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


def render_drivers(report):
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

    def bar(kind, start, end, title):
        left, right = sorted((pos(start), pos(end)))
        return (
            '<div class="wf" title="%s"><span class="wf-seg %s" style="left:%.2f%%;width:%.2f%%"></span></div>'
        ) % (esc(title), kind, left, right - left)

    body = [
        '<tr class="wf-total"><td class="d-step">Base rate</td>'
        '<td class="d-mult"><span class="num muted">start</span></td>'
        '<td class="d-bar">%s</td><td class="d-rate"><span class="num big">%s</span></td>'
        '<td class="d-why">%s</td></tr>' % (
            bar("base", 0.0, base, "Base rate"), fmt_rate(base), why_cell(drivers.get("base_reason")))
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
            '<tr class="wf-step %s"><td class="d-step">%s</td>'
            '<td class="d-mult"><span class="num big mult">%s&times;%.3f</span></td>'
            '<td class="d-bar">%s</td><td class="d-rate"><span class="num">%s</span></td>'
            '<td class="d-why">%s</td></tr>' % (
                tone, esc(label), arrow, value,
                bar(tone, before, after, "%s: %s to %s" % (label, fmt_rate(before), fmt_rate(after))),
                fmt_rate(after), why_cell(step.get("reason")))
        )
    shown_final = final if has_final else product
    body.append(
        '<tr class="wf-total wf-final"><td class="d-step">Final rate</td>'
        '<td class="d-mult"><span class="num mult-all">&times;%.3f overall</span></td>'
        '<td class="d-bar">%s</td><td class="d-rate"><span class="num big">%s</span></td>'
        '<td class="d-why">The conversion rate the simulation is centred on.</td></tr>' % (
            product / base, bar("final", 0.0, shown_final, "Final rate"), fmt_rate(shown_final))
    )

    chain = " &times; ".join([fmt_rate(base)] + ["%.3f" % float(step["value"]) for step in steps])
    if not has_final:
        check_class, check_tag = "bad", "check"
        check_text = "The input has no final rate to check against. The steps multiply to %s." % fmt_rate(product)
    elif _close(product, final) and row_mismatch is None:
        check_class, check_tag = "ok", "check passed"
        check_text = (
            '%s = %s<span class="check-unit"> sales per 1,000 viewers</span>. '
            "The steps multiply back to the final rate"
            '<span class="check-fine"> (checked on the unrounded values)</span>.'
        ) % (chain, fmt_rate(product))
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
    return (
        '<section class="block why">'
        '<div class="strip"><span>Why this product</span>'
        '<span>how the conversion rate is built, in sales per 1,000 viewers</span></div>'
        '<div class="why-top"><div class="why-head"><div class="why-title"><span class="rank">%s</span><h2>%s</h2>%s</div>'
        '<div class="fan-facts">%s</div>%s</div>'
        '<div class="why-sum">'
        '<div class="tile"><div class="tile-label">Base rate</div><div class="tile-value">%s</div></div>'
        '<div class="why-arrow">&times;%.2f</div>'
        '<div class="tile"><div class="tile-label">Final rate</div><div class="tile-value hi">%s</div></div>'
        '<div class="why-unit">sales per 1,000 viewers of the promotion posts'
        '<span>engine unit: %s</span></div>'
        '</div></div>'
        '<div class="table-wrap"><table class="drivers">'
        '<thead><tr><th class="d-step">Step</th><th class="d-mult">Multiplier</th>'
        '<th class="d-bar">Waterfall</th><th class="d-rate">Rate after</th><th class="d-why">Reason</th></tr></thead>'
        '<tbody>%s</tbody></table></div>'
        '<div class="why-foot">%s'
        '<p class="check %s"><span class="tag tag-%s">%s</span><span class="check-text">%s</span></p></div>'
        '</section>'
    ) % (
        esc("#%s" % ticket.get("rank", 1)), esc(ticket.get("name", "")), clipped,
        " &middot; ".join(f for f in facts if f),
        '<p class="thesis">%s</p>' % esc(thesis) if thesis else "",
        fmt_rate(base), shown_final / base, fmt_rate(shown_final), esc(unit),
        "".join(body), render_stability(report, ticket), check_class, check_class, check_tag, check_text,
    )


# --------------------------------------------------------------------------
# Rendering: fan charts (inline SVG)
# --------------------------------------------------------------------------

SVG_W, SVG_H = 960.0, 470.0
M_LEFT, M_RIGHT, M_TOP, M_BOTTOM = 96.0, 92.0, 22.0, 70.0
SERIES = (("p90", "P90", "s-p90"), ("p50", "P50", "s-p50"), ("p10", "P10", "s-p10"))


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
    parts.append('<text class="axis-title" x="%.1f" y="%.1f" text-anchor="middle">DAYS SINCE LAUNCH</text>' % (
        M_LEFT + plot_w / 2.0, SVG_H - 8))

    def points(key):
        return ["%.1f,%.1f" % (sx(d), sy(min(v, y_max))) for d, v in zip(days, fan[key])]

    upper, lower = points("p90"), points("p10")
    parts.append('<polygon class="band" points="%s"/>' % " ".join(upper + lower[::-1]))
    for key, _label, cls in (SERIES[2], SERIES[0], SERIES[1]):
        parts.append('<polyline class="line %s" points="%s"/>' % (cls, " ".join(points(key))))

    # End markers and direct labels, spread apart when the lines end close together.
    end_x = sx(d1)
    true_y = [sy(min(fan[key][-1], y_max)) for key, _l, _c in SERIES]
    label_y = spread_labels(true_y, 30.0, M_TOP + 4, base_y)
    for (key, label, cls), ty, ly in zip(SERIES, true_y, label_y):
        if abs(ty - ly) > 6.0:
            parts.append('<line class="leader" x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (end_x + 9, ty, end_x + 22, ly))
        parts.append('<circle class="end %s" cx="%.1f" cy="%.1f" r="6"/>' % (cls, end_x, ty))
        parts.append('<text class="end-label" x="%.1f" y="%.1f">%s</text>' % (end_x + 26, ly + 8, label))

    # Hover layer: crosshair, one dot per line, and a hit area over the whole plot.
    parts.append('<g class="hover" visibility="hidden">')
    parts.append('<line class="cross" x1="0" y1="%.1f" x2="0" y2="%.1f"/>' % (M_TOP, base_y))
    for _key, _label, cls in SERIES:
        parts.append('<circle class="dot %s" cx="0" cy="0" r="7"/>' % cls)
    parts.append('</g>')
    parts.append('<rect class="hit" x="%.1f" y="0" width="%.1f" height="%.1f"/>' % (M_LEFT, plot_w, SVG_H))

    data = {
        "day": days, "p10": fan["p10"], "p50": fan["p50"], "p90": fan["p90"],
        "x0": M_LEFT, "x1": SVG_W - M_RIGHT, "y0": base_y, "y1": M_TOP,
        "ymax": y_max, "w": SVG_W,
    }
    title = "Cumulative revenue for %s, day %d to %d, at the 10th, 50th and 90th percentile" % (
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
    rows = "".join(
        "<tr><td>%d</td><td>%s</td><td>%s</td><td>%s</td></tr>" % (
            days[i], fmt_money(fan["p10"][i]), fmt_money(fan["p50"][i]), fmt_money(fan["p90"][i]))
        for i in picks
    )
    return (
        '<details class="fan-data"><summary>Values as a table</summary>'
        '<table><thead><tr><th>Day</th><th>P10</th><th>P50</th><th>P90</th></tr></thead>'
        '<tbody>%s</tbody></table></details>'
    ) % rows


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
    parts = ['<line class="axis" x1="%.1f" x2="%.1f" y1="%.1f" y2="%.1f"/>' % (
        left, width - right, top + plot_h, top + plot_h)]
    for i, (day, value) in enumerate(zip(days, values)):
        cx = left + slot * (i + 0.5)
        h = plot_h * value / peak
        cls = "lbar close" if (close is not None and day == close) else "lbar"
        parts.append('<rect class="%s" x="%.1f" y="%.1f" width="%.1f" height="%.1f" rx="3"><title>Day %s: %s expected sales</title></rect>' % (
            cls, cx - bar_w / 2, top + plot_h - h, bar_w, max(h, 1.0), day, fmt_sales(value, fine)))
        parts.append('<text class="lval" x="%.1f" y="%.1f" text-anchor="middle">%s</text>' % (
            cx, top + plot_h - h - 9, fmt_sales(value, fine)))
        parts.append('<text class="tick" x="%.1f" y="%.1f" text-anchor="middle">Day %s</text>' % (
            cx, height - 36, esc(day)))
        if close is not None and day == close:
            last = i == len(values) - 1
            parts.append('<text class="tick close" x="%.1f" y="%.1f" text-anchor="%s">cart closes</text>' % (
                width - 2 if last else cx, height - 10, "end" if last else "middle"))
    total = sum(values)
    first = values[0] / total if total > 0 else 0.0
    name = (ticket or {}).get("name") or "the top product"
    rank = (ticket or {}).get("rank", 1)
    summary = "%s expected sales over %d days, %s of them on day %s" % (
        fmt_sales(total), len(values), fmt_pct(first), days[0])
    return (
        '<article class="fan launch"><div class="launch-text">'
        '<div class="fan-head"><span class="rank">%s</span><h3>Launch week: %s</h3></div>'
        '<div class="fan-facts">expected sales per day &middot; %s</div></div>'
        '<svg class="launch-svg" viewBox="0 0 %d %d" role="img" aria-label="%s">%s</svg>'
        '</article>'
    ) % (esc("#%s" % rank), esc(name), esc(summary), width, height, esc(summary), "".join(parts))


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
        top = max(fan["p90"]) if free_y else shared_top
        y_max, y_step = nice_ceiling(top)
        last = len(fan["day"]) - 1
        legend = ['<span class="lg-day">DAY <b data-role="day">%d</b></span>' % fan["day"][last]]
        for key, label, cls in SERIES:
            legend.append(
                '<span class="lg-item"><i class="key %s"></i><span class="lg-name">%s</span>'
                '<b data-role="%s">%s</b></span>' % (cls, label, key, fmt_money(fan[key][last]))
            )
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
            '%s%s%s'
            '</article>' % (
                esc("#%s" % ticket.get("rank", index + 1)),
                esc(ticket.get("name", "")),
                " &middot; ".join(f for f in facts if f),
                "".join(legend),
                render_fan_svg(ticket, fan, y_max, y_step, "fan-%d" % (index + 1)),
                '<p class="thesis">%s</p>' % esc(thesis) if thesis else "",
                render_fan_table(fan),
            )
        )
    scale_note = "each chart has its own dollar scale" if free_y else "same dollar scale on every chart"
    if len(charted) == 1:
        scale_note = ""
    hint = "cumulative revenue, 10th, 50th and 90th percentile"
    if scale_note:
        hint += ", " + scale_note
    return (
        '<section class="block">'
        '<div class="strip"><span>Fan charts: top %d</span><span>%s</span></div>'
        '<div class="charts charts-%d">%s</div>%s'
        '</section>'
    ) % (len(charted), esc(hint), min(len(charted), 3), "".join(cards), render_launch(report))


# --------------------------------------------------------------------------
# Rendering: footer and page
# --------------------------------------------------------------------------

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
        '<span>model beliefs before launch, not results</span></div>'
        '%s'
        '<p class="keys">Hover or use the arrow keys on a chart for daily values. '
        'Press 1 to %d to jump to a section, n and p for next and previous. '
        'Press + or - to change the text size, 0 to reset.</p>'
        '</footer>'
    ) % (notes, screens)


CSS = r"""
:root{
  --bg:#06080b; --panel:#0c1116; --panel2:#131b24; --rule:#1e2832; --rule2:#32404e;
  --ink:#eaf0f6; --ink2:#9eacba; --ink3:#6c7986;
  --amber:#ffb020; --green:#17b26a; --red:#f04438;
  --green-ink:#3ddc91; --red-ink:#ff7a70;
  --mono:ui-monospace,"SF Mono",SFMono-Regular,Menlo,Consolas,"Liberation Mono","DejaVu Sans Mono",monospace;
  --sans:system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
  --scale:1;
  color-scheme:dark;
}
*{box-sizing:border-box}
html{font-size:calc(clamp(15px,1.22vw,34px)*var(--scale));background:var(--bg)}
body{margin:0 auto;max-width:2400px;padding:1.1rem 1.6rem 2rem;background:var(--bg);color:var(--ink);
  font-family:var(--sans);line-height:1.35;-webkit-font-smoothing:antialiased}
b{font-weight:600}
.strip{display:flex;justify-content:space-between;gap:1.5rem;align-items:baseline;
  font-family:var(--mono);font-size:.72rem;letter-spacing:.14em;text-transform:uppercase;
  color:var(--amber);border-bottom:1px solid var(--rule2);padding-bottom:.4rem;margin-bottom:.9rem}
.strip span:last-child{color:var(--ink2);letter-spacing:.08em;text-align:right}
.block{margin-top:2.2rem}

/* Tear sheet header */
.tear-main{display:flex;flex-wrap:wrap;gap:1.1rem 3.2rem;align-items:flex-start}
.tear-main .tile-wide{flex:1 1 18rem}
.ident{min-width:0}
.handle{font-family:var(--mono);font-weight:700;font-size:3.2rem;line-height:1.05;letter-spacing:-.02em;
  overflow-wrap:anywhere;margin-top:.95rem}
.realname{color:var(--ink2);font-size:1rem;margin-top:.35rem;display:flex;flex-wrap:wrap;align-items:center;gap:.3rem .8rem}
.tag-quiet{color:var(--ink2);border-color:var(--rule2);font-size:.6rem}
.about{color:var(--ink2);font-size:.9rem;margin-top:.3rem}
.budget{display:flex;flex-wrap:wrap;align-items:baseline;gap:.2rem 1rem;margin-top:.85rem}
.budget-value{font-family:var(--mono);font-size:1.5rem;font-weight:600;white-space:nowrap}
.tiles{display:flex;flex-wrap:wrap;gap:1rem 2.6rem;align-items:flex-start;flex:1 1 30rem}
.tile-label{font-family:var(--mono);font-size:.66rem;letter-spacing:.12em;text-transform:uppercase;color:var(--ink2)}
.tile-value{font-family:var(--mono);font-size:1.7rem;font-weight:600;line-height:1.15;margin-top:.15rem}
.tile-hero .tile-value{font-size:3.2rem;font-weight:700;line-height:1.05;color:var(--green-ink)}
.tile-text .tile-value{font-family:var(--sans);font-size:1.5rem;line-height:1.25;max-width:26em;padding-top:.3rem}
.stats{display:flex;flex-wrap:wrap;gap:.8rem 3.2rem;align-items:flex-start;margin-top:1.3rem;padding-top:.9rem;
  border-top:1px solid var(--rule)}
.stats .tile-value{font-size:1.45rem}
.tile-missing .tile-value{color:var(--ink3);font-size:1.1rem;font-weight:400}
.tile-note{font-family:var(--mono);font-size:.7rem;color:var(--ink2);margin-top:.15rem}

/* Header notes: prior-only and calibration */
.flags{display:flex;flex-wrap:wrap;gap:.7rem 1.4rem;align-items:stretch;margin-top:1.2rem}
.flag{display:flex;flex-wrap:wrap;align-items:center;gap:.4rem .9rem;padding:.55rem .9rem;border:1px solid var(--rule2);
  background:var(--panel)}
.flag-text{font-size:1.1rem;font-weight:600}
.flag-detail{font-family:var(--mono);font-size:.7rem;color:var(--ink2)}
.flag-prior{border-color:var(--amber);box-shadow:inset 4px 0 0 var(--amber)}
.flag-prior .flag-text{font-size:1.25rem}
.flag-cal.ok{box-shadow:inset 4px 0 0 var(--green)}
.flag-cal.bad{border-color:var(--red);box-shadow:inset 4px 0 0 var(--red)}

/* Factor bars */
.factors{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.2rem 3rem}
.f-row{display:grid;grid-template-columns:minmax(9em,15em) minmax(6em,1fr) 9.6rem;gap:1rem;align-items:center;
  padding:.34rem 0 .2rem}
.f-name{font-size:1rem;font-weight:500}
.f-flag{display:inline-block;margin-left:.6em;font-family:var(--mono);font-size:.6rem;letter-spacing:.08em;
  text-transform:uppercase;color:var(--ink2);border:1px solid var(--rule2);padding:.05em .45em;vertical-align:middle}
.f-track{position:relative;height:1.12rem;display:block}
.f-track::before{content:"";position:absolute;left:0;right:0;top:0;height:.58rem;background:var(--panel2)}
.f-fill{position:absolute;left:0;top:0;height:.58rem;background:var(--amber);border-radius:0 3px 3px 0}
.whisker{position:absolute;bottom:.12rem;height:2px;background:var(--ink)}
.whisker::before,.whisker::after{content:"";position:absolute;top:-.16rem;bottom:-.16rem;width:2px;background:var(--ink)}
.whisker::before{left:0}.whisker::after{right:0}
.f-val{font-family:var(--mono);font-variant-numeric:tabular-nums;white-space:nowrap;text-align:right}
.f-val b{font-size:1.2rem}
.f-range{color:var(--ink2);font-size:.72rem;margin-left:.8em}
.f-quote{color:var(--ink2);font-size:.8rem;line-height:1.3;margin:0 0 .4rem;padding-left:.7rem;
  border-left:2px solid var(--rule2);display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
.f-quote q{quotes:"\201C" "\201D"}
.f-more{font-family:var(--mono);font-size:.62rem;color:var(--ink3);margin-left:.8em}

/* Audience panel */
.asset-grid{display:grid;gap:1.2rem;align-items:stretch}
.card{background:var(--panel);border:1px solid var(--rule);padding:.85rem 1.1rem .8rem;min-width:0}
.card-title{font-family:var(--mono);font-size:.7rem;letter-spacing:.12em;text-transform:uppercase;color:var(--ink2);
  margin-bottom:.5rem}
.card-title span{margin-left:1.1em;letter-spacing:.04em;text-transform:none;color:var(--ink3)}
.card-note{font-family:var(--mono);font-size:.64rem;color:var(--ink3);margin-top:.5rem}
.card-say{font-size:.8rem;line-height:1.35;color:var(--ink2);margin-top:.5rem}
.post-svg{display:block;width:100%;height:auto;outline:none}
.post-svg:focus-visible{outline:2px solid var(--amber);outline-offset:2px}
.post-svg text{font-family:var(--mono);fill:var(--ink2)}
.post-svg .tick{font-size:19px}
.post-svg .grid{stroke:var(--rule);stroke-width:1}
.post-svg .axis{stroke:var(--rule2);stroke-width:1}
.post-svg .med{stroke:var(--amber);stroke-width:2}
.post-svg .med-cap{font-size:14px;letter-spacing:.12em;fill:var(--amber)}
.post-svg .med-val{font-size:23px;font-weight:700;fill:var(--ink)}
.post-svg .pd.org{fill:var(--ink);stroke:var(--panel);stroke-width:2}
.post-svg .pd.spon{fill:var(--panel);stroke:var(--ink2);stroke-width:2.5}
.post-svg .pd.on{stroke:var(--amber);stroke-width:3.5}
.post-svg .phit{fill:transparent;cursor:pointer}
.post-legend{display:flex;flex-wrap:wrap;gap:.2rem 1.5rem;font-family:var(--mono);font-size:.7rem;color:var(--ink2);
  margin-top:.35rem}
.post-legend i{display:inline-block;vertical-align:middle;margin-right:.55em}
.k-org{width:.7rem;height:.7rem;border-radius:50%;background:var(--ink)}
.k-spon{width:.7rem;height:.7rem;border-radius:50%;border:2px solid var(--ink2)}
.k-med{width:1.3rem;height:2px;background:var(--amber)}
.post-read{font-family:var(--mono);font-size:.74rem;color:var(--ink);margin-top:.45rem;min-height:1.3em}
.dgroup+.dgroup{margin-top:.75rem}
.dg-title{font-family:var(--mono);font-size:.62rem;letter-spacing:.12em;text-transform:uppercase;color:var(--ink3);
  margin-bottom:.15rem}
.drow{display:grid;grid-template-columns:minmax(4.5em,8em) minmax(3em,1fr) 3em;gap:.7rem;align-items:center;
  padding:.13rem 0}
.d-label{font-size:.9rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.d-track{position:relative;height:.42rem;background:var(--panel2)}
.d-fill{position:absolute;left:0;top:0;bottom:0;background:var(--ink2);border-radius:0 2px 2px 0}
.d-val{font-family:var(--mono);font-variant-numeric:tabular-nums;font-size:.95rem;text-align:right}
.ret-row{display:grid;grid-template-columns:3.4em minmax(0,1fr);gap:0 .8rem;align-items:baseline;padding:.4rem 0;
  border-bottom:1px solid var(--rule)}
.ret-win{font-family:var(--mono);font-weight:700;color:var(--amber);font-size:1.05rem}
.ret-text{font-size:1.02rem}
.ret-text b{font-family:var(--mono);font-size:1.35rem}
.ret-text b.bad{color:var(--red-ink);font-size:1.1rem}
.ret-sub{grid-column:2;font-family:var(--mono);font-size:.68rem;color:var(--ink2)}
.mini-stats{display:flex;flex-wrap:wrap;gap:.6rem 2.2rem;margin-top:.8rem}
.mini-stats .tile-value{font-size:1.5rem}

/* Trade tickets */
.table-wrap{overflow-x:auto}
table.tickets{width:100%;border-collapse:collapse}
.tickets th{font-family:var(--mono);font-size:.66rem;font-weight:500;letter-spacing:.1em;text-transform:uppercase;
  color:var(--ink2);text-align:left;padding:0 .6rem .5rem;border-bottom:1px solid var(--rule2);white-space:nowrap;
  vertical-align:bottom}
.tickets td{padding:.7rem .6rem;border-bottom:1px solid var(--rule);vertical-align:middle}
.tickets .c-num{text-align:right;width:1%;white-space:nowrap}
.tickets th.c-num{white-space:normal}
.tickets .c-rank,.tickets .c-fmt{width:1%}
.tickets .c-prod{min-width:11em}
.tickets th.c-rank,.tickets td.c-rank{padding-left:.3rem;padding-right:.2rem}
.tickets tr.charted td{background:var(--panel)}
.tickets tr.charted td.c-rank{box-shadow:inset 3px 0 0 var(--green)}
.rank{font-family:var(--mono);font-weight:700;color:var(--amber);font-size:1.15rem;padding-left:.5rem}
.prod{font-size:1.2rem;font-weight:600;line-height:1.2}
.seg{color:var(--ink2);font-size:.82rem;margin-top:.15rem}
.tag{display:inline-block;font-family:var(--mono);font-size:.7rem;letter-spacing:.08em;text-transform:uppercase;
  color:var(--ink);border:1px solid var(--rule2);padding:.12em .55em;white-space:nowrap}
.tag-bad{color:var(--red-ink);border-color:var(--red);margin:0 .7em 0 0}
.prod .tag-bad{margin:0 0 0 .7em;vertical-align:middle}
.tag-amber{color:var(--amber);border-color:var(--amber)}
.tag-ok{color:var(--green-ink);border-color:var(--green)}
.check .tag-bad{margin:0}
.num{font-family:var(--mono);font-variant-numeric:tabular-nums;font-size:1.15rem;white-space:nowrap}
.num.big{font-size:1.5rem;font-weight:700}
.num.good{color:var(--green-ink)}
.num.bad{color:var(--red-ink)}
.muted{color:var(--ink3)}
.meter{position:relative;height:.34rem;width:6.5rem;background:var(--panel2);margin:.3rem 0 0 auto}
.meter-fill{position:absolute;left:0;top:0;bottom:0;border-radius:0 2px 2px 0}
.meter-fill.good{background:var(--green)}
.meter-fill.bad{background:var(--red)}
.meter-half{position:absolute;left:50%;top:-.14rem;bottom:-.14rem;width:1px;background:var(--ink2)}
.range-text .to{color:var(--ink2);font-size:.8em;margin:0 .5em}
.range-text .dn{color:var(--red);margin-right:.15em}
.range-text .up{color:var(--green);margin-right:.15em}
.range{position:relative;height:.34rem;width:100%;min-width:8rem;background:var(--panel2);margin-top:.3rem}
.range-seg{position:absolute;top:0;bottom:0;background:var(--ink2);border-radius:2px}
.range-med{position:absolute;top:-.16rem;bottom:-.16rem;width:3px;margin-left:-1.5px;background:var(--ink);
  box-shadow:0 0 0 1.5px var(--bg)}
.c-risk{color:var(--ink2);font-size:.92rem;min-width:9em;width:21%}
.tickets th.c-rph{color:var(--amber)}
.tickets tr td.c-rph{background:rgba(255,176,32,.07);box-shadow:inset 1px 0 0 var(--rule2),inset -1px 0 0 var(--rule2)}
.num.rph{font-size:1.6rem;font-weight:700;color:var(--amber)}
.meter-fill.amber{background:var(--amber)}
.hrs{font-family:var(--mono);font-size:.68rem;color:var(--ink2);margin-top:.3rem;white-space:nowrap}
.hrs span{display:block}
.hrs .over{color:var(--red-ink)}
.fmt-inline{display:none;margin-right:.7em}
.tickets tr.sep td{padding:1.3rem .75rem .45rem;font-family:var(--mono);font-size:.68rem;letter-spacing:.12em;
  text-transform:uppercase;color:var(--ink2);border-bottom:1px solid var(--rule2)}
.tickets tr.over-budget td{opacity:.82}
.tickets tr.over-budget td.c-rph{opacity:1}
.tickets .num.small{font-size:.95rem;font-weight:500;color:var(--ink2)}
.tickets .num.small.good{color:var(--ink2)}
.tickets.saturated th.c-p{color:var(--ink3)}
.tickets.saturated .c-p .meter{width:4rem;opacity:.6}
.tickets.saturated .num.big.good{color:var(--amber)}
.table-note{margin:.7rem 0 0;padding:.45rem .8rem;font-size:.92rem;color:var(--ink);background:var(--panel);
  border:1px solid var(--rule2);box-shadow:inset 3px 0 0 var(--amber)}
.table-note::before{content:"Note";font-family:var(--mono);font-size:.66rem;letter-spacing:.12em;text-transform:uppercase;
  color:var(--amber);margin-right:.9em}
.table-note.quiet{background:none;border-color:transparent;box-shadow:none;color:var(--ink2);font-size:.82rem;
  padding:.2rem 0 0}
.table-note.quiet::before{content:none}
.c-san{min-width:6rem}
.san-val{font-size:1.05rem}
.san-val.bad{color:var(--red-ink)}
.san{position:relative;height:.7rem;width:7rem;margin:.35rem 0 0 auto}
.san::before{content:"";position:absolute;left:0;right:0;top:.3rem;height:1px;background:var(--rule2)}
.san-band{position:absolute;top:.15rem;height:.4rem;background:var(--panel2);border-left:1px solid var(--ink3);
  border-right:1px solid var(--ink3)}
.san-dot{position:absolute;top:.05rem;width:.6rem;height:.6rem;margin-left:-.3rem;border-radius:50%;background:var(--ink);
  box-shadow:0 0 0 2px var(--bg)}
.strip span.ideas{margin-left:1.2em;padding:.1em .6em;border:1px solid var(--rule2);color:var(--ink2);letter-spacing:.06em}
.tickets tr.more td{padding:.55rem .75rem;color:var(--ink2);font-size:.86rem;border-bottom:1px solid var(--rule)}
.tickets tr.more .more-label{font-family:var(--mono);font-size:.66rem;letter-spacing:.12em;text-transform:uppercase;
  color:var(--ink2);margin-right:.6em}
.tickets tr.more .more-item{white-space:nowrap}
.tickets tr.more b{font-family:var(--mono);font-weight:500;color:var(--ink);margin-left:.3em}
.tickets tr.more i{font-style:normal;color:var(--red-ink);font-size:.85em;margin-left:.3em}
.chan{margin-top:.3rem;font-family:var(--mono);font-size:.66rem;color:var(--ink2);white-space:nowrap}
.chan-bar{display:block;position:relative;height:.3rem;width:6.5rem;margin:0 0 .2rem auto;background:var(--ink3)}
.chan-warm{position:absolute;left:0;top:0;bottom:0;background:var(--amber)}
.chan b{font-weight:500;color:var(--ink)}
.chan-share{display:none}
.chan.only.warm{color:var(--amber)}
.warm-big{font-size:1.1rem;margin:.4rem 0 .6rem}
.warm-big b{font-family:var(--mono);font-size:2.4rem;font-weight:700;margin-right:.3em}
.warm-say{margin-top:.8rem;padding:.45rem .7rem;box-shadow:inset 3px 0 0 var(--amber);background:var(--panel2);font-size:.95rem}
.warm-rates .drow{grid-template-columns:minmax(8em,20em) minmax(3em,1fr) 3.6em 6em}
.warm-sales{font-family:var(--mono);font-size:.75rem;color:var(--ink2);text-align:right;white-space:nowrap}
.warm-split .d-label i{font-style:normal;font-family:var(--mono);font-size:.75em;color:var(--ink3);margin-left:.4em}
.warm-rate .d-label i{font-style:normal;color:var(--ink2);margin-left:.4em}
.tickets tr.infeasible td{opacity:.55}
.tickets tr.infeasible td.c-risk{color:var(--ink);opacity:1}
.tickets tr.infeasible td.c-rph{background:none;box-shadow:none}
.out-label{display:block;font-family:var(--mono);font-size:.64rem;letter-spacing:.1em;text-transform:uppercase;
  color:var(--red-ink);margin-bottom:.15rem}

/* Why this product: drivers waterfall */
.why-title{display:flex;flex-wrap:wrap;align-items:baseline;gap:.4rem .9rem}
.why-foot{display:flex;flex-direction:column;align-items:flex-start}
.stab{display:inline-flex;flex-wrap:wrap;align-items:baseline;gap:.2rem .9rem;margin:.55rem 0 0;padding:.3rem .75rem;
  border:1px solid var(--rule2);background:var(--panel);font-size:1rem;font-weight:600}
.stab.ok{box-shadow:inset 3px 0 0 var(--green)}
.stab.mid{box-shadow:inset 3px 0 0 var(--amber)}
.stab.bad{box-shadow:inset 3px 0 0 var(--red);border-color:var(--red)}
.stab-tau{font-family:var(--mono);font-size:.72rem;font-weight:400;color:var(--ink2)}
.drivers td.d-why{width:46%;max-width:0}
.drivers .why-text{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.drivers tr.open .why-text{white-space:normal;overflow:visible}
.drivers tr.wf-step,.drivers tr.wf-total{cursor:pointer}
.why-title .rank{padding-left:0;font-size:1.6rem}
.why h2{margin:0;font-size:1.9rem;font-weight:600;line-height:1.15}
.why .thesis{font-size:1.05rem;margin:.5rem 0 0}
.why-sum{display:flex;flex-wrap:wrap;align-items:flex-end;gap:.6rem 2rem;margin:1.2rem 0 1.1rem}
.why-sum .tile-value{font-size:2.6rem;font-weight:700;line-height:1.05}
.why-sum .tile-value.hi{color:var(--green-ink)}
.why-arrow{font-family:var(--mono);font-size:1.5rem;font-weight:600;color:var(--ink2);padding-bottom:.25rem}
.why-arrow::before{content:"\2192";margin-right:.5em;color:var(--ink3)}
.why-arrow::after{content:"\2192";margin-left:.5em;color:var(--ink3)}
.why-unit{font-size:1rem;color:var(--ink);padding-bottom:.35rem}
.why-unit span{display:block;font-family:var(--mono);font-size:.68rem;color:var(--ink3);margin-top:.15rem}
table.drivers{width:100%;border-collapse:collapse}
.drivers th{font-family:var(--mono);font-size:.66rem;font-weight:500;letter-spacing:.1em;text-transform:uppercase;
  color:var(--ink2);text-align:left;padding:0 .9rem .5rem;border-bottom:1px solid var(--rule2);white-space:nowrap}
.drivers td{padding:.72rem .9rem;border-bottom:1px solid var(--rule);vertical-align:middle}
.drivers .d-mult,.drivers .d-rate{text-align:right;white-space:nowrap}
.drivers th.d-step,.drivers td.d-step{padding-left:.9rem}
.drivers td.d-step{font-size:1.2rem;font-weight:600;white-space:nowrap}
.drivers .d-bar{width:24%;min-width:11rem}
.drivers td.d-why{color:var(--ink2);font-size:.95rem}
.drivers tr.wf-total td{background:var(--panel)}
.drivers tr.wf-total td.d-step{box-shadow:inset 3px 0 0 var(--ink2)}
.drivers tr.wf-final td.d-step{box-shadow:inset 3px 0 0 var(--green)}
.drivers tr.wf-final td.d-rate .num{color:var(--green-ink)}
.drivers tr.wf-final td{border-bottom-color:var(--rule2)}
.drivers .arrow{font-size:.62em;margin-right:.45em;vertical-align:.12em}
.drivers tr.up .mult{color:var(--green-ink)}
.drivers tr.down .mult{color:var(--red-ink)}
.drivers tr.flat .mult{color:var(--ink3);font-weight:500}
.drivers .mult-all{color:var(--ink2);font-size:.95rem}
.drivers td.d-rate .num{font-size:1.5rem}
.wf{position:relative;height:1rem;border-left:1px solid var(--rule2)}
.wf-seg{position:absolute;top:.12rem;bottom:.12rem;min-width:3px;border-radius:2px}
.wf-seg.base{background:var(--ink2);border-radius:0 3px 3px 0}
.wf-seg.final{background:var(--ink);border-radius:0 3px 3px 0}
.wf-seg.up{background:var(--green)}
.wf-seg.down{background:var(--red)}
.wf-seg.flat{background:var(--ink3);margin-left:-1px}
.check{display:flex;flex-wrap:wrap;align-items:baseline;gap:.4rem .9rem;margin:1rem 0 0;font-family:var(--mono);
  font-size:.95rem;line-height:1.5;color:var(--ink)}
.check.bad{color:var(--red-ink)}
.check .tag{flex:none}

/* Fan charts */
.charts{display:grid;gap:1.4rem;grid-template-columns:repeat(2,minmax(0,1fr))}
.charts-1{grid-template-columns:minmax(0,1fr)}
.launch{margin-top:1.2rem;max-width:58rem}
.launch-svg{display:block;width:100%;height:auto;margin-top:.5rem}
.launch-svg text{font-family:var(--mono);fill:var(--ink2)}
.launch-svg .tick{font-size:19px}
.launch-svg .lval{font-size:22px;font-weight:700;fill:var(--ink)}
.launch-svg .axis{stroke:var(--rule2);stroke-width:1}
.launch-svg .lbar{fill:var(--ink2)}
.launch-svg .lbar.close{fill:var(--amber)}
.launch-svg .tick.close{fill:var(--amber)}
.charts-3{grid-template-columns:repeat(3,minmax(0,1fr))}
.fan{background:var(--panel);border:1px solid var(--rule);padding:1rem 1.2rem .9rem;min-width:0}
.fan-head{display:flex;align-items:baseline;gap:.8rem}
.fan-head .rank{padding-left:0;font-size:1.3rem}
.fan h3{margin:0;font-size:1.4rem;font-weight:600;line-height:1.2}
.fan-facts{font-family:var(--mono);font-size:.78rem;color:var(--ink2);margin-top:.3rem}
.legend{display:flex;flex-wrap:wrap;gap:.3rem 2rem;align-items:flex-end;margin:.8rem 0 .3rem;
  font-family:var(--mono);font-variant-numeric:tabular-nums}
.lg-day{color:var(--ink2);font-size:.8rem;letter-spacing:.1em;min-width:3.4em}
.lg-day b{display:block;color:var(--ink);font-size:1.45rem;font-weight:700;letter-spacing:0;line-height:1.25}
.lg-item{display:inline-grid;grid-template-columns:auto 1fr;column-gap:.5rem;align-items:center;white-space:nowrap}
.lg-item b{grid-column:1 / -1;font-size:1.45rem;font-weight:700;min-width:4em;line-height:1.25}
.lg-name{color:var(--ink2);font-size:.8rem;letter-spacing:.08em}
.key{display:inline-block;width:1.5rem;height:4px;border-radius:2px}
.key.s-p90{background:var(--green)}
.key.s-p50{background:var(--ink)}
.key.s-p10{background:var(--red)}
.fan-svg{display:block;width:100%;height:auto;outline:none;touch-action:pan-y}
.fan-svg:focus-visible{outline:2px solid var(--amber);outline-offset:2px}
.fan-svg text{font-family:var(--mono);fill:var(--ink2)}
.fan-svg .tick{font-size:21px}
.fan-svg .axis-title{font-size:16px;letter-spacing:.14em;fill:var(--ink3)}
.fan-svg .end-label{font-size:21px;font-weight:600;fill:var(--ink)}
.fan-svg .grid{stroke:var(--rule);stroke-width:1}
.fan-svg .axis{stroke:var(--rule2);stroke-width:1}
.fan-svg .band{fill:var(--ink);fill-opacity:.07}
.fan-svg .line{fill:none;stroke-width:3;stroke-linejoin:round;stroke-linecap:round}
.fan-svg .line.s-p50{stroke:var(--ink);stroke-width:4}
.fan-svg .line.s-p90{stroke:var(--green)}
.fan-svg .line.s-p10{stroke:var(--red)}
.fan-svg .end,.fan-svg .dot{stroke:var(--panel);stroke-width:2.5}
.fan-svg .s-p90.end,.fan-svg .s-p90.dot{fill:var(--green)}
.fan-svg .s-p50.end,.fan-svg .s-p50.dot{fill:var(--ink)}
.fan-svg .s-p10.end,.fan-svg .s-p10.dot{fill:var(--red)}
.fan-svg .leader{stroke:var(--ink3);stroke-width:1}
.fan-svg .cross{stroke:var(--ink2);stroke-width:1}
.fan-svg .hit{fill:transparent;cursor:crosshair}
.thesis{color:var(--ink2);font-size:.92rem;margin:.5rem 0 .2rem;max-width:60em}
.fan-data{margin-top:.5rem;font-family:var(--mono);font-size:.74rem;color:var(--ink2)}
.fan-data summary{cursor:pointer;letter-spacing:.08em;text-transform:uppercase;color:var(--ink3)}
.fan-data summary:hover{color:var(--ink2)}
.fan-data table{border-collapse:collapse;margin-top:.5rem;font-variant-numeric:tabular-nums;font-size:.9rem}
.fan-data th,.fan-data td{text-align:right;padding:.2rem 1.4rem .2rem 0;border-bottom:1px solid var(--rule)}
.fan-data th{font-weight:500;color:var(--ink3)}
.fan-data td{color:var(--ink)}
.empty{color:var(--ink2)}

/* Footer */
.foot{margin-top:2.4rem}
.caveats{margin:0;padding:0;list-style:none;color:var(--ink2);font-size:.86rem;display:grid;
  grid-template-columns:repeat(2,minmax(0,1fr));gap:.45rem 3rem}
.caveats li{padding-left:1.1em;position:relative}
.caveats li::before{content:"";position:absolute;left:0;top:.55em;width:.4em;height:.4em;background:var(--ink3)}
.caveats li.warn{color:var(--ink)}
.keys{font-family:var(--mono);font-size:.68rem;color:var(--ink3);margin:1rem 0 0}

/* Screens: one per stop of the walkthrough */
.screen+.screen{margin-top:0}
html.present{font-size:calc(clamp(16px,1.36vw,40px)*var(--scale));scroll-snap-type:y proximity}
.present body{padding-top:0;padding-bottom:0}
.present .screen{min-height:100vh;padding:1.1rem 0 1.3rem;scroll-snap-align:start}
.present .screen>.block:first-child{margin-top:0}
.present .block{margin-top:1.5rem}
.present .foot{margin-top:0;padding:1.5rem 0 2rem}
.present .secondary,.present .flag-detail,.present .fan-data,.present .fan .thesis,.present .keys,
.present .why-unit span,.present .card-note,.present .card-say,.present .tickets .c-fmt,
.present .f-range{display:none}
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
.present .risk-text{display:-webkit-box;-webkit-box-orient:vertical;-webkit-line-clamp:2;overflow:hidden}
.present .tickets tr.sep td{padding-top:.55rem;padding-bottom:.3rem}
.present .fmt-inline{display:inline-block;flex:none}
.present .flags{margin-top:.6rem}
.present .flag .tag{display:none}
.present .flag-text,.present .flag-prior .flag-text{font-size:1.05rem}
.present .tear-main{gap:.9rem 3rem}
.present .f-row{grid-template-columns:minmax(9em,15em) minmax(6em,1fr) 3.4rem;padding-top:.6rem}
.present .f-quote{font-size:.9rem;margin-bottom:.7rem}
.present .f-name{font-size:1.15rem}
.present .drow{padding:.08rem 0}
.present .why .thesis{display:none}
.present .why-top{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-end;gap:.4rem 2.5rem;
  margin-bottom:.7rem}
.present .why-sum{margin:0}
.present .why-unit,.present .check-fine,.present .check-unit{display:none}
.present .drivers tr.flat td{padding-top:.12rem;padding-bottom:.12rem}
.present .drivers tr.flat td.d-step{font-size:.95rem;font-weight:500;color:var(--ink2)}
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
.present .launch-svg .tick{font-size:25px}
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
.present .card{padding:.7rem 1rem .65rem}

@media (max-width:1100px){
  .asset-grid{grid-template-columns:minmax(0,1fr) !important}
  .charts,.charts-3{grid-template-columns:minmax(0,1fr)}
  .factors{grid-template-columns:minmax(0,1fr)}
  .caveats{grid-template-columns:minmax(0,1fr)}
}
@media print{
  html,html.present{font-size:11px}
  .present .screen{min-height:0}
  .keys{display:none}
}
"""

JS = r"""
(function(){
  var root=document.documentElement,scale=1;
  document.addEventListener('keydown',function(e){
    if(e.metaKey||e.ctrlKey||e.altKey)return;
    if(e.key==='+'||e.key==='=')scale=Math.min(1.8,scale+0.05);
    else if(e.key==='-'||e.key==='_')scale=Math.max(0.6,scale-0.05);
    else if(e.key==='0')scale=1;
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
  Array.prototype.forEach.call(document.querySelectorAll('.drivers tr.wf-step,.drivers tr.wf-total'),function(row){
    row.addEventListener('click',function(){row.classList.toggle('open');});
  });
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
    keys.forEach(function(k){out[k]=card.querySelector('[data-role="'+k+'"]');});
    var d0=d.day[0],d1=d.day[last];
    function sx(day){return d.x0+(day-d0)/(d1-d0)*(d.x1-d.x0);}
    function sy(v){return d.y0-(Math.min(v,d.ymax)/d.ymax)*(d.y0-d.y1);}
    function show(i,marks){
      cur=Math.max(0,Math.min(last,i));
      out.day.textContent=String(d.day[cur]);
      keys.forEach(function(k,j){
        out[k].textContent=money(d[k][cur]);
        dots[j].setAttribute('cx',sx(d.day[cur]));
        dots[j].setAttribute('cy',sy(d[k][cur]));
      });
      cross.setAttribute('x1',sx(d.day[cur]));
      cross.setAttribute('x2',sx(d.day[cur]));
      hover.setAttribute('visibility',marks?'visible':'hidden');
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
})();
"""


def render_page(report, profile=None, charts=2, free_y=False, title=None, present=False, rows=None):
    """Return the full HTML document as a string."""
    check_report(report)
    profile = profile if isinstance(profile, dict) else None
    factors = find_factors(report, profile)
    niche = find_niche(report, profile)
    charted = pick_charted(report["tickets"], max(0, charts))
    charted_names = set(t.get("name") for t in charted)
    creator = report.get("creator") or dig(profile or {}, "creator") or {}
    page_title = title or ("Tear sheet: %s" % (creator.get("handle") or creator.get("name") or "creator"))
    # One "screen" per stop of the walkthrough: tear sheet (identity and audience, then the
    # factor sheet), tickets, why this product, fan charts.
    screens = [
        render_header(report, profile, niche) + render_asset(report, profile, present),
        render_factors(factors),
        render_table(report, charted_names, profile, rows),
        render_drivers(report),
        render_charts(report, charted, free_y) if charts > 0 else "",
    ]
    screens = [part for part in screens if part]
    body = "".join(
        '<div class="screen" id="s%d">%s</div>' % (number, part) for number, part in enumerate(screens, 1)
    ) + render_footer(report, profile, len(screens))
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en"%s>\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        "<title>%s</title>\n<style>%s</style>\n</head>\n<body>\n%s\n<script>%s</script>\n</body>\n</html>\n"
    ) % (' class="present"' if present else "", esc(page_title), CSS, body, JS)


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
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if bool(args.report) == bool(args.run):
        print("Give either a saved report JSON file or --run PROFILE.json (not both).", file=sys.stderr)
        return 2
    try:
        if args.run:
            report = run_engine(args.run, args.seed, args.python, args.ai_assisted)
            profile_path = args.profile or args.run
        else:
            report = load_json_file(args.report, "report JSON")
            profile_path = args.profile
        profile = load_json_file(profile_path, "profile JSON") if profile_path else None
        if profile is not None and not isinstance(profile, dict):
            raise InputError("the profile JSON must be an object at the top level")
        page = render_page(report, profile, charts=args.charts, free_y=args.free_y, title=args.title,
                           present=args.present, rows=args.top)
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
