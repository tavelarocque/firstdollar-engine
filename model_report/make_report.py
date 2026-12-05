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
import html
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
DEFAULT_OUT = os.path.join(HERE, "report.html")

FACTOR_KEYS = ("factors", "factor_loadings", "factor_sheet", "person_factors")
SCORE_KEYS = ("score", "value", "median", "mean", "loading")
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


def fmt_axis(value, axis_top):
    """Axis tick label: full dollars on a small axis, compact once it reaches 10,000."""
    if axis_top >= 1e6:
        return "$" + ("%.2f" % (value / 1e6)).rstrip("0").rstrip(".") + "M" if value else "$0"
    if axis_top >= 1e4:
        return "$" + ("%.1f" % (value / 1e3)).rstrip("0").rstrip(".") + "K" if value else "$0"
    return fmt_money(value)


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


def run_engine(profile_path, seed, python=None):
    """Shell out to the model engine and parse the JSON it prints."""
    venv_python = os.path.join(REPO_ROOT, ".venv", "bin", "python")
    interpreter = python or (venv_python if os.path.exists(venv_python) else sys.executable)
    command = [interpreter, "-m", "model", "run", os.path.abspath(profile_path), "--json"]
    if seed is not None:
        command += ["--seed", str(seed)]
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


def _parse_factor(name, raw):
    """One factor in any accepted shape to a plain dict, or None."""
    score = low = high = None
    quotes = []
    insufficient = False
    if is_number(raw):
        score = raw
    elif isinstance(raw, dict):
        for key in SCORE_KEYS:
            if is_number(raw.get(key)):
                score = raw[key]
                break
        for lo_key, hi_key in RANGE_KEY_PAIRS:
            if is_number(raw.get(lo_key)) and is_number(raw.get(hi_key)):
                low, high = raw[lo_key], raw[hi_key]
                break
        if low is None:
            for key in RANGE_LIST_KEYS:
                pair = raw.get(key)
                if isinstance(pair, (list, tuple)) and len(pair) == 2 and all(is_number(v) for v in pair):
                    low, high = pair
                    break
        if low is None and score is not None:
            for key in SPREAD_KEYS:
                if is_number(raw.get(key)):
                    low, high = score - abs(raw[key]), score + abs(raw[key])
                    break
        for key in QUOTE_KEYS:
            quotes = _as_quotes(raw.get(key))
            if quotes:
                break
        insufficient = bool(raw.get("insufficient_evidence"))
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
# Rendering: header
# --------------------------------------------------------------------------

def render_tile(label, value, extra_class="", note=None):
    note_html = '<div class="tile-note">%s</div>' % esc(note) if note else ""
    return (
        '<div class="tile %s"><div class="tile-label">%s</div>'
        '<div class="tile-value">%s</div>%s</div>'
    ) % (extra_class, esc(label), value, note_html)


def render_factor(factor):
    score = factor["score"]
    value = "%.2f" % score
    whisker = ""
    if factor["low"] is not None:
        left = 100.0 * factor["low"]
        width = max(0.0, 100.0 * (factor["high"] - factor["low"]))
        whisker = '<span class="whisker" style="left:%.2f%%;width:%.2f%%"></span>' % (left, width)
        value_title = "%.2f, range %.2f to %.2f" % (score, factor["low"], factor["high"])
        range_text = '<span class="f-range">%.2f to %.2f</span>' % (factor["low"], factor["high"])
    else:
        value_title = "%.2f" % score
        range_text = ""
    flag = '<span class="f-flag">thin evidence</span>' if factor["insufficient"] else ""
    row = (
        '<span class="f-name">%s%s</span>'
        '<span class="f-track" title="%s"><span class="f-fill" style="width:%.2f%%"></span>%s</span>'
        '<span class="f-val"><b>%s</b>%s</span>'
    ) % (esc(factor["name"]), flag, esc(value_title), 100.0 * score, whisker, value, range_text)
    if factor["quotes"]:
        quotes = "".join("<li>%s</li>" % esc(q) for q in factor["quotes"])
        return (
            '<details class="factor has-quotes"><summary class="f-row">%s</summary>'
            '<ul class="f-quotes">%s</ul></details>'
        ) % (row, quotes)
    return '<div class="factor"><div class="f-row">%s</div></div>' % row


def render_header(report, profile, factors, niche):
    creator = report.get("creator") or dig(profile or {}, "creator") or {}
    audience = report.get("audience") or {}
    constraints = report.get("constraints") or {}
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

    platform = audience.get("platform")
    stats = []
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
    if is_number(audience.get("avg_views_per_post")):
        stats.append(render_tile("Avg views per post", esc(fmt_count(audience["avg_views_per_post"]))))
    if audience.get("tier_label"):
        note = None
        if is_number(audience.get("stan_tier_mean_monthly_revenue")):
            note = "tier mean %s a month" % fmt_money(audience["stan_tier_mean_monthly_revenue"])
        stats.append(render_tile("Follower tier", esc(audience["tier_label"]), note=note))
    if is_number(constraints.get("hours_per_week")):
        calls = constraints.get("calls")
        note = None if calls is None else ("calls: yes" if calls else "calls: no")
        stats.append(render_tile("Hours per week", esc("%g" % constraints["hours_per_week"]), note=note))
    if is_number(constraints.get("income_target")):
        stats.append(render_tile("Month 1 target", esc(fmt_money(constraints["income_target"]))))
    if is_number(report.get("hours_budget_30_days")):
        stats.append(render_tile("Time budget", esc("%g h" % report["hours_budget_30_days"]), note="over 30 days"))

    factors_html = ""
    if factors:
        has_quotes = any(f["quotes"] for f in factors)
        has_ranges = any(f["low"] is not None for f in factors)
        hint_bits = ["each factor is scored 0 to 1"]
        if has_ranges:
            hint_bits.append("the white line under a bar is its error bar")
        if has_quotes:
            hint_bits.append("click a factor for its quotes")
        factors_html = (
            '<div class="factors-block"><div class="sub-label">Factor sheet'
            '<span class="sub-hint">%s</span></div><div class="factors">%s</div></div>'
        ) % (esc(", ".join(hint_bits)), "".join(render_factor(f) for f in factors))

    return (
        '<header class="tear">'
        '<div class="strip"><span>Tear sheet</span><span>%s</span></div>'
        '<div class="tear-main">'
        '<div class="ident"><div class="handle">%s</div>%s</div>'
        '<div class="tiles">%s</div>'
        '</div>%s%s</header>'
    ) % (
        " &middot; ".join(meta_bits),
        esc(handle),
        '<div class="realname">%s</div>' % esc(name) if name else "",
        "".join(tiles),
        '<div class="stats">%s</div>' % "".join(stats) if stats else "",
        factors_html,
    )


# --------------------------------------------------------------------------
# Rendering: trade ticket table
# --------------------------------------------------------------------------

RANK_LABELS = {
    "p_sale": "chance of a first sale",
    "ev": "expected revenue",
    "ev_per_hour": "expected revenue per creator-hour",
    "sharpe": "Sharpe-like ratio",
}


def render_table(report, charted_names):
    tickets = report["tickets"]
    p90s = [dig(t, "revenue", "p90") for t in tickets if t.get("feasible", True)]
    scale_max = max([v for v in p90s if is_number(v)] or [0.0])
    rows = []
    for index, ticket in enumerate(tickets):
        feasible = ticket.get("feasible", True)
        revenue = ticket.get("revenue") or {}
        p_sale = ticket.get("p_at_least_one_sale")
        rank = ticket.get("rank", index + 1)
        name = ticket.get("name", "Product %d" % (index + 1))

        classes = []
        if not feasible:
            classes.append("infeasible")
        if name in charted_names:
            classes.append("charted")

        segment = ticket.get("target_segment")
        seg_html = '<div class="seg">for %s</div>' % esc(segment) if segment else ""
        tag_html = '' if feasible else '<span class="tag tag-bad">not feasible</span>'

        if feasible and is_number(p_sale):
            tone = "good" if p_sale >= 0.5 else "bad"
            p_html = (
                '<div class="num big %s">%s</div>'
                '<div class="meter"><span class="meter-fill %s" style="width:%.1f%%"></span>'
                '<span class="meter-half"></span></div>'
            ) % (tone, fmt_pct(p_sale), tone, 100.0 * max(0.0, min(1.0, p_sale)))
        else:
            p_html = '<div class="num big muted">n/a</div>'

        if feasible:
            mean_html = '<div class="num big">%s</div>' % fmt_money(revenue.get("mean"))
            median_html = '<div class="num">%s</div>' % fmt_money(revenue.get("median"))
            p10, p90, median = revenue.get("p10"), revenue.get("p90"), revenue.get("median")
            bar = ""
            if scale_max > 0 and is_number(p10) and is_number(p90):
                left = 100.0 * max(0.0, p10) / scale_max
                width = max(0.6, 100.0 * (p90 - p10) / scale_max)
                tick = ""
                if is_number(median):
                    tick = '<span class="range-med" style="left:%.2f%%"></span>' % (
                        100.0 * max(0.0, min(scale_max, median)) / scale_max)
                bar = (
                    '<div class="range" title="p10 to p90 on a shared scale, tick at the median">'
                    '<span class="range-seg" style="left:%.2f%%;width:%.2f%%"></span>%s</div>'
                ) % (left, min(width, 100.0 - left), tick)
            range_html = (
                '<div class="num range-text"><span class="dn">&#9662;</span>%s'
                '<span class="to">to</span><span class="up">&#9652;</span>%s</div>%s'
            ) % (fmt_money(p10), fmt_money(p90), bar)
        else:
            mean_html = median_html = range_html = '<div class="num muted">n/a</div>'

        rows.append(
            '<tr class="%s">'
            '<td class="c-rank"><span class="rank">%s</span></td>'
            '<td class="c-prod"><div class="prod">%s%s</div>%s</td>'
            '<td class="c-fmt"><span class="tag">%s</span></td>'
            '<td class="c-num"><div class="num">%s</div></td>'
            '<td class="c-num c-p">%s</td>'
            '<td class="c-num">%s</td>'
            '<td class="c-num">%s</td>'
            '<td class="c-num c-range">%s</td>'
            '<td class="c-risk">%s</td>'
            '</tr>' % (
                " ".join(classes),
                esc("#%s" % rank),
                esc(name), tag_html, seg_html,
                esc(ticket.get("type", "n/a")),
                fmt_price(ticket.get("price")),
                p_html, mean_html, median_html, range_html,
                esc(ticket.get("key_risk") or ""),
            )
        )

    metric = report.get("ranking_metric")
    ranked_by = RANK_LABELS.get(metric, metric)
    hint = ("ranked by %s" % ranked_by) if ranked_by else ""
    horizon = report.get("horizon_days") or 30
    return (
        '<section class="block">'
        '<div class="strip"><span>Trade tickets</span><span>%s</span></div>'
        '<div class="table-wrap"><table class="tickets">'
        '<thead><tr>'
        '<th class="c-rank">#</th><th class="c-prod">Product</th><th class="c-fmt">Format</th>'
        '<th class="c-num">Price</th><th class="c-num">P(first sale)</th>'
        '<th class="c-num">Expected %sd rev</th><th class="c-num">Median</th>'
        '<th class="c-num">P10 to P90</th><th class="c-risk">Key risk</th>'
        '</tr></thead><tbody>%s</tbody></table></div>'
        '</section>'
    ) % (esc(hint), esc(horizon), "".join(rows))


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
            facts.append("P(first sale) " + fmt_pct(ticket["p_at_least_one_sale"]))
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
        '<div class="charts charts-%d">%s</div>'
        '</section>'
    ) % (len(charted), esc(hint), min(len(charted), 3), "".join(cards))


# --------------------------------------------------------------------------
# Rendering: footer and page
# --------------------------------------------------------------------------

def render_footer(report):
    items = []
    for text in report.get("warnings") or []:
        items.append('<li class="warn"><span class="tag tag-bad">warning</span>%s</li>' % esc(text))
    for text in report.get("caveats") or []:
        items.append("<li>%s</li>" % esc(text))
    notes = '<ul class="caveats">%s</ul>' % "".join(items) if items else ""
    return (
        '<footer class="foot">'
        '<div class="strip"><span>Read this with the numbers</span>'
        '<span>model beliefs before launch, not results</span></div>'
        '%s'
        '<p class="keys">Hover or use the arrow keys on a chart for daily values. '
        'Press + or - to change the text size, 0 to reset.</p>'
        '</footer>'
    ) % notes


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
.tear-main{display:flex;flex-wrap:wrap;gap:1.2rem 3.5rem;align-items:flex-start}
.ident{min-width:0}
.handle{font-family:var(--mono);font-weight:700;font-size:3.2rem;line-height:1.05;letter-spacing:-.02em;
  overflow-wrap:anywhere;margin-top:.95rem}
.realname{color:var(--ink2);font-size:1rem;margin-top:.35rem}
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

/* Factor bars */
.factors-block{margin-top:1.5rem}
.sub-label{font-family:var(--mono);font-size:.7rem;letter-spacing:.12em;text-transform:uppercase;color:var(--ink2);
  margin-bottom:.5rem}
.sub-hint{margin-left:1.2em;letter-spacing:.04em;text-transform:none;color:var(--ink3)}
.factors{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.15rem 3rem}
.f-row{display:grid;grid-template-columns:minmax(9em,15em) minmax(6em,1fr) auto;gap:1rem;align-items:center;
  padding:.38rem 0;list-style:none}
.f-row::-webkit-details-marker{display:none}
.has-quotes>.f-row{cursor:pointer}
.has-quotes>.f-row:hover .f-name,.has-quotes[open] .f-name{color:var(--amber)}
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
.f-quotes{margin:.1rem 0 .7rem;padding:0 0 0 1.1rem;color:var(--ink2);font-size:.9rem;border-left:2px solid var(--amber);
  list-style:none}
.f-quotes li{margin:.25rem 0}
.f-quotes li::before{content:"\201C"}
.f-quotes li::after{content:"\201D"}

/* Trade tickets */
.table-wrap{overflow-x:auto}
table.tickets{width:100%;border-collapse:collapse}
.tickets th{font-family:var(--mono);font-size:.66rem;font-weight:500;letter-spacing:.1em;text-transform:uppercase;
  color:var(--ink2);text-align:left;padding:0 .9rem .5rem;border-bottom:1px solid var(--rule2);white-space:nowrap;
  vertical-align:bottom}
.tickets td{padding:.7rem .9rem;border-bottom:1px solid var(--rule);vertical-align:middle}
.tickets .c-num{text-align:right}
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
.c-risk{color:var(--ink2);font-size:.92rem;min-width:13em;max-width:24em}
.tickets tr.infeasible td{opacity:.62}
.tickets tr.infeasible td.c-risk{color:var(--red-ink);opacity:1}

/* Fan charts */
.charts{display:grid;gap:1.4rem;grid-template-columns:repeat(2,minmax(0,1fr))}
.charts-1{grid-template-columns:minmax(0,1fr)}
.charts-3{grid-template-columns:repeat(3,minmax(0,1fr))}
.fan{background:var(--panel);border:1px solid var(--rule);padding:1rem 1.2rem .9rem;min-width:0}
.fan-head{display:flex;align-items:baseline;gap:.8rem}
.fan-head .rank{padding-left:0;font-size:1.3rem}
.fan h3{margin:0;font-size:1.4rem;font-weight:600;line-height:1.2}
.fan-facts{font-family:var(--mono);font-size:.78rem;color:var(--ink2);margin-top:.3rem}
.legend{display:flex;flex-wrap:wrap;gap:.3rem 1.8rem;align-items:baseline;margin:.8rem 0 .3rem;
  font-family:var(--mono);font-variant-numeric:tabular-nums}
.lg-day{color:var(--ink2);font-size:.8rem;letter-spacing:.1em;min-width:5.2em}
.lg-day b{color:var(--ink);font-size:1.1rem;letter-spacing:0}
.lg-item{display:inline-flex;align-items:center;gap:.5rem;white-space:nowrap}
.lg-item b{font-size:1.45rem;font-weight:700;min-width:3.2em}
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

@media (max-width:1100px){
  .charts,.charts-3{grid-template-columns:minmax(0,1fr)}
  .factors{grid-template-columns:minmax(0,1fr)}
  .caveats{grid-template-columns:minmax(0,1fr)}
}
@media print{
  html{font-size:11px}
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
    else return;
    root.style.setProperty('--scale',String(scale));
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


def render_page(report, profile=None, top=2, free_y=False, title=None):
    """Return the full HTML document as a string."""
    check_report(report)
    factors = find_factors(report, profile)
    niche = find_niche(report, profile)
    charted = pick_charted(report["tickets"], max(0, top))
    charted_names = set(t.get("name") for t in charted)
    creator = report.get("creator") or {}
    page_title = title or ("Tear sheet: %s" % (creator.get("handle") or creator.get("name") or "creator"))
    body = "".join((
        render_header(report, profile, factors, niche),
        render_table(report, charted_names),
        render_charts(report, charted, free_y) if top > 0 else "",
        render_footer(report),
    ))
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        "<title>%s</title>\n<style>%s</style>\n</head>\n<body>\n%s\n<script>%s</script>\n</body>\n</html>\n"
    ) % (esc(page_title), CSS, body, JS)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="make_report.py",
        description="Build one self-contained HTML tear sheet from the model's JSON output.",
    )
    parser.add_argument("report", nargs="?", help="saved JSON output of the engine, or - for stdin")
    parser.add_argument("--run", metavar="PROFILE", help="run the engine on this profile and use its output")
    parser.add_argument("--seed", type=int, default=42, help="seed passed to the engine with --run (default 42)")
    parser.add_argument("--python", default=None, help="interpreter used for --run (default: .venv/bin/python if present)")
    parser.add_argument("--profile", default=None, help="profile JSON, read for the niche and the factor loadings")
    parser.add_argument("-o", "--out", default=DEFAULT_OUT, help="output HTML file (default: model_report/report.html)")
    parser.add_argument("--top", type=int, default=2, help="number of fan charts (default 2)")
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
            report = run_engine(args.run, args.seed, args.python)
            profile_path = args.profile or args.run
        else:
            report = load_json_file(args.report, "report JSON")
            profile_path = args.profile
        profile = load_json_file(profile_path, "profile JSON") if profile_path else None
        if profile is not None and not isinstance(profile, dict):
            raise InputError("the profile JSON must be an object at the top level")
        page = render_page(report, profile, top=args.top, free_y=args.free_y, title=args.title)
    except InputError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2

    out_path = os.path.abspath(args.out)
    out_dir = os.path.dirname(out_path)
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(page)

    charted = pick_charted(report["tickets"], max(0, args.top))
    print("wrote %s (%.0f KB, %d tickets, %d fan charts)" % (
        out_path, len(page.encode("utf-8")) / 1024.0, len(report["tickets"]), len(charted)))
    if not find_niche(report, profile):
        print("note: no niche in the input. Pass --profile PROFILE.json to fill it from 'interests'.", file=sys.stderr)
    if not find_factors(report, profile):
        print("note: no factor loadings in the input, so the factor bars are left out.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
