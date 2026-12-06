"""Guard against drift between the engine's /run output and api/model_result.ts.

Runs real POST /run requests on the committed examples and checks each block
in NESTED against its TypeScript type, key by key:

- every key in the response is declared in the type;
- every required (non-optional) field of the type is in the response (the
  engine never leaves a key out; a key that can be empty is null);
- a null in the response only arrives where the field is typed `| null`.

Marcus covers the full output; zero_audience covers the warm-only case, where
the sanity rate is null; tiny_account covers a profile without a warm network;
marcus_after_launch_flop covers the after_launch block, and with 5 hours a
week its pivot_brief; marcus_referral covers the referral block.
Standard library only.

    .venv/bin/python -m pytest api/tests/test_model_result_types.py
"""

import json
import re
import threading
import unittest
import urllib.request
from pathlib import Path

from api import server as api_server

REPO = Path(__file__).resolve().parents[2]
TYPES = REPO / "api" / "model_result.ts"
EXAMPLES = (
    "marcus_banker_bb.json",
    "zero_audience.json",
    "tiny_account.json",
    "marcus_after_launch_flop.json",
    "marcus_referral.json",
)
# Built from an example in memory: (base example, change to the profile). The
# flop with 5 hours a week pivots without --ai-assisted (the API default), so
# it reaches pivot_brief.
DERIVED = {
    "marcus_after_launch_flop.json, 5 h a week": (
        "marcus_after_launch_flop.json",
        lambda profile: profile["constraints"].update(hours_per_week=5),
    ),
}

# Where each checked type sits in the response. "[]" means every item of a
# list. A block that is null in a run is skipped there; whether it may be
# null is checked on its parent.
NESTED = {
    "": "ModelResult",
    "tickets[]": "Ticket",
    "tickets[].sanity": "Sanity",
    "tickets[].launch": "Launch",
    "tickets[].channels": "Channels",
    "tickets[].drivers": "Drivers",
    "tickets[].drivers.steps[]": "Driver",
    "tickets[].revenue": "Distribution",
    "tickets[].hours": "Hours",
    "tickets[].hours.parts[]": "HoursPart",
    "tickets[].reach": "TicketReach",
    "tickets[].conversion": "Conversion",
    "tickets[].fan_chart": "FanChart",
    "tickets[].fit_shrinkage": "FitShrinkage",
    "tickets[].selection_run": "SelectionRun",
    "stability": "Stability",
    "stability.one_at_a_time[]": "OneAtATime",
    "stability.most_flipping_parameter": "OneAtATime",
    "stability.perturbations": "Perturbations",
    "warm_network": "WarmNetwork",
    "warm_network.outreach_rates": "OutreachRates",
    "key_assumption": "KeyAssumption",
    "referral": "Referral",
    "referral.by_hop[]": "ReferralHop",
    "referral.per_ticket[]": "ReferralTicket",
    "referral.observed": "ReferralObserved",
    "referral.observed.reshare_p": "ReferralParameter",
    "referral.observed.open_rate": "ReferralParameter",
    "referral.observed.by_hop[]": "ReferralObservedHop",
    "after_launch": "AfterLaunch",
    "after_launch.launched[]": "AfterLaunchLaunched",
    "after_launch.launched[].observed": "AfterLaunchObserved",
    "after_launch.launched[].posterior": "AfterLaunchPosterior",
    "after_launch.launched[].posterior_with_creator": "AfterLaunchPosterior",
    "after_launch.launched[].warm": "AfterLaunchWarm",
    "after_launch.continue": "AfterLaunchOption",
    "after_launch.alternatives[]": "AfterLaunchOption",
    "after_launch.pivot_brief": "PivotBrief",
    "after_launch.pivot_brief.idea": "PivotBriefIdea",
    "after_launch.pivot_brief.must_differ_from": "PivotBriefDiffer",
    "surface": "Surface",
    "surface.x": "SurfaceAxis",
    "surface.y": "SurfaceAxis",
    "surface.current": "SurfaceCurrent",
    "best_pair": "Pair",
    "best_pair.revenue": "Distribution",
    "pairs[]": "Pair",
    "pairs[].revenue": "Distribution",
    "fit_spread": "FitSpread",
    "winners_curse": "WinnersCurse",
    "creator_heterogeneity": "CreatorHeterogeneity",
    "audience": "AudienceEcho",
    "constraints": "ConstraintsEcho",
}


def parse_types(source):
    """{type name: {field: (optional, type text)}} for every `export type X = {` block."""
    types = {}
    for match in re.finditer(r"^export type (\w+) = \{\n(.*?)^\};", source, re.M | re.S):
        fields = {}
        # Fields sit at two spaces of indent; nested object fields are deeper.
        for name, optional, text in re.findall(r"^  ([A-Za-z_]\w*)(\??): (.*);$", match.group(2), re.M):
            fields[name] = (optional == "?", text)
        types[match.group(1)] = fields
    return types


def declared_keys(source, type_name):
    """The field names of one type (kept for quick checks by hand)."""
    return set(parse_types(source)[type_name])


def blocks_at(doc, path):
    """Every non-null object at `path` (with "[]" for list items), with a readable location."""
    found = [("$", doc)]
    for part in [p for p in path.split(".") if p]:
        is_list = part.endswith("[]")
        key = part[:-2] if is_list else part
        nxt = []
        for where, obj in found:
            value = obj.get(key) if isinstance(obj, dict) else None
            if value is None:
                continue
            if is_list:
                nxt.extend(("%s.%s[%d]" % (where, key, i), item) for i, item in enumerate(value))
            else:
                nxt.append(("%s.%s" % (where, key), value))
        found = nxt
    return found


def nullable(type_text):
    return re.search(r"(^|\|)\s*null\s*(\||$)", type_text) is not None


def run_examples():
    """POST each example to a live server; return {example name: parsed response}."""
    server = api_server.make_server("127.0.0.1", 0, quiet=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    out = {}
    try:
        url = "http://127.0.0.1:%d/run?seed=42" % server.server_address[1]
        bodies = [(name, (REPO / "model" / "examples" / name).read_bytes()) for name in EXAMPLES]
        for name, (base, change) in DERIVED.items():
            profile = json.loads((REPO / "model" / "examples" / base).read_text(encoding="utf-8"))
            change(profile)
            bodies.append((name, json.dumps(profile).encode("utf-8")))
        for name, body in bodies:
            req = urllib.request.Request(url, data=body, method="POST")
            req.add_header("Content-Type", "application/json")
            with urllib.request.urlopen(req, timeout=180) as resp:
                out[name] = json.loads(resp.read())
    finally:
        server.shutdown()
        server.server_close()
    return out


class ModelResultTypesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.types = parse_types(TYPES.read_text(encoding="utf-8"))
        cls.results = run_examples()

    def _check(self, rule):
        problems = []
        for example, doc in self.results.items():
            for path, type_name in NESTED.items():
                fields = self.types.get(type_name)
                self.assertIsNotNone(fields, "api/model_result.ts has no `export type %s = {`" % type_name)
                for where, block in blocks_at(doc, path):
                    problems.extend("%s %s: %s" % (example, where, p) for p in rule(block, type_name, fields))
        self.assertFalse(problems, "\n" + "\n".join(sorted(set(problems))[:40]))

    def test_every_key_is_typed(self):
        self._check(
            lambda block, t, fields: ["key %r is not in %s" % (k, t) for k in block if k not in fields]
        )

    def test_no_typed_key_is_gone(self):
        self._check(
            lambda block, t, fields: [
                "%s.%s is not sent" % (t, k) for k, (optional, _) in fields.items() if not optional and k not in block
            ]
        )

    def test_nulls_only_where_typed_nullable(self):
        self._check(
            lambda block, t, fields: [
                "null in %s.%s, typed %r (add `| null`)" % (t, k, fields[k][1])
                for k, v in block.items()
                if v is None and k in fields and not nullable(fields[k][1])
            ]
        )

    def test_every_checked_path_is_reached(self):
        # A path that matches nothing in any example would pass every check above.
        unreached = [p or "(root)" for p in NESTED if not any(blocks_at(d, p) for d in self.results.values())]
        self.assertFalse(unreached, "no example reaches: %s" % unreached)

    def test_examples_cover_the_null_cases(self):
        # If these stop holding, the null checks above lose their coverage.
        zero = self.results["zero_audience.json"]["tickets"][0]
        self.assertIsNone(zero["sanity"]["purchases_per_1000"])
        self.assertIsNone(self.results["tiny_account.json"]["warm_network"])
        self.assertIsNotNone(self.results["marcus_banker_bb.json"]["warm_network"])


if __name__ == "__main__":
    unittest.main()
