"""api/examples/marcus_response.json is the exact /run output for Marcus at seed 42.

The platform renders steps 4 and 5 from that file, so it must not drift from
the engine. If this fails after a deliberate engine change, regenerate it with
the server running:

    curl -s -X POST --data-binary @model/examples/marcus_banker_bb.json \\
        'localhost:8787/run?seed=42' > api/examples/marcus_response.json

    .venv/bin/python -m pytest api/tests/test_example_response.py
"""

import json
import threading
import unittest
import urllib.request
from pathlib import Path

from api import server as api_server

REPO = Path(__file__).resolve().parents[2]
PROFILE = REPO / "model" / "examples" / "marcus_banker_bb.json"
RESPONSE = REPO / "api" / "examples" / "marcus_response.json"


class ExampleResponseTest(unittest.TestCase):
    def test_marcus_response_is_the_live_run_output(self):
        server = api_server.make_server("127.0.0.1", 0, quiet=True)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            url = "http://127.0.0.1:%d/run?seed=42" % server.server_address[1]
            req = urllib.request.Request(url, data=PROFILE.read_bytes(), method="POST")
            req.add_header("Content-Type", "application/json")
            with urllib.request.urlopen(req, timeout=180) as resp:
                live = resp.read()
        finally:
            server.shutdown()
            server.server_close()
        saved = RESPONSE.read_bytes()
        self.assertEqual(json.loads(saved), json.loads(live), "regenerate %s (see the docstring)" % RESPONSE.name)
        self.assertEqual(saved, live, "same content, different formatting: regenerate it")

    def test_fields_for_steps_4_and_5_are_present(self):
        doc = json.loads(RESPONSE.read_text())
        self.assertIs(doc["assumptions"]["ai_assisted"], False)
        top = doc["tickets"][0]
        for key in ("parts", "creation_hours", "hours_per_sale", "ai_assisted", "basis"):
            self.assertIn(key, top["hours"])
        self.assertIn("within_time_budget", top)
        self.assertIn("hours_budget_30_days", doc)
        self.assertEqual(sorted(top["launch"]), ["cart_close_day", "days", "expected_sales"])
        self.assertEqual(sorted(top["fan_chart"]), ["day", "p10", "p25", "p50", "p75", "p90"])


if __name__ == "__main__":
    unittest.main()
