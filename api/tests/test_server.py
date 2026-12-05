"""End-to-end tests: start the server on a random port and call it over HTTP.

    .venv/bin/python -m pytest api/tests
    .venv/bin/python -m unittest discover api/tests
"""

import json
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from api import server as api_server

REPO = Path(__file__).resolve().parents[2]
EXAMPLE = REPO / "model" / "examples" / "marcus_banker_bb.json"


def call(base, path, body=None, headers=None):
    """Return (status, headers, parsed JSON) for one request."""
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    req = urllib.request.Request(base + path, data=data, method="POST" if data is not None else "GET")
    req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            return resp.status, resp.headers, json.loads(resp.read())
    except urllib.error.HTTPError as err:
        return err.code, err.headers, json.loads(err.read())


class ServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = api_server.make_server("127.0.0.1", 0, quiet=True)  # port 0: random free port
        cls.base = "http://127.0.0.1:%d" % cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.profile = json.loads(EXAMPLE.read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_health(self):
        status, _, body = call(self.base, "/health")
        self.assertEqual(status, 200)
        self.assertIs(body["ok"], True)
        self.assertTrue(body["engine_version"])

    def test_example_is_the_marcus_profile(self):
        status, _, body = call(self.base, "/example")
        self.assertEqual(status, 200)
        self.assertEqual(body, self.profile)

    def test_run_marcus_returns_tickets(self):
        status, _, body = call(self.base, "/run?seed=42", self.profile)
        self.assertEqual(status, 200)
        self.assertGreater(len(body["tickets"]), 0)
        self.assertEqual(body["seed"], 42)
        for key in ("warnings", "missing_fields", "conversion_basis", "fit_spread"):
            self.assertIn(key, body)
        self.assertIn("drivers", body["tickets"][0])

    def test_run_matches_the_cli_json(self):
        """The server is a thin wrapper: same document as `python -m model run --json`."""
        _, _, body = call(self.base, "/run?seed=7&rank_by=ev", self.profile)
        cli = subprocess.run(
            [sys.executable, "-m", "model", "run", str(EXAMPLE), "--seed", "7", "--rank-by", "ev", "--json"],
            cwd=str(REPO), capture_output=True, text=True, check=True,
        )
        self.assertEqual(body, json.loads(cli.stdout))

    def _cli(self, *flags):
        cli = subprocess.run(
            [sys.executable, "-m", "model", "run", str(EXAMPLE), "--seed", "42", "--json", *flags],
            cwd=str(REPO), capture_output=True, text=True, check=True,
        )
        return json.loads(cli.stdout)

    def test_without_ai_assisted_the_run_is_unchanged(self):
        """No parameter, or ai_assisted=0, gives exactly the engine's default run."""
        default = self._cli()
        for path in ("/run?seed=42", "/run?seed=42&ai_assisted=0", "/run?seed=42&ai_assisted=false"):
            status, _, body = call(self.base, path, self.profile)
            self.assertEqual(status, 200)
            self.assertEqual(body, default, path)

    def test_ai_assisted_is_the_cli_flag(self):
        """ai_assisted=1 is --ai-assisted: the AI cut steadies the ranking, chances and EV stay put."""
        _, _, plain = call(self.base, "/run?seed=42", self.profile)
        status, _, ai = call(self.base, "/run?seed=42&ai_assisted=1", self.profile)
        self.assertEqual(status, 200)
        self.assertEqual(ai, self._cli("--ai-assisted"))
        _, _, ai_true = call(self.base, "/run?seed=42&ai_assisted=true", self.profile)
        self.assertEqual(ai_true, ai)
        self.assertAlmostEqual(ai["stability"]["p_top_unchanged"], 0.899, places=3)
        self.assertNotAlmostEqual(plain["stability"]["p_top_unchanged"], 0.899, places=3)
        by_name = {t["name"]: t for t in plain["tickets"]}
        for t in ai["tickets"]:
            self.assertEqual(t["p_at_least_one_sale"], by_name[t["name"]]["p_at_least_one_sale"], t["name"])
            self.assertEqual(t["revenue"]["mean"], by_name[t["name"]]["revenue"]["mean"], t["name"])

    def test_bad_ai_assisted_is_400(self):
        status, _, body = call(self.base, "/run?ai_assisted=maybe", self.profile)
        self.assertEqual(status, 400)
        self.assertEqual(body["error"], "bad_query")

    def test_junk_profile_is_400_with_problems(self):
        status, _, body = call(self.base, "/run", {"hello": "world"})
        self.assertEqual(status, 400)
        self.assertEqual(body["error"], "invalid_profile")
        self.assertTrue(body["problems"])
        self.assertNotIn("missing_fields", body)  # that key only ever means the output field

    def test_not_json_is_400(self):
        status, _, body = call(self.base, "/run", b"this is not json")
        self.assertEqual(status, 400)
        self.assertEqual(body["error"], "invalid_json")

    def test_bad_rank_by_is_400(self):
        status, _, body = call(self.base, "/run?rank_by=nonsense", self.profile)
        self.assertEqual(status, 400)
        self.assertIn("allowed", body)

    def test_engine_crash_is_500_with_message(self):
        with mock.patch.object(api_server, "run_model", side_effect=RuntimeError("boom")):
            status, _, body = call(self.base, "/run", self.profile)
        self.assertEqual(status, 500)
        self.assertEqual(body["error"], "engine_error")
        self.assertIn("boom", body["message"])

    def test_stuck_engine_is_504_not_a_hang(self):
        def slow(*args, **kwargs):
            time.sleep(1.0)
            return {}

        old = self.server.RequestHandlerClass.timeout_s
        self.server.RequestHandlerClass.timeout_s = 0.2
        try:
            with mock.patch.object(api_server, "run_model", side_effect=slow):
                start = time.time()
                status, _, body = call(self.base, "/run", self.profile)
            self.assertEqual(status, 504)
            self.assertLess(time.time() - start, 1.0)
        finally:
            self.server.RequestHandlerClass.timeout_s = old
            time.sleep(1.0)  # let the slow worker release the engine lock

    def test_cors_for_localhost_only(self):
        _, headers, _ = call(self.base, "/health", headers={"Origin": "http://localhost:5173"})
        self.assertEqual(headers.get("Access-Control-Allow-Origin"), "http://localhost:5173")
        _, headers, _ = call(self.base, "/health", headers={"Origin": "https://example.com"})
        self.assertIsNone(headers.get("Access-Control-Allow-Origin"))

    def test_unknown_path_is_404(self):
        status, _, body = call(self.base, "/nope")
        self.assertEqual(status, 404)


if __name__ == "__main__":
    unittest.main()
