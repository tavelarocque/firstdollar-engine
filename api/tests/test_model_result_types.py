"""Guard against drift between the engine's /run output and api/model_result.ts.

Runs a real POST /run on the Marcus example and checks, key by key, that every
top-level and ticket key in the response is declared in ModelResult and Ticket,
and that every key declared there is in the response (the engine never leaves
one out; a key that can be empty is null). Standard library only.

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
EXAMPLE = REPO / "model" / "examples" / "marcus_banker_bb.json"


def declared_keys(source, type_name):
    """The field names of `export type <type_name> = { ... };` in a .ts file."""
    match = re.search(r"^export type %s = \{\n(.*?)^\};" % re.escape(type_name), source, re.M | re.S)
    if match is None:
        raise AssertionError("api/model_result.ts has no `export type %s = {`" % type_name)
    # Fields sit at two spaces of indent; nested object fields are deeper.
    return set(re.findall(r"^  ([A-Za-z_][A-Za-z0-9_]*)\??:", match.group(1), re.M))


def run_marcus():
    """POST the Marcus example to a live server and return the parsed response."""
    server = api_server.make_server("127.0.0.1", 0, quiet=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = "http://127.0.0.1:%d/run?seed=42" % server.server_address[1]
        req = urllib.request.Request(url, data=EXAMPLE.read_bytes(), method="POST")
        req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.loads(resp.read())
    finally:
        server.shutdown()
        server.server_close()


class ModelResultTypesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = TYPES.read_text(encoding="utf-8")
        cls.result = run_marcus()

    def test_every_top_level_key_is_typed(self):
        missing = set(self.result) - declared_keys(self.source, "ModelResult")
        self.assertFalse(missing, "add to ModelResult in api/model_result.ts: %s" % sorted(missing))

    def test_every_ticket_key_is_typed(self):
        self.assertTrue(self.result["tickets"])
        keys = set().union(*(set(t) for t in self.result["tickets"]))
        missing = keys - declared_keys(self.source, "Ticket")
        self.assertFalse(missing, "add to Ticket in api/model_result.ts: %s" % sorted(missing))

    def test_no_typed_top_level_key_is_gone(self):
        gone = declared_keys(self.source, "ModelResult") - set(self.result)
        self.assertFalse(gone, "the engine no longer sends these ModelResult keys: %s" % sorted(gone))

    def test_no_typed_ticket_key_is_gone(self):
        declared = declared_keys(self.source, "Ticket")
        for ticket in self.result["tickets"]:
            gone = declared - set(ticket)
            self.assertFalse(gone, "ticket %r lacks these Ticket keys: %s" % (ticket["name"], sorted(gone)))


if __name__ == "__main__":
    unittest.main()
