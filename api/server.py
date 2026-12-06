"""Local HTTP wrapper around the model engine.

    python -m api.server --port 8787

Endpoints:
    POST /run?seed=42&rank_by=p_sale   body: a profile JSON (model/schema.md)
                                       returns the same document as
                                       `python -m model run PROFILE --json`;
                                       &ai_assisted=1 is --ai-assisted
    GET  /example                      the Marcus example profile
    GET  /health                       {"ok": true, "engine_version": ...}

A thin wrapper on purpose: it validates with the engine's own parse_profile and
runs the engine's own run_model, so engine changes flow through untouched.
Standard library only (the engine itself needs numpy).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import traceback
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import parse_qs, urlsplit

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model import priors  # noqa: E402  (read-only)
from model.profile import ProfileError, parse_profile  # noqa: E402
from model.report import run_model  # noqa: E402

EXAMPLE_PROFILE = REPO_ROOT / "model" / "examples" / "marcus_banker_bb.json"
DEFAULT_SEED = 42
MAX_BODY_BYTES = 5 * 1024 * 1024
DEFAULT_TIMEOUT_S = 120.0
LOCAL_ORIGIN = re.compile(r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$")

# One engine run at a time: runs are CPU-bound, and this keeps a burst of
# requests from starving each other.
_ENGINE_LOCK = threading.Lock()


class ApiError(Exception):
    """An error that maps straight to a JSON response."""

    def __init__(self, status: int, error: str, message: str, **extra: Any):
        super().__init__(message)
        self.status = status
        self.body: Dict[str, Any] = {"error": error, "message": message, **extra}


def engine_version() -> str:
    return str(getattr(priors, "MODEL_VERSION", "unknown"))


AI_ASSISTED_VALUES = {"1": True, "true": True, "0": False, "false": False}


def parse_query(query: str) -> Tuple[int, Optional[str], bool]:
    """Read seed, rank_by and ai_assisted from the query string."""
    params = parse_qs(query, keep_blank_values=True)
    seed = DEFAULT_SEED
    if "seed" in params:
        raw = params["seed"][-1]
        try:
            seed = int(raw)
        except ValueError:
            raise ApiError(400, "bad_query", "seed must be a whole number, got %r" % raw)
    rank_by = params["rank_by"][-1] if "rank_by" in params else None
    metrics = tuple(getattr(priors, "RANKING_METRICS", ()))
    if rank_by is not None and metrics and rank_by not in metrics:
        raise ApiError(400, "bad_query", "rank_by must be one of: %s" % ", ".join(metrics), allowed=list(metrics))
    ai_assisted = False
    if "ai_assisted" in params:
        raw = params["ai_assisted"][-1].strip().lower()
        if raw not in AI_ASSISTED_VALUES:
            raise ApiError(400, "bad_query", "ai_assisted must be 1, true, 0 or false, got %r" % raw, allowed=list(AI_ASSISTED_VALUES))
        ai_assisted = AI_ASSISTED_VALUES[raw]
    return seed, rank_by, ai_assisted


def run_engine(data: Any, seed: int, rank_by: Optional[str], ai_assisted: bool = False) -> Dict[str, Any]:
    """Validate and run, exactly as `python -m model run --json` does."""
    try:
        profile = parse_profile(data)
    except ProfileError as exc:
        raise ApiError(400, "invalid_profile", "The engine cannot run on this profile.", problems=list(exc.problems))
    config = priors.DEFAULT_CONFIG
    if rank_by is not None:
        config = replace(config, ranking_metric=rank_by)
    if ai_assisted:
        # As the CLI's --ai-assisted: only set when asked, so the default config is untouched.
        config = replace(config, ai_assisted=True)
    return run_model(profile, config, seed=seed, include_calibration=True)


def run_with_timeout(data: Any, seed: int, rank_by: Optional[str], timeout: float, ai_assisted: bool = False) -> Dict[str, Any]:
    """Run the engine in a worker thread so a stuck run returns 504, not a hang."""
    result: Dict[str, Any] = {}

    def work() -> None:
        try:
            with _ENGINE_LOCK:
                result["report"] = run_engine(data, seed, rank_by, ai_assisted)
        except BaseException as exc:  # handed back to the request thread
            result["error"] = exc
            result["trace"] = traceback.format_exc()

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        raise ApiError(504, "engine_timeout", "The engine did not finish within %g seconds." % timeout)
    if "error" in result:
        exc = result["error"]
        if isinstance(exc, ApiError):
            raise exc
        sys.stderr.write(result.get("trace", ""))
        raise ApiError(500, "engine_error", "%s: %s" % (type(exc).__name__, exc))
    return result["report"]


class Handler(BaseHTTPRequestHandler):
    server_version = "ModelAPI/1"
    timeout_s: float = DEFAULT_TIMEOUT_S
    quiet: bool = False

    # -- helpers ----------------------------------------------------------

    def _cors(self) -> None:
        origin = self.headers.get("Origin", "")
        if LOCAL_ORIGIN.match(origin):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Max-Age", "600")

    def _send_json(self, status: int, body: Any) -> None:
        payload = (json.dumps(body, indent=2) + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self._cors()
        self.end_headers()
        self.wfile.write(payload)

    def _read_json_body(self) -> Any:
        length = self.headers.get("Content-Length")
        if length is None:
            raise ApiError(411, "length_required", "Send the profile with a Content-Length header.")
        try:
            n = int(length)
        except ValueError:
            raise ApiError(400, "bad_request", "Content-Length is not a number.")
        if n > MAX_BODY_BYTES:
            raise ApiError(413, "too_large", "Profile is larger than %d bytes." % MAX_BODY_BYTES)
        raw = self.rfile.read(n)
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ApiError(400, "invalid_json", "Body is not valid JSON: %s" % exc)

    def _dispatch(self, fn) -> None:
        try:
            fn()
        except ApiError as exc:
            self._send_json(exc.status, exc.body)
        except Exception as exc:  # never leave a request hanging
            traceback.print_exc()
            self._send_json(500, {"error": "server_error", "message": "%s: %s" % (type(exc).__name__, exc)})

    def log_message(self, fmt: str, *args: Any) -> None:
        if not self.quiet:
            super().log_message(fmt, *args)

    # -- routes -----------------------------------------------------------

    def do_OPTIONS(self) -> None:  # CORS preflight
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        def route() -> None:
            path = urlsplit(self.path).path.rstrip("/") or "/"
            if path == "/health":
                self._send_json(200, {"ok": True, "engine_version": engine_version()})
            elif path == "/example":
                self._send_json(200, json.loads(EXAMPLE_PROFILE.read_text(encoding="utf-8")))
            else:
                raise ApiError(404, "not_found", "Use POST /run, GET /example or GET /health.")

        self._dispatch(route)

    def do_POST(self) -> None:
        def route() -> None:
            url = urlsplit(self.path)
            if (url.path.rstrip("/") or "/") != "/run":
                raise ApiError(404, "not_found", "Use POST /run, GET /example or GET /health.")
            seed, rank_by, ai_assisted = parse_query(url.query)
            data = self._read_json_body()
            self._send_json(200, run_with_timeout(data, seed, rank_by, self.timeout_s, ai_assisted))

        self._dispatch(route)


def make_server(host: str = "127.0.0.1", port: int = 8787, timeout_s: float = DEFAULT_TIMEOUT_S,
                quiet: bool = False) -> ThreadingHTTPServer:
    handler = type("ConfiguredHandler", (Handler,), {"timeout_s": timeout_s, "quiet": quiet})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m api.server", description="Local HTTP API for the model engine.")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--host", default="127.0.0.1", help="default 127.0.0.1 (this machine only)")
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="seconds before a run returns 504")
    args = ap.parse_args(argv)
    server = make_server(args.host, args.port, args.timeout)
    print("Model API (engine %s) on http://%s:%d" % (engine_version(), args.host, server.server_address[1]), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
