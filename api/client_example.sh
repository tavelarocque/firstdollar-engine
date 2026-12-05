#!/bin/sh
# Start the server first:  .venv/bin/python -m api.server --port 8787
curl -s http://localhost:8787/example > profile.json
curl -s -X POST -H 'Content-Type: application/json' --data-binary @profile.json 'http://localhost:8787/run?seed=42' > output.json
