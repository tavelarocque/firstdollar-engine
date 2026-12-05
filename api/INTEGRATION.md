# Calling the model from the platform

Start the API from the repo root. It listens on this machine only.

```
.venv/bin/python -m api.server --port 8787
```

| Call | What it does |
|---|---|
| `GET /health` | `{"ok": true, "engine_version": "0.7.0"}` |
| `GET /example` | A complete working profile (Marcus), to copy from. |
| `POST /run?seed=42&rank_by=p_sale` | Send a profile JSON as the body. You get back the engine's full output, the same document as `python -m model run PROFILE --json`. `seed` defaults to 42, so the same profile gives the same answer. `rank_by` is one of `p_sale` (default), `ev`, `ev_per_hour` or `sharpe`. |

**AI-assisted hours.** Add `ai_assisted=1` (or `true`) to `/run` to run the engine as `--ai-assisted` does: each product's writing and graphics hours are cut by the AI share, so more products fit the creator's time and `ticket.hours.ai_assisted` is true. What moves is the hours, which products fit the time budget (and so the order), and the stability check; for Marcus at seed 42 every chance of a sale and expected revenue is identical, and the top pick holds in 89.9% of stability runs instead of 55.3%. `ai_assisted=0`, `false` or no parameter gives the default run, unchanged. Any other value is a `400 bad_query`. The platform sends `ai_assisted=1` because step 4 builds the product with AI.

Copy-paste examples are in [client_example.sh](client_example.sh). Browser calls are allowed from any `localhost` or `127.0.0.1` port.

**What to send.** A profile in the shape described in [model/schema.md](../model/schema.md). This is the smallest profile that runs:

```json
{"constraints": {"hours_per_week": 6, "calls": true},
 "audience": {"followers": 800, "avg_views_per_post": 250},
 "candidate_products": [{"name": "Starter guide", "type": "download", "fit_score": 0.7}]}
```

**What comes back (200).** The main keys:

| Key | Meaning |
|---|---|
| `tickets` | One per candidate product, best first: price, revenue range, chance of a first sale, hours, and `fan_chart` data. |
| `tickets[].drivers` | Per ticket: the waterfall from the base conversion rate to the product's final rate (fit, format, price, segment and so on). |
| `stability` | How robust the ranking is: the chance #1 stays #1 when the experience assumptions are perturbed, the mean Kendall tau of the full ranking, and the single parameter that flips #1 most often. Null when the check is switched off. |
| `warnings` | Problems with the profile that did not stop the run (for example, a product with no target segment). Show these to the creator. |
| `missing_fields` | Fields the profile marked `"missing"` (data the creator doesn't have). The run still works and uses defaults for them. |
| `conversion_basis` | `prior_only` (no sales history yet) or `prior_and_own_sales`, with `conversion_note` as one display line. |
| `fit_spread` | How far apart the product fit scores are. If they are too close, the ranking rests mostly on format and price, and `fit_spread.warning` says so. |

Every other key (`best_pair`, `winners_curse`, `summary`, `calibration` and more) is described in the Output section of [model/schema.md](../model/schema.md).

**Errors.** Every error is JSON with `error` and `message`:

- `400 invalid_profile`: the engine cannot run on the profile. `problems` lists every problem at once, for example `"audience.followers is missing or null: fill it in"`. Fix them all and resend.
- `400 invalid_json` or `400 bad_query`: the body is not JSON, or `seed` or `rank_by` is invalid.
- `500 engine_error`: the engine crashed. The `message` says why.
- `504 engine_timeout`: a run took longer than 120 s (change it with `--timeout`). Normal runs take well under a second.

**Rendering the report page** from a saved output:

```
curl -s -X POST --data-binary @profile.json localhost:8787/run > output.json
python3 model_report/make_report.py output.json --profile profile.json -o report.html
```

The API is a thin wrapper around the engine and has no logic of its own, so engine updates take effect when you restart the server. Run its tests with `.venv/bin/python -m pytest api/tests`.
