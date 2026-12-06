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

## Steps 4 and 5 from one response

Both screens can render from the `/run` response the platform already has; neither needs a second call. A full example is in [examples/marcus_response.json](examples/marcus_response.json): the exact `/run` output for [model/examples/marcus_banker_bb.json](../model/examples/marcus_banker_bb.json) at seed 42 with AI assistance off, which is what the API returns by default. A test (`api/tests/test_example_response.py`) fails if the file falls behind the engine. Use the #1 ticket, `tickets[0]`.

**Step 4, Build it.** `ticket.hours` says how much making the product takes. `parts` lists the pieces of work, each with `part` (for example `guide`), `hours`, `ai_cut` (the share AI assistance removes) and `hours_after_ai`. `creation_hours` is the one-off build time and `hours_per_sale` the time each sale costs afterwards (0 for a download, the call length for a 1:1 call). `ai_assisted` says whether the AI cut was applied; the API runs with it off, so `hours_after_ai` equals `hours` unless the engine is run with `--ai-assisted`. `basis` is `sourced` when the hours come from the format's sourced estimates and `judged` when the profile gave its own `setup_hours` or `weekly_hours`. Next to it, `ticket.within_time_budget` says whether the product fits the creator's time, and the top-level `hours_budget_30_days` is that time (hours per week x 4), so the screen can show "12 of your 16 hours". An over-budget product also carries a `budget_flag` sentence.

**Step 5, Launch week.** `ticket.launch` is the plan for the seven launch days: `days` (1 to 7) and `expected_sales` (the ticket's expected sales split across those days, front-loaded with about 40% on day 1 and 65% by day 3). `cart_close_day` is null from the API; it is 7 only when the engine is run with `--cart-close`. `ticket.fan_chart` is the 30-day outlook for the chart under the plan: `day` (0 to 30) with `p10`, `p25`, `p50`, `p75` and `p90` of cumulative revenue on each day.

**After the launch.** Once the creator has sold, add `past_sales` to the profile and run it again: `count` (sales made), `viewers` (the views that produced them) and `avg_price` (optional, the average price paid). The engine then weights the creator's own conversion against its prior, `conversion_basis` turns to `prior_and_own_sales`, and the ranking and chances update from real results. Sales to friends, family and other contacts messaged personally go in `warm_count`, with `warm_asked` (how many were asked): they update the direct outreach rate instead of counting as sales from views, so `viewers` may be 0 when every sale came that way.

## After launch: keep, pivot or next product

After a launch, add `launch_results` to the profile and call `/run` again. Each entry is one launched product: `product` (its exact name from `candidate_products`), `days` since launch (1 to 30), `views` (promo impressions), `sales`, and optionally the `price` charged, `warm_sent` (contacts messaged directly; all reachable contacts when left out) and `warm_sales` (how many of the sales came from those messages). An unknown product name or more sales than views is a `400 invalid_profile` like any other profile problem. Examples: [marcus_after_launch_good.json](../model/examples/marcus_after_launch_good.json) and [marcus_after_launch_flop.json](../model/examples/marcus_after_launch_flop.json).

The response then carries an `after_launch` block; without `launch_results` it is null and the rest of the response is unchanged. Show `after_launch.verdict` with `after_launch.reason`, a one-line explanation with the numbers. There are four verdicts. `pivot`: the launch did worse than predicted and another product that fits the remaining hours is ahead by more than 2 points of chance of a first sale. `next_product`: the launch sold as predicted and keeps selling on its own, and another product that fits is ahead by more than 2 points when launched to a fresh audience, so the creator's next hours go there. `keep`: continuing is best, too close to call, or nothing else fits. `too_early`: not enough data yet. On a pivot or next product, `switch_to` names the product to build next. On a pivot only, `pivot_brief` says what a new idea would need: `brief` is one line to show (hours left, a price ceiling for a 50% chance of a first sale, and what to change from the product that flopped), with the figures behind it alongside. Candidates added to the profile after a launch are scored with the launch evidence too, so a new idea can be checked by adding it and calling `/run` again. `launched[]` has the evidence for each launched product: what was observed against what was expected, the updated conversion rate with an 80% interval, how much the launch data counts (`weight_on_observed`), and the chance the product converts at least as well as predicted (with the creator's own level included, `posterior_with_creator`), and `creator_share`, how much of the launch's evidence is read as being about the creator rather than the product and so carries over to the other products. `continue` and `alternatives[]` give each option's chance of a first sale and expected revenue over the next 30 days, its build hours, and whether it fits `remaining_hours` (the creator's 30-day hours minus the launched product's build). Only products that fit can be recommended, and a pivot also needs the launch to show the product converts below prediction: a product that sells as predicted is never dropped, at most joined by a next product. Continuing counts the audience as having seen the offer (`reach_factor` 0.4) and gets no new sales from contacts already messaged; another product gets fresh reach and may ask those contacts again at half the first ask (`warm_factor`). `launched[].warm` has the direct outreach figures. With too little data the verdict is `too_early` and the reason says roughly how many more views to collect.

## Referral chain

To model friends passing the product on, add `referral` to `warm_network`: `{"enabled": true, "opted_in_contacts": 30}`, where the opted-in contacts are people who asked to hear about the launch (at most `reachable_contacts`). After launch week, add `referral_observed` next to it, one entry per hop with `hop` (1 is the creator's own messages), `sent`, `opened`, `bought` and `reshared`. Opened above sent, bought or reshared above opened, or hops that skip a number are a `400 invalid_profile`. Example: [marcus_referral.json](../model/examples/marcus_referral.json).

The response then carries a `referral` block; without it the block is null and nothing else changes. The chain never changes the ranking or any ticket. `r` is the branching factor, how many new openers each opener brings on average, with `r_interval`; below 1 the chain dies out, which is the usual case. `by_hop` gives, for each hop from 1 to 6, the expected recipients and buyers with their 10th and 90th percentiles, for the #1 product (or the launched one). Hop 1 buyers are already part of the ticket's warm sales, so `extra_buyers` counts only hop 2 onward. `drops_off_at_hop` is the first hop with fewer than one expected recipient, for a line such as "drops off at hop 4". `per_ticket` gives each product's chance of a first sale without and with the chain. With observed data, `observed` has the updated reshare and open probabilities (`mean`, `p10`, `p90`) and each observed hop's updated purchase rate.

## Errors

Every error is JSON with `error` and `message`:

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
