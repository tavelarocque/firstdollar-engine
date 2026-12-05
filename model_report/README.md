# model_report

Turns the model's JSON output into one self-contained HTML tear sheet for the demo.

- One file out: inline CSS, inline JS, inline SVG. No CDN, no fonts to download, no network calls. It opens from disk with the wifi off.
- Python standard library only (3.8 or later). Nothing to install.
- Read only with respect to the engine: it never writes outside the output file you name.

## How to run it

All commands are run from the repo root.

**1. From the engine, in one step**

```
python3 model_report/make_report.py --run model/examples/marcus_banker_bb.json --seed 42
```

This shells out to `.venv/bin/python -m model run PROFILE --seed 42 --json`, reads the JSON it prints, and also reads the profile, because some of what the page shows is only in the profile (see "Where each piece comes from"). If the engine fails, the script prints the engine's last error line and stops.

**2. For the projector**

```
python3 model_report/make_report.py --run model/examples/marcus_banker_bb.json --seed 42 --present --ai-assisted
```

Same page, laid out as one screen per stop of the walkthrough. See "Presentation mode".

**3. From a saved JSON file**

```
.venv/bin/python -m model run model/examples/marcus_banker_bb.json --seed 42 --json > /tmp/run.json
python3 model_report/make_report.py /tmp/run.json --profile model/examples/marcus_banker_bb.json
```

A saved run is kept in `examples/tiny_account_report.json` (model 0.7.0, seed 42), so a page can be rebuilt even when the engine is mid-change:

```
python3 model_report/make_report.py model_report/examples/tiny_account_report.json --profile model/examples/tiny_account.json
```

**4. From a pipe**

```
.venv/bin/python -m model run model/examples/tiny_account.json --seed 42 --json | python3 model_report/make_report.py - --profile model/examples/tiny_account.json
```

Then open the result:

```
open model_report/report.html
```

## Options

| Option | Default | What it does |
|---|---|---|
| `REPORT.json` or `-` | | Saved engine output, or `-` to read it from stdin. |
| `--run PROFILE.json` | | Run the engine on this profile instead of reading a saved file. |
| `--seed N` | 42 | Seed passed to the engine with `--run`. |
| `--ai-assisted` | off | Passed to the engine with `--run`: it cuts the writing and graphics share of creation hours. The page then says so in a quiet line under the ticket table. |
| `--python PATH` | `.venv/bin/python` if present | Interpreter used for `--run`. |
| `--profile PROFILE.json` | the `--run` profile | Profile to read the display-only fields from. |
| `-o`, `--out FILE` | `model_report/report.html` | Where to write the page. |
| `--present` | off | Presentation mode: larger type, fewer secondary stats, one section per screen. |
| `--top N` | all | Show only the first N feasible products in the ticket table. The rest go in one row, for example "4 more considered:", with each one's chance of a first sale and "over budget" where it applies. Ruled-out products are still listed. |
| `--charts N` | 2 | How many fan charts to draw (the first N feasible tickets). |
| `--free-y` | off | Give each fan chart its own dollar scale. By default they share one scale so the charts can be compared by eye. |
| `--title TEXT` | `Tear sheet: HANDLE` | Browser tab title. |

Exit code 0 on success, 2 on bad input (missing file, invalid JSON, a profile passed where the engine output was expected, or an engine failure).

## What is on the page

Every piece below is drawn only when its data is in the input. A missing piece leaves no empty box and moves nothing else.

1. **Tear sheet header.**
   - The handle, or the name when there is no handle. Under it the name, the occupation and location when the profile gives them, and a small **"Fictional demo persona"** tag when the profile has `"fictional": true`. The profile's `note` is the hover text of the tag and is printed with the caveats at the bottom.
   - **Budget line**, for example "Budget 4 hrs/week, no calls", from `constraints.hours_per_week` and `constraints.calls`.
   - Follower count and niche.
   - A strip of secondary stats: average views per post, follower tier, month 1 target, 30-day time budget.
   - **Prior-only note.** "Conversion is prior-only until your first launch." Shown when the engine reports `conversion_basis: "prior_only"`. For engine output without that field, it is shown when every feasible ticket has `conversion.weight_on_own_data` equal to 0, and failing that when the profile has no `past_sales`.
   - **Calibration badge.** One line from the engine's `calibration` block: "Calibrated to Stan State of the Creator Economy 2026: within 2.2%". The figure is the largest gap between a tier's simulated and published mean (`ratio` furthest from 1). If the engine says a tier is outside its tolerance the badge turns red and reads "Not calibrated to Stan State of the Creator Economy 2026", naming the worst tier.
2. **The asset: audience.** Up to three cards, built from the creator's own platform aggregates.
   - **Views per post.** One dot per post on a log scale, in date order (in listed order when the posts carry no dates). Posts the engine left out of the reach fit are drawn hollow and the legend reads "sponsored: excluded from reach fit". The amber line is the median of the posts in the fit. Hover a dot, or click the chart and use the arrow keys, to read one post.
   - **Who follows.** Gender, age and top countries as thin horizontal bars (top 5 countries, top 3 in presentation mode).
   - **Retention and engagement.** One row per growth window, for example "30d kept 58% of new followers" with "+412 net of 710 new follows" under it (net followers over gross follows), then the organic share rate and comment rate as two small stats.
   - **No audience yet.** With 0 followers the section becomes "The asset: warm network", with two cards:
     - **Warm network.** The number of contacts the creator can message, the split into close contacts, acquaintances and other contacts with the engine's tie weights (2x, 0.5x, 1x) when the input gives a split, and the line "No audience yet: every sale here comes from people you already know."
     - **Purchase rate per contact, by price.** One row per product, cheapest first: the assumed rate at its price from the engine's `outreach_rates` (flat up to the low price and from the high price, log-linear between, the call rate for calls) and the expected sales from outreach. Without that schedule the rate is the product's warm-channel sales over the contacts.
   - With followers but no posts, the warm network card takes the place of the views-per-post card.
3. **Factor sheet.** One horizontal bar per factor, with the score, its error bar, and the first quote in small text under the bar ("+2 more" when there are several; hover for all of them). Hover the factor name for the one-line basis. The section is left out when `factors` is null or missing.
4. **Trade tickets.** One row per product in the engine's rank order: product and segment, format, price, P(first sale), expected 30-day revenue, **$ per hour**, median, p10 to p90, sales per 1,000 views (when the engine sends it), key risk.
   - Three groups, in this order: products that fit the time budget; then, under an "Over your time budget" line, products the engine flags as over budget; then, under "Considered and ruled out by the constraints", products the constraints rule out, greyed, with the engine's reason under "Why not".
   - The **$ per hour** column is tinted and set in large amber type, with a bar scaled to the best ticket. Under it are the hours of work, or for an over-budget product the engine's `budget_flag` in red, for example "needs 24 hrs, you have 16".
   - P(first sale) is green at 50% or more and red below. The tick on its bar marks 50%. A chance of 99.5% or more is printed as ">99%", never as 100%, and one below 0.5% as "<1%".
   - **When P(first sale) stops separating products.** If every product that fits the budget is at 95% or more (`P_CERTAIN` in the script), the column moves after revenue and $ per hour and is set small, and a quiet line under the table says to compare on expected revenue and $ per hour. A product below 95%, such as a course at 89%, keeps its large amber figure, so the one that differs still stands out.
   - **Sales per 1,000 views.** Implied purchases per 1,000 promotion impressions on a tiny log scale between two reference bounds, cold traffic (0.01) and a warm email list (186). The band is the span between them and the dot is the product. A value outside the bounds is printed in red with "outside the bounds". The column is left out when no ticket has the field.
   - **Warm vs social.** Under the expected revenue, a small bar splits each product's expected sales between the warm channel (people the creator messages, amber) and the social channel (the creator's posts), with the two numbers ("1.3 warm, 11 social"; in presentation mode just the warm share, "10% warm"). When one side is zero the bar is replaced by the channel's name, "warm network" or "social posts".
   - **Ideas label.** When the products carry a `source` (on the ticket, or on the matching `candidate_products[]` entry in the profile), a small label next to the title shows it as "Ideas: " and the source, whatever it is, for example "Ideas: Stanley (Stan AI)". A trailing date is dropped. If only some products have one, the label says how many.
   - **Ranking rule.** The engine's `ranking_rule` text is the hover text of the "ranked by" line.
   - The key risk column shows the engine's `key_risk` for each product, including a risk written into the profile's product.
   - **Hours note.** When the engine's hours assume AI-assisted writing (`assumptions.ai_assisted`, or `tickets[].hours.ai_assisted`), a quiet line under the table says so, with the cut from `assumptions.ai_writing_cut`.
   - **Notes under the table.** The engine's fit-spread warning (`fit_spread.warning`, `fit_spread.experience_warning`, and any `model_warnings`) as small amber notes directly under the table, each once. They also stay in the warnings at the bottom.
   - The bar under p10 to p90 uses one dollar scale for the whole table, with a tick at the median.
   - Rows with a green edge are the ones charted below.
5. **Why this product.** The drivers waterfall for the top feasible ticket, from `tickets[].drivers`: base rate, then one row per step with its multiplier, the rate after it and the engine's one-line reason, then the final rate.
   - Rates are shown as sales per 1,000 viewers of the promotion posts (the engine's per-viewer rate times 1,000).
   - The bar in each row runs from the rate before the step to the rate after it: green when the step raises the rate, red when it lowers it, a tick when it leaves it unchanged.
   - Steps are rendered in the order the engine sends them, whatever their keys, so a new step in the engine shows up without a change here.
   - Each reason is one line, cut with "..." when it is long. Hover it for the full text, or click the row to open it.
   - **Stability line.** When the engine sends a `stability` block, one line under the table: "#1 holds in 94% of 1,000 weight perturbations; most sensitive to: format demand weight", with the mean Kendall tau in small type. Its edge is green at 80% or more, amber from 50%, red below. Left out when the block is missing or has no share.
   - The check line under the table multiplies the base rate by every multiplier, on the unrounded values, and compares the result with the engine's final rate and with each running rate. It says "check passed" or, in red, what did not match.
   - The section is left out when the top ticket has no `drivers` block.
6. **Fan charts.** Cumulative revenue from day 0 to day 30 at p10 (red), p50 (white) and p90 (green), drawn as inline SVG. The row above each chart shows the day 30 values and doubles as the readout when you hover.
   - **Launch week.** When the engine sends a launch timeline, a small bar chart of expected sales per day for #1 sits under the fan charts, with a line such as "11 expected sales over 7 days, 40% of them on day 1". The cart-close day, when given, is amber and labelled "cart closes".
7. **Caveats and warnings** from the engine, with its reach, conversion and calibration notes, printed at the bottom, because the ranges are the model's beliefs before launch and not results.

## Presentation mode

`--present` is for the stage. The projector target is 1920 by 1080, browser in full screen.

- Larger base type.
- One section per screen, in walkthrough order. Each screen fills the window and the page snaps to it:
  1. Tear sheet: who, budget, the two notes, the audience panel.
  2. Factor sheet (only when the input has factors).
  3. Trade tickets.
  4. Why this product.
  5. Fan charts.
- Press `1` to `5` to jump to a screen, `n` for the next one and `p` for the previous one.
- Secondary detail is hidden so each screen fits: the occupation line, the stats strip under the header, the median column and the format column of the ticket table (the format becomes a tag under the product name), the factor range text, the detail text of the calibration badge, the source lines and the engine's reach note on the audience cards, the thesis lines and the "values as a table" toggles. Key risks are cut to two lines, the sales per 1,000 views unit is dropped from the check line, the launch chart sits beside its title, and waterfall steps that leave the rate unchanged shrink to one small row. Nothing is removed from the normal page.

The screens were checked at 1920 by 1080 with the Marcus profile (6 products in three groups, 11 waterfall steps, 8 factors, plus the stability line, the launch chart and the sales per 1,000 views column). Content ends at about 967 px on the tear sheet, 568 on the factor sheet, 1010 on the tickets, 958 on why this product and 1027 on the fan charts. A profile with 10 products fits the tickets screen with `--top 6` (962 px). A profile with many more products, or much longer names, can push a screen past one window; the page then simply scrolls.

## Where each piece comes from

The page reads the engine's output first and the profile second. The engine echoes some of the profile and not the rest, so run with `--run` or pass `--profile` to get everything.

| Piece | Read from | If it is not there |
|---|---|---|
| Handle, name, occupation, location | `creator` in the output, then the profile | The name stands in for a missing handle. |
| Fictional tag and note | `fictional` and `note` at the top level of the output or the profile | No tag. The engine does not echo these today, so they come from the profile. |
| Niche | the first of `niche`, `creator.niche`, `audience.niche` or `interests` (a list is joined with commas), output then profile | The tile says "not in the input". |
| Budget | `constraints.hours_per_week`, `constraints.calls` | The line is left out. Either field alone is enough. |
| Prior-only note | `conversion_basis`, then `tickets[].conversion.weight_on_own_data`, then the profile's `past_sales` | No note. |
| Calibration badge | `calibration` in the output | No badge. The source name in the badge is fixed text in the script (`CALIBRATION_SOURCE`). |
| Post dots | `audience.posts[]` in the profile: `views` (required), `date`, `label`, `sponsored`, `shares`, `comments` | No card. A row without a usable `views` number is skipped. |
| Which posts are hollow | `signals.reach.posts_excluded[]` in the output (matched on label, date and views) | Posts marked `sponsored: true` in the profile. |
| Median line | `signals.reach.post_fit.median` | The median of the posts that are not left out. |
| Gender, age, countries | `audience.gender`, `audience.age_bands` (or `age`), `audience.countries` (or `locations`) in the profile, each a list of `{label, share}` or a `{label: share}` map | That group is left out. With none of the three the card is left out. `locations` is titled "Top locations". |
| Retention | `signals.momentum.windows[]` (`days`, `net_followers`, `gross_follows`, `retention`) | Computed from `audience.growth[]` as net over gross. A window without gross follows is left out. |
| Share rate, comment rate | `signals.intent.share_rate`, `signals.intent.comment_rate` | Shares and comments over views, pooled over the posts that are not sponsored. No recency weighting in this fallback. |
| Source lines on the cards | `sources["audience.posts"]`, `sources["audience.growth"]` | The parent key, `sources["audience"]`. No line when that is missing too, or when the value is "missing". |
| Factors | `factors` in the output, then the profile (also `factor_loadings`, `factor_sheet`, `person_factors`, at the top level or under `creator`) | No factor sheet. |
| Ruled-out rows | tickets with `feasible: false`, reason from `key_risk` | No separator and no extra rows. |
| $ per hour | `tickets[].revenue_per_creator_hour`, `creator_hours`, `within_time_budget` | The column is left out when no ticket has it. |
| Warm network cards | `warm_network` in the output, then the profile: `reachable_contacts` (or `close_contacts` + `acquaintance_contacts`), `close_contacts`, `acquaintance_contacts` (no split shown when both are 0), `tie_multiplier`, `outreach_rates` (`up_to_low_price`, `from_high_price`, `call`, `low_price`, `high_price`), or an older flat `outreach_purchase_rate`. Shown instead of the audience panel when `audience.followers` is 0. | No warm cards. With 0 followers and no contacts the section is left out. |
| Warm vs social split | `tickets[].channels.warm_expected_sales`, `social_expected_sales` | No split. Left out when both are 0 or either is not a number. |
| Over-budget group | `tickets[].within_time_budget: false` on a feasible ticket, text from `budget_flag` | No "Over your time budget" line. |
| Notes under the table | `fit_spread.warning`, `fit_spread.experience_warning`, `model_warnings[]` | No note. |
| Stability line | `stability`: share from `p_top_unchanged` (0 to 1, or a percent), count from `runs`, tau from `mean_kendall_tau`, parameter from `most_flipping_parameter` (a string, or an object with `parameter`), else the `one_at_a_time[]` row with the highest `flip_share` above 0. Other spellings the script accepts are listed in `STABILITY_*_KEYS`. | No line. When #1 holds in every run and nothing flips it, the line ends "no single parameter flips it". |
| Launch week | `launch_timeline` (or `launch_week`, `launch`) at the top level or on a ticket: `days[]`, `expected_sales[]`, optional `cart_close_day` (or `cart_close: true` for the last day), optional `product` to name the ticket | No chart. Days and values that do not pair up, or are not numbers, leave the chart out. |
| Sales per 1,000 views | `tickets[].sanity` (or `sanity_band`, `plausibility`): `purchases_per_1000`, `cold_traffic`, `warm_email`; bounds may also come from a top-level `sanity_bounds` | Bounds default to 0.01 and 186. No column when no ticket has a value. |

`audience.languages` is not drawn.

## Factor shapes

The schema's shape is the main one:

```json
"factors": {
  "credibility": {
    "mean": 0.65, "sd": 0.15, "source": "judged",
    "basis": "Claims come with countable outcomes. None is verified by a third party yet.",
    "quotes": ["Four years in IB, closed six deals."],
    "insufficient_evidence": false
  }
}
```

`mean` is the bar, `mean` plus or minus `sd` is the error bar (the white line under the bar), the first of `quotes` is printed under the bar, `basis` is the hover text of the name, and `insufficient_evidence: true` adds a "thin evidence" tag. Factors are drawn in the order they appear.

These also work, so an earlier or simpler file still renders:

```json
{"factors": {"reach": 0.18,
             "demand_pull": {"score": 0.63, "quote": "People keep asking for my meal prep spreadsheet.", "sd": 0.12},
             "expertise_depth": [0.6, 0.7, 0.8, 0.7, 0.7]}}
```

```json
{"factors": [{"name": "Reach", "score": 0.18, "p10": 0.15, "p90": 0.22}]}
```

- Score keys: `score`, `value`, `median`, `mean`, `loading`.
- Samples: a bare list of numbers, or a list under `samples`, `scores` or `draws`. The bar shows the median and the error bar runs from the lowest to the highest sample.
- Error bar: `low` and `high` (also `lo`/`hi`, `p10`/`p90`, `min`/`max`), a two item list under `range`, `ci`, `interval` or `error_bar`, or a plus or minus amount under `error`, `err`, `spread`, `std`, `sd`. A stated range wins over a plus or minus amount, which wins over the range of the samples.
- Quotes: `quotes`, `evidence_quotes`, `evidence_quote`, `quote` or `evidence`, as one string or a list.
- A value that carries no score is skipped. Scores are clamped to 0 to 1.

## On stage

- Type scales with the window width, so put the browser in full screen.
- Press `+` or `-` to change the text size, `0` to reset.
- Hover a fan chart, or click it and use the left and right arrow keys, to read any day. `Home` and `End` jump to day 0 and day 30.
- "Values as a table" under each chart opens the same numbers as text (normal mode).
- The same input always produces the same file, byte for byte: there is no timestamp in the page.

## Files

| File | What it is |
|---|---|
| `make_report.py` | The generator. |
| `examples/tiny_account_report.json` | Saved engine output for `model/examples/tiny_account.json`, seed 42. |
| `report.html` | The generated page. Not tracked in git (see `.gitignore`); build it with any command above. |
