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
| `--what-if` | off | Run the engine 20 more times at build time (hours per week 1 to 10, AI drafting off and on, same seed and profile otherwise) and add the What if panel to "Why this product". Needs `--run`, or a saved file with `--profile`. |
| `--engine-root DIR` | the repo root | Folder the engine is run from with `--run` and `--what-if`, for example an exported commit, when the working tree's `model/` is mid-edit. |
| `--theme dark\|light` | dark with `--present`, light otherwise | Colour theme. Press `t` on the page to switch. Print is always light. |

Exit code 0 on success, 2 on bad input (missing file, invalid JSON, a profile passed where the engine output was expected, or an engine failure).

## How it looks

A quant research report: system sans for labels, a monospace stack with tabular figures for every number, numbers right-aligned in tables, and hierarchy carried by weight and size rather than colour.

- **Themes.** Colours are roles set as CSS custom properties at the top of the stylesheet, with a light and a dark set, each chosen step by step rather than inverted. Surfaces are `#ffffff` and `#191919`; text is `#191919` / `#666666` on light and `#efefef` / `#9c9c9c` on dark.
- **Series colours.** Four categorical slots in a fixed order, never cycled: light `#257de0`, `#f47230`, `#00b894`, `#f2a600`; dark `#338ced`, `#e76624`, `#00a888`, `#d28e05`. A single series is always slot 1 (blue). Where two series share a chart (organic and sponsored posts, social and warm sales), slot 2 (orange) is the second, and a legend names both.
- **Sequential.** One blue ramp of ten steps, one step per 10 points of probability, for the price and reach surface and its heatmap. On light, low is pale and high is dark. On dark, the same steps run the other way, so low values recede into the dark surface.
- **Up and down.** The waterfall uses blue for a step that raises the rate and orange for one that lowers it.
- **Status colours** are kept for warnings only, and always come with an icon and a label: a warning triangle for over budget, outside the bounds, prior-only, calibration off, a shaky ranking, a clipped multiplier and the model's notes; a cross for ruled out and a failed check. A passing check is plain text with a tick. Green and red are never used for data.
- **Marks.** 2px lines, thin bars with 4px rounded data ends standing on the baseline, a 2px surface-coloured gap between adjacent bars and segments, markers at least 8px across, no gradients or shadows. Gridlines and axes are thin and low-contrast, with few ticks and units in the axis titles. No chart has a border, and no chart has two y-axes.
- **Labels.** Text is always in the text colours, never in a series colour. Charts with two or more series have a legend; the fan charts are also labelled at their right edge, and the launch chart labels only its peak day and the cart-close day.
- **Fan bands.** On light, the p10 to p90 band is pale blue and the median a 2px blue line. On dark, the band is a clearly visible mid blue (`#3a6aa3`), the inner p25 to p75 band a darker step of the same hue (`#24538a`), and the median a 2px light line (`#cce3fd`) that stands out from both band and background.
- **Projector type.** In presentation mode no text is under 14 px at any window width, chart labels included (SVG text is sized for the scale each chart is drawn at). The root size never drops under 24 px, so the smallest text (0.6 rem) is at least 14.4 px. Where something would not fit at that size, secondary text is shortened or dropped, or the screen scrolls, rather than the type shrinking.
- **Hover.** The fan charts have a crosshair and a tooltip. Bars, table cells, waterfall rows, heatmap cells and launch days each have their own tooltip, on a hit area larger than the mark. The "values as a table" toggles stay.

## What is on the page

Every piece below is drawn only when its data is in the input. A missing piece leaves no empty box and moves nothing else.

1. **Tear sheet header.**
   - The handle, or the name when there is no handle. Under it the name, the occupation and location when the profile gives them, and a small **"Fictional demo persona"** tag when the profile has `"fictional": true`. The profile's `note` is the hover text of the tag and is printed with the caveats at the bottom.
   - **Budget line**, for example "Budget 4 hrs/week, no calls", from `constraints.hours_per_week` and `constraints.calls`.
   - Follower count and niche.
   - A strip of secondary stats: average views per post, follower tier, month 1 target, 30-day time budget.
   - **Prior-only note.** "Conversion is prior-only until your first launch." Shown when the engine reports `conversion_basis: "prior_only"`. For engine output without that field, it is shown when every feasible ticket has `conversion.weight_on_own_data` equal to 0, and failing that when the profile has no `past_sales`.
   - **Calibration badge.** One line from the engine's `calibration` block: "Calibrated to Stan State of the Creator Economy 2026: within 2.2%". The figure is the largest gap between a tier's simulated and published mean (`ratio` furthest from 1). If the engine says a tier is outside its tolerance the badge gets a warning mark and reads "Not calibrated to Stan State of the Creator Economy 2026", naming the worst tier.
2. **The asset: audience.** Up to three cards, built from the creator's own platform aggregates.
   - **Views per post.** One dot per post on a log scale, in date order (in listed order when the posts carry no dates). Posts the engine left out of the reach fit are drawn as hollow orange rings and the legend reads "sponsored: excluded from reach fit". The dashed line is the median of the posts in the fit. Hover a dot, or click the chart and use the arrow keys, to read one post.
   - **Who follows.** Gender, age and top countries as thin horizontal bars (top 5 countries, top 3 in presentation mode).
   - **Retention and engagement.** One row per growth window, for example "30d kept 58% of new followers" with "+412 net of 710 new follows" under it (net followers over gross follows), then the organic share rate and comment rate as two small stats.
   - **No audience yet.** With 0 followers the section becomes "The asset: warm network", with two cards:
     - **Warm network.** The number of contacts the creator can message, the split into close contacts, acquaintances and other contacts with the engine's tie weights (2x, 0.5x, 1x) when the input gives a split, and the line "No audience yet: every sale here comes from people you already know."
     - **Purchase rate per contact, by price.** One row per product, cheapest first: the assumed rate at its price from the engine's `outreach_rates` (flat up to the low price and from the high price, log-linear between, the call rate for calls) and the expected sales from outreach. Without that schedule the rate is the product's warm-channel sales over the contacts.
   - With followers but no posts, the warm network card takes the place of the views-per-post card.
3. **Factor sheet.** One horizontal bar per factor, with the score, its error bar, and the first quote in small text under the bar ("+2 more" when there are several; hover for all of them). Hover the factor name for the one-line basis. The section is left out when `factors` is null or missing.
4. **Trade tickets.** One row per product in the engine's rank order: product and segment, format, price, P(first sale), expected 30-day revenue, **$ per hour**, median, p10 to p90, sales per 1,000 views (when the engine sends it), key risk.
   - Three groups, in this order: products that fit the time budget; then, under an "Over your time budget" line, products the engine flags as over budget; then, under "Considered and ruled out by the constraints", products the constraints rule out, greyed, with the engine's reason under "Why not".
   - The **$ per hour** column is tinted and set in large bold type, with a bar scaled to the best ticket. Under it are the hours of work, or for an over-budget product the engine's `budget_flag` with a warning mark, for example "needs 24 hrs, you have 16".
   - P(first sale) is a figure and a blue bar; the tick on the bar marks 50%. A chance of 99.5% or more is printed as ">99%", never as 100%, and one below 0.5% as "<1%".
   - **When P(first sale) stops separating products.** If every product that fits the budget is at 95% or more (`P_CERTAIN` in the script), the column moves after revenue and $ per hour and is set small, and a quiet line under the table says to compare on expected revenue and $ per hour. A product below 95%, such as a course at 89%, keeps its large figure, so the one that differs still stands out.
   - **Sales per 1,000 views.** Implied purchases per 1,000 promotion impressions on a tiny log scale between two reference bounds, cold traffic (0.01) and a warm email list (186). The band is the span between them and the dot is the product. A value outside the bounds gets a warning mark and "outside the bounds". The column is left out when no ticket has the field.
   - **Warm vs social.** Under the expected revenue, a small bar splits each product's expected sales between the social channel (the creator's posts, blue) and the warm channel (people the creator messages, orange), with a legend under the table and the two numbers ("1.3 warm, 11 social"; in presentation mode just the warm share, "10% warm"). When one side is zero the bar is replaced by the channel's name, "warm network" or "social posts".
   - **Ideas label.** When the products carry a `source` (on the ticket, or on the matching `candidate_products[]` entry in the profile), a small label next to the title shows it as "Ideas: " and the source, whatever it is, for example "Ideas: Stanley (Stan AI)". A trailing date is dropped. If only some products have one, the label says how many.
   - **Ranking rule.** The engine's `ranking_rule` text is the hover text of the "ranked by" line.
   - **Key risk** shows only risks specific to the product: a risk written into the profile's product (`key_risk_source: "product"`, for example a compliance note), being over the time budget ("Over budget: needs 23 h, 16 h available", from the engine's key risk or its `budget_flag`), and for a ruled-out product the reason. A long risk is cut to its first clause so it fits in two lines, never with "..."; hover it for the full text. A product with none says "No specific risk". The engine's generic caveats (the estimate is platform prior, more likely than not to sell nothing) are the same for every product, so they are not repeated per row: one quiet line under the table says how much of each conversion estimate is platform prior, for example "Every conversion estimate is 100% platform prior: there is no own sales data yet, so the ranges are wide." or, with a little own data, "Own sales data carries at most 4% of the weight in any conversion estimate".
   - **Hours note.** When the engine's hours assume AI-assisted writing (`assumptions.ai_assisted`, or `tickets[].hours.ai_assisted`), a quiet line under the table says so, with the cut from `assumptions.ai_writing_cut`.
   - **Notes under the table.** The engine's fit-spread warning (`fit_spread.warning`, `fit_spread.experience_warning`, and any `model_warnings`) as notes with a warning mark directly under the table, each once. They also stay in the warnings at the bottom.
   - The bar under p10 to p90 uses one dollar scale for the whole table, with a tick at the median.
   - Rows with a dark edge on the rank are the ones charted below.
5. **Why this product.** The drivers waterfall for the top feasible ticket, from `tickets[].drivers`: base rate, then one row per step with its multiplier, the rate after it and the engine's one-line reason, then the final rate.
   - Rates are shown as **sales per 1,000 promo views** (the engine's rate per promotion impression times 1,000). The unit is printed under the base and final rate and in the "Rate after" column header.
   - **No audience yet.** The engine's rate stays per promo impression even with 0 followers, so those figures keep that unit (the strip says the same multipliers scale the warm-network rate). A third tile gives the warm channel in its own unit: the #1 product's expected warm-network sales per 100 contacts the creator can message (warm sales over contacts).
   - A horizontal waterfall from the base rate to the final rate. The bar in each row runs from the rate before the step to the rate after it: blue when the step raises the rate, orange when it lowers it, a tick when it leaves it unchanged. A thin line joins the rows at the running rate, and a legend sits in the column header.
   - Steps are rendered in the order the engine sends them, whatever their keys, so a new step in the engine shows up without a change here.
   - Each reason is one line, cut with "..." when it is long. Hover it for the full text, or click the row to open it.
   - **Stability line.** When the engine sends a `stability` block, one line under the table: "#1 holds in 94% of 1,000 weight perturbations; most sensitive to: format demand weight", with the mean Kendall tau in small type. Below 80% it gets a warning mark. Left out when the block is missing or has no share.
   - The check line under the table multiplies the base rate by every multiplier, on the unrounded values, and compares the result with the engine's final rate and with each running rate. It says "check passed" or, with a cross, what did not match.
   - The section is left out when the top ticket has no `drivers` block.
   - **What if** (only with `--what-if`). A panel beside the waterfall with a slider for hours per week (1 to 10, starting at the profile's value) and an "AI drafting" switch (starting at the setting the build used). See "What if".
6. **Price and reach.** P(first sale) for the #1 product over a grid of prices and reach levels, everything else held fixed, from the engine's `surface` block. Only P(first sale) is drawn: the block's expected revenue grid is not read.
   - **3D surface** (the default view): a wireframe mesh projected by the script, with faces shaded by height on the sequential blue ramp, the floor and back walls gridded, price and reach axes on the two near edges and a "P(first sale)" axis from 0% to 100%. Drag to rotate; the tilt is clamped so the view never turns upside down or flat. "Reset view" goes back to the default angle. The arrow keys also rotate it. Hover for the price, reach and P(first sale) at the nearest grid point.
   - **You are here.** A dot with a dashed drop to the floor at the product's own price and 1x reach. Its label is a solid pill (surface fill, 1px border, text colour) reading "You are here" over "$39, 1x reach, 88%", joined to the dot by a short leader. The pill is placed off the mesh: at every redraw it takes the free spot nearest the dot that clears the box (floor, walls and surface) and the axis labels by 10 units, so it never covers cells or gridlines, at any angle and in both themes; the view box keeps a free column on the right for this. In the heatmap the pill sits in a band above the cells, over the dot's column. The dot's height, its label and the figures beside the chart are the ticket's own (`tickets[0].p_at_least_one_sale` and `revenue.mean`), not the grid's.
   - **Heatmap** and **Table** buttons show the same grid flat (cells with 2px gaps, a tooltip per cell) and as numbers, for a projector, for print and for colour-blind readers. In print all three views are shown.
   - Caption: "Chance of a first sale across price and reach. Everything else held fixed." A side panel has the ramp legend, the hover readout and a note on what reach scales (promotion impressions, or for a creator with no audience the warm contacts).
7. **Fan charts.** Cumulative revenue from day 0 to day 30: a light blue band from p10 to p90 and a 2px median line, labelled at the right edge ("P90 $1,092", "P50 $156", "P10 $0"). When the engine also sends `p25` and `p75` in `fan_chart`, a darker inner band of the same hue is drawn, with its own legend item and table columns; the engine sends only p10, p50 and p90 there today (its `revenue` block has p25 and p75, but the fan series do not), and a small note under each chart says so.
   - **No fan to draw.** When p90 stays at $0 for the whole horizon, the chart is replaced by one line: "No sales in at least 90% of simulated launches." The row above each chart shows the day 30 values and doubles as the readout when you hover, with a crosshair and a tooltip.
   - **Launch week.** When the engine sends a launch timeline, a small bar chart of expected sales per day for #1 sits under the fan charts, with a line such as "11 expected sales over 7 days, 40% of them on day 1". Only the peak day and the cart-close day carry a number; hover any day, or open "Values as a table".
8. **Sharing chain** (only when the engine sends a `referral` block with at least one usable `by_hop` entry). How far the top product travels when people pass it on, from `referral`: `r`, `r_interval`, `by_hop` (`hop`, `recipients`, `buyers`, `recipients_p10`, `recipients_p90`, `buyers_p10`, `buyers_p90`; a bare `p10` and `p90` are read as the people range), `extra_buyers`, `per_ticket` (`name`, `p_first_sale_without`, `p_first_sale_with`), `drops_off_at_hop`, `observed` (optional: `reshare_p` and `open_rate` as `mean`, `p10`, `p90`, and `by_hop` with `hop`, `sent`, `opened`, `bought`, `reshared`) and `assumptions`.
   - **Label.** A boxed line under the title: "Model estimate.", plus "Observed counts are from a fictional launch." when the block has observed hops.
   - **r in words.** "Each sharer leads to about 0.22 new sharers, so the chain fades. Range 0.11 to 0.35." Above 1 the chain keeps growing. With observed hops, a smaller line gives the open and reshare rates the engine estimates after them, with their p10 to p90.
   - **Tiles.** P(first sale) without and with sharing for the top ticket, with one decimal so a small lift shows (88.2% and 89.3% for Marcus) (the first ticket, matched by name in `per_ticket`; left out when it is not there), and the extra buyers from sharing.
   - **Drop-off chart.** One row per hop: people reached as a blue bar and buyers as a thin dark bar on the same scale, each with its p10 to p90 as a thin line with end caps, and the numbers with their ranges (whole counts, as the engine simulates them). A range that is a single value, such as hop 1's fixed 30 recipients, is not drawn. Under each hop with observed counts, a smaller "Observed" row shows what actually happened: people sent as an orange bar, buyers as a thin dark bar, the sent and bought counts, and the opened and reshared counts under the label. The hop in `drops_off_at_hop` is tagged "drops off" and named above the chart; later hops are greyed.
   - The assumptions are listed on the normal page and left out in presentation mode. A missing or malformed block leaves the panel out.
9. **After launch** (only when the engine's `after_launch` block is not null, that is when the profile has `launch_results`).
   - **Verdict.** A large badge, KEEP (green, a check), PIVOT (amber, an arrow, with the product to switch to), TOO EARLY (grey, a clock) or NEXT PRODUCT (green-blue, a circled plus), next to the engine's `reason`. Its decision sentence ("Keep going with ...", "Switching to ...", "Too early to judge ...") is set in bold and what happened in the launch week sits under it in smaller type.
   - **Next product** (`verdict: next_product`: the launched product sold about as predicted and keeps selling, and the next hours go into launching `switch_to`). The bold line is "It worked. Next: <switch_to>" ("It worked." without a `switch_to`), with the engine's whole `reason` under it. In the next 30 days table the launched product is tagged "keeps selling" and `switch_to` "launch next". The engine sends it for the good launch with `--ai-assisted` (engine 13f2c31): the launched product keeps selling at 81% and the Meal Prep system is launched next at 97%.
   - **Next idea.** When the verdict is PIVOT and the engine sends `pivot_brief`, a card under the verdict with the brief. On the normal page three facts follow it: the build hours left, the highest price that keeps a 50% chance of a first sale, and the format, price and audience to change at least one of. In presentation mode the card shows the brief alone at full width, since the facts repeat it.
   - **Launch week.** For each launched product, predicted against observed sales from posts as two bars on one scale (predicted grey, observed blue), and from messages too when the engine sends the warm counts. Under it the conversion rate in sales per 1,000 promo views: the 80% interval after launch as a band with the posterior mean as a dot, and the predicted rate as a vertical line, with the chance that the rate is at least the prediction and the weight the launch data carries.
   - **Next 30 days.** Continuing the launched product against the top 4 alternatives (the product to switch to is always shown), each with P(first sale) and expected revenue over the next 30 days. The product to switch to has a blue edge and a "switch to" tag; alternatives whose build does not fit the hours left say "needs 5 h" with a warning mark, and products the constraints rule out are greyed. The hours left are in the title line.
   - The engine's assumptions are listed under the screen on the normal page and left out in presentation mode.
10. **Caveats and warnings** from the engine, with its reach, conversion and calibration notes, printed at the bottom, because the ranges are the model's beliefs before launch and not results. With an After launch section the strip says that only that section uses results.

## Presentation mode

`--present` is for the stage. The projector target is 1920 by 1080, browser in full screen, but a laptop mirrored to a projector (1440 by 900, 1280 by 800) works too: type keeps its 14 px floor and a screen that no longer fits scrolls.

- Larger base type.
- One section per screen, in walkthrough order. Each screen fills the window and the page snaps to it:
  1. Tear sheet: who, budget, the two notes, the audience panel.
  2. Factor sheet (only when the input has factors). With 8 factors or fewer it is scaled up to fill the screen: larger names, scores and quotes, thicker bars and error bars.
  3. Trade tickets.
  4. Why this product.
  5. Price and reach (only when the engine sends a surface): the 3D view at a fixed angle.
  6. Fan charts.
  7. Sharing chain (only with a `referral` block).
  8. After launch (only with an `after_launch` block).
- Press `1` to `8` (as many as there are screens) to jump to a screen, `n` for the next one and `p` for the previous one.
- Secondary detail is hidden so each screen fits: the occupation line, the stats strip under the header, the median column and the format column of the ticket table (the format becomes a tag under the product name), the factor range text, the detail text of the calibration badge, the source lines and the engine's reach note on the audience cards, the thesis lines and the "values as a table" toggles. The sales per 1,000 views unit is dropped from the check line (it stays on the rate tiles and the column header), the launch chart sits beside its title, and waterfall steps that leave the rate unchanged shrink to one small row. Nothing is removed from the normal page.
- Under 1800 px wide (a laptop) the root size stays at 24 px and the layout changes instead of the type: the two fan charts stack in one column (at most 46 rem wide), the post chart takes the full width (at most 36 rem), the 3D view and heatmap take the full width with their side panel below, the sales per 1,000 views column of the ticket table is hidden and the table and waterfall get tighter padding and shorter bars. Waterfall reasons stay on one line with an ellipsis; click a row to read the whole reason.

The screens were checked at 1920 by 1080, in both themes, with the Marcus profile (6 products in three groups, 11 waterfall steps, 8 factors, plus the stability line, the launch chart, the sales per 1,000 views column and the surface). Content ends at about 944 px on the tear sheet, 1007 on the factor sheet, 1045 on the tickets, 1014 on why this product, 906 on price and reach (968 with the heatmap view) and 998 on the fan charts. A profile with 10 products fits the tickets screen with `--top 6` (1026 px). The zero-audience and tiny-account profiles end at 1006 px or less on every screen. A profile with many more products, or much longer names, can push a screen past one window; the page then simply scrolls. The After launch screens for Marcus (engine 13f2c31) end at about 805 px with KEEP (the good and the flop launch at 4 hours a week, where no other product fits), 926 with NEXT PRODUCT (the good launch with `--ai-assisted`) and 1053 with PIVOT and its next-idea card (the flop with `--ai-assisted`); at 1440 and 1280 the PIVOT screen scrolls. The sharing chain for `marcus_referral.json` with `--ai-assisted` (engine d07fad8, with its two observed hops) ends at about 1013 px.

On a laptop the same screens are taller than the window and scroll. At 1440 by 900, Marcus ends at about 1567 px on the tear sheet, 990 on the factor sheet, 1000 on the tickets, 1054 on why this product, 1201 on price and reach and 1813 on the fan charts; zero audience at 1132, 834, 1047, 1201 and 1813. At 1280 by 800, Marcus ends at 1567, 1160, 1145, 1055, 1132 and 1813; zero audience at 1132, 864, 1048, 1132 and 1813. Nothing overflows sideways at either width.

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
| Price and reach | `surface`: `x` and `y` (`label`, `values`, both increasing and above 0), `p_sale` (rows are y, columns are x), `current` (`x`, `y`, used only to place the dot), `product`, `axis`, `draws_per_point`. `expected` and the current point's `p_sale`, `expected` and `expected_se` are not read; the dot's figures come from the ticket. | No section and no screen. A grid that does not match its axes, or axes that are not positive and increasing, leave it out. A current point outside the grid draws the surface without the dot. |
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

`mean` is the bar, `mean` plus or minus `sd` is the error bar (the line under the bar), the first of `quotes` is printed under the bar, `basis` is the hover text of the name, and `insufficient_evidence: true` adds a "thin evidence" tag. Factors are drawn in the order they appear.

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

## What if

Built with `--what-if`, for example:

```
python3 model_report/make_report.py --run model/examples/marcus_banker_bb.json --seed 42 --present --ai-assisted --what-if
```

- **Build time.** The engine runs once per setting: hours per week 1 to 10 (plus the profile's own value if it is not a whole number in that range), each with AI drafting off and on, 20 runs for Marcus, same seed and the same profile otherwise. Only what the panel needs is embedded per run: ranked product names, P(first sale), expected revenue, creator hours, the within-budget flag and the stability share. The page makes no network calls and the result is the same every time.
- **Default.** The panel opens at the build settings and shows exactly the numbers of the main page, because that position uses the main run itself. For Marcus (4 h a week, AI on) that is The 4-Hour Banker Program at 88.2%, $580, and "#1 holds in 89.9% of 1,000 weight perturbations". If the engine's own run at those settings differs from the main run, the script prints a note.
- **Controls.** The slider and the switch are native, labelled and reachable with Tab: arrow keys, Home and End move the slider, Space or Enter flips the switch. "Back to the build settings" appears once something has changed.
- **On change.** The ranking reorders with a short slide (no animation when the system asks for reduced motion), the #1 card updates, products over the hours budget show "needs X h", and one line explains the change, for example "At 2 hours a week without AI drafting, The 4-Hour Banker Program (12 h) no longer fits; 45-Minute Family Meal Prep system moves to #1." The result area is announced to screen readers.
- **Left side.** The title, rate tiles and waterfall always describe the build settings. While the panel shows other settings they are dimmed, and a note under the panel says so.
- **On stage.** The panel sits to the right of the waterfall; to make room, the waterfall's Reason column is hidden in presentation mode (click a row for the reason on the normal page). Under 1800 px wide in presentation mode, and under 1100 px on the normal page, the panel goes under the waterfall. At 1920 by 1080 the screen ends at about 1061 px at both 4 h and 2 h.

## On stage

- Type scales with the window width, so put the browser in full screen.
- Press `+` or `-` to change the text size, `0` to reset, `t` to switch between the light and dark theme.
- Drag the 3D surface to rotate it; "Reset view" puts it back.
- Hover a fan chart, or click it and use the left and right arrow keys, to read any day. `Home` and `End` jump to day 0 and day 30.
- "Values as a table" under each chart opens the same numbers as text (normal mode).
- The same input always produces the same file, byte for byte: there is no timestamp in the page.

## Files

| File | What it is |
|---|---|
| `make_report.py` | The generator. |
| `examples/tiny_account_report.json` | Saved engine output for `model/examples/tiny_account.json`, seed 42. |
| `report.html` | The generated page. Not tracked in git (see `.gitignore`); build it with any command above. |
