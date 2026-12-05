# model_report

Turns the model's JSON output into one self-contained HTML tear sheet for the demo.

- One file out: inline CSS, inline JS, inline SVG. No CDN, no fonts to download, no network calls. It opens from disk with the wifi off.
- Python standard library only (3.8 or later). Nothing to install.
- Read only with respect to the engine: it never writes outside the output file you name.

## How to run it

All commands are run from the repo root.

**1. From the engine, in one step**

```
python3 model_report/make_report.py --run model/examples/tiny_account.json --seed 42
```

This shells out to `.venv/bin/python -m model run PROFILE --seed 42 --json`, reads the JSON it prints, and also reads the profile for the niche and the factor loadings. If the engine fails, the script prints the engine's last error line and stops.

**2. From a saved JSON file**

```
.venv/bin/python -m model run model/examples/tiny_account.json --seed 42 --json > /tmp/run.json
python3 model_report/make_report.py /tmp/run.json --profile model/examples/tiny_account.json
```

A saved run is kept in `examples/tiny_account_report.json` (model 0.2.0, seed 42), so the page can be rebuilt even when the engine is mid-change:

```
python3 model_report/make_report.py model_report/examples/tiny_account_report.json --profile model/examples/tiny_account.json
```

**3. From a pipe**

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
| `--python PATH` | `.venv/bin/python` if present | Interpreter used for `--run`. |
| `--profile PROFILE.json` | the `--run` profile | Profile to read the niche and factor loadings from. |
| `-o`, `--out FILE` | `model_report/report.html` | Where to write the page. |
| `--top N` | 2 | How many fan charts to draw (the first N feasible tickets). |
| `--free-y` | off | Give each fan chart its own dollar scale. By default they share one scale so the charts can be compared by eye. |
| `--title TEXT` | `Tear sheet: HANDLE` | Browser tab title. |

Exit code 0 on success, 2 on bad input (missing file, invalid JSON, a profile passed where the engine output was expected, or an engine failure).

## What is on the page

1. **Tear sheet header.** Handle, follower count, niche, then a strip with average views per post, follower tier, hours per week, month 1 target and the 30-day time budget. Factor bars follow when the input carries them.
2. **Trade tickets.** One row per product in the engine's rank order: product and segment, format, price, P(first sale), expected 30-day revenue, median, p10 to p90, key risk.
   - P(first sale) is green when a sale is more likely than not (50% or more) and red otherwise. The tick on its bar marks 50%.
   - The bar under p10 to p90 uses one dollar scale for the whole table, with a tick at the median.
   - Rows with a green edge are the ones charted below. Products the engine marks as not feasible are dimmed and tagged.
3. **Fan charts.** Cumulative revenue from day 0 to day 30 at p10 (red), p50 (white) and p90 (green), drawn as inline SVG. The row above each chart shows the day 30 values and doubles as the readout when you hover.
4. **Caveats and warnings** from the engine, printed at the bottom, because the ranges are the model's beliefs before launch and not results.

## Where the niche and the factors come from

The engine's output does not carry these yet, so the script looks in the report first and then in the profile.

**Niche:** the first of `niche`, `creator.niche`, `audience.niche` or `interests` (a list is joined with commas). If none is found the tile says so and the script prints a note.

**Factors:** the first of `factors`, `factor_loadings`, `factor_sheet` or `person_factors`, at the top level or under `creator`. Each score is 0 to 1. Any of these shapes works:

```json
{
  "factors": {
    "expertise_depth": 0.71,
    "credibility": {"score": 0.64, "low": 0.50, "high": 0.74,
                    "quotes": ["I train every new grad who lands on our unit."]},
    "demand_pull": {"median": 0.58, "spread": 0.12, "insufficient_evidence": true}
  }
}
```

or a list:

```json
{"factors": [{"name": "Reach", "score": 0.18, "p10": 0.15, "p90": 0.22}]}
```

- Score keys: `score`, `value`, `median`, `mean`, `loading`.
- Error bar: `low` and `high` (also `lo`/`hi`, `p10`/`p90`, `min`/`max`), a two item list under `range`, `ci`, `interval` or `error_bar`, or a plus or minus amount under `error`, `err`, `spread`, `std`, `sd`.
- Quotes: `quotes`, `evidence_quotes`, `evidence_quote`, `quote` or `evidence`. A factor with quotes can be clicked to show them.
- `insufficient_evidence: true` adds a "thin evidence" tag.

If there are no factors in the input, the factor block is left out and nothing else changes.

## On stage

- Type scales with the window width, so put the browser in full screen (the page is tuned for 1920 by 1080).
- Press `+` or `-` to change the text size, `0` to reset.
- Hover a fan chart, or click it and use the left and right arrow keys, to read any day. `Home` and `End` jump to day 0 and day 30.
- "Values as a table" under each chart opens the same numbers as text.
- The same input always produces the same file, byte for byte: there is no timestamp in the page.

## Files

| File | What it is |
|---|---|
| `make_report.py` | The generator. |
| `examples/tiny_account_report.json` | Saved engine output for `model/examples/tiny_account.json`, seed 42. |
| `report.html` | The generated page. Not tracked in git (see `.gitignore`); build it with any command above. |
