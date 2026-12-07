# firstdollar-engine

A Monte Carlo simulation engine that answers one question for a new creator: **if you launch this product, what is the chance you make your first sale in the next 30 days, and what could it earn?**

It ranks every product idea a creator could launch (guide, template, course, webinar, 1:1 call) by its chance of a first sale, anchored to Stan's *State of the Creator Economy 2026* data. Standalone Python, one dependency (numpy), about 0.2 seconds per run.

Built at HackAI Toronto x Stan (December 2026) as the engine behind [First Dollar](https://devpost.com/software/first-dollar), with Seif Otefa (platform) and Youseph El-Khouly (AI and voice). The full app lives at [seifotefa/firstdollar](https://github.com/seifotefa/firstdollar).

## What it does

- **Reach:** fits a lognormal to the creator's own organic post views (at least 10 posts), capping the spread so one viral post can't inflate the forecast. A launch is 6 promo posts at 60% of normal reach.
- **Base rate:** Stan's average monthly sales by follower tier ($89, $273, $666, $1,378) and $67 per sale, interpolated in log space and turned into purchases per impression. Typical reach uses a follower-to-views slope fitted on 120,357 YouTube channels (YouNiverse).
- **Multipliers:** price (elasticity 0.6, clipped to 0.5x to 1.5x), fit (shrunk toward the group mean, Smith and Winkler 2006), format demand, audience segment, purchasing power and warm network. The stack is clipped to 0.33x to 3x of the base rate.
- **Who you know:** direct outreach to contacts the creator can message, with rates from research on giving among friends (5% up to $39, 2.5% from $99, 2% for calls).
- **Uncertainty:** a Beta prior worth 5 pseudo-sales, and a creator multiplier H (lognormal, mean 1, sigma 1.6) shared by every product in a draw. 10,000 draws per product, Poisson sales over 30 days.
- **Ranking:** products that fit the creator's weekly hours first, then by chance of at least one sale. Within 2 points, expected revenue breaks the tie.
- **Checks:** a winner's-curse re-run of the top 2 on fresh random numbers, and a stability check over 1,000 perturbations of the uncertain parameters.
- **After launch:** compares real sales with what was expected given the real views, and returns too early, keep, next product or pivot.

## Results

- Reproduces Stan's average month in every follower tier within 0.7% (20,000 synthetic creators per tier). That calibration sets the level; it checks the wiring, not the predictions.
- Demo creator (about 2,000 Instagram followers): top pick at an 89% chance of a first sale, $367 expected first month, $75 typical. The pick held in 98.7% of 1,000 stability reruns.
- 163 parameters, each labelled with its source in [docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md). 327 tests.

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r model/requirements.txt
.venv/bin/python -m model run model/examples/tiny_account.json --seed 42
.venv/bin/python -m model run model/examples/marcus_banker_bb.json --seed 42 --json
.venv/bin/python -m model calibrate
.venv/bin/python -m pytest model/tests api/tests
```

HTTP API (for the app): `.venv/bin/python -m api.server --port 8787`, then `POST /run?seed=42` with a profile as the body. See [api/INTEGRATION.md](api/INTEGRATION.md).

Tear sheet: [model_report/](model_report/README.md) turns a run into one self-contained HTML page.

## Layout

| Folder | What's in it |
|---|---|
| `model/` | The engine: reach, conversion, simulation, ranking, stability, after launch. [model/README.md](model/README.md) has the full method. |
| `api/` | A small HTTP server around the engine. |
| `validation/` | Reach check against YouTube data, after-launch verdict study, robustness checks. |
| `model_report/` | HTML tear sheet generator. |
| `docs/` | Every parameter and its source. |

## Limits

- Nothing has been validated against real launches yet.
- Base rates come from Stan's public averages, so the engine fits the population, not one creator, until their own sales arrive.
- The outreach rates are borrowed from research on giving among friends, not measured for digital products.
- 88 of the 163 parameters are our own assumptions; only the reach slope is fitted to data.

The example profiles in `model/examples/` are fictional.
