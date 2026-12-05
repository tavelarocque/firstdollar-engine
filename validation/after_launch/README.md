# Is the keep or pivot verdict right?

After a launch the engine reads the launch week's views and sales and says one of three things: keep the product, pivot to another, or too early to judge (`model/after_launch.py`). This folder checks that verdict against a known truth. It simulates launches where the true conversion rate is known, runs the engine's verdict on each simulated result, and compares the verdict with the decision the truth calls for. Nothing in `model/` or `api/` is changed.

The numbers below come from engine commit 461cc7c (model version 0.7.0), exported with `git archive` so that the after-launch edit then in progress in the working tree did not leak in. The whole run takes about 40 seconds at the engine's full draw count (10,000 draws per simulation, 100,000 posterior draws), so no reduction was needed.

```
.venv/bin/python validation/after_launch/run_after_launch.py
```

That one command exports the engine at HEAD to a temporary folder, runs everything and writes `results.json`. Rerun it after the engine's pending after-launch fix is committed; `--rev <commit>` tests another commit and `--working-tree` tests the working tree as it is. The script detects the fix (its option rows carry `reach_factor`) and then scores the truth under the fix's rules: continuing reaches the same audience again at `after_launch_repeat_reach`, and the launch's contacts have all been messaged.

## How a world is built

The template is `model/examples/marcus_after_launch_flop.json` (Marcus is fictional). The good-launch file is the same profile with 11 sales instead of 0; since the sales here are simulated, both give the same worlds. The launched product is The 4-Hour Banker Program at $39, which the engine predicts converts 0.0216% of views.

1. **Truth.** The engine's own prior is sampled once per world: a fit draw and a Beta conversion draw c for every candidate, and one creator multiplier H shared by all of them (sigma 1.6, mean 1). The launched product's true rate per view is c times H, exactly as the engine's sales formula uses it.
2. **Launch week.** Views are drawn log-uniform from 1,000 to 200,000, so small and large launches are both covered. Sales are Poisson(views times the true rate). The engine's `after_launch` then runs on that launch, at seed 42 as the app runs it.
3. **The right answer.** Each option's chance of a first sale in the next 30 days is computed with its conversion fixed at the true value (c times H, and outreach times the warm-channel multiplier). Reach and the Poisson step are still random. The options are the same ones the engine considers: continuing (no new build hours) and every alternative whose build fits the hours left. They are ranked with the engine's own rule: chance of a first sale, near ties within 2 points broken by expected revenue. Pivot is right when continuing does not come first.

Launch views are split into three bands, the tertiles of the range rounded: low (under 6,000), medium (6,000 to 35,000) and high (over 35,000).

**The template's own hours give no test.** At 4 hours a week the 30-day budget is 16 hours, the Banker Program's build takes 12, and the 4 hours left fit no other product. The verdict can only say keep or too early, and the truth is always keep: in 1,000 worlds it said keep 599 times, all right, and too early 401 times. So the main study uses 5 hours a week (8 hours left, two alternatives fit: the Meal Prep system and the Deal Week live session). This is the setup the API type test uses to reach a pivot. A third run at 10 hours a week (28 hours left, three alternatives fit) gives almost the same results as 5 hours.

## Results at 5 hours a week

In 1,000 worlds the truth calls for a pivot 21.4% of the time. The verdict said keep 274 times, pivot 325 times and too early 401 times.

| Launch views | Worlds | Too early | False pivot | Missed flop | Right, of all worlds | Right, when it decided | Always keep, when it decided |
|---|---|---|---|---|---|---|---|
| Low (under 6,000) | 344 | 100% | 0% | 0% | 0% | none decided | none decided |
| Medium (6,000 to 35,000) | 337 | 16.9% | 30.0% | 6.2% | 46.9% | 56.4% | 80.0% |
| High (over 35,000) | 319 | 0% | 38.9% | 2.2% | 58.9% | 58.9% | 77.4% |
| All | 1,000 | 40.1% | 22.5% | 2.8% | 34.6% | 57.8% | 78.6% |

The false pivot and missed flop rates are shares of all worlds in the band. A false pivot means the verdict said pivot and the truth said keep. A missed flop means it said keep and the truth said pivot.

**Too early works as designed.** The verdict waits until the launch carries 25% of the weight, which for this product is about 7,700 views: every launch under 7,647 views was too early and every launch over 7,755 was decided. That makes the whole low band too early. In those launches the truth called for a pivot 21% of the time, the same as overall, so waiting loses nothing it could have known.

**Keep is reliable, pivot is not.** When the verdict says keep it is right 90% of the time (246 of 274). When it says pivot it is wrong 69% of the time (225 of 325), and every pivot goes to the Meal Prep system. When it decides, it is right 57.8% of the time, while always saying keep would be right 78.6% of the time. More launch data does not fix this: the high-views band has the most false pivots.

**The cost of a wrong call is small on average.** Following the verdict gives up 1.2 points of true chance of a sale on average, against the option with the highest true chance; the median wrong pivot gives up 1.8 points and the worst 17.6. Half the wrong pivots (112 of 225) follow a launch with no sales.

**Why the pivots go wrong.** In the engine's own prior, the creator multiplier H carries 92% of the variance of the launched product's log true rate (variance 2.57 for H against 0.23 for the product's own conversion), and the products' own conversions are independent of each other (correlations within 0.02 of zero). So a weak launch is mostly evidence about the creator, and the creator goes with Marcus to the next product. The verdict attributes only 45% of the evidence to the creator (`after_launch_creator_share`) and the other 55% to the product. After a flop it marks the Banker Program down much further than the Meal Prep system, and the truth, where the same weak creator sells both, usually disagrees.

The creator share is a config value, so its effect can be checked without changing the engine:

| Creator share | Pivots | False pivot | Missed flop | Right, when it decided |
|---|---|---|---|---|
| 0.20 (low end of the engine's range) | 394 | 28.6% | 2.0% | 48.9% |
| 0.45 (engine default) | 325 | 22.5% | 2.8% | 57.8% |
| 0.55 (high end of the range) | 272 | 17.9% | 3.5% | 64.3% |
| 0.80 | 92 | 5.6% | 9.1% | 75.5% |
| 1.00 | 0 | 0% | 12.7% | 78.8% |

None of these values beats always keeping, and at a share of 1 the verdict never pivots. Under this prior the launched product's own conversion moves too little between products for one launch week to show which product is better; the 21% of worlds where a pivot is right are decided by margins (median 3.9 points) that the launch data cannot reveal. If the engine should pivot, its prior has to give products more of their own spread, or the creator share has to be read from the variance split above (about 0.9). Both are engine decisions, and nothing is changed here.

## Calibration of P(true rate at least predicted)

Each verdict reports the chance that the launched product's true rate is at least the predicted rate. The worlds are binned by that figure and compared with how often the true rate actually was at least the prediction (main study, all 1,000 worlds; the figure does not depend on the hours).

| Reported | Worlds | Mean reported | Actual share |
|---|---|---|---|
| 0.0 to 0.1 | 329 | 0.018 | 0.000 |
| 0.1 to 0.2 | 78 | 0.152 | 0.026 |
| 0.2 to 0.3 | 123 | 0.251 | 0.057 |
| 0.3 to 0.4 | 240 | 0.358 | 0.108 |
| 0.4 to 0.5 | 50 | 0.436 | 0.260 |
| 0.5 to 0.6 | 43 | 0.556 | 0.465 |
| 0.6 to 0.7 | 28 | 0.661 | 0.571 |
| 0.7 to 0.8 | 13 | 0.751 | 0.846 |
| 0.8 to 0.9 | 16 | 0.845 | 1.000 |
| 0.9 to 1.0 | 80 | 0.984 | 1.000 |

The figure is not well calibrated in the middle. Reported values from 0.1 to 0.4 come true a sixth to a third as often as stated (0.36 reported, 0.11 actual in the largest bin), and the top bins are slightly too cautious. On average it reports 0.30 and the actual share is 0.19 (Brier score 0.084). The cause is the same as above: the posterior behind the figure is a Beta for the product's conversion alone and leaves out the creator multiplier, whose median is well below 1 (0.28 at sigma 1.6). Most creators convert below the average prediction, and the figure does not know that.

What this does not cover: launches with direct-message sales (the committed engine counts every sale as coming from views; the pending fix adds `warm_sales`), other creators than Marcus, and more than one launched product.

## For the stage

"We simulated 1,000 launches where we knew the true conversion rate, and when our verdict gave an answer it was right 58% of the time: when it says keep going it is right 90% of the time, and it waits for about 7,700 views before judging at all. Its pivots are too eager, because most of what one launch reveals is about the creator rather than the product, and that is the next thing we are tuning."

If a judge asks for the baseline: always keeping would be right 79% of the time in the same worlds, and the average wrong call costs about one point of chance of a sale.
