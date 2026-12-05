# Is the after-launch verdict right?

After a launch the engine reads the launch week's views and sales and gives one of four verdicts (`model/after_launch.py`):

- **keep**: keep promoting the launched product;
- **pivot**: the product underperformed; switch to another candidate;
- **next_product**: the product sells as predicted, but the next hours do more launching another candidate to a fresh audience;
- **too_early**: not enough data to judge.

This folder checks the verdict against a known truth. It simulates launches where the true conversion rate is known, runs the engine's verdict on each simulated result, and compares the verdict with the answer the truth calls for. Nothing in `model/` or `api/` is changed.

**What this tests, and what it does not.** Every world is drawn from the engine's own prior. That checks internal consistency: whether the verdict draws the right conclusion when the world behaves the way the model assumes. It says nothing about real-world accuracy. If the model's assumptions are wrong, for example about how much creators differ or how much a repeat promotion reaches, this study cannot see it. Real launches are the only test of that.

The numbers below come from engine commit 13f2c31 (model version 0.7.0), exported with `git archive` so that nothing uncommitted leaks in. The whole run takes about 100 seconds at the engine's full draw count (10,000 draws per simulation, 100,000 posterior draws), so no reduction was needed.

```
.venv/bin/python validation/after_launch/run_after_launch.py
```

That one command exports the engine at HEAD to a temporary folder, runs everything and writes `results.json`. `--rev <commit>` tests another commit and `--working-tree` tests the working tree as it is. The committed `results.json` was written with `--rev 13f2c31`; a second run gives the same numbers, only the run time differs.

## How a world is built

The template is `model/examples/marcus_after_launch_flop.json` (Marcus is fictional). The good-launch file is the same profile with 11 sales instead of 0; since the sales here are simulated, both give the same worlds. The launched product is The 4-Hour Banker Program at $39.

1. **Truth.** The engine's own prior is sampled once per world: a fit draw and a Beta conversion draw c for every candidate, and one creator multiplier H shared by all of them (sigma 1.6, mean 1). The launched product's true rate per view is c times H, as in the engine's sales formula.
2. **Launch week.** Views are drawn log-uniform from 1,000 to 200,000, so small and large launches are both covered. Sales are Poisson(views times the true rate). The engine's `after_launch` then runs on that launch, at seed 42 as the app runs it.
3. **The right answer.** Each option's chance of a first sale in the next 30 days is computed with its conversion fixed at the true value. Reach and the Poisson step are still random. The 30-day setup follows the engine's: continuing reaches the same audience again at 0.4 of the promotion impressions and gets no new sales from contacts already messaged; another product gets fresh reach and may ask those contacts again at half the first ask. The options are ranked with the engine's own rule (chance of a first sale, near ties within 2 points broken by expected revenue), among the products whose build fits the hours left. The truth is **keep** when continuing comes first. When another product comes first, the truth is **pivot** if the launched product's true rate is below the engine's prediction, and **next_product** if it is at or above it.

Launch views are split into three bands, the tertiles of the range rounded: low (under 6,000), medium (6,000 to 35,000) and high (over 35,000).

**The template's own hours give no test.** At 4 hours a week the 30-day budget is 16 hours, the Banker Program's build takes 12, and the 4 hours left fit no other product, so keep is the only possible answer. In 1,000 worlds the verdict said keep 599 times, all right, and too early 401 times. The main study uses 5 hours a week (8 hours left; the Meal Prep system and the Deal Week live session fit), the same setup the API type test uses. A run at 10 hours a week (28 hours left) is reported below.

## Results at 5 hours a week

Rows are the truth, columns the verdict, 1,000 worlds.

| Truth \ Verdict | keep | next_product | pivot | too_early | Worlds |
|---|---|---|---|---|---|
| keep | **6** | 11 | 0 | 10 | 27 |
| next_product | 14 | **74** | 5 | 71 | 164 |
| pivot | 0 | 64 | **425** | 320 | 809 |
| All | 20 | 149 | 430 | 401 | 1,000 |

**When it decides, it is right 84.3% of the time** (505 of the 599 worlds where it gave a verdict).

**Its pivots are almost always right: 425 of 430 (98.8%).** The other 5 were launches that in truth sold at or above prediction, where the right call was next_product; the advice to move on was still right.

**No world that should have been kept was pivoted.** Of the 17 decided worlds where keeping was right, it kept 6 and said next_product for 11.

**It is too early in 40.1% of worlds.** It waits until the launch carries 25% of the weight, which for this product is about 7,700 views: every launch under 7,647 views was too early and every launch over 7,755 was decided. That makes the whole low band too early.

**The main error is caution about calling a flop.** In 64 worlds it said next_product where the truth was pivot: the product did underperform, but mildly (median true rate 64% of the prediction, median 19,279 views and 3 sales), and one week of data could not put the rate below the 80% interval the pivot rule asks for. In both cases the creator's next hours go to another product, so the cost is the missing pivot brief, not a wrong direction. Following the verdict gives up 0.45 points of true chance of a sale on average against the best option (median 0, worst 17.1).

By launch size, accuracy when it decides is 78.6% for medium launches (280 decided of 337) and 89.3% for high launches (all 319 decided).

### Against naive rules

Under these mechanics keeping is rarely right: continuing reaches an audience that has already seen the offer, without fresh contacts, so another product usually has the better next 30 days. And because H has a median well below 1 (0.28 at sigma 1.6), most true rates are below the average prediction. So the truth is pivot in 80.9% of all worlds, and a rule that ignores the data does well:

- **Always pivot** is right in 80.9% of all worlds and 81.6% of the decided ones. The verdict, at 84.3%, beats it by 2.7 points, and unlike it, never pivots a product that should be kept and separates the 74 launches that sold as predicted from the flops.
- At the coarser level of stay or switch, **always switch** is right in 97.2% of the decided worlds against the verdict's 95.8%: its 25 stay-or-switch errors (14 kept a product that should have given way, 11 moved on from one that should have been kept) outnumber the 17 of always switching, which are exactly the worlds where keeping was right.

The honest reading is that the verdict's value is in telling a flop from a product that works, and in not abandoning a product too early; on the bare question of whether to move on, the prior already says yes for Marcus most of the time.

### 10 hours a week

With 28 hours left (three alternatives fit), the verdicts are the same (keep 20, next_product 149, pivot 430, too early 401), accuracy when it decides is 85.0%, pivots are right in 425 of 430, and again no world that should have been kept was pivoted.

### The creator share

The verdict reads the share of the launch evidence that is about the creator from the profile's own prior: here 0.92, the creator multiplier's share of the variance of the launched product's log rate (2.57 for H against 0.23 for the product's own conversion). Fixing the share at 0.20, 0.55, 0.80 or 1.00 instead gives 84.1% to 85.3% accuracy when it decides and the same 430 pivots, so the pivot decision now rests on the launch evidence and the 80% interval rule, not on the share.

## Calibration of P(true rate at least predicted)

Each verdict reports the chance that the launched product's true rate is at least the predicted rate, now including the creator's own level (`posterior_with_creator`). The worlds are binned by that figure and compared with how often the true rate actually was at least the prediction (5 hours a week, all 1,000 worlds).

| Reported | Worlds | Mean reported | Actual share |
|---|---|---|---|
| 0.0 to 0.1 | 634 | 0.025 | 0.017 |
| 0.1 to 0.2 | 137 | 0.127 | 0.190 |
| 0.2 to 0.3 | 30 | 0.248 | 0.167 |
| 0.3 to 0.4 | 17 | 0.348 | 0.235 |
| 0.4 to 0.5 | 20 | 0.440 | 0.350 |
| 0.5 to 0.6 | 30 | 0.546 | 0.600 |
| 0.6 to 0.7 | 12 | 0.654 | 0.333 |
| 0.7 to 0.8 | 13 | 0.744 | 0.769 |
| 0.8 to 0.9 | 16 | 0.843 | 0.938 |
| 0.9 to 1.0 | 91 | 0.987 | 1.000 |

On average it reports 0.193 and the actual share is 0.191 (Brier score 0.059). The bins sit near the diagonal; the small middle bins (12 to 30 worlds each) wander by up to 0.3, which is within what so few worlds can show.

## What changed since the first run

The first version of this study (commit 3601910, engine 461cc7c, a keep-or-pivot verdict) found 69% of the verdict's pivots wrong (225 of 325): it attributed only 45% of the launch evidence to the creator, though the engine's own prior puts about 92% of the variance there, so it blamed the product for a creator who would carry into the next product too. Its P(true rate at least predicted) also left the creator out (Brier 0.084). Since then the engine reads the creator share from the prior, includes the creator in that probability, treats continuing as a repeat promotion to a used audience and used contacts, pivots only when the rate falls below the 80% interval, and separates next_product from pivot. The truth in this study changed with it: continuing is now simulated the way the engine simulates it, which is why keeping is rarely right here.

What this does not cover: real launches, launches with direct-message sales (the simulated launches have none), other creators than Marcus, and more than one launched product.

## For the stage

"When it tells you a product flopped, it is right 99% of the time. In 1,000 simulated launches it never told a creator to drop a product that should have been kept, and it waits for about 7,700 views before it judges at all."

If a judge asks: the launches were drawn from the model's own assumptions, so this shows the verdict is consistent with the model, not that the model matches real creators; and a rule that always says move on would be right about 81% of the time, against the verdict's 84%.
