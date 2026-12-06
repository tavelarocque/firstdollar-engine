# Robustness checks

Two questions a judge is likely to ask about the engine: is the headline result just Monte Carlo noise, and does the engine behave sensibly on creators it was not tuned on? This folder answers both without changing the engine. `run_robustness.py` imports the engine, runs it, and writes `results.json`; any profile that breaks a property is saved under `failures/`.

The numbers below come from engine commit 6a93d05 (model version 0.7.0). The whole run takes about 30 seconds.

```
git archive HEAD model | tar -x -C /tmp/engine
ENGINE_ROOT=/tmp/engine ENGINE_COMMIT=$(git rev-parse --short HEAD) .venv/bin/python validation/robustness/run_robustness.py
```

Without `ENGINE_ROOT` it tests the engine in the working tree.

## A. Seed noise

Each example ran at seeds 1 to 50 with the default settings and 10,000 draws per product, once as is and once with AI-assisted writing. The rank stability check was switched off for speed; it does not change the tickets (identical at seed 42 with it on and off). AI-assisted writing cuts hours (Marcus's #1 goes from 12 to 8.4 hours) but changes no chance of a sale and no rank in either example, so both settings give the same figures below.

**Marcus** (`marcus_banker_bb.json`)

| Product (rank at seed 42) | P(first sale): mean, SD, min to max | Expected revenue: mean, SD, min to max | Rank over 50 seeds |
|---|---|---|---|
| The 4-Hour Banker Program (1) | 88.6%, 0.21, 88.2 to 89.0 | $573, $13, $549 to $606 | #1 in 50 of 50 |
| 45-Minute Family Meal Prep system (2) | 88.5%, 0.23, 88.0 to 88.8 | $285, $6, $276 to $301 | #2 in 50 of 50 |
| Training Through a Deal Week (3) | 82.7%, 0.37, 81.7 to 83.3 | $304, $9, $287 to $336 | #3 in 50 of 50 |

The Monte Carlo standard error of a single P at 10,000 draws, sqrt(p(1-p)/n), is 0.32 points for the top two. The gap between them averages 0.13 points (SD 0.05), well inside that error, so the 88.2% versus 88.0% at seed 42 is not evidence on its own. The order does not rest on it: the two are always within the 2-point near-tie, and inside a near-tie the engine ranks by expected revenue, where the Banker Program is about twice the Meal Prep system ($573 versus $285). That comparison is never close, so the order is the same on every seed. Seed 42 happens to give the Banker Program its lowest P of the 50 seeds; the average is 88.6%.

Verdict: stable. The same #1 on all 50 seeds, P within 88.2% to 89.0%, and the order is set by a 2x revenue difference, not by the 0.2-point P difference.

**Zero audience** (`zero_audience.json`)

| Product (rank at seed 42) | P(first sale): mean, SD, min to max | Expected revenue: mean, SD, min to max | Rank over 50 seeds |
|---|---|---|---|
| First Tax Year as a Freelancer (1) | 70.4%, 0.22, 69.9 to 70.9 | $90.3, $0.5, $89.2 to $91.4 | #1 in 50 of 50 |
| Freelancer Bookkeeping Template (2) | 70.7%, 0.22, 70.2 to 71.2 | $44.5, $0.2, $44.0 to $45.1 | #2 in 50 of 50 |
| 1:1 Books Review (3) | 38.3%, 0.20, 37.7 to 38.6 | $49.1, $0.5, $48.0 to $50.3 | #3 in 50 of 50 |

The standard error of a single P is 0.46 points. Here the #2 product has the higher P on every seed, by 0.29 points (SD below 0.01). The near-tie rule puts First Tax Year first because its expected revenue is twice the template's ($90 versus $44).

Verdict: stable, the same #1 on all 50 seeds, but it is #1 because of the near-tie rule and revenue, not because it has the higher chance of a sale. Say it that way if asked.

## B. Property checks

300 synthetic creators, half built from Marcus and half from the zero-audience example (generator seed 2026). Each one draws followers from 0 to 500,000 (log-uniform, 21 of them at exactly 0), a price multiplier of 0.5x to 2x per product, 1 to 20 hours a week, 0 to 200 warm contacts, and a fit shift of up to 0.15 per product. Marcus copies keep his posts half of the time; otherwise views per post sit on the engine's own typical-views curve for the follower count. Every run uses seed 42 and the full 10,000 draws (no reduction was needed). For the paired checks the winner's-curse re-simulation was also switched off, so each product is compared on its own random numbers in both runs; otherwise a change that reshuffles the top 3 would swap which draws a product is shown from.

A strict violation is any move the wrong way. A material one is more than 1 point of P, or more than 1% of expected sales. Smaller moves come from the random draws: the two runs share each product's random streams, but a changed input still shifts the draws a little.

| # | Property | Checked | Material violations | Strict violations |
|---|---|---|---|---|
| 1 | More followers never lowers P (views per post held fixed) | 2,100 product pairs in 300 profiles | 444 (in 166 profiles) | 971 |
| 1b | More followers never lowers P (views per post move with followers along the typical curve) | 1,310 pairs in 221 profiles | 0 | 0 |
| 2 | Higher price never raises expected sales | 2,100 pairs | 0 | 4 |
| 3 | No over-budget product ranks above an in-budget one | 300 profiles | 0 | |
| 4 | Probabilities in [0, 1], p10 <= p25 <= median <= p75 <= p90, no NaN or infinity | 300 profiles plus the 200 runs of part A | 0 | |
| 5 | Zero followers and zero contacts gives no sales | 300 profiles | 0 (all 300 ran and gave P = 0 and 0 sales) | |
| 6 | More warm contacts never lowers P for a zero-audience profile | 300 profiles (a zero-audience copy of each) | 0 | 0 |

**Property 1 fails when followers grow but views do not.** Cause: conversion per view is the tier's revenue anchor divided by the typical reach for that follower count, and doubling followers raises the typical reach faster than the anchor. The saved case, `failures/p1_followers.json`, is one product (a 1:1 review) for a creator with 391 followers and 1,398 views per post. Doubling followers to 782 raises the typical reach 1.64x and the anchor 1.40x, so conversion per view falls 13% and P drops from 61.7% to 60.8%. The largest drop seen was 8 points (49.7% to 41.8%, a community product). When views grow with followers (property 1b) P never falls; in the same case it rises to 64.3%. So the engine reads "more followers, same views" as a less engaged audience. That is defensible, but it is a choice, and the literal property does not hold. The engine is not changed here.

**Property 2's four strict cases are noise.** All are below 1% (the largest is 1.452 to 1.463 expected sales), and the direction flips across seeds 1 to 10, with an average change of zero or below. Three are 1:1 calls, whose outreach rate does not depend on price and whose sales are often capped by the hours available, so price barely moves them.

What these checks do not cover: the rank stability block (switched off here; part A's 200 runs and the 300 profiles check every other number in the output), and properties with more than one input changing at once.

## For the stage

"We reran the main result on 50 different random seeds and the same product came out on top every time, with its chance of a first sale staying between 88.2% and 89.0%. We also ran 300 synthetic creators, from zero to half a million followers, and the engine never put an over-budget product first, never produced an impossible number, and never gave a sale to a creator with no audience and no contacts."

If a judge asks about followers: more followers only raises the chance of a sale when views grow with them; at fixed views the model treats a bigger audience as a less engaged one.
