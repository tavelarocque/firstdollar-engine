# Model engine

Picks the first digital product a person should sell, to which audience segment, at what price, with expected first-30-day revenue and its uncertainty. The person is the asset, candidate products are trades, and the output is one trade ticket per product.

Standalone Python 3.9+ package. The only runtime dependency is numpy.

## Setup

From the repo root:

```
python3 -m venv .venv
.venv/bin/pip install -r model/requirements.txt
```

## Run it

```
.venv/bin/python -m model run model/examples/tiny_account.json --seed 42
.venv/bin/python -m model run model/examples/tiny_account.json --seed 42 --json
.venv/bin/python -m model run profile.json --out tickets.json
.venv/bin/python -m model calibrate
.venv/bin/python -m pytest model/tests
.venv/bin/python -m pytest model/tests -m demo -q
```

Demo safety net: `-m demo` reruns the demo profiles exactly as the CLI does at seed 42 (Marcus with and without `--ai-assisted`, and the raw Stanley list when it is present) and compares the top 5 order, each P(sale) to 1 decimal and each expected revenue to the dollar against saved snapshots: `examples/demo_snapshot.json`, and `examples/raw/demo_snapshot.json` for the raw file (gitignored with it). The ordinary test run leaves these out and prints the command at the end. After a deliberate model change, accept the new numbers with `--update-demo`.

`run` prints a plain-text summary. With `--json` it prints only the full output as JSON: tickets with their drivers and fan chart data, the best pair, the winner's curse check, the calibration summary and the text summary. An app in any language can shell out and parse stdout. Exit code 2 means the profile is invalid; the problems are listed on stderr.

`--rank-by p_sale|ev|ev_per_hour|sharpe` switches the ranking metric (default `p_sale`, the chance of at least one sale). `--reach-source auto|posts|profile|tier` picks where reach comes from. `--cart-close` closes the cart on day 7 of the launch timeline. `--no-surface` skips the decision surface (P(first sale) and expected revenue for the #1 product over a 12 x 12 grid of price and reach, `surface` in the JSON). `--ai-assisted` cuts the writing and graphics share of creation hours by 30% (an assumption; recording and live delivery are never cut). Other flags for sensitivity checks: `--draws`, `--promotions`, `--overlap`, `--pseudo-sales`, `--elasticity`.

## Examples

- `model/examples/marcus_banker_bb.json`: the main demo persona. Fictional demo persona. Numbers are invented, anchored to Stan State of the Creator Economy 2026 tier data.
- `model/examples/tiny_account.json` and `tiny_account_close.json`: a small fictional account, and the same account with a near tie at the top.
- `model/examples/tave_real.json`: a placeholder template that refuses to run until it is filled in.

## Use it as a library

```python
from model import ModelConfig, load_profile, parse_profile, run_model

report = run_model(load_profile("model/examples/tiny_account.json"), seed=42)
best = report["tickets"][0]
print(best["name"], best["revenue"]["median"], best["revenue"]["p10"], best["revenue"]["p90"])
print(report["summary"])

# From a dict already in memory, with an ablation (no price effect):
report = run_model(parse_profile(profile_dict), ModelConfig(price_elasticity=0.0), seed=42)

# Re-rank live by a different metric:
report = run_model(parse_profile(profile_dict), ModelConfig(ranking_metric="ev"), seed=42)
```

Input and output fields are documented in [schema.md](schema.md).

## How the model works

Revenue over the first 30 days is promo impressions x conversion x price. "Reach" in the code and the JSON keys means total promo impressions (views summed over the promotion posts), not unique people: repeat posts mostly reach the same followers, and no source measures the overlap.

1. **Promo impressions** are lognormal with mean = average views per post x planned promotions (6) x a promo reach factor (0.6: a post promoting the creator's own product does worse than a normal post; an assumption guided by studies of likes on sponsored posts, range 0.4 to 1.0 in the stability check). Stan calibration absorbs the level. Its spread comes from how much the person's own post views vary. When the profile lists at least 10 of the person's own organic posts, a lognormal fit to their views replaces the aggregate numbers, and the output says so. Sponsored posts and posts tagged `immature` are left out. `--reach-source tier` ignores the person's own views and uses the typical reach for the follower count, for comparison.
2. **Segment**: effective reach = reach x target segment share x relevance factor (2.0). A product for half the audience is neutral, a product for a quarter gets half the reach, and the share is floored at 10% so niche products are discounted but never zeroed.
3. **Conversion prior** comes from Stan's State of the Creator Economy 2026: average monthly revenue divided by the $67 average sale gives sales per month, and dividing by the typical monthly promo impressions gives purchases per impression. Typical views per post follow a power law in followers, 31,623 x (followers / 31,623) ^ 0.71, with the slope from 120,357 YouTube channels (YouNiverse, Ribeiro and West 2021) and 1.0 views per follower at 31,623 followers (an assumption); typical reach is that x 6 posts x 0.6 overlap, with no cap at the top. A per-tier adjustment, tuned so a synthetic population reproduces Stan's four tier figures, backs out the rest. Stan's figures and the adjustment are pinned at the tier midpoints and interpolated in log10(followers), so there is no cliff at 1K, 10K or 100K followers. The prior is then adjusted for price (higher price converts less), for the interview fit score, and for format demand (a multiplier derived from Stan's units sold by type).
   - **Multiplier discipline**: the stack of fit x format x segment x purchasing power x warm network is clipped to 0.33 to 3.0, so no pile of optimistic inputs can more than triple the base rate. Every ticket carries a `drivers` waterfall: base rate, each multiplier with a one-line reason, final rate.
   - **Purchasing power**: if the profile gives the audience's country mix, conversion is multiplied by an index = sum of share x tier weight (tier 1 countries 1.0, unlisted or unknown 0.6, low 0.25). It sits inside the clipped stack and has its own driver line. The weights are assumptions with no source yet.
   - **Price clip**: the price multiplier is held inside 0.5 to 1.5, which is the range Stan's per-sale averages cover ($33 to $191). Below about $34 a cheaper price is not assumed to convert better, so underpricing cannot buy a higher chance of a sale.
   - **Experience**: each entry of the person's track record is scored per product as relevance x seniority x tenure x recency x verification x outcomes, and the entries are combined into one score. Consecutive or overlapping entries with the same topic count as one career (years added up, overlaps once, latest role's job zone, best verification), so an analyst who became an associate has one 4-year career. Outcomes can carry a count (`{"text": "deals closed", "count": 6}`). That score and the interview scores for expertise and credibility are combined by precision weighting with a weak prior. The result moves the fit score up or down, by more for formats that lean on expertise (call and course 1.0, webinar and community 0.5, download 0.25: coarse tiers, not fitted). Every ticket has an Experience driver line. If the spread of fit scores across products after shrinkage is below 0.05, the output warns that the judged fits barely separate the products. Sources and assumptions are listed in `priors.py`.
   - **Fit shrinkage** (Smith and Winkler 2006): each fit score is pulled toward the mean fit of its format group (the mean of all the candidates when the group has fewer than 3) by k = tau^2 / (tau^2 + sd^2), where tau^2 is the spread of fit across candidates, floored at tau = 0.1. It shows as its own line in the drivers.
   - **Fit uncertainty**: the fit score can be a number, `{"mean", "sd"}` or a list of repeated LLM scores. Each draw samples the fit from a beta distribution with that mean and sd (default sd 0.1).
4. **Shrinkage**: the prior is worth 5 pseudo-sales, which is m = 5 / prior conversion pseudo-viewers. If the person has sold before, the weight on their own data is n / (n + m). Sizing the prior in sales keeps it equally informative for small and large accounts.
5. **Monte Carlo**: 10,000 draws per product of reach, conversion and Poisson sales. Meetings are capped at hours per week x 4.
6. **Ranking**: the hours budget binds first. Creation hours in the 30-day window: a download guide 12 h (a template 5 h), a webinar 8 h per session, a course 40 h per finished hour of video, a community or membership 8 h setup plus 4 h every week, a call 1 h plus 0.5 h prep per booking. Sources and ranges are in priors.py; the ranges feed the rank stability check. Products whose creator-hours fit the 30-day budget are ranked ahead of all products that do not; over-budget products are ranked among themselves after them and flagged "over budget: needs X hrs, you have Y". Infeasible products are last. Inside each group, by chance of at least one sale (the promise is getting from 0 to a first sale). Near-tie guard, checked between each product and the one directly above it: when their chances are within 2 points, the one with the higher expected revenue goes above, so a small edge in the chance of a sale cannot outrank a much larger payoff. The ranking uses the figures the tickets show (fresh figures for re-simulated products), so no two adjacent tickets contradict the rule. Remaining ties go to expected revenue per creator-hour. One config switch changes the metric: `p_sale`, `ev`, `ev_per_hour` or `sharpe`. Expected value, median and the 10th to 90th percentile range stay on every ticket.
7. **Winner's curse correction** (Smith and Winkler 2006, "The Optimizer's Curse", Management Science 52(3)): the top 2 products are re-simulated on an independent random stream after ranking. Their tickets show the fresh figures and keep the selection-run figures under `selection_run`. The final order is ranked again on the figures shown; a product that reaches the top 2 that way is re-simulated too. This removes the selection bias that comes from simulation noise. It does not fix an input that is too generous, such as an inflated fit score.
8. **Portfolio**: products aimed at the same segment share reach draws, so their revenues are correlated. Pairs are ranked by a Sharpe-like ratio and get a half-Kelly style time split. This part is a heuristic.
9. **Fan chart**: cumulative revenue by day at the 10th, 50th and 90th percentile, with sales front-loaded.
10. **Warm network**: if the profile gives the share of reach who know the person and how many contacts they can message, conversion is multiplied by (1 - share) + share x 1.25 (extrapolated from referral studies in a bank and on a social network site), and direct outreach adds contacts x the outreach rate at the product's price: 5% up to $39, 2.5% from $99 (log-linear in price between) and 2% for calls. The rates are secondary analogues from giving and crowdfunding among friends (Scharf and Smith 2014, Meer 2011, Mollick 2014, Barry 2013, DiMaggio and Louch 1998), not measured for digital products. Contacts can be split into close contacts (x2) and acquaintances (x0.5, an assumption). Each product also gets its conversion multiplier without price over the in-budget average, so a product that fits better also sells better to contacts. It has its own driver line and is the hook for the future vouch/trust feature. Each ticket splits its expected sales into `channels`: social (the posts) and warm (direct outreach).
11. **Zero audience**: a creator with 0 followers and no posts gets exactly 0 promo impressions, so every sale comes from the warm network (`model/examples/zero_audience.json`, fictional). Below 316 followers the base rate per impression is held at its value at 316 (an assumption; otherwise it would grow without limit as the account shrinks, and the Under 1K calibration was retuned for it). When direct outreach carries at least half of the top product's expected sales, the outreach rate is flagged as the key assumption: the report shows the top product's chance of a first sale at both ends of its range, and the rank stability check perturbs the rates over their ranges (1% to 15% up to $39, 0.5% to 8% from $99, 1% to 3% for calls).
12. **Audience signals**, reported next to the tickets and not used in ranking: intent (shares and comments per view over the organic posts, with a 90-day half-life) and momentum (net followers over new follows per window). With no sales history the output states that conversion is prior-only until the first launch.
13. **Creator heterogeneity**: creators in the same tier differ widely, far more than one launch's noise. Each simulation draw also draws a creator multiplier H, lognormal with mean 1 (sigma 1.6, an assumption below the 1.84 fitted to about 130K Patreon creators, with a sensitivity range of 1.2 to 2.0), shared by all products in that draw so they are compared for the same unknown creator. Sales from direct outreach use the same creator draw with a smaller spread, sigma_warm 1.0 (derived from the mean / median of donations per JustGiving page, Scharf and Smith 2014; range 0.6 to 1.6 in the stability check), so a creator who does well on the posts also does well with contacts, but less extremely. Since the mean is 1 the calibration to Stan's tier means holds; own sales history narrows both sigmas by (1 - w), with w the weight the posterior gives the creator's own data.
14. **Launch realism**, reported on every ticket and not used in ranking. `launch`: expected sales over a 7-day launch, front-loaded (40% on day 1 from Stan's Ellie case study and Nathan Barry 2013; 65% by day 3, extrapolated); with `--cart-close` about 40% moves into the last two days (Duffield-Thomas 2022). `sanity`: implied purchases per 1,000 promo impressions next to cold traffic (about 0.01) and a warm email list (about 186); tickets outside that band are flagged.
15. **Rank stability**: the run perturbs the experience assumptions 1,000 times and reranks: the expertise loadings by a Dirichlet draw centred on the tier weights (concentration 20), every other experience parameter (including the 0.15 fit shift) by a uniform factor in 0.75 to 1.25, sigma_H uniformly over 1.2 to 2.0, the promo reach factor over 0.4 to 1.0 (calibration held, so an upper bound on its effect) and the creation hours over their sourced ranges. Each rerank reuses the main run's draws (common random numbers) with each product's conversion rescaled. The output reports the chance #1 is unchanged, the mean Kendall tau of the full ranking against the base ranking, and, from a one-at-a-time sweep, the single parameter that flips #1 most often (`stability` in the JSON).
16. **After launch**: a two-stage Thompson sampler (click rate, then purchase given click) over price points or hooks, starting from the launch posterior.

```python
from model import ThompsonSampler, conversion_posterior, DEFAULT_CONFIG

posterior = conversion_posterior(followers=312, price=51, fit_score=0.8, past_sales=None, config=DEFAULT_CONFIG)
sampler = ThompsonSampler.from_launch_posterior(
    posterior, launch_price=51, arms=[{"name": "$39", "price": 39}, {"name": "$51", "price": 51}]
)
arm = sampler.pick()                                # which price to show next
sampler.update(arm, views=400, clicks=12, purchases=2)
state = sampler.to_dict()                           # store it, restore with ThompsonSampler.from_dict
```

## Open issues

- Above 316K followers the real slope is ~0.81 (CI 0.78 to 0.85) vs the engine's 0.71, so the largest accounts are slightly understated.
- The per-viewer conversion rate is now calibrated at realistic reach: typical views per post follow the YouNiverse slope (0.71) with 1.0 views per follower at 31,623 followers. Reach above that typical level still scales revenue linearly. A sublinear term for viral views from non-followers, who likely convert worse, is still open.
- Calibration targets Stan's tier MEANS. The creator heterogeneity term (H, mean 1, sigma 1.6) now spreads creators around that mean, so the typical creator earns below it and P(first sale) is no longer near 99%. The remaining issue: Stan does not say whether its tier averages include creators with zero sales.

## What is data and what is assumed

Every number lives in [priors.py](priors.py). Stan's figures are marked STAN DATA. Everything we chose ourselves is marked ASSUMPTION and can be overridden per run through `ModelConfig`.

Stan's figures are platform means. They are right-skewed and selection-biased, so most creators earn less than the mean.

## Calibration

`python -m model calibrate` simulates synthetic creators in each follower tier (median views per post on the typical curve) and compares their mean monthly revenue with Stan's four tier figures (tolerance: within 10%). The per-tier conversion adjustment was tuned to make this table match, so it checks that the wiring is consistent. It does not show that the ranges are right for any one person; only real launches can do that.

`python -m model calibrate --suggest` prints a re-tuned conversion adjustment to paste into `priors.py` after changing an assumption.
