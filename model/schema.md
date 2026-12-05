# Profile schema

The model reads one JSON file per creator. It is produced by the onboarding interview and the audience upload. Examples: `examples/tiny_account.json` (runs as is), `examples/tiny_account_close.json` (the same account with a near tie at the top) and `examples/tave_real.json` (placeholders to fill in).

Only platform aggregates go in the audience block. No data about individual followers.

Legend: **required** means the model refuses to run without it and tells you what is missing. *optional* fields improve the estimate. "display" fields are not used in the maths; they are carried through for the app.

## Top level

| Field | Type | Status | Notes |
|---|---|---|---|
| `schema_version` | integer | optional | Currently 2. Version 2 adds per-post data, growth, country mix, `factors` and `sources`. Version 1 profiles load unchanged. |
| `creator` | object | display | `handle`, `name`. Copied into the output. |
| `experiences` | list | display | See below. |
| `skills` | list | display | See below. |
| `story` | object | display | See below. |
| `interests` | list of strings | display | Niche and serious hobbies. |
| `constraints` | object | **required** | See below. |
| `audience` | object | **required** | See below. |
| `past_sales` | object or null | optional | See below. |
| `candidate_products` | list | **required** | At least one. See below. |
| `factors` | object or null | display | Reserved for the interview factor scores, each with a quote behind it. Carried through to the output untouched. Leave as `null` until they are scored. |
| `sources` | object | optional | Where each value came from, keyed by field path. See below. |

## experiences[]

| Field | Type | Notes |
|---|---|---|
| `role` | string | Job or role title. |
| `field` | string | Industry or domain. |
| `years` | number | Years in the role. |
| `evidence_quote` | string | Verbatim quote from the interview. |

## skills[]

| Field | Type | Notes |
|---|---|---|
| `name` | string | The skill. |
| `proficiency` | integer 1 to 5 | 1 = beginner, 5 = recognised expert. A warning is raised if outside 1 to 5. |
| `evidence_quote` | string | Verbatim quote from the interview. A warning is raised if missing. |

## story

| Field | Type | Notes |
|---|---|---|
| `challenges` | list of strings | Challenges overcome. |
| `transformation` | object | `from` and `to`, both strings. |
| `evidence_quotes` | list of strings | Verbatim quotes. |

## constraints

| Field | Type | Status | Used for |
|---|---|---|---|
| `hours_per_week` | number, 0 or more | **required** | Meeting capacity (hours x 4 weeks x 1 call per hour) and the 30-day time budget. |
| `calls` | boolean | **required** | If false, meeting products are marked not feasible. |
| `income_target` | number (dollars per month) | optional | Each ticket reports the chance of reaching it. |

## audience

| Field | Type | Status | Used for |
|---|---|---|---|
| `platform` | string | display | For example `instagram`, `linkedin`. |
| `followers` | number, 0 or more | **required** | Sets the conversion prior, interpolated smoothly between Stan's follower tiers. |
| `avg_views_per_post` | number, above 0 | **required**, unless `posts` lists at least 10 usable posts | Reach centre = this x planned promotions x overlap discount. If it is null and there are enough posts, it is computed from them (and so is `std_views_per_post`). |
| `std_views_per_post` | number, 0 or more | optional | Spread of the reach distribution. If missing, a fallback sigma of 0.5 is used. |
| `posts_last_90_days` | number | display | Posting cadence. |
| `engagement_rate` | number 0 to 1 | display | As a fraction, so 4.5% is 0.045. |
| `segments` | list | optional | Each: `name` (string), `share` (0 to 1), `description`. Effective reach for a product = reach x its segment's share (floored at 0.1) x 2.0, applied as a conversion multiplier. Products that name the same segment share reach draws. |
| `posts` | list | optional | The creator's own recent posts. See below. With at least 10 usable posts, a lognormal fit to their views replaces the aggregate view numbers as the reach model, and the output says so. |
| `growth` | list | optional | Follower growth windows. See below. Reported as momentum; not used in ranking. |
| `countries` | list | optional | Each item: `label` (country name), `share` (0 to 1). Drives the purchasing power multiplier on conversion. The share the platform does not list is counted at the default tier. |
| `gender`, `languages` | lists | display | Each item: `label` (string), `share` (0 to 1). |
| `job_titles`, `industries`, `seniority`, `locations`, `age_bands` | lists | display | Each item: `label` (string), `share` (0 to 1). |

All shares are fractions: 29.1% is `0.291`.

## audience.posts[]

Aggregate counts for one post, as the creator's own dashboard shows them.

| Field | Type | Status | Notes |
|---|---|---|---|
| `views` | number, 0 or more | **required** | Views of the post. |
| `date` | string `YYYY-MM-DD` | optional | Used for recency weighting of the intent rates. |
| `label` | string | display | Caption or short name. |
| `likes`, `comments`, `reposts`, `shares` | numbers | optional | `shares` and `comments` feed the intent rates. |
| `sponsored` | boolean | optional | Default false. Sponsored posts are left out of the reach fit and the intent rates. |
| `tags` | list of strings | optional | Free labels. `immature` (too young for its view count to have settled) excludes the post from the reach fit. Any tagged organic post is listed under `signals.intent.flagged_posts`, for example with `comment_spike_unexplained`. |

A post is usable for the reach fit if it is not sponsored, has views above 0 and carries no excluded tag.

## audience.growth[]

| Field | Type | Status | Notes |
|---|---|---|---|
| `days` | number, above 0 | **required** | Length of the window, for example 7, 30 or 90. |
| `net_followers` | number | optional | Net change in followers over the window. |
| `gross_follows` | number, 0 or more | optional | New follows before unfollows. Retention = `net_followers` / `gross_follows`. |

## sources

An object mapping a field path to a short note on where the value came from. The value `"missing"` marks a field the data does not cover; those paths are listed in the output under `missing_fields`. A real zero (no sales yet, no email list) is a value with a source, not a missing field.

```json
"sources": {
  "audience.followers": "instagram dashboard, captured 2026-12-05",
  "constraints.hours_per_week": "missing",
  "past_sales": "creator statement: lifetime sales 0"
}
```

## past_sales

Leave as `null` (or all fields null) if the creator has never sold anything. `{"count": 0, "viewers": 0}` also means no history. Without a history the output says that conversion is prior-only until the first launch.

| Field | Type | Status | Used for |
|---|---|---|---|
| `count` | number | required if present | Number of sales. |
| `viewers` | number | required if present | Views that produced those sales. Weight on own data = viewers / (viewers + m), where m = 5 / prior conversion rate (the prior is worth 5 pseudo-sales). |
| `avg_price` | number | optional | Average price of those sales. If given, past sales are rescaled to each candidate's price with the model's price elasticity. |

## candidate_products[]

| Field | Type | Status | Notes |
|---|---|---|---|
| `name` | string | **required** | Must be unique within the profile. |
| `type` | string | **required** | One of `download`, `course`, `meeting`, `membership`, `webinar`, `community`. Common synonyms are accepted (for example `1:1 call`, `digital download`, `workshop`). |
| `target_segment` | string | optional | Should match a `segments[].name`, whose share scales the product's reach. If missing or not listed, the share is treated as neutral (0.5) and a warning is raised. |
| `thesis` | string | display | Why this person, why this buyer. |
| `fit_score` | number 0 to 1, or object, or list | **required** | From the interview. 0.5 is neutral. Maps to a conversion multiplier of 0.5 to 1.5. Three accepted forms, see below. |
| `price` | number, above 0 | optional | Defaults to the Stan average per sale for the type. |

### fit_score forms

The fit score is uncertain, so each Monte Carlo draw samples it from a beta distribution with the given mean and standard deviation.

| Form | Example | Meaning |
|---|---|---|
| number | `0.7` | Mean 0.7, default sd 0.1. |
| object | `{"mean": 0.7, "sd": 0.15}` | Mean and sd given. `sd` is optional (default 0.1); `"sd": 0` means certain. |
| list | `[0.6, 0.7, 0.8, 0.7, 0.7]` | Samples from repeated LLM scoring: their mean and sample sd are used. A single sample gets the default sd. |

## Minimal valid profile

```json
{
  "constraints": {"hours_per_week": 6, "calls": true},
  "audience": {"followers": 800, "avg_views_per_post": 250},
  "candidate_products": [
    {"name": "Starter guide", "type": "download", "fit_score": 0.7}
  ]
}
```

# Output

`python -m model run profile.json --json` prints one JSON document.

| Field | Notes |
|---|---|
| `model_version`, `seed`, `n_draws`, `horizon_days` | Run metadata. The seed is always recorded, so any run can be repeated. |
| `ranking_metric`, `ranking_near_tie`, `ranking_tie_break`, `rank_basis` | How tickets are ordered: `p_sale` (default), `ev`, `ev_per_hour` or `sharpe`. Under `p_sale`, products within `ranking_near_tie` (0.02 = 2 points) of the leader are ordered by expected revenue. Remaining ties go to revenue per creator-hour. Ranks come from the selection run. |
| `creator`, `audience`, `constraints`, `hours_budget_30_days` | Echo of the inputs that matter, plus the Stan tier. `audience.views_source` is `profile` or `posts`. |
| `reach_source`, `reach_note` | Where reach came from: `posts` (lognormal fit to the creator's own organic posts), `profile` (average views per post) or `tier` (typical reach for the follower count). The note is one sentence for display. |
| `conversion_basis`, `conversion_note` | `prior_only` when there is no sales history, with a note that says conversion is prior-only until the first launch. Otherwise `prior_and_own_sales`. |
| `signals` | Read from the creator's own platform data, see below. |
| `factors`, `sources`, `missing_fields` | `factors` and `sources` as given in the profile; `missing_fields` lists the paths marked `"missing"`. |
| `tickets` | Trade tickets, best first by the ranking metric. Infeasible products are last. |
| `winners_curse` | Winner's curse check: `winner`, `metric`, `selection_estimate`, `resimulated_estimate`, `change`, `relative_change`, `expected_revenue` (`selection`, `resimulated`, `change`), `resimulated` (names), `reference`. Null if the correction is off. |
| `best_pair` | The pair with the best Sharpe-like ratio (heuristic), or null. |
| `pairs` | Up to 10 pairs, best first. |
| `assumptions` | The settings used for this run. |
| `calibration` | Calibration summary (`--json` and `--out` only): `tolerance`, `all_within_tolerance`, `creators_per_tier`, `note`, and `tiers[]` with `tier`, `label`, `stan_mean_monthly_revenue`, `simulated_mean_monthly_revenue`, `ratio`, `within_tolerance`, `share_with_a_sale`, `avg_per_sale`. |
| `caveats`, `warnings` | Text to show next to the numbers. |
| `summary` | The plain-text summary. |

## tickets[]

| Field | Notes |
|---|---|
| `rank`, `name`, `type`, `target_segment`, `segment_share`, `thesis` | Identity. |
| `fit_score`, `fit_sd`, `fit_source` | Fit as given: mean, sd, and how the profile gave it (`number`, `mean_sd` or `samples`). |
| `fit_shrinkage` | What the model used after shrinkage: `shrunk`, `sd_after`, `target`, `target_source`, `weight_on_score` (k), `tau`, `tau_floored`. |
| `feasible` | False for meetings when calls are off or there are no hours. |
| `price`, `price_source` | `stan_type_average` or `profile`. |
| `resimulated` | True for the top 2: their headline figures below come from a fresh, independent re-simulation. |
| `selection_run` | For re-simulated tickets, the figures from the run that ranked them (same keys as the headline figures). Otherwise null. |
| `revenue` | `mean`, `median`, `p10`, `p90`, `std` of 30-day revenue in dollars. |
| `expected_sales`, `p_at_least_one_sale`, `p_hit_income_target` | Counts and probabilities. The chance of a sale integrates the Poisson step exactly, so it is steadier than counting draws. |
| `creator_hours`, `revenue_per_creator_hour`, `within_time_budget` | Time cost. |
| `sharpe_like`, `ranking_metric_value` | Mean over spread of revenue per creator-hour, and the value of whichever metric ranked the tickets. |
| `capacity`, `p_capacity_binds` | Meeting cap and how often demand exceeds it. |
| `reach` | `centre` (viewers of the promotion posts), `effective_centre` (inside the target segment), `sigma`, `source`, `source_note`, `p10`, `p50`, `p90`. |
| `conversion` | Purchases per viewer of the promotion posts: `tier`, `revenue_anchor`, `typical_reach`, `base_conversion` (all interpolated to the follower count), `price_factor` (clipped to 0.5 to 1.5), `price_factor_unclipped`, `fit_factor` (after shrinkage), `format_factor`, `segment_share_used`, `segment_factor`, `purchasing_power_factor`, `stacked_multiplier`, `clip_factor`, `prior_mean`, `prior_pseudo_sales`, `prior_pseudo_viewers`, `posterior_mean`, `weight_on_own_data`, `alpha`, `beta`. |
| `drivers` | Waterfall from the base rate to the final rate, see below. |
| `key_risk`, `notes` | Plain sentences. |
| `fan_chart` | `day` (0 to 30), `p10`, `p50`, `p90`: cumulative revenue by day. |

## tickets[].drivers

Made to render as a waterfall. `base_rate` times every step's `value` equals `final_rate`.

| Field | Notes |
|---|---|
| `unit` | Purchases per viewer of the promotion posts. |
| `base_rate`, `base_reason` | The rate implied by Stan's figures for this follower count, and where it comes from. |
| `steps[]` | In order: `price`, `fit`, `fit_shrinkage`, `format`, `segment`, `purchasing_power`, `clip`, `own_data`. Each has `key`, `label`, `value` (the multiplier), `rate_after` (the running rate) and `reason` (one line). |
| `final_rate` | The conversion rate the simulation is centred on (the posterior mean). |
| `clipped` | True if the stack of fit x format x segment x purchasing power hit the 0.33 to 3.0 band. |

## signals

| Field | Notes |
|---|---|
| `reach` | `source`, `note`, `centre`, `sigma`, `tier_prior_centre` (what the follower-tier prior would give), `posts_listed`, `posts_used`, `posts_needed`, `posts_excluded[]` (`label`, `date`, `views`, `reason`) and `post_fit` (`n`, `median`, `geometric_mean`, `log_sd`, `implied_mean`, `sample_mean`, `sample_sd`), or null without posts. |
| `purchasing_power` | `index` (sum of share x tier weight), `multiplier` (what conversion was multiplied by), `applied_to`, `tier_shares`, `tier_weights`, `unlisted_share`, `defaulted_countries`. Null without a country mix. The weights are assumptions. |
| `intent` | `share_rate` and `comment_rate`: shares and comments per view, pooled over the usable organic posts and weighted by recency (`half_life_days`, default 90). Also the unweighted rates, `posts_used`, and `flagged_posts[]` (tagged organic posts with their own rates and the ratio to the norm). Not used in ranking. |
| `momentum` | `windows[]` with `days`, `net_followers`, `gross_follows`, `retention`. Not used in ranking. |

## best_pair and pairs[]

| Field | Notes |
|---|---|
| `products` | The two product names. |
| `same_segment`, `correlation` | Same-segment pairs share reach draws, so their revenues move together. |
| `revenue` | Combined `mean`, `median`, `p10`, `p90`, `std`. |
| `p_at_least_one_sale`, `creator_hours`, `within_time_budget`, `revenue_per_creator_hour` | Combined. |
| `sharpe_like` | Mean over standard deviation of revenue per creator-hour. Heuristic. |
| `time_split` | Suggested share of time per product. Heuristic: half-Kelly style, capped at 70%. |
