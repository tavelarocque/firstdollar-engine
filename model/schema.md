# Profile schema

The model reads one JSON file per creator. It is produced by the onboarding interview and the audience upload. Examples: `examples/tiny_account.json` (runs as is) and `examples/tave_real.json` (placeholders to fill in).

Only platform aggregates go in the audience block. No data about individual followers.

Legend: **required** means the model refuses to run without it and tells you what is missing. *optional* fields improve the estimate. "display" fields are not used in the maths; they are carried through for the app.

## Top level

| Field | Type | Status | Notes |
|---|---|---|---|
| `schema_version` | integer | optional | Currently 1. |
| `creator` | object | display | `handle`, `name`. Copied into the output. |
| `experiences` | list | display | See below. |
| `skills` | list | display | See below. |
| `story` | object | display | See below. |
| `interests` | list of strings | display | Niche and serious hobbies. |
| `constraints` | object | **required** | See below. |
| `audience` | object | **required** | See below. |
| `past_sales` | object or null | optional | See below. |
| `candidate_products` | list | **required** | At least one. See below. |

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
| `followers` | number, 0 or more | **required** | Picks the Stan follower tier, which sets the conversion prior. |
| `avg_views_per_post` | number, above 0 | **required** | Reach centre = this x planned promotions x overlap discount. |
| `std_views_per_post` | number, 0 or more | optional | Spread of the reach distribution. If missing, a fallback sigma of 0.5 is used. |
| `posts_last_90_days` | number | display | Posting cadence. |
| `engagement_rate` | number 0 to 1 | display | As a fraction, so 4.5% is 0.045. |
| `segments` | list | optional | Each: `name` (string), `share` (0 to 1), `description`. Products that name the same segment share reach draws. |
| `job_titles`, `industries`, `seniority`, `locations`, `age_bands` | lists | display | Each item: `label` (string), `share` (0 to 1). |

## past_sales

Leave as `null` (or all fields null) if the creator has never sold anything.

| Field | Type | Status | Used for |
|---|---|---|---|
| `count` | number | required if present | Number of sales. |
| `viewers` | number | required if present | Views that produced those sales. Weight on own data = viewers / (viewers + 2000). |
| `avg_price` | number | optional | Average price of those sales. If given, past sales are rescaled to each candidate's price with the model's price elasticity. |

## candidate_products[]

| Field | Type | Status | Notes |
|---|---|---|---|
| `name` | string | **required** | Must be unique within the profile. |
| `type` | string | **required** | One of `download`, `course`, `meeting`, `membership`, `webinar`, `community`. Common synonyms are accepted (for example `1:1 call`, `digital download`, `workshop`). |
| `target_segment` | string | optional | Should match a `segments[].name`. Defaults to `all`. |
| `thesis` | string | display | Why this person, why this buyer. |
| `fit_score` | number 0 to 1 | **required** | From the interview. 0.5 is neutral. Maps to a conversion multiplier of 0.5 to 1.5. |
| `price` | number, above 0 | optional | Defaults to the Stan average per sale for the type. |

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
| `creator`, `audience`, `constraints`, `hours_budget_30_days` | Echo of the inputs that matter, plus the Stan tier. |
| `tickets` | Trade tickets, sorted by expected 30-day revenue, highest first. |
| `best_pair` | The pair with the best Sharpe-like ratio (heuristic), or null. |
| `pairs` | Up to 10 pairs, best first. |
| `assumptions` | The settings used for this run. |
| `caveats`, `warnings` | Text to show next to the numbers. |
| `summary` | The plain-text summary. |

## tickets[]

| Field | Notes |
|---|---|
| `rank`, `name`, `type`, `target_segment`, `segment_share`, `thesis`, `fit_score` | Identity. |
| `feasible` | False for meetings when calls are off or there are no hours. |
| `price`, `price_source` | `stan_type_average` or `profile`. |
| `revenue` | `mean`, `median`, `p10`, `p90`, `std` of 30-day revenue in dollars. |
| `expected_sales`, `p_at_least_one_sale`, `p_hit_income_target` | Counts and probabilities. |
| `creator_hours`, `revenue_per_creator_hour`, `within_time_budget` | Time cost. |
| `capacity`, `p_capacity_binds` | Meeting cap and how often demand exceeds it. |
| `reach` | `centre`, `sigma`, `p10`, `p50`, `p90`. |
| `conversion` | `tier`, `tier_base`, `price_factor`, `fit_factor`, `prior_mean`, `posterior_mean`, `weight_on_own_data`, `alpha`, `beta`. |
| `key_risk`, `notes` | Plain sentences. |
| `fan_chart` | `day` (0 to 30), `p10`, `p50`, `p90`: cumulative revenue by day. |

## best_pair and pairs[]

| Field | Notes |
|---|---|
| `products` | The two product names. |
| `same_segment`, `correlation` | Same-segment pairs share reach draws, so their revenues move together. |
| `revenue` | Combined `mean`, `median`, `p10`, `p90`, `std`. |
| `p_at_least_one_sale`, `creator_hours`, `within_time_budget`, `revenue_per_creator_hour` | Combined. |
| `sharpe_like` | Mean over standard deviation of revenue per creator-hour. Heuristic. |
| `time_split` | Suggested share of time per product. Heuristic: half-Kelly style, capped at 70%. |
