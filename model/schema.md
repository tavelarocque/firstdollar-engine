# Profile schema

The model reads one JSON file per creator. It is produced by the onboarding interview and the audience upload. Examples:

- `examples/marcus_banker_bb.json`: the main demo persona. Fictional demo persona. Numbers are invented, anchored to Stan State of the Creator Economy 2026 tier data.
- `examples/tiny_account.json`: a small fictional account, runs as is.
- `examples/tiny_account_close.json`: the same fictional account with a near tie at the top.
- `examples/tave_real.json`: a placeholder template. It refuses to run until it is filled in.

Only platform aggregates go in the audience block. No data about individual followers.

Legend: **required** means the model refuses to run without it and tells you what is missing. *optional* fields improve the estimate. "display" fields are not used in the maths; they are carried through for the app.

## Top level

| Field | Type | Status | Notes |
|---|---|---|---|
| `schema_version` | integer | optional | Currently 2. Version 2 adds per-post data, growth, country mix, `factors` and `sources`. Version 1 profiles load unchanged. |
| `creator` | object | display | `handle`, `name`. Copied into the output. |
| `experiences` | list | display | Free-text roles for display. See below. The structured track record that the model uses is `experience`. |
| `experience` | list | optional | Structured track record. See below. Moves each product's fit score. |
| `warm_network` | object or null | optional | People who know the creator. See below. |
| `as_of` | string or number | optional | The date (`2026-12-05`) or year the profile describes. Tenure and recency are counted to it. Defaults to the current year. |
| `skills` | list | display | See below. |
| `story` | object | display | See below. |
| `interests` | list of strings | display | Niche and serious hobbies. |
| `constraints` | object | **required** | See below. |
| `audience` | object | **required** | See below. |
| `past_sales` | object or null | optional | See below. |
| `launch_results` | list or null | optional | What launched products did, for the after-launch verdict. See below. |
| `candidate_products` | list | **required** | At least one. See below. |
| `fictional`, `note` | boolean, string | display | Mark an invented persona. `note` is a one-line label to show wherever the profile is shown. |
| `interview` | object | optional | The interview answers, one string per question (for example `life_story`, `work`, `skills`). Used to check that every factor quote is verbatim. |
| `factors` | object or null | display | The person factor sheet: 8 scores from 0 to 1, each with a quote. See below. Carried through to the output untouched. Leave as `null` until they are scored. |
| `sources` | object | optional | Where each value came from, keyed by field path. See below. |

## experiences[]

| Field | Type | Notes |
|---|---|---|
| `role` | string | Job or role title. |
| `field` | string | Industry or domain. |
| `years` | number | Years in the role. |
| `evidence_quote` | string | Verbatim quote from the interview. |

## experience[]

One entry per job, sport or long practice. Consecutive or overlapping entries with the same `topic` (a gap of up to 1 year still chains) are merged into one career before scoring: tenure is the union of their years (overlaps once, gaps not counted), the job zone is the latest role's, verification is the best level, and outcomes with a count and the same text add up. Relevance is the best judgement among the merged roles. Each career is scored for each product as E = R x S x f(t) x D(a) x V x O, and the entries are combined as 1 - exp(-sum of E). The formulas, sources and assumptions are in `priors.py`.

| Field | Type | Status | Notes |
|---|---|---|---|
| `title` | string | **required** | Unique within the profile. Products refer to it by this title. |
| `topic` | string | optional | The field. Entries with the same topic that follow on from each other are one career. |
| `start_year` | number | **required** | Year the role started. |
| `end_year` | number or null | optional | Null means current. Sets tenure t and the years since the role ended a. |
| `job_zone` | integer 1 to 5 | optional | O*NET Job Zone. Default 3. Seniority S = 0.6 + 0.1 x (job_zone - 1). |
| `verification` | string | optional | `claimed` (default), `linked` or `verified`. Sets V (0.85, 0.92, 1.0) and how noisy the entry is as evidence (sd 0.10, 0.06, 0.03). |
| `outcomes` | list | optional | Quantified achievements. Each item is a string (counts as one) or `{"text": "deals closed", "count": 6}` (counts as six). n is the total count; O = min(1.4, 1 + 0.2 x ln(1 + n)). |
| `notes` | string | display | Anything else. |

## warm_network

| Field | Type | Status | Notes |
|---|---|---|---|
| `known_personally_share` | number 0 to 1 | **required** if present | Share of the launch's reach who know the creator personally. Conversion is multiplied by (1 - share) + share x 1.25 (warm buyers convert at 1.25x cold ones: extrapolated from Schmitt, Skiera and Van den Bulte 2011 and Trusov, Bucklin and Pauwels 2009). |
| `reachable_contacts` | whole number | **required** if present, unless `close_contacts` or `acquaintance_contacts` is given | The total number of people the creator can message directly. A separate direct outreach channel: tie-weighted contacts x the outreach rate at the product's price (5% up to $39, 2.5% from $99, log-linear in price between, 2% for calls; secondary analogues from giving and crowdfunding among friends, see priors.py), scaled per product by its conversion multiplier without price over the in-budget average. How it combines with the split: close contacts count x2, acquaintances x0.5, and the rest (`reachable_contacts` - `close_contacts` - `acquaintance_contacts`) x1, at the central rate. So 40 contacts with 12 close and 20 acquaintances are 12 x 2 + 20 x 0.5 + 8 x 1 = 42 weighted contacts. A split that adds up to more than `reachable_contacts` is rejected; without `reachable_contacts` the total is the split's sum. |
| `close_contacts`, `acquaintance_contacts` | whole numbers | optional | Split of the contacts by tie strength: close contacts buy at 2x the rate, acquaintances at 0.5x (an assumption; direction from Meer 2011). Together at most `reachable_contacts`; the rest count at 1x. |
| `source` | string | optional | Default `interview`. |
| `notes` | string | display | Who the contacts are. |
| `referral` | object or null | optional | The referral chain: `enabled` (true or false) and `opted_in_contacts` (whole number, at most `reachable_contacts`: people who ticked "tell me when it launches"). With `enabled` true the output gains a `referral` block. Nothing else in the run changes. |
| `referral_observed` | list or null | optional, needs `referral` | Observed figures after launch, one object per hop: `hop` (1 = sent directly by the creator; hops run 1, 2, 3 in order), `sent`, `opened` (at most `sent`), `bought` (at most `opened`), `reshared` (at most `opened`), all whole numbers. They update the reshare probability, the open rate and each hop's purchase rate. |

This is the hook for the future vouch/trust feature.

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
| `hours_per_week` | number, 0 or more | **required** | The 30-day time budget (hours x 4 weeks) and meeting capacity (that budget over 1.5 h per booking: a 1 h call plus 0.5 h prep). |
| `calls` | boolean | **required** | If false, meeting products are marked not feasible. |
| `income_target` | number (dollars per month) | optional | Each ticket reports the chance of reaching it. |

## audience

| Field | Type | Status | Used for |
|---|---|---|---|
| `platform` | string | display | For example `instagram`, `linkedin`. |
| `followers` | number, 0 or more | **required** | Sets the conversion prior, interpolated smoothly between Stan's follower tiers. |
| `avg_views_per_post` | number, above 0 | **required**, unless `posts` lists at least 10 usable posts, or `followers` is 0 | Reach centre = this x planned promotions x overlap discount. If it is null and there are enough posts, it is computed from them (and so is `std_views_per_post`). With 0 followers, no usable posts and no views given, the audience is a real zero: no promo impressions, and every sale comes from the warm network. |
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

Note on reach: The per-viewer conversion rate is now calibrated at realistic reach: typical views per post follow the YouNiverse slope (0.71) with 1.0 views per follower at 31,623 followers. Reach above that typical level still scales revenue linearly. A sublinear term for viral views from non-followers, who likely convert worse, is still open. So a profile whose views per follower are far above the typical curve gets revenue that scales one for one with those views.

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

## factors

The person factor sheet. An object with these 8 keys: `expertise_depth`, `credibility`, `transformation_strength`, `reach`, `audience_purchasing_power`, `niche_specificity`, `demand_pull`, `teaching_ability_and_capacity`. Each value is an object:

| Field | Type | Notes |
|---|---|---|
| `mean` | number 0 to 1 | The score. |
| `sd` | number | Its uncertainty, for the error bar. |
| `source` | string | `judged` (scored from the interview), `computed` (from the analytics) or `judged_and_computed`. |
| `basis` | string | One line on why the score is what it is. |
| `quotes` | list of strings | Verbatim quotes from the interview. At least one. |
| `insufficient_evidence` | boolean | True when the evidence is thin. |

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

The model warns about a factor with no quote, a score outside 0 to 1, a missing or unknown factor name, and, when the profile carries `interview`, a quote that does not appear word for word in the answers. The interview scores of `expertise_depth` and `credibility` are used as evidence in the experience step, next to the experience entries. The other factors are not used in the maths yet.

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
| `warm_count` | whole number, 0 to `count` and to `warm_asked` | optional, with `warm_asked` | How many of `count` came from contacts asked directly (friends, family, people messaged personally). They are left out of the per-view evidence (`count` less `warm_count` sales on `viewers`) and update the direct outreach rate instead. With them, `viewers` may be 0. |
| `warm_asked` | whole number | optional, with `warm_count` | How many contacts were asked. The outreach rate per contact q (the rate at `avg_price`, or the low-price rate, times the tie weighting per contact) gets a Beta update worth the prior's 5 pseudo-sales, (5 + warm_count) / (5 / q + warm_asked), and every product's outreach is scaled by that over q. Only with a `warm_network`. |

## launch_results[]

Optional. One entry per launched product, after the launch. With it the output gains an `after_launch` block (keep, pivot or too early); without it `after_launch` is null and nothing else in the run changes.

| Field | Type | Status | Used for |
|---|---|---|---|
| `product` | string | **required** | The launched product: must match a `candidate_products[].name` exactly. One entry per product. |
| `days` | whole number, 1 to 30 | **required** | Days since the launch that the figures cover. |
| `views` | number, more than 0 | **required** | Promo impressions: views of the posts promoting the product. |
| `sales` | whole number, 0 to `views` | **required** | All sales in the period. Sales from direct messages to contacts count here too; give them in `warm_sales` so they are taken out of the views' rate. |
| `price` | number, more than 0 | optional | The price actually charged; defaults to the candidate's price. |
| `warm_sent` | whole number, 0 to `warm_network.reachable_contacts` | optional | Contacts messaged directly for this product. Left out: every reachable contact is assumed messaged. Contacts messaged are used up for this product: continuing it gets no fresh sales from them, and another product may ask them again at the re-ask factor (0.5). |
| `warm_sales` | whole number, 0 to `sales` and to `warm_sent` | optional | Sales from those messages. Given, the outreach rate per contact is updated from them (Beta, worth the prior's pseudo-sales) and the other products' outreach moves by the pooled share rho. |

An unknown product, a repeated product, `sales` above `views`, or `days` outside 1 to 30 is a validation problem (a 400 from the API). So are `warm_sent` or `warm_sales` without a warm network with reachable contacts, `warm_sent` above `reachable_contacts`, and `warm_sales` above `sales` or `warm_sent`.

## candidate_products[]

| Field | Type | Status | Notes |
|---|---|---|---|
| `name` | string | **required** | Must be unique within the profile. |
| `type` | string | **required** | One of `download`, `course`, `meeting`, `membership`, `webinar`, `community`. Common synonyms are accepted (for example `1:1 call`, `digital download`, `workshop`). |
| `target_segment` | string | optional | Should match a `segments[].name`, whose share scales the product's reach. `all segments` (or `all`, `everyone`) means the whole audience and is neutral (segment factor 1.0): the base rate already describes the whole audience at average relevance. If missing or not listed, the share is treated as neutral (0.5) and a warning is raised; a missing segment raises no warning on a product that is infeasible anyway (a call when calls are off or no hours are left for them). |
| `thesis` | string | display | Why this person, why this buyer. |
| `fit_score` | number 0 to 1, or object, or list | **required** | From the interview. 0.5 is neutral. Maps to a conversion multiplier of 0.5 to 1.5. Three accepted forms, see below. |
| `price` | number, above 0 | optional | Defaults to the Stan average per sale for the type. |
| `topic` | string | display | What the product is about. |
| `download_kind` | `guide` or `template` | optional | Downloads only. A guide (about 5,000 words) takes 12 creation hours, a template or checklist 5. Default `guide`. |
| `sessions` | number, above 0 | optional | Webinars only. 8 creation hours per session. Default 1. |
| `setup_hours`, `weekly_hours` | numbers, 0 or more | optional | Judged hours for this product: they replace the format's sourced hours. Weekly hours count in every week of the 30-day window. Shown with `basis: "judged"` under the ticket's `hours`. |
| `key_risk` | string | optional | A product-specific risk given with the idea (for example compliance). It becomes the ticket's `key_risk`; the model's own risk moves to `notes`. |
| `source` | string | display | Where the idea came from. |
| `video_hours` | number, above 0 | optional | Courses only. Finished hours of video, at 40 creation hours each. Default 1. |
| `experience_relevance` | list | optional | How relevant each experience entry is to this product. Each item: `experience` (an entry's `title`), `level` (`same` 1.0, `adjacent` 0.6 or `unrelated` 0.2) and `reason` (one line). An entry with no judgement counts as `unrelated`, with a warning. |

### fit_score forms

The fit score is uncertain, so each Monte Carlo draw samples it from a beta distribution with the given mean and standard deviation.

| Form | Example | Meaning |
|---|---|---|
| number | `0.7` | Mean 0.7, default sd 0.1. |
| object | `{"mean": 0.7, "sd": 0.15}` | Mean and sd given. `sd` is optional (default 0.1); `"sd": 0` means certain. An optional `"source"` label such as `"judged"` is carried to the ticket as `fit_basis`. |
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
| `ranking_metric`, `ranking_near_tie`, `budget_binds`, `ranking_tie_break`, `rank_basis` | How tickets are ordered. With `budget_binds` (default true), products that fit the hours budget come first, over-budget products after them, infeasible products last. Inside each group: `p_sale` (default), `ev`, `ev_per_hour` or `sharpe`. Under `p_sale` (rule in `ranking_rule`): chance of a first sale, highest first; when a product is within `ranking_near_tie` (0.02 = 2 points) of the product directly above it, the one with the higher expected revenue goes above. Remaining ties go to revenue per creator-hour. `rank_basis` is `shown_figures`: the ranking compares the figures each ticket shows (chance to 4 decimals, revenue to the cent), fresh for re-simulated products. |
| `creator`, `audience`, `constraints`, `hours_budget_30_days` | Echo of the inputs that matter, plus the Stan tier. `audience.views_source` is `profile`, `posts` or `none` (no audience). |
| `reach_source`, `reach_note` | Where reach came from: `posts` (lognormal fit to the creator's own organic posts), `profile` (average views per post), `tier` (typical reach for the follower count) or `none` (0 followers and no views: exactly 0 promo impressions). The note is one sentence for display. |
| `surface` | Decision surface for the #1 ticket, or null with `--no-surface` (or when #1 is infeasible). Changes no ranking. `product`; `x` (`label` "Price ($)", `values`: 12 prices log-spaced from 0.25x to 4x the product's price, clamped to $5 to $500); `y` (`label` "Promo impressions (x expected)", or "Warm contacts (x current)" for a creator with no audience, `values`: 12 multipliers log-spaced from 0.25 to 4); `p_sale` and `expected` (12 x 12 grids: rows are y, columns are x, so `p_sale[i][j]` is at `y.values[i]`, `x.values[j]`); `current` (`x` the price, `y` 1.0, `p_sale`, `expected`, `expected_se`); `draws_per_point` (2,000), `axis` (`promo_impressions` or `warm_contacts`), `note`. Each price is one run on the #1 ticket's own seed and stream with everything else held fixed; the reach points reuse its draws. |
| `referral` | The referral chain, or null unless `warm_network.referral.enabled`. Reported only: it never changes the ranking or any ticket. Hop 1 is the creator's own messages to the opted-in contacts, whose buyers are already part of each ticket's warm sales; each opened recipient reshares with probability s (0.10) to k people (2.5), who open with probability o (0.5), simulated in every draw as a branching process to hop 6 (recipients at hop h ~ Poisson(s x k x openers at h - 1), openers ~ Binomial(recipients, o)). s and o are Beta priors worth 10 pseudo-recipients each, updated by `referral_observed`. The purchase rate per recipient at hop 1 is the ticket's warm outreach rate per contact; at hop h it is that x 0.5^(h - 1), and observed purchases scale each hop's rate by its Beta posterior over the prior (hops past the observed ones keep the deepest observed hop's factor). Buyers use the ticket's own creator draw for the warm channel. `r` (mean of s x k x o over the draws) and `r_interval` [p10, p90]; `by_hop[]` for the #1 ticket (the launched product when there are `launch_results`): `hop`, `recipients` (expected), `buyers` (expected), `recipients_p10`, `recipients_p90`, `buyers_p10`, `buyers_p90`; `extra_buyers` (expected buyers from hop 2 on); `per_ticket[]`: `name`, `p_first_sale_without` (the ticket's own chance), `p_first_sale_with` (adding the chain's buyers from hop 2 on, Poisson step integrated as for the ticket); `drops_off_at_hop` (the first hop where expected recipients fall below 1, or null); `observed` (null without `referral_observed`: `reshare_p` and `open_rate`, each `mean`, `p10`, `p90` of the posterior; `by_hop[]`: `hop`, `sent`, `opened`, `bought`, `reshared`, `purchase_rate_mean`); `assumptions` (four notes). The chain has its own random stream. |
| `after_launch` | The after-launch verdict (keep, pivot, next product or too early), or null without `launch_results`. Always the last key. `launched[]`: per launched product, `product`; `observed` (`days`, `views`, `sales`, `price`, `rate` = sales / views, `expected_sales` = predicted rate x views); `predicted_rate` (the conversion the ticket used); `posterior` (`mean`, `interval` [low, high], `interval_level` 0.8), Beta(alpha + sales, beta + views - sales) from the ticket's own Beta posterior; `posterior_with_creator` (`mean`, `interval`, `interval_level`: the true rate c x H, the product's conversion times the creator multiplier, given the launch, integrated over the prior's conversion draws and a grid over log H); `weight_on_observed` = views / (views + alpha + beta); `p_rate_at_least_predicted` (from `posterior_with_creator`); `creator_share` (this launch's rho); `warm` (null without a warm network: `sent`, `sent_assumed`, `sales` (null without `warm_sales`), `predicted_rate` per contact, `expected_sales` = predicted rate x sent, `posterior_rate` = (k + warm sales) / (k / predicted rate + sent) with k = 5 pseudo-sales, null without `warm_sales`). Sales and views here are those from the promo impressions: `sales` less `warm_sales` when given. `continue` and each of `alternatives[]`: `product`, `price`, `p_first_sale_next_30`, `ev`, `expected_sales`, `build_hours`, `feasible`, `fits_remaining_hours`, `evidence_views`, `evidence_sales` (the launch evidence that option was updated with), `warm_expected_sales` (direct outreach sales in the next 30 days), `reach_factor` (promo impressions against a fresh launch: 0.4 when continuing, the same audience having seen the offer; 1 otherwise), `warm_factor` (direct outreach against the main run: the warm update times the contacts available, 1 - sent / reachable when continuing and (1 - U) + U x 0.5 for another product, U the share of contacts already messaged). `remaining_hours` (the 30-day hours budget minus the launched products' creation hours, floored at 0); `verdict` (`too_early` when `weight_on_observed` is below `min_weight` 0.25, else, with the best alternative that fits `remaining_hours` (by the main ranking rule) ahead of continuing by more than the 2-point near-tie band in chance of a first sale: `pivot` when the launch underperformed (the predicted rate above the 80% interval of `posterior_with_creator`, `p_rate_at_least_predicted` below 0.1) and `next_product` when it did not (the launched product keeps selling on its own and the creator's next hours go into launching the alternative to a fresh audience); otherwise `keep` (continuing is best or within the band, or nothing else fits)); `switch_to` (the product to launch next on `pivot` or `next_product`, else null); `reason` (one line with the numbers); `pivot_brief` (null unless the verdict is `pivot`: `remaining_hours`; `max_price_for_50pct`, the highest whole-dollar price at which a new download with the candidates' average fit, aimed at the largest audience segment, keeps P(first sale in 30 days) at 0.5 or more under the revised beliefs, found by bisection from $5 to `max_price_searched` (where the calibrated price response stops, about $212), equal to it when even that price clears 0.5 and null when $5 does not; `max_price_searched`; `idea` (`type`, `fit_score`, `target_segment` of that hypothetical download); `must_differ_from` (`type`, `price`, `target_segment` of the flopped product, `rule` "change at least one"); `brief`, one line for display); `creator_share` (rho: the share of a launch's evidence that updates the other products, as rho x sales on rho x views x p_launched / p_other; it is the creator's share of the variance of the launched product's log rate in this profile's prior, Var(log H) / (Var(log H) + Var(log c)), about 0.92 for Marcus; the published real-world split, about 0.45, is noted in `assumptions[0]` but not used); `min_weight`; `assumptions` (four notes). The next 30 days are re-simulated on their own random stream with the same draw count: continuing needs no new build hours; another product must fit its build into `remaining_hours` (which also caps calls); direct outreach moves with the warm update when `warm_sales` is given, else with how far the evidence moved each product's conversion. |
| `key_assumption` | How the top product's chance of a first sale moves with the outreach purchase rate, or null without an outreach channel: `parameter`, `band` (which rate applies, by price), `base` and `range` (that rate and its range), `product`, `warm_share_of_expected_sales`, `flagged` (true when direct outreach carries at least half of the top product's expected sales; the note is then also in `model_warnings` and the summary), `p_sale` and `expected_revenue` (each at `low`, `base`, `high`), `p_sale_swing_points`, `note`. |
| `conversion_basis`, `conversion_note` | `prior_only` when there is no sales history, with a note that says conversion is prior-only until the first launch. Otherwise `prior_and_own_sales`. |
| `signals` | Read from the creator's own platform data, see below. |
| `warm_network` | `known_personally_share`, `reachable_contacts`, `close_contacts`, `acquaintance_contacts`, `weighted_contacts`, `tie_multiplier`, `source`, `applied`, `conversion_multiplier`, `warm_conversion_multiplier`, `outreach_rates` (`up_to_low_price`, `from_high_price`, `call`, `low_price`, `high_price`), `note`. Null without a warm network. |
| `creator_heterogeneity` | `applied`, `sigma_h` (the spread used, after own-data narrowing), `sigma_h_central` (1.6), `sigma_h_range` ([1.2, 2.0]), `sigma_warm` (the direct outreach channel's spread, same creator draw, after narrowing), `sigma_warm_central` (1.0), `sigma_warm_range` ([0.6, 1.6]), `weight_on_own_data` (w), `note`. |
| `stability` | Rank stability check, or null when switched off. `runs`, `seed`, `draws_per_product`, `base_ranking` (the check's own ranking at the base settings), `matches_engine_ranking` (against the selection-run ranking, which the check reranks), `base_top`, `shown_top` and `base_top_is_shown_top` (whether the fresh figures shown kept the same #1), `p_top_unchanged`, `mean_kendall_tau` (full ranking, infeasible products included), `top_share` (how often each product came first), `most_flipping_parameter` (null when no single parameter flips #1), `one_at_a_time` (per parameter: `base`, `range`, `flip_share`, `new_top`), `perturbations`, `note`. With a warm network the outreach rates that apply to the candidates (`outreach_rate_low_price` 1% to 15%, `outreach_rate_high_price` 0.5% to 8%, `outreach_rate_call` 1% to 3%) are ranged parameters, drawn on a log scale with the median at the central value. |
| `fit_spread` | Standard deviation of fit scores across products as `judged`, `after_experience` and `after_shrinkage`, with `threshold` (0.05). `warning` is set when the final spread is below it: "Judged fit scores are too uncertain to separate products much; ranking is driven mainly by format, price, segment and budget." `experience_warning` is set when the experience step itself flattened the products (`collapsed`). |
| `model_warnings` | Warnings about the run itself (the fit spread ones). They are also in `warnings`. |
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
| `fit_after_experience`, `experience` | The fit score after the experience step, and its detail: `applied`, `score` (E for this product), `sd`, `format_loading`, `expertise` and `credibility` (`mean`, `sd`), `factor` (their average), `fit_before`, `fit_after`, `multiplier`, `careers[]` (what the score is built from) and `entries[]` (each entry scored on its own, for transparency, with `counted_in` naming its career). Each item has every component: `title`, `roles`, `relevance_level`, `relevance_reason`, `relevance`, `seniority`, `tenure_years`, `tenure`, `years_since`, `recency`, `verification_level`, `verification`, `sd`, `outcomes`, `outcome_count`, `outcome`, `score`. Null without experience entries. |
| `fit_score`, `fit_sd`, `fit_source`, `fit_basis` | Fit as given: mean, sd, how the profile gave it (`number`, `mean_sd` or `samples`), and the optional `source` label of an object-form fit, for example `judged`. |
| `fit_shrinkage` | What the model used after shrinkage: `shrunk`, `sd_after`, `target`, `target_source`, `weight_on_score` (k), `tau`, `tau_floored`. |
| `feasible` | False for meetings when calls are off or there are no hours. |
| `price`, `price_source` | `stan_type_average` or `profile`. |
| `resimulated` | True for the top 2: their headline figures below come from a fresh, independent re-simulation. |
| `selection_run` | For re-simulated tickets, the figures from the run that ranked them (same keys as the headline figures). Otherwise null. |
| `revenue` | `mean`, `median` (the 50th percentile), `p10`, `p25`, `p75`, `p90`, `std` of 30-day revenue in dollars, all from the same draws. |
| `expected_sales`, `p_at_least_one_sale`, `p_hit_income_target` | Counts and probabilities. The chance of a sale integrates the Poisson step exactly, so it is steadier than counting draws. |
| `channels` | Where the expected sales come from: `promo_impressions` (the reach centre), `social_expected_sales` (the posts), `warm_expected_sales` (direct outreach), `warm_share` (null when there are no expected sales). The split is taken before any call cap and the two parts add up to `expected_sales`. With no promo impressions the `sanity` band is not checked. |
| `outreach_expected_sales` | Expected sales from direct outreach to the warm network's contacts, included in the revenue figures. 0 without a warm network or for an infeasible product. |
| `outreach_scale` | This product's conversion multiplier over the average across in-budget products; outreach sales are the flat figure times this. 0 for an infeasible product. |
| `launch` | `{"days": [1, ..., 7], "expected_sales": [...], "cart_close_day": null or 7}`: the ticket's expected sales split over a 7-day launch (40% on day 1, 65% by day 3; with `--cart-close`, 40% in the last two days). |
| `sanity` | `{"purchases_per_1000": x, "cold_traffic": 0.01, "warm_email": 186}`: implied purchases per 1,000 promo impressions (the final rate x 1,000) and the two reference bounds. A ticket outside the band gets a note and a model warning. `purchases_per_1000` is null when there are no promo impressions (no audience); the bounds are still sent. |
| `hours` | The creation hours behind `creator_hours`: `parts` (each with `part`, `hours`, `ai_cut`, `hours_after_ai`), `creation_hours`, `hours_per_sale`, `ai_assisted`, and `basis` (`sourced` from the format's estimates, or `judged` when the profile gives `setup_hours` or `weekly_hours`). |
| `creator_hours`, `revenue_per_creator_hour`, `within_time_budget`, `budget_flag` | Time cost. `budget_flag` is `"over budget: needs X hrs, you have Y"` for a product whose hours exceed the 30-day budget, else null. |
| `sharpe_like`, `ranking_metric_value` | Mean over spread of revenue per creator-hour, and the value of whichever metric ranked the tickets. |
| `capacity`, `p_capacity_binds` | Meeting cap and how often demand exceeds it. |
| `reach` | Promo impressions: `centre` (views summed over the promotion posts), `effective_centre` (inside the target segment), `sigma`, `source`, `source_note`, `p10`, `p50`, `p90`. |
| `conversion` | Purchases per promo impression: `tier`, `revenue_anchor`, `typical_reach` (typical views per post from the power-law curve x 6 x 0.6), `conversion_adjustment` (the tuned calibration factor), `base_conversion` (all at the follower count), `price_factor` (clipped to 0.5 to 1.5), `price_factor_unclipped`, `fit_factor` (after shrinkage), `format_factor`, `segment_share_used`, `segment_factor`, `purchasing_power_factor`, `warm_network_factor`, `stacked_multiplier`, `clip_factor`, `prior_mean`, `prior_pseudo_sales`, `prior_pseudo_viewers`, `posterior_mean`, `weight_on_own_data`, `alpha`, `beta`. |
| `drivers` | Waterfall from the base rate to the final rate, see below. |
| `key_risk`, `notes` | Plain sentences. |
| `fan_chart` | `day` (0 to 30), `p10`, `p25`, `p50`, `p75`, `p90`: cumulative revenue by day, all from the same draws. |

## tickets[].drivers

Made to render as a waterfall. `base_rate` times every step's `value` equals `final_rate`.

| Field | Notes |
|---|---|
| `unit` | Purchases per promo impression. |
| `base_rate`, `base_reason` | The rate implied by Stan's figures for this follower count, and where it comes from. |
| `steps[]` | In order: `price`, `fit`, `experience`, `fit_shrinkage`, `format`, `segment`, `purchasing_power`, `warm_network`, `clip`, `own_data`. Each has `key`, `label`, `value` (the multiplier), `rate_after` (the running rate) and `reason` (one line). |
| `final_rate` | The conversion rate the simulation is centred on (the posterior mean). |
| `clipped` | True if the stack of fit x format x segment x purchasing power x warm network hit the 0.33 to 3.0 band. |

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
| `revenue` | Combined `mean`, `median` (the 50th percentile), `p10`, `p25`, `p75`, `p90`, `std`, all from the same draws. |
| `p_at_least_one_sale`, `creator_hours`, `within_time_budget`, `revenue_per_creator_hour` | Combined. |
| `sharpe_like` | Mean over standard deviation of revenue per creator-hour. Heuristic. |
| `time_split` | Suggested share of time per product. Heuristic: half-Kelly style, capped at 70%. |
