# Validation: the engine's reach assumption against public data

This folder checks one assumption in the model engine against real data: **how many views a post gets per follower, and how that changes with audience size**. The engine uses this "typical reach" to turn Stan's tier revenue figures into a conversion rate. A smaller second test looks at list price and enrolment on Udemy.

Everything here is reproducible from public CC BY 4.0 data. The engine in `../model` is imported read-only.

## Run it

```
python3 -m venv validation/.venv
validation/.venv/bin/pip install numpy pandas
# download into validation/data/ (never committed):
#   df_timeseries_en.tsv.gz  https://zenodo.org/records/4650046  (571 MB)
#   df_channels_en.tsv.gz    https://zenodo.org/records/4650046  (6 MB, downloaded but not read)
#   udemy/udemy_courses.csv  https://zenodo.org/records/11202648 (unzip "Udemy Courses.zip")
validation/.venv/bin/python validation/run_validation.py
```

It runs in about 10 seconds and peaks at about 0.7 GB of memory. It writes `results.json` (every number below) and `reach_check.svg` (the chart). Only channel IDs, categories and counts are read; channel names are never loaded.

## Test B (headline): views per follower against audience size

**Data.** YouNiverse weekly channel statistics for English-language YouTube. We use the 2019 rows, and only these columns: channel ID, category, week, weekly views, subscribers and weekly uploads.

**Metric.** For each channel, views per new video is total 2019 views divided by total 2019 uploads. Views per subscriber is that figure divided by the channel's mean 2019 subscriber count. We keep channels present for at least 26 weeks that uploaded at least once in 2019: 120,357 of the 132,365 channels with 2019 rows.

**Engine side.** For the engine, typical reach per post per follower is `typical_reach(f) / (6 promotions x 0.6 overlap) / f` (`model/conversion.py`, `model/priors.py`). The chart also plots the separate calibration view rate (30%, 20%, 12% and 8% by tier).

![Views per subscriber per new video, real channels against the engine](reach_check.svg)

### Level: median and middle 50% by tier

| Subscribers | Channels | Real median | Real IQR | Engine at the bin's median size | Engine inside IQR? |
|---|---:|---:|---:|---:|:---:|
| Under 1K | 2 | n/a | n/a | n/a | not testable |
| 1K to 10K (fast growers only) | 7,433 | 4.16x | 1.43x to 15.0x | 22% | no |
| 10K to 100K | 79,250 | 1.98x | 0.68x to 6.86x | 16% | no |
| 100K to 1M | 28,750 | 1.11x | 0.41x to 3.49x | 14% | no |
| 1M+ | 4,922 | 0.70x | 0.26x to 2.05x | 2.3% | no |

The engine sits below the 25th percentile in every bin. At the median it is 8% to 13% of the real figure between 10K and 1M subscribers, and 3% above 1M.

**This level gap overstates the miss.** A channel's weekly views include views of its whole back catalogue, not just the videos released that week. Views per new video is therefore an upper bound on what one new post earns. Video-level data would separate the two, but it is a separate 14 GB file that was out of scope. Platform also matters: a YouTube subscriber is not an Instagram or TikTok follower. Read the level comparison as "the engine is at least conservative", not as "the engine is 10 times too low".

### Shape: slope of log views per video on log subscribers

Fitting `log(views per video) = a + b log(subs)` on all 120,357 channels gives **b = 0.71 (95% CI 0.707 to 0.720, HC1 robust; R squared 0.27)**. Views grow with audience, but less than in proportion, so views per follower fall as channels grow.

| Subscriber range | Real b (95% CI) | Engine b |
|---|---|---:|
| 10K to 32K | 0.74 (0.69 to 0.79) | 0.72 |
| 32K to 316K | 0.73 (0.70 to 0.75) | 0.95 |
| above 316K | 0.81 (0.78 to 0.85) | 0.00 |
| all midpoints, 316 to 316K | n/a | 0.84 |

The engine's pooled slope fitted on the same channels is 0.70, almost equal to the real 0.71, but that match is a coincidence. The engine has a steep segment (0.95) followed by a flat one (0, where `typical_reach` is held constant above the 100K+ midpoint). In the real data the slope stays between 0.73 and 0.81 throughout. The flat hold makes the engine's reach per follower fall as 1/followers above 316K, which the data does not show.

### Does niche matter? Slope by category

Across the 15 YouTube categories with at least 100 channels, b ranges from **0.44 (News and Politics) to 0.81 (Education)**. The standard deviation is 0.09 and the middle half runs 0.66 to 0.75. Most categories sit within 0.1 of the pooled 0.71. Niche matters more for the level: the median views per subscriber per new video ranges from 0.37x (News and Politics) to 4.4x (Music). That is about a 12-fold spread, larger than the gap between the 10K and 1M tiers. The full per-category table is in `results.json`.

## Test A (secondary): Udemy list price and enrolment

**Data.** 3,672 unique Udemy courses in four subjects (Business Finance, Graphic Design, Musical Instruments, Web Development).

**Model.** Paid courses only (n = 3,361 with a positive duration): `log(subscribers + 1) ~ log(price) + log(content hours) + level + publication year`. It is fitted within each subject, and pooled with subject fixed effects.

| | Elasticity of enrolment to list price (95% CI) |
|---|---|
| Pooled, subject fixed effects | **+0.61 (0.52 to 0.69)** |
| Business Finance | +0.68 (0.53 to 0.83) |
| Graphic Design | +0.95 (0.71 to 1.19) |
| Musical Instruments | +0.88 (0.59 to 1.17) |
| Web Development | +0.27 (0.18 to 0.37) |

Free courses have a median enrolment **6.6 times** that of paid courses (4.1x to 22.8x by subject).

**Reading it.** The `price` field is the *list* price, not the selling price. Udemy discounts heavily and almost permanently, so most buyers pay far less than list. Instructors with strong courses also tend to set a high anchor. A flat or positive slope is therefore expected, and **it does not refute the engine's price elasticity of -0.6**. The data cannot test that number. The free-to-paid ratio is the cleaner signal: moving from free to any price cuts take-up several-fold, which agrees in direction with a price penalty.

## What this does NOT validate

- **Conversion.** Neither test measures purchases from a creator's audience. The engine's conversion rates come from Stan's figures and remain unvalidated here.
- **Small accounts.** The YouNiverse sample was drawn from channels with 10K+ subscribers. There is no data under 1K, and the 1K to 10K bin holds only channels that later crossed 10K.
- **Platforms other than YouTube.** Instagram, TikTok and newsletter reach behave differently.
- **Credentials or expertise.** Nothing here tests whether a creator's background changes sales.
- **Product types.** Downloads, courses, memberships and community products are not separated.
- **1:1 pricing.** Coaching calls and consultations have no counterpart in either dataset, and Udemy list prices say little about price sensitivity.
- **Time.** All reach data is from 2019.

## Citations and licenses

- Manoel Horta Ribeiro and Robert West. *YouNiverse: Large-Scale Channel and Video Metadata from English-Speaking YouTube.* ICWSM 2021. Data: Zenodo, doi:10.5281/zenodo.4650046, CC BY 4.0. Docs: https://github.com/epfl-dlab/YouNiverse
- *Udemy Courses.* Zenodo, 2024, doi:10.5281/zenodo.11202648, CC BY 4.0 (no creator listed on the record).

The datasets are not redistributed here. `validation/data/` is gitignored.
