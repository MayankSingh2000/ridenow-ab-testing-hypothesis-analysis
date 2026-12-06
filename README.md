# RideNow: A/B Testing and Hypothesis Testing Project

An end-to-end statistical analysis of 6,000 cab bookings from a ride-hailing app. The project cleans messy data, engineers features, explores the data visually, runs a full A/B test on a new app version, and tests three further business hypotheses with effect sizes, assumption checks and post-hoc comparisons.

**Tools:** Python, pandas, NumPy, Matplotlib, Seaborn, SciPy, statsmodels, Jupyter Notebook

---

## Table of contents
1. [Business problem](#business-problem)
2. [Hypotheses](#hypotheses)
3. [Key results at a glance](#key-results-at-a-glance)
4. [Dataset](#dataset)
5. [Project workflow and notebook structure](#project-workflow-and-notebook-structure)
6. [Data cleaning](#data-cleaning)
7. [Feature engineering](#feature-engineering)
8. [Exploratory data analysis](#exploratory-data-analysis)
9. [A/B test: app v1.0 vs v2.0 (Hypothesis 1)](#ab-test-app-v10-vs-v20-hypothesis-1)
10. [Other hypothesis tests (Hypotheses 2 to 4)](#other-hypothesis-tests-hypotheses-2-to-4)
11. [Statistical methodology](#statistical-methodology)
12. [Business recommendations](#business-recommendations)
13. [Challenges and how they were handled](#challenges-and-how-they-were-handled)
14. [Limitations](#limitations)
15. [Skills demonstrated](#skills-demonstrated)
16. [Glossary](#glossary)
17. [Author](#author)

---

## Business problem

RideNow is a cab-booking app operating in six Indian cities (Kolkata, Mumbai, Delhi, Bengaluru, Hyderabad, Chennai) with four vehicle types (Auto, Mini, Sedan, SUV). About 1 in 6 bookings is cancelled, and customer experience varies across the day. The company released a new app version (v2.0) to half of its customers and needs to know whether it works before rolling it out to everyone.

**Goal:** use statistical analysis to find what drives cancellations, ratings and pricing, and to decide whether app v2.0 should be rolled out.

**Research questions**
1. Did app v2.0 reduce the cancellation rate compared with v1.0? (A/B test)
2. Do customer ratings differ between peak and off-peak hours?
3. Is payment type related to whether a booking is completed or cancelled?
4. Does fare per km differ across vehicle types?

---

## Hypotheses

The hypotheses and the significance level (alpha = 0.05) were written down before any testing, so the choice of test could not be influenced by the results.

| # | H0 (null) | H1 (alternative) | Test |
|---|---|---|---|
| 1 (A/B) | The cancellation rate of v2.0 is equal to or higher than v1.0 (p2 >= p1) | The cancellation rate of v2.0 is lower than v1.0 (p2 < p1) | Two-proportion z-test (one-sided) |
| 2 | Mean rating is the same in peak and off-peak hours | Mean rating differs between peak and off-peak hours | Independent t-test (Welch, two-sided) |
| 3 | Payment type and booking status are independent | Payment type and booking status are related | Chi-square test of independence |
| 4 | Mean fare per km is the same across all vehicle types | At least one vehicle type has a different mean | One-way ANOVA with Tukey HSD post-hoc test |

---

## Key results at a glance

| # | Question | Test | Statistic | p-value | Decision | Effect size |
|---|---|---|---|---|---|---|
| 1 (A/B) | Did v2.0 reduce cancellations? | Two-proportion z-test (one-sided) | z = -5.47 | 2.2e-08 | Reject H0 | -5.3 pp (95% CI -7.2 to -3.4), 27% relative drop |
| 2 | Do ratings differ at peak hours? | Welch t-test | t = 13.20 | 1.97e-38 | Reject H0 | 0.31 points lower, Cohen's d = 0.43 |
| 3 | Is payment type related to cancellation? | Chi-square test of independence | chi2 = 23.58 | 3.1e-05 | Reject H0 | Cramér's V = 0.063 (small) |
| 4 | Does fare per km differ by vehicle type? | One-way ANOVA + Tukey HSD | F = 228.9 | 2.4e-140 | Reject H0 | Eta squared = 0.106 |

All tests used a significance level of alpha = 0.05. Every p-value is also below 0.0125 (alpha divided by four tests), so the conclusions hold under a conservative Bonferroni correction for multiple testing.

![image alt](https://github.com/MayankSingh2000/ridenow-ab-testing-hypothesis-analysis/blob/main/visualization/cancellation_rate_by_app_version.png?raw=true)
![image alt](https://github.com/MayankSingh2000/ridenow-ab-testing-hypothesis-analysis/blob/main/visualization/rating_in_peak_vs_off_peak_hours.png?raw=true)
![image alt](https://github.com/MayankSingh2000/ridenow-ab-testing-hypothesis-analysis/blob/main/visualization/cancellation_by_payment_type.png?raw=true)
![image alt](https://github.com/MayankSingh2000/ridenow-ab-testing-hypothesis-analysis/blob/main/visualization/fare_per_km_by_vehicle_type.png?raw=true)

**Main findings**
- **App v2.0 works:** cancellations fell from 19.6% to 14.3% (a 27% reduction). The result held in all six cities and at customer level, and fare, wait time and rating were unchanged.
- **Peak-hour trips are rated lower** by about 0.31 points.
- **Cash bookings cancel most often** (20.3%), although payment type is only a modest driver.
- **Fare per km rises from Auto to SUV**, and every pair of vehicle types differs significantly.

---

## Dataset

`ridenow_bookings_raw.csv` is a synthetic dataset created for this project to mirror a ride-hailing business. The numbers are illustrative, and the focus is on the statistical method. The raw file has 6,045 rows and 14 columns, and it contains deliberate data-quality problems for the cleaning step. Customers were assigned to one app version each (about 2,056 customers, roughly 2.9 bookings per customer).

| Column | Type | Description |
|---|---|---|
| booking_id | text | Unique booking identifier |
| booking_datetime | text in raw, datetime after cleaning | Date and time of the booking (two formats mixed in the raw file) |
| customer_id | text | Customer identifier (each customer used only one app version) |
| customer_age | number | Age of the customer (valid range 18 to 70) |
| city | text | Kolkata, Mumbai, Delhi, Bengaluru, Hyderabad, Chennai |
| vehicle_type | text | Auto, Mini, Sedan, SUV |
| payment_type | text | UPI, Cash, Credit Card, Wallet |
| app_version | text | v1.0 (control) or v2.0 (treatment), assigned per customer |
| distance_km | number | Trip distance in kilometres |
| fare_inr | number | Fare in Indian rupees |
| surge_applied | text | Whether surge pricing was applied (Yes or No) |
| wait_time_min | number | Wait time for pickup in minutes |
| customer_rating | number | Rating from 1 to 5 (completed trips only) |
| booking_status | text | Completed or Cancelled |

---

## Project workflow and notebook structure

The notebook `ridenow_analysis.ipynb` follows these sections in order, and each analysis step is preceded by a Markdown cell stating what is done and why.

1. **Introduction:** business problem, research questions, hypotheses, alpha fixed at 0.05, analysis plan
2. **Data cleaning:** inspection, duplicates, inconsistent categories, mixed date formats, impossible values, missing values, before-and-after summary
3. **Feature engineering:** nine new columns for time, price, cancellation and grouping
4. **Exploratory data analysis:** summary statistics, overview charts, one chart per hypothesis, supporting charts, and a takeaway under every chart
5. **A/B test:** design, sample size, sample ratio check, balance checks, primary z-test, effect size, robustness checks, guardrail metrics, conclusion
6. **Other hypothesis tests:** t-test, chi-square and ANOVA with effect sizes and post-hoc comparisons
7. **Results summary:** one table of all tests, key findings, recommendations and limitations

Hypotheses are stated in the introduction and again right before each test. Exploratory charts use cautious wording ("appears", "looks") because charts alone cannot prove a difference.

---

## Data cleaning

The raw file had 6,045 rows. After cleaning, 6,000 reliable bookings remained.

| Issue found | Count | Fix applied | Why |
|---|---|---|---|
| Duplicate rows | 45 | Removed | Repeated bookings would inflate counts |
| Inconsistent city names | several variants (lower case, Bangalore, Calcutta) | Standardised to six cities | Each city must be one category |
| Inconsistent payment types | casing and trailing spaces | Standardised to four types | Chi-square would otherwise split one type into several |
| Mixed date formats | 30 rows in dd/mm/yyyy | Each format parsed separately | Letting pandas guess can swap days and months silently |
| Impossible ages | about 15 rows (0, 5, 150, 999) | Set to missing, then filled with the median | Values are errors |
| Negative wait times | about 10 rows | Set to missing, then filled with the city median | Time cannot be negative |
| Inflated fares (x100) | about 12 rows | Divided by 100 | A clear gap from normal fares (above 6,000 vs a normal maximum below 800) showed a typing error |
| Missing age | 91 | Median fill | Robust to outliers |
| Missing distance | 185 in the raw file (180 after de-duplication) | Median by vehicle type, flagged in `distance_imputed` | Rows kept for other analyses, excluded from the fare-per-km test |
| Missing wait time | 149 | Median by city | Wait time varies by city |
| Missing ratings | 1,023 in the raw file (1,018 after de-duplication) | Left as is | Cancelled trips have no rating, so these are legitimate |

**Missing values before and after cleaning**

| Column | Before (raw) | After |
|---|---|---|
| customer_age | 91 | 0 |
| distance_km | 185 | 0 |
| wait_time_min | 149 | 0 |
| customer_rating | 1,023 | 1,018 (cancelled trips only) |
| All other columns | 0 | 0 |

**Verification:** after cleaning, the number of missing ratings (1,018) equals the number of cancelled bookings exactly, and no completed booking is missing a rating.

---

## Feature engineering

Nine columns were added to the cleaned data, plus the `distance_imputed` flag from cleaning, giving 24 columns in the final features file.

| New column | How it is made | Used for |
|---|---|---|
| hour | Hour of the booking time | Peak flag and heatmap |
| day_of_week | Name of the weekday | Heatmap |
| month | Name of the month | Monthly trend |
| is_weekend | 1 for Saturday or Sunday | Weekday vs weekend patterns |
| is_peak | 1 for hours 8 to 10 and 17 to 20 | Hypothesis 2 |
| fare_per_km | Fare divided by distance | Hypothesis 4 |
| cancelled_flag | 1 if cancelled, else 0 | Hypothesis 1 and the A/B test |
| age_group | Bins: 18-25, 26-35, 36-45, 46-70 | Charts |
| wait_bucket | Bins: 0-5, 5-10, 10+ minutes | Charts |
| distance_imputed | 1 if the distance was filled during cleaning | Excluding rows from Hypothesis 4 |

**Group sizes:** 1,728 peak bookings and 4,272 off-peak; age groups of 1,479 (18-25), 2,558 (26-35), 1,637 (36-45) and 326 (46-70); wait buckets of 522 (0-5 min), 3,856 (5-10 min) and 1,622 (10+ min).

Peak hours use conventional commute times (morning and evening rush), because booking volume is spread evenly across the day. Fare per km includes the base fare, so very short trips have a high value per km (overall mean about 21, from about 6 to about 89).

---

## Exploratory data analysis

**Summary statistics (6,000 bookings)**

| Measure | Value |
|---|---|
| Cancelled bookings | 1,018 (17.0%) |
| Completed bookings | 4,982 (83.0%) |
| Average fare | ₹161.66 (median ₹138, range ₹45 to ₹787) |
| Average distance | 9.25 km (median 7.9 km, maximum 45 km) |
| Average wait time | 8.57 minutes (range 1 to 19.2) |
| Average rating (completed trips) | 4.09 out of 5 |
| Average customer age | 31.7 years |

**Findings from the charts**
- **Bookings by city:** Mumbai (1,374) and Delhi (1,304) lead, together about 45% of bookings. Bengaluru has 1,184, Kolkata 845, Hyderabad 714 and Chennai 579.
- **Completed vs cancelled:** 17.0% of bookings are cancelled, roughly 1 in 6.
- **Monthly trend:** bookings are stable at 439 to 540 per month, with January the busiest and February (439) and November (454) the quietest. There is no strong seasonality.
- **Day by hour heatmap:** demand is spread evenly across hours and days, with most cells between about 20 and 55 bookings and no clear rush-hour block. The few dark cells look like random variation.
- **Distance and fare distributions:** both are right-skewed. Most trips are short (about three quarters under 12 km), with a long tail of longer ones.
- **Wait time by city:** Bengaluru (about 9.6 minutes), Mumbai (about 9.2) and Delhi (about 8.8) have the longest waits. Hyderabad is about 7.7, and Chennai and Kolkata about 7.3.
- **Distance vs fare:** fare rises steadily with distance, and surge-priced trips sit consistently above non-surge trips at every distance. A vertical line of points at about 8 km comes from filling missing distances with the median.
- **Correlations:** distance and fare are strongly correlated (0.86). Wait time has a weak negative correlation with rating (-0.17). Other numeric pairs, including cancellation against distance, fare, age and wait time, are close to zero.
- **Patterns that became hypotheses:** cancellation rate by app version (19.6% vs 14.3%), mean rating at peak vs off-peak (4.18 vs 3.87), cancellation share by payment type (Cash about 20% down to Wallet about 14%), and fare per km by vehicle type (rising from Auto to SUV).

A chart of cancellation by wait-time bucket was checked and left out, because the rates were close across buckets (roughly 16% to 18%) and did not support a clear story.

---

## A/B test: app v1.0 vs v2.0 (Hypothesis 1)

### Design
- **Control (A):** customers on app v1.0. **Treatment (B):** customers on app v2.0.
- **Assignment:** each customer saw only one version, split roughly 50/50. This was verified in the data: no customer appears under both versions.
- **Primary metric:** cancellation rate.
- **Guardrail metrics:** fare, wait time and customer rating (v2.0 must not make them worse).
- **Minimum effect worth detecting:** a drop from 20% to 15% (5 percentage points).
- **Unit of analysis:** bookings, with a customer-level check as a robustness test.
- **Hypotheses:** H0: the cancellation rate on v2.0 is equal to or higher than on v1.0 (p2 >= p1). H1: it is lower (p2 < p1).
- **Test:** one-sided two-proportion z-test, alpha = 0.05.

### Sample size
To detect a drop in cancellation rate from 20% to 15% with 80% power at alpha = 0.05, about **903 observations per group** are needed. The experiment had 3,044 (v1.0) and 2,956 (v2.0) bookings, and 1,030 and 1,026 customers, so it is well powered even when counting customers only. The calculation used a two-sided alpha, which is slightly conservative for a one-sided test.

### Validity checks

**Sample ratio check (chi-square goodness of fit).** H0: customers are split 50/50. Result: 1,030 customers on v1.0 and 1,026 on v2.0, chi-square = 0.008, p = 0.93. The split matches the intended 50/50, so the assignment worked.

**Balance checks.** H0: the column has the same distribution (or mean) in both groups. A high p-value is the desired result.

| Column | Test | p-value | Result |
|---|---|---|---|
| Vehicle type | Chi-square | 0.984 | Balanced |
| Payment type | Chi-square | 0.852 | Balanced |
| Customer age | t-test | 0.739 | Balanced (31.70 vs 31.77) |
| Distance (km) | t-test | 0.882 | Balanced (9.26 vs 9.24) |
| City | Chi-square | 0.021 | Slight imbalance |

City showed a statistically significant imbalance. With five checks at alpha = 0.05, there is roughly a 1 in 4 chance that at least one falls below 0.05 purely by chance, so this is not unexpected. Mumbai had slightly more v1.0 bookings, and the other cities were close to 50/50. Because city could in principle affect cancellations, the result was checked within each city (see robustness checks).

### Primary result

| Version | Cancelled | Bookings | Cancellation rate |
|---|---|---|---|
| v1.0 | 596 | 3,044 | 19.6% |
| v2.0 | 422 | 2,956 | 14.3% |

z = -5.47, p = 2.2e-08, so H0 is rejected. The lower rate on v2.0 is very unlikely to be due to chance.

### Effect size
- Absolute difference: **-5.3 percentage points** (19.58% to 14.28%).
- Relative lift: **-27.1%** (v2.0 cancels roughly 27% less often).
- 95% confidence interval for the difference: **-7.2 to -3.4 percentage points**. The whole interval is below zero, and even the cautious end is a meaningful improvement.
- The observed drop is slightly larger than the 5 points the sample size was designed to detect.

### Robustness checks

**Within each city.** v2.0 had a lower cancellation rate in all six cities.

| City | v1.0 | v2.0 | Difference |
|---|---|---|---|
| Bengaluru | 22.1% | 14.0% | -8.1 pp |
| Chennai | 17.5% | 10.9% | -6.6 pp |
| Delhi | 16.1% | 15.3% | -0.8 pp |
| Hyderabad | 19.2% | 14.8% | -4.4 pp |
| Kolkata | 22.7% | 15.1% | -7.6 pp |
| Mumbai | 19.9% | 14.2% | -5.7 pp |

Delhi's gap is small. Each city has far fewer bookings than the full sample, so individual city gaps are noisy and were not tested separately. The direction is the same everywhere, so the result is not explained by the city imbalance.

**Customer level.** Each customer has about three bookings, so bookings from the same customer are not fully independent. Repeating the test with one cancellation rate per customer (1,030 vs 1,026 customers, Welch t-test, one-sided) gave v1.0 = 20.1% and v2.0 = 14.9% (t = -4.45, p = 0.000005). The conclusion is unchanged, so it does not depend on treating bookings as independent.

### Guardrail metrics
H0: the mean is equal in both versions. A high p-value is the desired result. Rating uses completed trips only.

| Metric | v1.0 | v2.0 | p-value | Result |
|---|---|---|---|---|
| Fare (INR) | 161.40 | 161.93 | 0.826 | No significant change |
| Wait time (min) | 8.58 | 8.56 | 0.789 | No significant change |
| Rating (completed trips) | 4.08 | 4.10 | 0.400 | No significant change |

v2.0 reduced cancellations without changing fares, wait times or ratings, so there is no sign of harmful side effects.

### A/B test conclusion

| Question | Finding |
|---|---|
| Was the experiment valid? | Yes. The split was 50/50 (p = 0.93), and groups were balanced on vehicle, payment, age and distance. City was slightly imbalanced (p = 0.021). |
| Did v2.0 reduce cancellations? | Yes. 19.6% to 14.3% (p < 0.001). |
| By how much? | 5.3 percentage points, a 27% relative reduction (95% CI: 3.4 to 7.2 points). |
| Is the result robust? | Yes. It is consistent in all six cities and at customer level. |
| Any harm? | No significant change in fare, wait time or rating. |

**Decision: roll out app v2.0 to all customers.**

---

## Other hypothesis tests (Hypotheses 2 to 4)

### Hypothesis 2: customer rating, peak vs off-peak (Welch t-test)
- **H0:** the mean rating is the same in peak and off-peak hours. **H1:** it differs. Two-sided, alpha = 0.05.
- **Data:** completed trips only (4,982), because cancelled trips have no rating.
- **Assumption check:** both groups are large and have similar spread. Welch's version does not need equal variances. Ratings are whole numbers, so the test relies on the large sample size.

| Group | Ratings | Mean | Standard deviation |
|---|---|---|---|
| Off-peak | 3,582 | 4.180 | 0.692 |
| Peak | 1,400 | 3.874 | 0.753 |

- t = 13.20, **p = 1.97e-38**, so H0 is rejected.
- Mean difference **0.306 points** (95% CI: 0.261 to 0.352). Cohen's d = **0.43**, a small-to-medium effect.
- **Conclusion:** peak-hour trips are rated lower. The test shows that the difference exists, not why. Longer waits or surge pricing are possible causes that need separate analysis.

### Hypothesis 3: payment type and booking status (chi-square)
- **H0:** payment type and booking status are independent. **H1:** they are related. Alpha = 0.05.

| Payment type | Cancelled | Completed | Cancellation rate |
|---|---|---|---|
| Cash | 364 | 1,429 | 20.3% |
| UPI | 406 | 2,090 | 16.3% |
| Credit Card | 129 | 704 | 15.5% |
| Wallet | 119 | 759 | 13.6% |

- chi-square = 23.58, df = 3, **p = 0.000031**, so H0 is rejected.
- **Assumption check:** the smallest expected count is 141, well above the minimum of 5.
- Cramér's V = **0.063**, a small effect.
- **Conclusion:** payment type and cancellation are related, and cash bookings cancel most often (about 7 percentage points more than wallet). The effect is modest, so payment type is a contributing factor and not a major driver. The chi-square test shows that groups differ overall, not which pairs differ, so the cash comparison is descriptive.

### Hypothesis 4: fare per km across vehicle types (one-way ANOVA)
- **H0:** mean fare per km is the same for Auto, Mini, Sedan and SUV. **H1:** at least one differs. Alpha = 0.05.
- **Data:** 5,820 bookings with an original distance (180 bookings with imputed distance excluded, because fare per km depends on distance).
- **Assumption check:** standard deviations are similar across groups (8.3 to 9.4) and all groups are large. The data is right-skewed, which the large sample sizes tolerate.

| Vehicle type | Bookings | Mean fare per km (₹) | Median | Standard deviation |
|---|---|---|---|---|
| Auto | 1,635 | 17.97 | 15.27 | 9.44 |
| Mini | 1,954 | 19.59 | 17.12 | 8.87 |
| Sedan | 1,486 | 22.83 | 20.50 | 8.30 |
| SUV | 745 | 27.41 | 24.81 | 8.95 |

- F = 228.9, **p = 2.4e-140**, so H0 is rejected.
- Eta squared = **0.106**, so vehicle type explains about 11% of the variation in fare per km.

**Post-hoc comparisons (Tukey HSD)**

| Comparison | Mean difference (₹/km) | 95% CI | Significant? |
|---|---|---|---|
| Mini - Auto | +1.62 | 0.86 to 2.39 | Yes |
| Sedan - Auto | +4.86 | 4.04 to 5.68 | Yes |
| SUV - Auto | +9.44 | 8.43 to 10.45 | Yes |
| Sedan - Mini | +3.24 | 2.45 to 4.02 | Yes |
| SUV - Mini | +7.81 | 6.83 to 8.80 | Yes |
| SUV - Sedan | +4.58 | 3.55 to 5.61 | Yes |

- **Conclusion:** every pair of vehicle types differs significantly, and the ranking is Auto < Mini < Sedan < SUV. Fare per km includes the base fare, so short trips have a high value per km, which adds spread within each group. Excluding the imputed distances changes the group means by 0.1 or less.

### Summary of all tests

| # | Question | Test | Statistic | p-value | Decision | Effect size | Business meaning |
|---|---|---|---|---|---|---|---|
| 1 (A/B) | Did v2.0 reduce cancellations? | Two-proportion z-test | z = -5.47 | 2.2e-08 | Reject H0 | -5.3 pp, -27% | v2.0 cancels far less often |
| 2 | Do ratings differ at peak? | Welch t-test | t = 13.20 | 1.97e-38 | Reject H0 | d = 0.43 | Peak-hour trips are rated lower |
| 3 | Is payment type related to cancellation? | Chi-square | chi2 = 23.58 | 3.1e-05 | Reject H0 | V = 0.063 | Cash cancels most (20.3%) |
| 4 | Does fare per km differ by vehicle? | One-way ANOVA | F = 228.9 | 2.4e-140 | Reject H0 | eta squared = 0.106 | Fare per km rises from Auto to SUV |

---

## Statistical methodology

**Tests and the reasons for choosing them**

| Question type | Test | Why this test |
|---|---|---|
| Compare two proportions (cancellation rates) | Two-proportion z-test | Outcome is yes or no in two independent groups |
| Compare two means (ratings, fare, wait time, age, distance) | Welch t-test | Two groups, no assumption of equal variance |
| Association between two categories | Chi-square test of independence | Both variables are categorical |
| Compare more than two means | One-way ANOVA with Tukey HSD | Four vehicle types, so pairwise t-tests would inflate false positives |
| Check an intended split | Chi-square goodness of fit | Compares observed counts with equal expected counts |

**Formulas used**
- Sample size per group: n = (z(1 - alpha/2) + z(power))^2 x [p1(1 - p1) + p2(1 - p2)] / (p1 - p2)^2
- Two-proportion z-statistic: z = (p2 - p1) / sqrt( p(1 - p) x (1/n1 + 1/n2) ), where p is the pooled proportion
- Confidence interval for the difference: (p2 - p1) plus or minus 1.96 x sqrt( p1(1 - p1)/n1 + p2(1 - p2)/n2 )
- Cohen's d: difference in means divided by the pooled standard deviation
- Cramér's V: sqrt( chi2 / (n x (min(rows, columns) - 1)) )
- Eta squared: between-group sum of squares divided by total sum of squares

**Conventions:** alpha = 0.05 for every test, and the A/B test is one-sided because the business question is whether v2.0 reduces cancellations. For balance checks and guardrails, a high p-value is the desired outcome. Every result is reported with an effect size, because a small p-value shows that an effect exists but not how large it is.

---

## Business recommendations

1. **Roll out app v2.0 to all customers.** Cancellations dropped by about 5 percentage points with no side effects on fare, wait time or rating.
2. **Investigate cash cancellations.** Cash has the highest cancellation rate. Test incentives for digital payments in an A/B test before making any change, since this analysis shows a relationship, not a cause.
3. **Improve the peak-hour experience.** Ratings are lower at peak times, and longer waits are weakly linked to lower ratings (correlation -0.17). Look at driver supply during 8 to 10 am and 5 to 8 pm.
4. **Review wait times in Bengaluru and Mumbai.** They have the longest average waits (about 9 to 10 minutes) and are among the largest markets.

---

## Challenges and how they were handled

| Challenge | How it was handled |
|---|---|
| Two date formats in one column | Parsed each format separately, then checked that there were no missing dates and the range was 1 Jan to 31 Dec 2025 |
| Missing distances filled with the median created a vertical stripe in the distance vs fare chart and distorted fare per km | Added a `distance_imputed` flag and excluded those rows from Hypothesis 4 |
| City was slightly imbalanced between app versions (p = 0.021) | Reported it openly, explained it by chance across five checks, and confirmed the A/B result in every city |
| Bookings from the same customer are not independent | Repeated the A/B test with one value per customer |
| Ratings are whole numbers, so box plots of peak vs off-peak looked identical (same median) | Used a bar chart of means for the exploratory chart and a Welch t-test for the formal comparison |
| Heatmap showed no rush-hour pattern in volume | Reported this honestly and defined peak hours using conventional commute times |
| Weak pattern between wait time and cancellation | Left it out instead of building a story on a weak signal |

---

## Limitations

- The dataset is simulated to mirror a ride-hailing business, so the numbers are illustrative and the focus is on the method.
- Only the A/B test (Hypothesis 1) involved random assignment. Hypotheses 2 to 4 compare naturally occurring groups, so they show differences, not causes.
- The A/B test measured cancellation over one period. Long-term effects of v2.0 are not covered.
- City was slightly imbalanced between app versions (p = 0.021). This was handled with a within-city check and not by statistical adjustment.
- About 3% of bookings had missing distances filled with a median. They were excluded from the fare-per-km analysis.
- Ratings are whole numbers, so the t-test relies on the large sample size for its reliability.
- Fare per km includes the base fare, so it overstates the per-km price of very short trips.

---

## Skills demonstrated

- Data cleaning and validation with pandas
- Feature engineering and exploratory data analysis
- Data visualisation with Matplotlib and Seaborn
- Experiment design: sample size and power, sample ratio check, balance checks, guardrail metrics
- Hypothesis testing: z-test, t-test, chi-square, ANOVA and Tukey post-hoc comparisons
- Effect sizes (Cohen's d, Cramér's V, eta squared) and confidence intervals
- Robustness checks and honest reporting of limitations
- Translating statistical results into business recommendations

---

## Repository structure and file descriptions

```
ridenow-ab-testing/
├── README.md
├── requirements.txt
├── ridenow_analysis.ipynb
├── data/
│   ├── ridenow_bookings_raw.csv
│   ├── ridenow_bookings_clean.csv
│   └── ridenow_bookings_features.csv
├── images/
└── ridenow_results_summary.csv
```

| File | Description |
|---|---|
| `ridenow_analysis.ipynb` | Full analysis notebook, from introduction to results summary |
| `data/ridenow_bookings_raw.csv` | Raw synthetic dataset (6,045 rows, 14 columns) with deliberate data-quality problems |
| `data/ridenow_bookings_clean.csv` | Cleaned dataset (6,000 rows) including the `distance_imputed` flag |
| `data/ridenow_bookings_features.csv` | Cleaned dataset with engineered features (6,000 rows, 24 columns) |
| `ridenow_results_summary.csv` | Table of all four hypothesis test results |
| `images/` | Charts used in this README |
| `requirements.txt` | Python libraries and versions used |

---

## Glossary

| Term | Meaning |
|---|---|
| Null hypothesis (H0) | The default assumption of no difference or no relationship |
| Alternative hypothesis (H1) | The claim being tested, that there is a difference or relationship |
| Alpha | The threshold for rejecting H0 (0.05 here) |
| p-value | How likely a result at least this extreme would be if H0 were true |
| A/B test | A controlled experiment comparing a control group with a treatment group |
| Guardrail metric | A metric that must not get worse when a change is rolled out |
| Sample ratio check | A test that the observed split between groups matches the intended split |
| Balance check | A test that the groups started out similar on other characteristics |
| Confidence interval | A range of plausible values for the true effect |
| Effect size | How large a difference or relationship is, independent of sample size |
| Cohen's d | Effect size for a difference in means |
| Cramér's V | Effect size for an association between two categories (0 to 1) |
| Eta squared | Share of variation explained by the groups in an ANOVA |
| Post-hoc test | A follow-up comparison that finds which groups differ after ANOVA |
| Imputation | Filling missing values with an estimate, such as the median |

---

## Author

**Mayank Singh |
Aspiring Data Analyst | SQL | Power BI | Excel | Python**

Passionate about transforming raw data into meaningful insights through data cleaning, exploratory data analysis, visualization, and business reporting.

Currently seeking entry-level Data Analyst opportunities where I can apply my analytical and technical skills to solve real-world business problems.

GitHub: https://github.com/MayankSingh2000

LinkedIn: www.linkedin.com/in/mayank-singh-aaa112135

---

⭐ If you find this project useful, feel free to explore the files, documents and its analytical findings.

**Thank you for visiting!**

