# nudge-lab

Tools for designing and analyzing randomized field experiments on learning persistence in an edtech product. Everything that ships with the repo runs on simulated students. Every simulated file, chart and report is labeled SYNTHETIC DATA, and no number in this repository comes from a real product or real users.

## The question

Does seeing your own progress keep you learning? A student who can see that they have finished twelve lessons, and how that compares with last week, may feel pulled to add a thirteenth. That is the idea behind the goal-gradient effect, where effort rises as a goal gets closer, and behind progress feedback more broadly. It could also backfire. A visible streak can turn a missed day into a reason to quit, and a progress bar on a hard topic can make the distance left look discouraging.

Asking students afterward is a weak test, because students who like the product also like its progress display. A proper test assigns the display to some students at random and compares them with the rest. The outcome should come from behavior, such as whether a student is still active four weeks later and how many sessions they complete per week. The test needs a plan written before the data arrives, a sample large enough to detect an effect worth caring about, and an analysis that counts every assigned student whether or not they looked at the display. This repository is a worked version of that plan.

## Install

Python 3.11 or newer.

```
git clone <this repository>
cd nudge-lab
python -m pip install -e ".[dev]"
```

Use `-e ".[cox]"` instead if you only want the optional Cox model without pytest. Without lifelines everything else works and the Cox step is skipped with a message in the report.

## Quickstart

Run the full example. It takes under a minute and writes to `examples/output/`.

```
python examples/run_demo.py
```

It reads `examples/experiment.toml`, writes a pre-registration, simulates 2,400 students, randomizes them in blocks, saves the audit log and the synthetic CSVs, runs the pre-registered analysis and writes `report.html` with the survival curve. The printed summary from a run:

```
SYNTHETIC DATA. Not real users.
students: 2400, sessions: 40628
primary active_d28: control 0.374, treated 0.429, ITT +0.055 (95% CI +0.016 to +0.093), p = 0.0053
log-rank p = 0.0215
Cox hazard ratio 0.89
```

The simulation was told to use a hazard ratio of 0.85, and the report prints the finite-sample true effects next to the estimates so you can see how close the analysis lands. The Cox estimate of 0.89 sits above 0.85. Likely causes are individual differences in churn, which pull Cox hazard ratios toward 1, and a lapse definition that only approximates the churn process. I did not isolate which one dominates.

The pieces can also be used on their own:

```python
import nudge_lab as nl

# How big an effect can 1,200 students per arm detect?
print("MDE for a 40% baseline:", round(nl.mde_proportion(0.40, 1200), 3))

# Simulated power if the display slows churn by 15%
params = nl.SynthParams(hazard_ratio=0.85)
res = nl.simulate_power(params, n_per_arm=1200, n_sims=100, seed=1)
print("power for active_d28:", res.power["active_d28"], "+/-", round(res.mc_se("active_d28"), 3))

# Simulate, randomize and estimate
exp = nl.generate_experiment(nl.SynthParams(n=2400), seed=7)
data = nl.build_outcomes(exp.students, exp.sessions, nl.OutcomeSpec())
itt = nl.itt_effect(data, "active_d28", "control", "progress_display", strata_cols=["grade_band", "prior_use"])
print(f"ITT {itt.estimate:+.3f}  95% CI [{itt.ci_low:+.3f}, {itt.ci_high:+.3f}]  true {exp.truth['ate_active_d28']:+.3f}")
```

Output:

```
MDE for a 40% baseline: 0.057
power for active_d28: 0.74 +/- 0.044
ITT +0.075  95% CI [+0.037, +0.114]  true +0.045
```

Run the tests with `python -m pytest`. They take a few seconds.

## What is in the package

| Module | What it does |
| --- | --- |
| `config` | Loads and validates the TOML experiment config |
| `randomize` | Permuted-block randomization within strata, audit log, balance table |
| `power` | Formula and simulation power, minimum detectable effects |
| `synth` | Synthetic students and session logs with a known built-in effect |
| `outcomes` | Active-at-day-t, sessions per week and time to lapse from session logs |
| `analysis` | ITT estimates, Kaplan-Meier, log-rank test, Cox model, Holm adjustment |
| `prereg` | Fills `templates/prereg.md` from the config |
| `report` | Self-contained HTML report |

## Design choices and why

Blocking. Students are randomized in permuted blocks within strata of grade band and prior usage. A simple coin flip can by chance put more heavy users in one arm, which adds noise to the comparison. Blocks keep the arms within a couple of students of each other in every stratum, so the comparison is between similar groups. Each stratum draws from its own random stream, so adding students to one stratum leaves every other stratum's assignments unchanged. Bruhn and McKenzie compare randomization methods in practice and find that stratification and matching do best in smaller samples.

Audit log. Randomization writes a JSON log with the seed, the design, per-stratum counts and a SHA-256 hash of the full assignment. `verify_audit` recomputes the hash from an assignment file, so a later edit to the file shows up. The log is meant to be committed next to the pre-registration.

Pre-registration from the config. The same TOML file produces the pre-registration, drives the randomization and defines the outcomes. That makes it harder for the plan and the analysis to drift apart. The template fixes one primary outcome, labels everything else exploratory and applies a Holm adjustment across the secondary family.

Intent-to-treat. Every randomized student is analyzed in the arm they were assigned to, whether or not they ever opened the progress display. A per-protocol comparison of students who viewed it against students who did not compares people who chose to look with people who chose not to, and engaged students tend to persist anyway. ITT answers the question a product team faces, which is what happens if we ship the display to everyone it is assigned to. The cost is that it understates the effect on students who actually saw it. Estimating that effect would need an instrument, which is outside this toolkit.

Persistence defined from logs. A student is active at day t if they have a session in the seven days starting at day t. A student lapses after seven days with no session. Students who have not lapsed by the end of follow-up are censored at their last session. The Kaplan-Meier curve and log-rank test use the lapse time and the Cox model adds a hazard ratio, stratified by the randomization strata. The Kaplan-Meier estimator and log-rank test are written from scratch, and the tests check them against lifelines when it is installed.

Simulation with known truth. The generator builds both potential outcomes for each student from shared random numbers and then reveals the one matching the assigned arm. That gives the tests an exact finite-sample answer to compare against. The power simulation reuses the same generator, so it includes covariate effects and individual churn differences that a closed-form formula leaves out. Formula-based minimum detectable effects are included as a check.

## Limitations

The simulator encodes assumptions. The baseline churn rate, the covariate effects and the shape of the treatment effect are round numbers picked to look plausible. A power figure from this generator tells you how the method behaves under those assumptions, and a real study would replace them with estimates from its own pre-period logs.

The treatment in the simulation only changes churn and the daily session probability. Real progress displays could also change what students do inside a session, or could push some students away. Nothing here models that.

Confidence intervals are normal approximations. They are fine at a few thousand students and unreliable for rare outcomes or very small strata, and `itt_effect` raises an error when a stratum has fewer than two students in an arm. There is no clustering, so a design that randomizes classrooms or schools would need cluster-robust errors that this package does not provide. The ITT effect is a difference in means with no covariate adjustment beyond stratum weighting. Time to lapse is measured in whole days, and the censoring rule treats a student as known to be active until their last session.

Only two arms and one treatment are supported. There is no sequential monitoring, so peeking at results before the planned sample is reached invalidates the stated error rates.

## References

Each entry was checked against a publisher, index or repository record for authors, year and venue. The one-line summaries come from abstracts and I did not read every full text.

- Hull, C. L. (1932). The goal-gradient hypothesis and maze learning. Psychological Review, 39(1), 25-44. Origin of the idea that effort rises as a goal gets closer.
- Kivetz, R., Urminsky, O., and Zheng, Y. (2006). The goal-gradient hypothesis resurrected: Purchase acceleration, illusionary goal progress, and customer retention. Journal of Marketing Research, 43(1), 39-58. Field experiments in reward programs, including a coffee-shop card where customers purchased faster as they approached a free coffee.
- Nunes, J. C., and Dreze, X. (2006). The endowed progress effect: How artificial advancement increases effort. Journal of Consumer Research, 32(4), 504-512. A car-wash loyalty card experiment where showing some progress already made raised the chance of completing the card.
- Milkman, K. L., Patel, M. S., Gandhi, L., Graci, H. N., and others (2021). A megastudy of text-based nudges encouraging patients to get vaccinated at an upcoming doctor's appointment. Proceedings of the National Academy of Sciences, 118(20), e2101165118. Nineteen text-message interventions tested at once in a field experiment with 47,306 patients.
- Milkman, K. L., and others (2021). Megastudies improve the impact of applied behavioural science. Nature, 600, 478-483. A 54-program, 61,293-member gym study in which experts forecasting the winners did poorly. The gym study is listed on the site of Penn's Behavior Change for Good initiative, which is the style of work this toolkit imitates.
- Bruhn, M., and McKenzie, D. (2009). In pursuit of balance: Randomization in practice in development field experiments. American Economic Journal: Applied Economics, 1(4), 200-232.
- Kaplan, E. L., and Meier, P. (1958). Nonparametric estimation from incomplete observations. Journal of the American Statistical Association, 53(282), 457-481.
- Cox, D. R. (1972). Regression models and life-tables. Journal of the Royal Statistical Society, Series B, 34(2), 187-220.

None of these papers tests a progress display in an education product. Whether goal-gradient effects carry over to learning persistence is the open question this toolkit is built to ask.

## License

MIT. See `LICENSE`.
