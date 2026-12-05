# Report outline: Smart Traffic Management (Project C)

Numbers below come from the full run of `scripts/run_all.py` (files under `results/`). Delay is mean delay per vehicle in seconds, ± half-width of the 95% confidence interval over seeds. Citations are in `references.bib`.

## 1. Problem and setup

- Goal: reduce congestion at one four-way intersection, and predict next-hour traffic volume to support that.
- SUMO [lopez2018sumo]: two lanes per approach (through/right and left), 300 m arms, 13.89 m/s.
- Four green phases in fixed order: NS through/right, NS left, EW through/right, EW left.
- Safety layer that no method can override: 3 s yellow, 2 s all-red, green 8 to 60 s.
- Episode: 300 s warm-up (not measured) and 900 s measured. Metric definitions: see `README.md`.

## 2. Data and simulator choice

- UCI Metro Interstate Traffic Volume [hogue2019metro]: 48,204 rows, 2012-10-02 to 2018-09-30.
- Cleaning: 7,629 duplicate hours removed (first row kept), holiday flag spread to the whole day, 10 temperatures of 0 K and 1 extreme rain value filled from the previous hour. Missing hours are not filled. Longest gap: August 2014 to June 2015 (308 days).
- Split by the year of the predicted hour: train 2012-2016 (17,287 rows), validation 2017 (8,522), test 2018-01-01 to 2018-09-30 (6,437).
- Why SUMO: established, citable, repeatable with a seed, has a viewer. Why this dataset: real hourly volumes with weather and holidays over six years.
- Demand levels from training-year percentiles 25 / 50 / 90: 1204, 3339 and 5822 veh/h, rescaled to 431, 1194 and 2082 veh/h at the intersection (99th percentile maps to 2400).

## 3. Scenarios and fairness

- Training: 3 levels × 3 direction patterns × seeds 1-3. Validation: same combinations, seeds 101-105 (only used to choose the final GA plans and GP rule).
- Test A: same combinations, 10 unseen seeds (90 episodes per method).
- Test B: unseen conditions, 40 % left turns at each level, and demand changing light → heavy → medium at 0, 400 and 800 s of simulation time, so the measured 900 s hold 100 s light, 400 s heavy and 400 s medium (40 episodes per method).
- Test C: three real days from 2018 (Tuesday-Thursday 2018-05-22, Saturday 2018-06-16, holiday 2018-05-28), 15 simulated minutes per real hour, queues carried over, 10 seeds each.
- Every method sees identical vehicles (arrivals are written into the route file from the scenario seed).

## 4. Baseline and reference

- Baseline: fixed 30 / 15 / 30 / 15 s at every demand level.
- Reference (not a required baseline): SUMO actuated control with the same phases and min/max green.

## 5. GA: optimised fixed timing

- Chromosome: 4 integer green times in [8, 60] s. One evolution per demand level.
- Fitness (minimise): mean delay + 0.1 × longest queue, averaged over 9 training scenarios. Delay is the main goal; the queue term (10 queued vehicles cost as much as 1 s of delay) discourages plans that let the total queue at the intersection (all eight incoming lanes together, at its peak) grow long.
- Operators: tournament selection (size 3) keeps pressure moderate; blend crossover (alpha 0.5, probability 0.7) suits numeric genes; Gaussian mutation (sigma 5 s, per gene 0.25, probability 0.3) makes local changes; genes are rounded and clipped; 2 elites so the best plan is never lost.
- Settings: population 30, 30 generations, 3 independent runs per level.
- Cost: 24,993 simulated episodes in about 9 minutes on 11 processes (identical plans are not re-simulated).

| Level | Final plan (NS, NS left, EW, EW left) | Best training fitness, mean ± sd over 3 runs |
|---|---|---|
| light | 9, 8, 12, 8 | 24.58 ± 0.48 |
| medium | 22, 8, 21, 8 | 32.92 ± 0.11 |
| heavy | 42, 9, 45, 11 | 82.30 ± 1.73 |

Figure: `results/plots/fitness_curves.png`.

## 6. GP: evolved adaptive rule

- Every 5 s after minimum green, one expression scores each of the 4 phases; the highest score gets green, ties keep the current phase, at 60 s the best other phase takes over.
- Terminals (per phase): queue, total waiting time, longest wait, approaching vehicles, time since served, is green, green elapsed (0 for phases that are not green), queue of the other phases, constants (random in [-1, 1], and 1, 5, 10).
- Functions: add, sub, mul, protected divide (returns 1 when the denominator is near 0), min, max, if-greater.
- Fitness (minimise): mean delay + 1.0 × vehicles waiting over 120 s + 0.5 × switches per minute + 0.05 × tree nodes. Unsafe signal behaviour cannot happen: the safety layer enforces yellow, all-red and green limits.
- Constraints and operators: maximum depth 6; tournament 3; subtree crossover (0.7); subtree or point mutation (0.2); 2 elites. Each generation trains on 6 rotating scenarios (2 per level); the 5 best final trees are re-scored on all 27.
- Settings: population 100, 30 generations, 3 runs. Cost: 50,385 episodes in about 24 minutes.
- Runs: training fitness 31.30, 36.70, 37.53; validation 30.40, 35.45, 35.71. Run 0 was chosen on validation.

Final rule (11 nodes, `results/gp/best_tree.png`):

```
if_gt(mul(approaching, is_green), max(5, is_green), approaching, pdiv(wait_max, 10))
```

In words:
- A red phase scores (longest wait among its vehicles) / 10.
- The green phase, while more than 5 vehicles are still driving towards it, scores that number of vehicles.
- With 5 or fewer approaching, the green phase is scored like the others.

So green is held while a platoon is arriving, and is given up once some other phase's longest wait, divided by 10, is larger. With 8 vehicles approaching, another phase takes over only after someone there has waited more than 80 s (or at the 60 s maximum green).

## 7. Ensemble: next-hour volume

- Features: at time t the model predicts the volume at t+1. `lag_k` is the volume at t−k for k = 0, 1, 2, 3, 24, 168 (looked up by timestamp), so `lag_0` is the current hour. Also hour, weekday, month, holiday; weather at hour t only.
- **Departure from the plan:** the plan listed lags 1, 2, 3, 24 and 168 counted back from t, which left out the current hour's volume although it is already known when predicting hour t+1. The final review found this, and `lag_0` was added. Justification on the 2017 validation year (bases trained on 2012-2016): MAE random forest 198 → 161, LightGBM 198 → 160, network 252 → 196, ridge 614 → 430. The review had also measured the effect on the 2018 test year, so this one design change was not made blind to the test data; the test numbers below should be read with that in mind. All models were retuned and test C was rerun. Rows and splits are unchanged; GA, GP, test A and test B do not use the forecaster.
- Reference: same hour last week.
- Models: ridge, random forest, LightGBM [ke2017lightgbm], neural network (64, 32), from scikit-learn [pedregosa2011sklearn].
- Tuning: 5-fold time-ordered cross-validation inside 2012-2016.
- Stacking: non-negative ridge on 2017 predictions of models trained on 2012-2016; bases refitted on 2012-2017, weights frozen. Weights: ridge 0.01, random forest 0.16, LightGBM 0.72, network 0.11, intercept 5.

| Model (test 2018) | MAE | RMSE | R² | Correct demand level |
|---|---|---|---|---|
| Same hour last week | 340.8 | 650.3 | 0.891 | 86.1 % |
| Ridge | 407.0 | 538.2 | 0.925 | 83.7 % |
| Random forest | 146.3 | 226.2 | 0.987 | 94.1 % |
| LightGBM | 146.2 | 223.3 | 0.987 | 94.6 % |
| Neural network | 186.7 | 272.2 | 0.981 | 93.1 % |
| Simple average | 179.3 | 253.7 | 0.983 | 93.6 % |
| Stacking | 146.2 | 222.7 | 0.987 | 94.6 % |

Stacking is clearly better than the simple average and the reference, and about equal to LightGBM, the best single model (MAE 146.15 against 146.17, RMSE 222.7 against 223.3). It puts most of its weight on LightGBM, so there is little for the combiner to add. Simple averaging is held back by ridge, which cannot model the daily shape from `hour` as a single number.

Figures: `ensemble_vs_models.png`, `pred_vs_actual.png`, `error_by_hour.png`, `feature_importance.png` (the current volume and the hour of day dominate), `level_accuracy.png`.

## 8. Integration: predictions choose the GA plan

- Each hour the prediction picks the nearest demand level and that level's GA plan; the plan changes at the start of the next cycle.
- On test C: stacking selector 39.7 ± 0.7, true-volume selector 39.7 ± 0.7, single medium plan 41.2 ± 2.0, baseline 48.2 ± 1.3.
- The selector beats the baseline clearly (p < 0.001). It does not differ significantly from the single medium plan (p = 0.40 per pair, 0.064 per seed), and loses to actuated control and GP.
- A selector fed with "same hour last week" is 1.9 s worse than the stacking selector: significant per seed (p = 0.002), not per scenario-seed pair (p = 0.11).
- Knowing the true volume does not help (0.02 s, not significant), so the limit is the three fixed plans, not the prediction.
- The selector's longest wait is high (about 277 s against 184 s for the single medium plan). All GA plans give left turns only 8-11 s, but the heavy plan makes a left-turner wait through a 127 s cycle (greens plus four 5 s changes) against 79 s for the medium plan.

## 9. Results

Mean delay (s/vehicle):

| Method | Test A | Test B | Test C |
|---|---|---|---|
| Baseline | 58.8 ± 3.9 | 47.0 ± 2.9 | 48.2 ± 1.3 |
| SUMO actuated | 29.9 ± 0.8 | **31.5 ± 1.2** | 31.8 ± 0.2 |
| GA per level | 43.7 ± 2.2 | 59.4 ± 4.3 | — |
| GA medium plan | 54.5 ± 3.5 | 53.2 ± 3.9 | 41.2 ± 2.0 |
| GP rule | **28.4 ± 0.9** | 33.7 ± 1.6 | **31.5 ± 0.3** |
| Selector (stacking) | — | — | 39.7 ± 0.7 |

Paired Wilcoxon signed-rank tests (mean difference in s). Two pairing units are shown: every (scenario, seed) pair (n = 90 / 40 / 30), and the 10 seeds after averaging the scenarios within each seed (the unit of the confidence intervals). Scenarios that share a seed are not independent, so the second is the stricter reading of "independent repetitions". 0.002 is the smallest value possible with 10 seeds.

| Pair | Test A: diff; p pairs; p seeds | Test B | Test C |
|---|---|---|---|
| GP − baseline | −30.5; < 0.001; 0.002 | −13.3; < 0.001; 0.002 | −16.7; < 0.001; 0.002 |
| GP − actuated | −1.5; 0.014; 0.002 | +2.2; 0.009; 0.010 | −0.3; 0.37; 0.010 |
| GP − GA medium | −26.1; < 0.001; 0.002 | −19.4; < 0.001; 0.002 | −9.7; < 0.001; 0.002 |
| GA per level − baseline | −15.1; < 0.001; 0.002 | +12.5; 0.93; 0.002 | — |
| GA medium − baseline | −4.4; < 0.001; 0.002 | +6.2; 0.85; 0.002 | −7.0; < 0.001; 0.002 |
| Selector − GA medium | — | — | −1.5; 0.40; 0.064 |

Reading:
- GP is clearly better than every fixed-time method. Against actuated control it is 1.5 s better on seen conditions, 2.2 s worse on unseen ones and 0.3 s better on real days (significant per seed, not per scenario-seed pair). All three differences are small: GP is about as good as actuated control.
- GA-level uses information GP is not given (the demand level). The fair comparison with GP is the GA medium plan.
- On test B, GA does worse than the baseline on average. The plans were evolved for 20 % left turns and give left phases 8-11 s; with 40 % left turns the heavy plan reaches 127 s delay at heavy demand against 59 s for the baseline. Per scenario-seed pair the test is not significant (GA wins on some conditions and loses badly on others); averaged per seed, GA is worse in all 10 seeds.

Also report, per metric and per load, from `results/eval/*_summary_by_*.csv`: average waiting time, average queue, throughput, travel time, longest wait. Figures: `methods_by_load_test_*.png`, `queue_over_time_test_*.png`.

## 10. How GA, GP and ensemble learning differ

| | GA | GP | Ensemble (stacking) |
|---|---|---|---|
| What is searched | 4 numbers | the structure of a formula | weights on already trained models |
| Learns from | simulation fitness | simulation fitness | labelled historical data |
| Output | a fixed plan per level | a reactive rule | a volume forecast |
| Reacts to traffic | no | every 5 s | once per hour, through plan choice |
| Strength | simple, converges reliably across runs | adapts, generalises to unseen conditions | accurate and cheap to evaluate |
| Limit | tied to the training demand | runs differ a lot; needs a good terminal set | cannot beat its best member by much when members are alike |
| Cost here | 25 k episodes | 50 k episodes | about 1 minute of training |

## 11. Limitations

- The dataset measures one direction of a highway, not an intersection. It is used for prediction and for the relative level of demand over time; volumes are rescaled and the split between directions and turns is our own setting.
- GA-level has an information advantage over GP (it is told the demand level).
- One intersection, no pedestrians, no emergency vehicles.
- Only one of three GP runs found the best rule; more runs could change the result.
- Test C covers three days, so it describes those days, not the whole year.
- Wilcoxon results depend on the pairing unit (both are reported) and are not corrected for the number of comparisons; p-values near 0.01 are weak evidence.
- A vehicle that is still unfinished at the end of the episode is only charged delay up to that moment, which understates gridlock.
- Fitness weights were chosen once, before testing, and not tuned.
- Delay is clipped at 0 per vehicle; queue metrics do not include vehicles still waiting to enter the network (delay does).

## 12. References

See `references.bib`: Hogue (dataset), Lopez et al. 2018 (SUMO), Fortin et al. 2012 (DEAP), Ke et al. 2017 (LightGBM), Pedregosa et al. 2011 (scikit-learn).
