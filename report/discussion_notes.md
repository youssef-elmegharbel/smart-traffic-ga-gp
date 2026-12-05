# Discussion notes: how each model works and what its numbers mean

Delay is mean delay per vehicle in seconds on test A / B / C. Lower is better.

## Safety layer
The baseline, GA, GP and selector controllers only ask for a phase. The safety layer ignores requests before 8 s of green, forces a change at 60 s, and always inserts 3 s yellow and 2 s all-red. No evolved rule can produce an unsafe signal. SUMO's actuated reference runs inside SUMO instead, with the same 3 s, 2 s and 8-60 s limits written into its signal program (checked by a test).

## Baseline (fixed time): 58.8 / 47.0 / 48.2
A cycle of 30, 15, 30 and 15 s that never looks at traffic. It wastes green on empty phases at light demand and cannot serve a one-sided heavy flow: at heavy demand with a dominant direction, vehicles fail to even enter the network.

## SUMO actuated (reference): 29.9 / 31.5 / 31.8
Same phase order, but a green is extended while detectors keep seeing vehicles, between 8 and 60 s. It is a strong, hand-designed adaptive method, so matching it is a meaningful result.

## GA fixed plans: per level 43.7 / 59.4, medium plan 54.5 / 53.2 / 41.2
A chromosome is the four green times. 30 plans compete; each is simulated on 9 training scenarios and scored by delay plus 0.1 × longest queue. Tournament winners are blended and nudged, the two best survive unchanged. All three runs per level reach nearly the same fitness, so the search is reliable. The plans give short greens to left turns (8-11 s) because only 20 % of training vehicles turn left. That is why GA beats the baseline on test A but loses to it on test B, where 40 % turn left: an optimised fixed plan is only as good as the demand it was optimised for.

## GP rule: 28.4 / 33.7 / 31.5
GP evolves the formula itself, not just numbers. Every 5 s the formula scores all four phases. The winning rule says: a waiting phase scores its longest wait divided by 10; the green phase, while more than 5 vehicles are still approaching, scores that count. So it holds green for an arriving platoon and leaves when someone else has waited long enough. It cuts delay roughly in half against the baseline on test A, stays good on unseen conditions because it reacts to measurements, and performs about like actuated control. Protected division returns 1 when dividing by zero, and a score that is not finite is never chosen.

## What the forecaster sees
At time t it predicts the volume at t+1 from the volume now (`lag_0`) and 1, 2, 3, 24 and 168 hours before now, the calendar, and the weather at t. The plan originally left out the current volume; adding it is a stated departure, justified on the 2017 validation year (random forest and LightGBM MAE about 198 to 160). Be open that the review had also seen its effect on 2018.

## Ridge regression: MAE 407
A weighted sum of the features with a penalty on large weights. It treats hour of day as one number, so it cannot draw two rush-hour peaks. It is worse than repeating last week's value (341), which shows the problem is non-linear.

## Random forest: MAE 146
200 decision trees, each on a bootstrap sample, averaged. Trees split on hour and weekday, so daily shapes come naturally. Averaging many trees reduces variance (bagging).

## LightGBM: MAE 146, best single RMSE 223
Gradient boosting: trees are added one at a time, each correcting the errors left by the previous ones, with histogram-based splits that make it fast [Ke et al. 2017]. The most important inputs are the current volume and the hour of day.

## Neural network: MAE 187
Two hidden layers (64 and 32 units) trained by gradient descent on standardised inputs and target, stopping early when a held-out part of the training data stops improving.

## Simple average: MAE 179
Mean of the four predictions. It gives the weak ridge model a quarter of the vote, so it is worse than both tree models.

## Stacking: MAE 146, RMSE 223
A second model (ridge with non-negative weights) learns how much to trust each base model, from predictions on 2017, a year they did not train on. It gave ridge 0.01, random forest 0.16, LightGBM 0.72 and the network 0.11. It fixes the average's weakness but is only level with LightGBM: when one member dominates, there is little to combine. MAE of 146 vehicles/h is less than half the error of "same hour last week" (341), and its RMSE is about a third (223 against 650).

## Prediction-driven plan selection: 39.7 on test C
Each hour the forecast picks light, medium or heavy, and that GA plan runs. It picks the correct level in 94.6 % of test hours. It beats the baseline (48.2) but not significantly the single medium plan (41.2), and using the true volume gives the same (39.7). Making the forecast much more accurate (MAE 186 to 146) moved the selector only from 39.9 to 39.7: better or more adaptive plans are what would help.

## Likely questions
- **How do you know there is no leakage?** Splits are by the year of the predicted hour; lags are looked up by timestamp; weather is from hour t; tuning stays inside 2012-2016; the combiner is fitted on 2017; GA and GP are chosen on validation seeds; test seeds never appear before testing. Tests check each of these.
- **Why a paired test?** All methods see the same vehicles, so differences per scenario and seed remove most of the random variation. We also test on per-seed averages, because scenarios that share a seed are not independent.
- **Why is throughput almost equal across methods on test C?** Over a day nearly every vehicle eventually gets through; methods differ in how long they wait.
- **Why did GA-level lose on test B?** See the GA paragraph: left-turn share changed.
