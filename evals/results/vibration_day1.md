# Vibration brain — Day 1 results

Data: CWRU 12k drive end + normal baseline (resampled 48k->12k). 40 recordings, 395 one-second windows.

## Physics diagnosis (no training)

Threshold calibrated on 0 HP only (= 1.3); tested on 300 windows at 1-3 HP.

- Accuracy: **60.3%**  (balanced: 66.9%)
- Recall per class: normal 100%, inner_race 100%, outer_race 67%, ball 1%
- Accuracy by fault size: 0.0 in: 100%, 0.007 in: 67%, 0.014 in: 33%, 0.021 in: 68%

Confusion (rows = truth, columns = prediction):

| truth \ pred | normal | inner_race | outer_race | ball |
|---|---|---|---|---|
| normal | 30 | 0 | 0 | 0 |
| inner_race | 0 | 90 | 0 | 0 |
| outer_race | 29 | 1 | 60 | 0 |
| ball | 60 | 23 | 6 | 1 |

## ML comparison (random forest)

| split | features | accuracy | recall per class |
|---|---|---|---|
| leave_one_load_out | stats_only | 95.2% | normal 100%, inner_race 98%, outer_race 94%, ball 92% |
| leave_one_load_out | stats_plus_physics | 96.5% | normal 100%, inner_race 96%, outer_race 93%, ball 99% |
| leave_one_fault_size_out | stats_only | 32.5% | inner_race 1%, outer_race 33%, ball 63% |
| leave_one_fault_size_out | stats_plus_physics | 73.6% | inner_race 92%, outer_race 50%, ball 78% |

![envelope examples](../../docs/img/envelope_examples.png)
