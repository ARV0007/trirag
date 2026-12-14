# Watchdog: early warning on simulated degrading bearings

SIMULATED fleet: 40 bearings that start failing on a random day (degradation rate varies 2x), 20 healthy, 120 days, one 2-second reading every 2 days. Same readings for every policy. 'Warning' = days between the alert and the simulated failure.

| policy | failures caught in time | median warning (days) | shortest warning | false alarms (healthy) |
|---|---|---|---|---|
| threshold_alarm | 39/40 | 10.3 | 3.8 | 0/20 |
| threshold_detect | 40/40 | 24.9 | 16.3 | 1/20 |
| watchdog_trend | 40/40 | 20.0 | 12.3 | 0/20 |

Remaining-life estimate at alert time vs true days to the alarm level: median error 4.6 days.
