# Closed loop + learning from confirmed repairs

300 simulated cases in a dusty plant whose real causes differ from the textbook priors (contamination 45%). Technician answers 80% as reliable as stated; 10% of correct fixes are botched and come back. Averaged over 20 seeds; every policy sees the same cases and answers.

| policy | first-fix rate | cases solved | avg repair attempts |
|---|---|---|---|
| open_loop | 37.7% | 37.7% | 1.0 |
| closed_loop | 37.7% | 90.0% | 2.56 |
| closed+learning | 43.4% | 90.0% | 2.49 |

First-fix rate as cases accumulate (learning needs outcomes to learn from):

| policy | cases 1-50 | cases 51-100 | cases 101-150 | cases 151-200 | cases 201-250 | cases 251-300 |
|---|---|---|---|---|---|---|
| open_loop | 38% | 37% | 39% | 37% | 38% | 38% |
| closed_loop | 38% | 37% | 39% | 37% | 38% | 38% |
| closed+learning | 43% | 43% | 44% | 41% | 44% | 44% |
