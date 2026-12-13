# Agent reasoning — choosing the follow-up question

600 simulated conversations per fault type (x3), true causes drawn with realistic frequencies; up to 3 questions, stop early at 60% belief. Each question has a stated reliability (seed.json); `technician quality` 100% = answers exactly that reliable, lower = noisier than the agent assumes.

Baseline with no questions (always guess the most common cause): top-1 29%

| technician quality | strategy | top-1 | top-3 | avg questions |
|---|---|---|---|---|
| 100% | info_gain | 50.4% | 87.3% | 3.0 |
| 100% | fixed | 48.7% | 80.1% | 3.0 |
| 100% | random | 45.8% | 83.9% | 3.0 |
| 80% | info_gain | 40.9% | 82.9% | 3.0 |
| 80% | fixed | 43.1% | 77.0% | 3.0 |
| 80% | random | 39.9% | 79.3% | 3.0 |
| 60% | info_gain | 32.9% | 78.5% | 3.0 |
| 60% | fixed | 37.6% | 73.4% | 3.0 |
| 60% | random | 34.8% | 74.7% | 3.0 |
