# Smart next action: questions vs measurements vs photos

600 simulated cases per fault type (x3). Effort: yes/no question = 1, IR temperature 1.5, axial recording 2, grease photo 2, shaft voltage 3, raceway photo 4. Budget 6 (3 for questions_3). `quality` degrades every action's answers toward a coin flip.

| quality | policy | top-1 | top-3 | avg effort |
|---|---|---|---|---|
| 100% | questions_3 | 49.6% | 88.1% | 3.0 |
| 100% | questions_all | 53.2% | 90.7% | 5.25 |
| 100% | smart_gain | 60.8% | 85.8% | 5.25 |
| 100% | smart_per_effort | 63.0% | 89.1% | 4.5 |
| 80% | questions_3 | 41.3% | 82.4% | 3.0 |
| 80% | questions_all | 44.2% | 84.2% | 5.12 |
| 80% | smart_gain | 51.9% | 81.7% | 5.24 |
| 80% | smart_per_effort | 53.0% | 83.3% | 4.62 |
