# Cross-dataset test: CWRU-calibrated physics on MFPT (no re-tuning)

Bearing: MFPT NICE test-rig bearing — defect multipliers {'BPFO': 3.245, 'BPFI': 4.755, 'BSF': 5.109, 'FTF': 0.406}
Windows: 36 (1 s each) from 10 files

**Window accuracy 100.0% · file accuracy (majority vote) 100.0%**

| class | recall |
|---|---|
| normal | 100.0% |
| inner_race | 100.0% |
| outer_race | 100.0% |

| file | truth | fs | load (lbs) | votes | verdict |
|---|---|---|---|---|---|
| InnerRaceFault_vload_1.mat | inner_race | 48828 | 0 | {'inner_race': 3} | inner_race |
| InnerRaceFault_vload_2.mat | inner_race | 48828 | 50 | {'inner_race': 3} | inner_race |
| InnerRaceFault_vload_4.mat | inner_race | 48828 | 150 | {'inner_race': 3} | inner_race |
| InnerRaceFault_vload_7.mat | inner_race | 48828 | 300 | {'inner_race': 3} | inner_race |
| OuterRaceFault_1.mat | outer_race | 97656 | 270 | {'outer_race': 6} | outer_race |
| OuterRaceFault_vload_1.mat | outer_race | 48828 | 25 | {'outer_race': 3} | outer_race |
| OuterRaceFault_vload_2.mat | outer_race | 48828 | 50 | {'outer_race': 3} | outer_race |
| OuterRaceFault_vload_4.mat | outer_race | 48828 | 150 | {'outer_race': 3} | outer_race |
| OuterRaceFault_vload_7.mat | outer_race | 48828 | 300 | {'outer_race': 3} | outer_race |
| baseline_1.mat | normal | 97656 | 270 | {'normal': 6} | normal |
