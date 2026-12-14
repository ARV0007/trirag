# Retrieval results (reranker: data/processed/models/reranker-trirag)

14 questions, each asked in English, Hindi and Hinglish. Hit@5 = the right manual page is in the top 5. MRR = how high it ranks (1.0 = always first).

| mode | English hit@5 | Hindi hit@5 | Hinglish hit@5 | English MRR | Hindi MRR | Hinglish MRR |
|---|---|---|---|---|---|---|
| dense | 86% | 79% | 71% | 0.82 | 0.70 | 0.61 |
| sparse | 93% | 0% | 79% | 0.70 | 0.00 | 0.61 |
| hybrid | 93% | 79% | 79% | 0.82 | 0.65 | 0.62 |
| hybrid_rerank | 93% | 79% | 71% | 0.73 | 0.65 | 0.66 |
| hybrid_rewrite | 93% | 86% | 100% | 0.86 | 0.77 | 0.83 |

Misses with hybrid + rewrite: 3

- q10 (en): Dirt got into the bearing. What damage does it cause and what should I do? -> got [('skf_bearing_damage', [12]), ('skf_bearing_damage', [40]), ('skf_bearing_damage', [23])]
- q10 (hi): बेयरिंग में धूल-मिट्टी चली गई है। इससे क्या नुकसान होता है और क्या करें? -> got [('skf_bearing_damage', [23]), ('skf_bearing_damage', [23]), ('skf_bearing_damage', [24])]
- q14 (hi): मोटर और पंप का अलाइनमेंट गलत होने से बेयरिंग पर क्या असर पड़ता है? -> got [('pump_om_guyer', [53]), ('pump_om_guyer', [15]), ('weg_motor_iom', [36])]
