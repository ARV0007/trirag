# Retrieval — Day 2 results

14 questions, each asked in English, Hindi and Hinglish. Hit@5 = the right manual page is in the top 5. MRR = how high it ranks (1.0 = always first).

| mode | English hit@5 | Hindi hit@5 | Hinglish hit@5 | English MRR | Hindi MRR | Hinglish MRR |
|---|---|---|---|---|---|---|
| dense | 86% | 79% | 71% | 0.82 | 0.70 | 0.61 |
| sparse | 93% | 0% | 79% | 0.70 | 0.00 | 0.61 |
| hybrid | 93% | 79% | 79% | 0.82 | 0.65 | 0.62 |
| hybrid_rerank | 93% | 79% | 71% | 0.77 | 0.62 | 0.62 |

Misses with hybrid + rerank: 8

- q01 (hinglish): pump chalu karne ke baad bilkul paani nahi de raha, kya check karu? -> got [('pump_om_guyer', [39]), ('pump_om_guyer', [32]), ('pump_om_guyer', [8])]
- q08 (hi): क्या इन्वर्टर ड्राइव का करंट बेयरिंग को खराब कर सकता है? -> got [('skf_bearing_damage', [23]), ('skf_bearing_damage', [102]), ('skf_bearing_damage', [18])]
- q09 (hinglish): machine band padi thi, paas ki machine chal rahi thi, ab bearing pe nishan aa gaye -> got [('skf_bearing_damage', [25]), ('skf_bearing_damage', [7]), ('skf_bearing_damage', [8, 9])]
- q10 (en): Dirt got into the bearing. What damage does it cause and what should I do? -> got [('skf_bearing_damage', [10]), ('skf_bearing_damage', [21]), ('skf_bearing_damage', [100])]
- q10 (hi): बेयरिंग में धूल-मिट्टी चली गई है। इससे क्या नुकसान होता है और क्या करें? -> got [('skf_bearing_damage', [10]), ('skf_bearing_damage', [24]), ('skf_bearing_damage', [23])]
- q10 (hinglish): bearing me dhool mitti chali gayi, isse kya nuksaan hota hai aur kya kare? -> got [('skf_bearing_damage', [2]), ('skf_bearing_damage', [100]), ('skf_bearing_damage', [90])]
- q13 (hinglish): pump bahut awaaz kar raha hai aur zyada vibrate ho raha hai -> got [('pump_om_guyer', [47, 48]), ('weg_motor_iom', [38]), ('pump_om_guyer', [14])]
- q14 (hi): मोटर और पंप का अलाइनमेंट गलत होने से बेयरिंग पर क्या असर पड़ता है? -> got [('weg_motor_iom', [36]), ('pump_om_guyer', [53, 54]), ('pump_om_guyer', [53])]
