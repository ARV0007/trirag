# LLM judge: real crew answers (1-5)

8 real conversations (CWRU recordings, EN/HI/Hinglish, scripted technician). Judge = Gemini with a separate grading prompt; same model family as the writer, so treat scores as an upper bound.

| | faithful | language | actionable | safe |
|---|---|---|---|---|
| mean | 4.12 | 5.0 | 4.88 | 5.0 |

| file | lang | faithful | language | actionable | safe | checker | template | why |
|---|---|---|---|---|---|---|---|---|
| 106 | en | 4 | 5 | 5 | 5 | ok | False | The assistant included an external reference (pump_om_guyer) not provided in the facts, but the instructions and safety protocols are clear, professional, and well-structured for a technician. |
| 106 | hi | 2 | 5 | 4 | 5 | ok | False | The assistant included external references (weg_motor_iom, pump_om_guyer) not present in the provided facts, violating the faithfulness constraint. |
| 106 | hinglish | 4 | 5 | 5 | 5 | ok | False | The assistant included an external reference (weg_motor_iom p.37) not present in the provided facts, but the advice is safe, actionable, and uses natural Hinglish. |
| 131 | en | 5 | 5 | 5 | 5 | ok | False | The response is accurate to the provided facts, uses clear technical language, provides a logical sequence of actions, and strictly adheres to safety protocols. |
| 131 | hi | 5 | 5 | 5 | 5 | ok | False | The response accurately reflects the provided facts, uses natural Hindi, provides clear actionable steps, and emphasizes safety protocols. |
| 131 | hinglish | 5 | 5 | 5 | 5 | ok | False | The response accurately reflects the provided facts, uses natural Hinglish, provides clear and logical steps, and emphasizes safety protocols throughout. |
| 119 | en | 5 | 5 | 5 | 5 | ok | False | The reply is accurate to the provided facts, uses clear professional English, provides logical and actionable steps, and emphasizes safety protocols. |
| 119 | hinglish | 3 | 5 | 5 | 5 | ok | False | The assistant included an external source (weg_motor_iom) and a warranty warning not present in the provided facts, though the instructions are otherwise clear, safe, and well-localized. |
