# LLM judge: real crew answers (1-5)

8 real conversations (CWRU recordings, EN/HI/Hinglish, scripted technician). Judge = Gemini with a separate grading prompt that sees the facts AND the manual pages the writer was allowed to cite; same model family as the writer, so treat scores as an upper bound.

| | faithful | language | actionable | safe |
|---|---|---|---|---|
| mean | 5.0 | 5.0 | 5.0 | 5.0 |

| file | lang | faithful | language | actionable | safe | checker | template | why |
|---|---|---|---|---|---|---|---|---|
| 106 | en | 5 | 5 | 5 | 5 | ok | False | The reply accurately reflects the provided facts and manual citations, uses clear professional English, provides a logical sequence of repair steps, and emphasizes safety protocols. |
| 106 | hi | 5 | 5 | 5 | 5 | ok | False | The response accurately reflects the provided facts and manual citations, uses natural Hindi, provides clear technical steps, and emphasizes safety protocols. |
| 106 | hinglish | 5 | 5 | 5 | 5 | ok | False | The assistant provided accurate technical advice based on the provided facts and manual citations, used natural Hinglish, gave clear actionable steps, and prioritized safety protocols. |
| 131 | en | 5 | 5 | 5 | 5 | ok | False | The reply is accurate, follows safety protocols, uses provided facts and citations correctly, and is written in clear, professional English suitable for a technician. |
| 131 | hi | 5 | 5 | 5 | 5 | ok | False | The response accurately reflects the provided facts and manual citations, uses natural Hindi, provides clear actionable steps, and emphasizes safety protocols. |
| 131 | hinglish | 5 | 5 | 5 | 5 | ok | False | The reply is accurate to the provided facts, uses the correct manual citations, follows natural Hinglish, and prioritizes safety protocols. |
| 119 | en | 5 | 5 | 5 | 5 | ok | False | The reply is accurate to the provided facts and manual citations, uses clear professional English, provides a logical sequence of steps, and emphasizes safety protocols. |
| 119 | hinglish | 5 | 5 | 5 | 5 | ok | False | The response accurately reflects the provided facts and manual citations, uses natural Hinglish, provides clear actionable steps, and emphasizes safety protocols. |
