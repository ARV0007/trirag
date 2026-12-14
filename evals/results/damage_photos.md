# Damage photos: vision model vs SKF handbook sections

61 photos extracted from the SKF bearing damage handbook (images only, no captions), labelled by handbook section. Caveats: section labels are weak (a page can hold an unrelated photo), and the public handbook may be in the model's training data.

**Accuracy 28%** · unclear 10% · evidence moved the belief toward the true cause in 37% of cases

| truth \ predicted | adhesive_wear | abrasive_indentations | true_brinelling | fluting | false_brinelling | spalling_unclear | offset_wear_path | unclear |
|---|---|---|---|---|---|---|---|---|
| adhesive_wear | 0 | 0 | 1 | 1 | 0 | 0 | 0 | 0 |
| abrasive_indentations | 1 | 2 | 0 | 0 | 0 | 4 | 1 | 2 |
| true_brinelling | 0 | 1 | 2 | 0 | 0 | 1 | 1 | 2 |
| fluting | 2 | 4 | 1 | 5 | 1 | 7 | 1 | 1 |
| false_brinelling | 2 | 0 | 3 | 2 | 0 | 0 | 0 | 0 |
| spalling_unclear | 0 | 2 | 0 | 2 | 0 | 8 | 0 | 1 |
