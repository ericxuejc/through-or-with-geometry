# Step 89: image-free label-prior baselines on the debiased P-Rel options (audit after the freeze; report-only)

Regression check, original options: uniform among structurally valid options 62.1 (all 669); test half 63.9; with the train-half label prior 71.3 (test half, 321): identical to viewspatial_shortcut.md

Debiased direction questions: 669 (step 61's split: train half 348, test half 321); every option set is the gold's cross

| rule (no image, no question) | test half | train half | all |
|---|---|---|---|
| options only (uniform) | 25.0 | 25.0 | 25.0 |
| benchmark label prior, fitted on the other half | 35.5 | 38.8 | 37.2 (cross-fitted) |
| training-data label prior (data_jb, 6891 direction rows) | 23.7 | 26.1 | 25.0 |

Gold labels by direction (share of the set):

| set | n | front | front-right | right | back-right | back | back-left | left | front-left |
|---|---|---|---|---|---|---|---|---|---|
| benchmark (debiased P-Rel) | 669 | 29.7 | 10.8 | 17.0 | 4.5 | 9.1 | 4.3 | 16.6 | 7.9 |
| training data (data_jb) | 6891 | 13.8 | 15.5 | 16.7 | 7.9 | 6.9 | 7.9 | 15.8 | 15.6 |

cardinal cross: 485 questions; most frequent gold 'front' (41.0%); the training data's most frequent direction in this cross is 'right' (gold in 23.5% here)
diagonal cross: 184 questions; most frequent gold 'front-right' (39.1%); the training data's most frequent direction in this cross is 'front-left' (gold in 28.8% here)

Reading: the debiased options leave no structural cue (25%), but the benchmark's gold labels are uneven ('front' alone is 29.7% of them), so a rule that knows the benchmark's label frequencies reaches 37.2% without the image. The training data's frequencies differ, and their prior scores 25.0% on the benchmark: a student can absorb only that prior from its training data.
