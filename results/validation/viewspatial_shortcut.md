# The option-structure shortcut of ViewSpatial-Bench P-Rel (report-only)

Direction questions: 669. Smallest angle between the gold and any distractor: 90 degrees (the benchmark's distractor rule excludes the gold's two 45-degree neighbours); distractors may be 45 degrees apart.
Options that are >= 90 degrees from every other option, per question: {1: 197, 2: 401, 4: 71} -> 197 questions (29%) are answerable from the options alone.
Text-only baselines (no image): uniform among those options 62.1 (all 669; chance 25.0); test half 63.9; plus the train-half label prior 71.3 (test half, 321 questions)

group sizes (test half): 1 valid 106, 2 valid 182, 4 valid 33; text-only shortcut + prior per group: 100.0 / 59.9 / 42.4
Consequence: the evaluation uses geometry-balanced options (the gold's cross: four directions 90 degrees apart, so no option is structurally distinguishable).
