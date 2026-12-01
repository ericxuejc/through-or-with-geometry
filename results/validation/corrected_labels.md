# Step 104: the core comparison retrained on coordinate-corrected training labels (round 38)

Corrected data: 7306 questions (6909 direction, 6909 with factors); |alpha| median 5.7, p90 17.8, p95 20.8, max 41.3 deg; > 15 deg 16.9%, > 22.5 deg 3.1%
Direction questions: original 6891, corrected 6909, shared (same image and question) 3011; answer changed on 56 of the shared (1.9%)

K1 (primary) QA (669), PSD-PTF - PTF 0%, corrected data: +4.6 points (95% CI +2.2 to +7.0, n 669) -> PERSISTS
K2 facing vs human labels converted to the camera frame (300), PSD-PTF - PTF 0%: +15.8 points (95% CI +12.2 to +19.5, n 300) -> HIGHER
   sensitivity, unconverted human labels: +6.0 points (95% CI +3.2 to +8.8, n 300)

| model | QA (%) | facing vs converted labels (%) | facing vs unconverted labels (%) |
|---|---|---|---|
| orig ptf0 | 58.4 | 62.0 | 81.2 |
| orig psdptf | 65.8 | 77.0 | 87.3 |
| corr ptf0 | 61.9 | 65.3 | 81.5 |
| corr psdptf | 66.5 | 81.2 | 87.5 |

Report-only, difference-in-differences of the QA gain (corrected - original data): -2.7 points (95% CI -5.8 to +0.5, n 669); the two data sets differ in composition, so this is not attributable to the correction alone
