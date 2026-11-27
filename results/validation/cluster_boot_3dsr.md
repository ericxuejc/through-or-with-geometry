# Step 97: image-clustered bootstrap for the 3DSRBench transfer (post hoc sensitivity analysis)

245 person-perspective questions from 220 images; paired differences as in step 83 (per question averaged over seeds 0 / 1). Question-level: step 83's bootstrap over questions (pre-specified). Image-level: 10000 resamples of images with all their questions.

| model | test | comparison | delta (pp) | 95% CI, questions (pre-specified) | 95% CI, images |
|---|---|---|---|---|---|
| 4B | T1 | PTF 0% readout - untrained VLM letters | +25.1 | [+18.2, +31.8] | [+17.7, +32.2] |
| 4B | T2 | PTF 0% readout - constant facing | +19.8 | [+13.9, +25.5] | [+13.9, +25.7] |
| 4B | T3 | PTF 0% readout - Aux 0% letters | +3.2 | [-1.6, +7.9] | [-1.5, +8.0] |
| 2B | T1 | PTF 0% readout - untrained VLM letters | +23.9 | [+16.6, +31.1] | [+16.4, +31.3] |
| 2B | T2 | PTF 0% readout - constant facing | +18.0 | [+12.2, +23.5] | [+12.6, +23.4] |
| 2B | T3 | PTF 0% readout - Aux 0% letters | +6.5 | [+2.1, +10.9] | [+2.2, +10.7] |

The 2B rows are report-only in step 83 as well.
