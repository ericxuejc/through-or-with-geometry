# Step 107: sensitivity of the error-cancellation baseline (post hoc, descriptive)

Permutations: 10000 per baseline (numpy default_rng(0)); persons: human-labelled with a prediction in both seeds

| model | facing ref | persons | observed mean C | step 105 (pooled, 200) | within-seed null mean [2.5%, 97.5%] | p | person-level observed | person-level null mean [2.5%, 97.5%] | p |
|---|---|---|---|---|---|---|---|---|---|
| PTF 0% | appearance | 300 | 15.8 | 14.3 [12.2, 16.2] | 14.2 [12.2, 16.2] | 0.056 | 15.8 | 14.2 [11.9, 16.5] | 0.079 |
| PTF 0% | camera (+alpha) | 300 | 17.9 | 16.4 [14.6, 18.6] | 16.3 [14.3, 18.4] | 0.067 | 17.9 | 16.3 [14.0, 18.7] | 0.089 |
| PSD-PTF | appearance | 300 | 13.5 | 12.9 [10.9, 14.4] | 12.9 [11.1, 14.7] | 0.242 | 13.5 | 12.9 [10.9, 14.9] | 0.264 |
| PSD-PTF | camera (+alpha) | 300 | 15.1 | 14.9 [13.1, 16.7] | 14.9 [13.0, 16.7] | 0.384 | 15.1 | 14.9 [12.8, 17.1] | 0.393 |
| PTF (teacher labels) | appearance | 300 | 12.6 | 12.9 [11.5, 14.7] | 13.0 [11.3, 14.8] | 0.669 | 12.6 | 13.0 [11.1, 15.0] | 0.650 |
| PTF (teacher labels) | camera (+alpha) | 300 | 14.1 | 14.7 [12.9, 16.4] | 14.8 [13.1, 16.6] | 0.782 | 14.1 | 14.8 [12.8, 16.9] | 0.749 |
| 2B PTF 0% | appearance | 300 | 23.1 | 22.1 [19.7, 24.6] | 22.4 [20.0, 24.9] | 0.269 | 23.1 | 22.4 [19.8, 25.1] | 0.283 |
| 2B PTF 0% | camera (+alpha) | 300 | 23.0 | 22.7 [20.1, 25.1] | 22.8 [20.4, 25.2] | 0.422 | 23.0 | 22.8 [20.0, 25.5] | 0.426 |

C = |e_phi| + |e_theta| - |wrap(e_theta - e_phi)| (degrees); p: one-sided permutation p-value for excess cancellation (observed >= null). Descriptive; 16 tests (four models x two facing references x two baselines), no multiplicity correction.
