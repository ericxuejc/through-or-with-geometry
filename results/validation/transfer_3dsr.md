# Step 83: transfer to 3DSRBench's person-perspective orientation questions (no fine-tuning on 3DSRBench)

Set: 700 questions of four types; person references 245 (orientation_on_the_left 48, orientation_in_front_of 65, orientation_viewpoint 52, multi_object_viewpoint_towards_object 80); dropped from 'ours' 0

T1 (primary) 4B ptf 0% factor readout ('ours') - untrained 4B letters (rotation-averaged, 'orig'): +25.1 points (95% CI +18.2 to +31.8, n 245) -> SUPPORTED
T2 4B ptf 0% factor readout - const facing (same model, 'ours'): +19.8 points (95% CI +13.9 to +25.5, n 245) -> SUPPORTED
T3 4B ptf 0% factor readout ('ours') - aux 0% letters (rotation-averaged, 'ours'): +3.2 points (95% CI -1.6 to +7.9, n 245) -> AMBIGUOUS (not rescued)

(report-only, 2B) T1 2B ptf 0% factor readout ('ours') - untrained 2B letters (rotation-averaged, 'ours'): +23.9 points (95% CI +16.6 to +31.1, n 245) -> SUPPORTED
(report-only, 2B) T2 2B ptf 0% factor readout - const facing (same model, 'ours'): +18.0 points (95% CI +12.2 to +23.5, n 245) -> SUPPORTED
(report-only, 2B) T3 2B ptf 0% factor readout ('ours') - aux 0% letters (rotation-averaged, 'ours'): +6.5 points (95% CI +2.1 to +10.9, n 245) -> SUPPORTED

Report-only (person references, the four types pooled; per question averaged over seeds):

| model | seeds | readout ours | readout orig | const facing ours | letters ours | letters orig | letters rotation-avg (best) | CircularEval (best) |
|---|---|---|---|---|---|---|---|---|
| base4b | - | - | - | - | 39.2 | 38.0 | 39.8 (orig) | 29.4 |
| base2b | - | - | - | - | 39.6 | 37.6 | 38.0 (ours) | 30.2 |
| 4b_ptf_f0 | 0,1 | 64.9 | 60.8 | 45.1 | 58.8 | 57.6 | 59.2 (ours) | 50.8 |
| 4b_ptf_f100 | 0,1 | 68.4 | 68.0 | 44.9 | 59.4 | 58.4 | - | - |
| 4b_pfx_f0 | 0,1 | 66.7 | 44.5 | 45.5 | 60.4 | 58.0 | - | - |
| 4b_pfx_f100 | 0,1 | 76.1 | 46.3 | 46.1 | 60.8 | 60.0 | - | - |
| 4b_psdaux | 0,1 | 69.4 | 66.7 | 46.1 | 58.4 | 55.7 | - | - |
| 4b_psdptf | 0,1 | 73.3 | 69.0 | 46.9 | 60.0 | 59.2 | - | - |
| 4b_aux_f0 | 0,1 | 59.2 | 59.2 | 45.3 | 62.7 | 61.6 | 61.7 (ours) | 54.1 |
| 2b_ptf_f0 | 0,1 | 61.8 | 59.6 | 43.9 | 56.3 | 51.2 | - | - |
| 2b_mlp_f0 | 0,1 | 53.1 | 53.5 | 44.5 | 57.1 | 55.3 | - | - |
| 2b_ptf_f100 | 0,1 | 64.7 | 63.7 | 46.9 | 54.3 | 49.4 | - | - |
| 2b_pfx_f100 | 0,1 | 70.0 | 41.6 | 45.5 | 55.3 | 52.7 | - | - |
| 2b_pfx_f0 | 0,1 | 59.6 | 41.8 | 45.3 | 57.1 | 52.0 | - | - |
| 2b_aux_f0 | 0,1 | 56.9 | 52.4 | 45.3 | 54.5 | 51.2 | 55.4 (ours) | 50.0 |

Per question type (persons; factor readout 'ours' / const facing 'ours' / letters 'orig'):

| model | orientation_on_the_left | orientation_in_front_of | orientation_viewpoint | multi_object_viewpoint_towards_object |
|---|---|---|---|---|
| 4b_ptf_f0 | 86.5 / 82.3 / 71.9 | 82.3 / 60.0 / 80.0 | 40.4 / 11.5 / 35.6 | 53.8 / 32.5 / 45.0 |
| 4b_ptf_f100 | 85.4 / 81.2 / 69.8 | 83.1 / 57.7 / 80.0 | 52.9 / 11.5 / 38.5 | 56.2 / 34.4 / 46.9 |
| 4b_pfx_f0 | 85.4 / 80.2 / 67.7 | 85.4 / 57.7 / 83.8 | 39.4 / 11.5 / 31.7 | 58.1 / 36.9 / 48.1 |
| 4b_pfx_f100 | 87.5 / 80.2 / 69.8 | 85.4 / 57.7 / 81.5 | 64.4 / 11.5 / 35.6 | 69.4 / 38.8 / 52.5 |
| 4b_psdaux | 84.4 / 81.2 / 75.0 | 82.3 / 56.9 / 83.8 | 58.7 / 11.5 / 15.4 | 56.9 / 38.8 / 47.5 |
| 4b_psdptf | 82.3 / 80.2 / 72.9 | 87.7 / 57.7 / 85.4 | 59.6 / 11.5 / 28.8 | 65.0 / 41.2 / 49.4 |
| 4b_aux_f0 | 81.2 / 80.2 / 74.0 | 84.6 / 60.0 / 84.6 | 20.2 / 11.5 / 35.6 | 50.6 / 34.4 / 52.5 |
| 2b_ptf_f0 | 86.5 / 76.0 / 55.2 | 79.2 / 57.7 / 83.1 | 35.6 / 11.5 / 23.1 | 50.0 / 34.4 / 41.2 |
| 2b_mlp_f0 | 76.0 / 77.1 / 61.5 | 66.9 / 55.4 / 83.1 | 29.8 / 11.5 / 27.9 | 43.1 / 37.5 / 46.9 |
| 2b_ptf_f100 | 76.0 / 74.0 / 46.9 | 83.8 / 60.0 / 85.4 | 38.5 / 11.5 / 16.3 | 59.4 / 43.1 / 43.1 |
| 2b_pfx_f100 | 81.2 / 77.1 / 53.1 | 83.1 / 59.2 / 82.3 | 56.7 / 11.5 / 26.0 | 61.2 / 37.5 / 45.6 |
| 2b_pfx_f0 | 85.4 / 80.2 / 49.0 | 77.7 / 56.9 / 86.2 | 32.7 / 11.5 / 22.1 | 46.9 / 36.9 / 45.6 |
| 2b_aux_f0 | 76.0 / 80.2 / 46.9 | 79.2 / 55.4 / 81.5 | 31.7 / 11.5 / 21.2 | 43.8 / 38.1 / 48.8 |
| base4b | - / - / 29.2 | - / - / 60.0 | - / - / 42.3 | - / - / 22.5 |
| base2b | - / - / 35.4 | - / - / 60.0 | - / - / 32.7 | - / - / 23.8 |

Non-person references (animal, n 115), factor readout 'ours': 4b_ptf_f0 57.0; 4b_ptf_f100 62.2; 4b_psdaux 57.8; base4b letters 43.5

Non-person references (other, n 340), factor readout 'ours': 4b_ptf_f0 56.6; 4b_ptf_f100 59.0; 4b_psdaux 55.6; base4b letters 40.6
orientation_viewpoint, 4b_ptf_f0: facing-only 40.4 vs full composition 23.1 (n 52)
orientation_viewpoint, 4b_ptf_f100: facing-only 52.9 vs full composition 25.0 (n 52)
orientation_viewpoint, 4b_pfx_f0: facing-only 39.4 vs full composition 23.1 (n 52)
orientation_viewpoint, 4b_psdaux: facing-only 58.7 vs full composition 27.9 (n 52)
position bias base4b: answer 'A' on 35.1% of 245 ('orig', benchmark order)
position bias base2b: answer 'A' on 40.8% of 245 ('orig', benchmark order)
position bias 4b_ptf_f0: answer 'A' on 21.2% of 245 ('orig', benchmark order)
position bias 4b_ptf_f0: answer 'A' on 42.4% of 245 ('orig', benchmark order)
4b_ptf_f0 seed 0: reload {'n': 100, 'readout': 100.0, 'facing': 100.0}; counts {}
4b_ptf_f0 seed 1: reload {'n': 100, 'readout': 100.0, 'facing': 100.0}; counts {}
4b_ptf_f100 seed 0: reload {'n': 100, 'readout': 100.0, 'facing': 100.0}; counts {}
4b_ptf_f100 seed 1: reload {'n': 100, 'readout': 100.0, 'facing': 100.0}; counts {}
4b_pfx_f0 seed 0: reload {'n': 100, 'readout': 100.0, 'facing': 100.0}; counts {'reference-clause fallbacks': 700}
4b_pfx_f0 seed 1: reload {'n': 100, 'readout': 100.0, 'facing': 100.0}; counts {'reference-clause fallbacks': 700}
4b_pfx_f100 seed 0: reload {'n': 100, 'readout': 100.0, 'facing': 100.0}; counts {'reference-clause fallbacks': 700}
4b_pfx_f100 seed 1: reload {'n': 100, 'readout': 100.0, 'facing': 100.0}; counts {'reference-clause fallbacks': 700}
4b_psdaux seed 0: reload {'n': 100, 'readout': 100.0, 'facing': 100.0}; counts {}
4b_psdaux seed 1: reload {'n': 100, 'readout': 100.0, 'facing': 100.0}; counts {}
4b_psdptf seed 0: reload {'n': 100, 'readout': 100.0, 'facing': 100.0}; counts {}
4b_psdptf seed 1: reload {'n': 100, 'readout': 100.0, 'facing': 100.0}; counts {}
4b_aux_f0 seed 0: reload {'n': 100, 'readout': 100.0, 'facing': 100.0}; counts {}
4b_aux_f0 seed 1: reload {'n': 100, 'readout': 100.0, 'facing': 100.0}; counts {}
2b_ptf_f0 seed 0: reload {'n': 100, 'readout': 100.0, 'facing': 100.0}; counts {}
2b_ptf_f0 seed 1: reload {'n': 100, 'readout': 100.0, 'facing': 100.0}; counts {}
2b_mlp_f0 seed 0: reload {'n': 100, 'readout': 100.0, 'facing': 100.0}; counts {}
2b_mlp_f0 seed 1: reload {'n': 100, 'readout': 100.0, 'facing': 100.0}; counts {}
2b_ptf_f100 seed 0: reload {'n': 100, 'readout': 100.0, 'facing': 100.0}; counts {}
2b_ptf_f100 seed 1: reload {'n': 100, 'readout': 100.0, 'facing': 100.0}; counts {}
2b_pfx_f100 seed 0: reload {'n': 100, 'readout': 100.0, 'facing': 100.0}; counts {'reference-clause fallbacks': 700}
2b_pfx_f100 seed 1: reload {'n': 100, 'readout': 100.0, 'facing': 100.0}; counts {'reference-clause fallbacks': 700}
2b_pfx_f0 seed 0: reload {'n': 100, 'readout': 100.0, 'facing': 100.0}; counts {'reference-clause fallbacks': 700}
2b_pfx_f0 seed 1: reload {'n': 100, 'readout': 100.0, 'facing': 100.0}; counts {'reference-clause fallbacks': 700}
2b_aux_f0 seed 0: reload {'n': 100, 'readout': 100.0, 'facing': 100.0}; counts {}
2b_aux_f0 seed 1: reload {'n': 100, 'readout': 100.0, 'facing': 100.0}; counts {}
