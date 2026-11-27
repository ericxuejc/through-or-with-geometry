# Step 77: three seeds for step 72's key comparisons

Seeds found: ptf 0%: [0, 1, 2]; aux 0%: [0, 1, 2]; ptf 10%: [0, 1, 2]; mlp 10%: [0, 1, 2]; mlp 0%: [0, 1, 2]

| comparison | seeds 0, 1 | verdict | seeds 0, 1, 2 | verdict | same category |
|---|---|---|---|---|---|
| T1 (step 72 H1) gap(0%) = ptf readout - aux readout | -2.5 [-4.6, -0.3] | NOT SUPPORTED | -2.9 [-4.7, -1.0] | NOT SUPPORTED | yes |
| T2 (step 72 H3) ptf 0% facing vs JointBDOE - 'best given the target's bearing (8 bins)' | +12.7 [+9.2, +16.2] | SUPPORTED | +14.3 [+10.8, +17.8] | SUPPORTED | yes |
| T3 (step 74 HF2) ptf 0% facing vs human - 'best given the target's bearing (8 bins)' | +17.8 [+13.7, +22.2] | SUPPORTED | +20.4 [+16.2, +24.8] | SUPPORTED | yes |
| T4 (step 72 H4) ptf readout - mlp readout at 10% | +6.4 [+3.7, +9.0] | SUPPORTED | +8.2 [+5.9, +10.7] | SUPPORTED | yes |

Report-only: ptf readout - mlp readout at 0%, three seeds: +9.6 [+7.1, +12.2]

| arm | facing labels | seed | letters | readout | facing vs JointBDOE | facing vs human | last-epoch letters loss |
|---|---|---|---|---|---|---|---|
| ptf | 0% | 0 | 59.0 | 61.0 | 76.4 | 77.3 | 0.993 |
| ptf | 0% | 1 | 60.4 | 55.9 | 76.0 | 76.3 | 0.930 |
| ptf | 0% | 2 | 68.6 | 64.3 | 80.9 | 84.7 | 0.997 |
| ptf | 0% | spread | | 55.9-64.3 (sd 4.2) | | | |
| aux | 0% | 0 | 55.0 | 57.8 | 30.5 | 47.7 | 0.988 |
| aux | 0% | 1 | 58.3 | 64.0 | 56.8 | 50.0 | 0.920 |
| aux | 0% | 2 | 67.7 | 68.0 | 25.6 | 42.0 | 0.949 |
| aux | 0% | spread | | 57.8-68.0 (sd 5.1) | | | |
| ptf | 10% | 0 | 58.9 | 59.0 | 79.5 | 75.0 | 0.965 |
| ptf | 10% | 1 | 61.7 | 60.1 | 79.5 | 77.3 | 0.920 |
| ptf | 10% | 2 | 67.4 | 65.6 | 79.1 | 78.3 | 0.939 |
| ptf | 10% | spread | | 59.0-65.6 (sd 3.5) | | | |
| mlp | 10% | 0 | 25.6 | 46.6 | 57.9 | 64.3 | 1.369 (near ln 4) |
| mlp | 10% | 1 | 61.1 | 59.8 | 56.8 | 62.0 | 0.921 |
| mlp | 10% | 2 | 63.1 | 53.7 | 62.1 | 66.0 | 0.992 |
| mlp | 10% | spread | | 46.6-59.8 (sd 6.6) | | | |
| mlp | 0% | 0 | 56.7 | 48.4 | 35.9 | 48.0 | 1.016 |
| mlp | 0% | 1 | 63.4 | 51.1 | 14.0 | 25.3 | 0.937 |
| mlp | 0% | 2 | 62.6 | 52.8 | 15.2 | 16.0 | 0.969 |
| mlp | 0% | spread | | 48.4-52.8 (sd 2.2) | | | |
