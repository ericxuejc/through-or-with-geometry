# Step 98: fresh blind facing check

Annotator: -; sample v212535b1a5a; new persons labelled 150 of 150; certain 150; can't tell 0; wrong-box flags 0
Label distribution (certain): 0: 10, 45: 5, 90: 19, 135: 19, 180: 48, 225: 23, 270: 21, 315: 5

F1 (primary) PSD-PTF - PTF 0% facing agreement: +5.7 points (95% CI +1.3 to +10.3, n 150) -> REPLICATED

F2 PTF 0% - B*: +22.0 points (95% CI +15.3 to +28.7, n 150)
F3 2B PTF 0% - B*: +2.7 points (95% CI -4.3 to +9.3, n 150)
F4 PTF 0% - MLP 0%: +46.0 points (95% CI +39.0 to +52.7, n 150)
F5 PSD-Aux - PTF 0%: +6.7 points (95% CI +2.3 to +11.0, n 150)

| reference | agreement on the new persons (%) | n |
|---|---|---|
| PTF 0% | 84.0 | 150 |
| PSD-PTF | 89.7 | 150 |
| PSD-Aux | 90.7 | 150 |
| MLP 0% | 38.0 | 150 |
| PTF (teacher labels) | 92.7 | 150 |
| Aux (teacher labels) | 92.3 | 150 |
| 2B PTF 0% | 64.7 | 150 |
| 2B MLP 0% | 29.0 | 150 |
| JointBDOE | 98.0 | 150 |
| B* | 62.0 | 150 |

Report-only:
- F1 per seed (seed s of PSD-PTF minus seed s of PTF 0%): +4.7 / +6.7
- pooled 450-person pool (450 certain): PSD-PTF - PTF 0% +6.0 points (95% CI +3.3 to +8.7, n 450)
- B* re-selected on the new labels: 'best given the target's bearing (8 bins)' 62.0% (fixed B*: 62.0%)
- anchors vs step 74's labels: 15 certain pairs, same direction 100.0%, within 45 100.0%, kappa 1.00
- repeats: 15 certain pairs, same direction 73.3%, within 45 100.0%, kappa 0.67
