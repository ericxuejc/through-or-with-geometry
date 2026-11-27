# Step 80: entity-anchored facing

Human labels: facing_labels_annotator_ddad3207171f.json (300 persons); JointBDOE: 551 persons; QA: 669 questions; probe set 1bc437ae95bbe399517bff7c50d843d8
E1 (primary) facing within 45 of the human label, ent 0% - ptf 0%: -2.2 points (95% CI -5.2 to +0.8, n 300) -> NOT SUPPORTED
E2 facing within 45 of JointBDOE, ent 0% - ptf 0%: -0.3 points (95% CI -3.0 to +2.5, n 551) -> NOT SUPPORTED
E3 QA (readout, 669), ent 0% - ptf 0%: +1.2 (95% CI -1.2 to +3.6, n 669) -> NON-INFERIOR; CI excludes 0: no
E4 facing within 45 of the human label, ent 0% - pfx 0%: -1.5 points (95% CI -4.7 to +1.7, n 300) -> NOT SUPPORTED

Report-only:

| arm | facing labels | QA letters | QA readout | QA fused | facing vs JointBDOE | facing vs human | swap moved | para moved | max TV (swap, para) | para QA (readout) |
|---|---|---|---|---|---|---|---|---|---|---|
| ptf | 100% | 59.0 | 67.6 | 65.2 | 87.6 | 86.2 | 7.9 | 1.8 | 0.6304, 0.5300 | 71.3 |
| ptf | 0% | 57.3 | 58.4 | 60.8 | 79.5 | 81.2 | 13.8 | 2.6 | 0.7207, 0.3737 | 59.8 |
| pfx | 100% | 59.3 | 72.0 | 67.7 | 95.0 | 93.3 | 0.0 | 0.5 | 0.0361, 0.5598 | 73.0 |
| pfx | 0% | 61.3 | 62.7 | 63.9 | 82.4 | 80.5 | 0.0 | 4.1 | 0.2172, 0.8652 | 64.4 |
| ent | 100% | 57.1 | 69.7 | 66.5 | 95.6 | 93.3 | 0.0 | 0.0 | 0.0138, 0.0090 | 70.7 |
| ent | 0% | 58.6 | 59.6 | 61.8 | 79.2 | 79.0 | 0.0 | 0.0 | 0.0111, 0.0054 | 61.1 |
  facing vs human, ent 100% - ptf 100%: +7.2 points (95% CI +4.0 to +10.5, n 300)
  facing vs JointBDOE, ent 100% - ptf 100%: +8.0 points (95% CI +5.7 to +10.3, n 551)
  QA readout, ent 100% - ptf 100%: +2.1 (95% CI -0.5 to +4.7, n 669)
  facing vs human, ent 100% - pfx 100%: +0.0 points (95% CI -2.0 to +2.0, n 300)
  facing vs JointBDOE, ent 100% - pfx 100%: +0.5 points (95% CI -0.8 to +1.9, n 551)
  QA readout, ent 100% - pfx 100%: -2.3 (95% CI -4.3 to -0.3, n 669)
  facing vs human, ent 0% - ptf 0%: -2.2 points (95% CI -5.2 to +0.8, n 300)
  facing vs JointBDOE, ent 0% - ptf 0%: -0.3 points (95% CI -3.0 to +2.5, n 551)
  QA readout, ent 0% - ptf 0%: +1.2 (95% CI -1.2 to +3.6, n 669)
  facing vs human, ent 0% - pfx 0%: -1.5 points (95% CI -4.7 to +1.7, n 300)
  facing vs JointBDOE, ent 0% - pfx 0%: -3.2 points (95% CI -5.5 to -0.8, n 551)
  QA readout, ent 0% - pfx 0%: -3.1 (95% CI -5.2 to -0.9, n 669)
  ent 100% QA readout by reference: person (n 566) 70.1, other (n 103) 68.0; ptf 100%: 70.4, 52.4
  ent 100% seed 0: QA readout 67.6; facing vs human 89.7; entity readouts 8229 (box 8221, tiny 0, nobox 8); M-RoPE order checked on 50 prompts; positions in the linear probes {'box': 1551}
  ent 100% seed 1: QA readout 71.9; facing vs human 97.0; entity readouts 8229 (box 8221, tiny 0, nobox 8); M-RoPE order checked on 50 prompts; positions in the linear probes {'box': 1551}
  ent 0% QA readout by reference: person (n 566) 61.0, other (n 103) 51.9; ptf 0%: 60.2, 49.0
  ent 0% seed 0: QA readout 61.1; facing vs human 81.0; entity readouts 8229 (box 8221, tiny 0, nobox 8); M-RoPE order checked on 50 prompts; positions in the linear probes {'box': 1551}
  ent 0% seed 1: QA readout 58.1; facing vs human 77.0; entity readouts 8229 (box 8221, tiny 0, nobox 8); M-RoPE order checked on 50 prompts; positions in the linear probes {'box': 1551}
Linear probe, ent 100%: entity: vs JointBDOE 97.2%, vs human 97.5% (train 99.8%); clause: vs JointBDOE 91.4%, vs human 90.5% (train 98.8%); question: vs JointBDOE 83.3%, vs human 82.8% (train 94.0%)
Linear probe, ent 0%: entity: vs JointBDOE 89.2%, vs human 86.5% (train 97.4%); clause: vs JointBDOE 81.9%, vs human 81.8% (train 97.5%); question: vs JointBDOE 81.0%, vs human 80.3% (train 92.0%)
Linear probe, base (untrained), step 80: entity: vs JointBDOE 70.4%, vs human 73.3% (train 100.0%); clause: vs JointBDOE 66.1%, vs human 67.0% (train 97.8%); question: vs JointBDOE 64.6%, vs human 61.7% (train 96.8%)
Linear probe, base (untrained), step 75: clause: vs JointBDOE 66.1%, vs human 67.0% (train 97.8%); question: vs JointBDOE 64.6%, vs human 61.7% (train 96.8%)
Training boxes: 100.0% of the direction rows; {"direction rows": 6891, "facing source JointBDOE": 6851, "facing source keypoint rule": 40, "phrase-level reference candidates: 1": 6891, "recovered": 6891, "target category consistent": 6891}; position-side check {'checked': 6473, 'consistent': 6473}
Test boxes: 665 of 669 questions; persons 551 of 551; human-labelled persons 300 of 300

Transfer to the camera-orientation questions naming step 74's persons (n 264; benchmark label within 45 of the human label 90.5%; 'always facing the camera' 52.3% of the benchmark labels):
  ent 100% facing (P-Rel entity state) scored with the camera-orientation options: benchmark label 81.8%, human label 92.6% (question-runs 528)
  ptf 100% facing readout on the camera-orientation question (step 78): benchmark label 64.8%, human label 71.4% (question-runs 528)
  ent 0% facing (P-Rel entity state) scored with the camera-orientation options: benchmark label 68.9%, human label 76.9% (question-runs 528)
  ptf 0% facing readout on the camera-orientation question (step 78): benchmark label 54.9%, human label 60.2% (question-runs 528)
