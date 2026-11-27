# Step 98: fresh blind facing check, frozen protocol

Frozen 2026-11-27 by `98_fresh_facing.py sample`, before any new label exists. The rules are in the script's header; this file records what they resolve to.

- sample id: v212535b1a5a; slots 180 = 150 new persons (ranks 300-449 of step 74's md5 order) + 15 blind repeats + 15 anchors from step 74's labelled persons
- items.json md5: f8aec6c4f894d80c0d17fa53aae13792; annotate.html md5: 848cff292e4f0b1f5b910e87b5e85bfc
- step 74's label file (anchors only): facing_labels_annotator_ddad3207171f.json, md5 f444c5f54b195a495b96f0ed08dd4185
- bearing-only prior: fixed to 'best given the target's bearing (8 bins)' (step 74's choice; not re-selected)
- primary F1: agreement(PSD-PTF) - agreement(PTF 0%) on the new persons; REPLICATED if delta > 0 and CI lower end > 0; DIRECTIONALLY CONSISTENT if delta > 0 otherwise; NOT REPLICATED if delta <= 0; PRELIMINARY if fewer than 100 certain new labels

Prediction files (seeds 0 / 1):

- PTF 0%: `runs/orient75/f0/train_ptf/s0_ptf.json` md5 b40a65b746a2b3163524df6da2405887; `runs/orient75/f0/train_ptf/s1_ptf.json` md5 68878a15790cdc9b125cee5f8f7347a6
- PSD-PTF: `runs/orient81/psd/train_ptf/s0_ptf.json` md5 321728cc901be422862ab2e6f8ed6610; `runs/orient81/psd/train_ptf/s1_ptf.json` md5 d96a961e3382382a758dad85038eb0f6
- PSD-Aux: `runs/orient81/psd/train_aux/s0_aux.json` md5 a4fa3641b3a5e78357760fc9ce0f107c; `runs/orient81/psd/train_aux/s1_aux.json` md5 d854a3fb8b0da9dd90cd3c7a870a26bd
- MLP 0%: `runs/orient72/f0/train_mlp/s0_mlp.json` md5 f80883f158c23b1d25fe9a314efa20ec; `runs/orient72/f0/train_mlp/s1_mlp.json` md5 e6849d134f8e0fbee24b097974405f85
- PTF (teacher labels): `runs/orient68/train_ptf/s0_ptf.json` md5 c8981b55b68c4151eaa1ded3ce6a1eb5; `runs/orient68/train_ptf/s1_ptf.json` md5 c8f17dd625c747b6ac70c68bcf4c0146
- Aux (teacher labels): `runs/orient70/train_aux/s0_aux.json` md5 34685b86da5305401cac5f3140c7c105; `runs/orient70/train_aux/s1_aux.json` md5 fd7cf7c7e7937cc35f7f16c846098427
- 2B PTF 0%: `runs/orient82/f0/train_ptf/s0_ptf.json` md5 de0e3cf336b5b16ed9073fc2d0e959c2; `runs/orient82/f0/train_ptf/s1_ptf.json` md5 d57b72816b7d993e47ba0df54a8a372c
- 2B MLP 0%: `runs/orient82/f0/train_mlp/s0_mlp.json` md5 54a9b1fb2a502531d3a49e540b8703ea; `runs/orient82/f0/train_mlp/s1_mlp.json` md5 e259cb33b09766e58b2cbe2759870de3
- JointBDOE facings: `68_orient_factors.py`'s facing file (step 68), as in step 74
