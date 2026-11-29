# Step 99: two additional facing annotators, frozen protocol

Frozen 2026-11-29 by `99_multi_annotator.py sample`, before any label of this step exists. The rules are in the script's header; this file records what they resolve to.

- annotator A: sample v3A1b0b306e94, 470 slots (450 persons + 20 blind repeats), 450 images; items_A.json md5 bd58e4d9abc133a8a5b16269eb3613ff, annotate_A.html md5 1c6a888a8474db54bb458f7cdf7ddee4
- annotator B: sample v3B6641efba2a, 470 slots (450 persons + 20 blind repeats), 450 images; items_B.json md5 fb1bccced580324ee69aa4175cffca08, annotate_B.html md5 d0e60cce684456e4fcc21814fc61bc4a
- the author's labels: `runs/human_facing/facing_labels_annotator_ddad3207171f.json` md5 f444c5f54b195a495b96f0ed08dd4185 (ranks 0-299); `runs/human_facing_v2/facing_labels_annotator_v212535b1a5a.json` md5 41e10c848729975ee99fa80fd5a74ff3 (ranks 300-449)
- bearing-only prior: fixed to 'best given the target's bearing (8 bins)'
- primary M1: agreement(PSD-PTF) - agreement(PTF 0%) against the majority labels; HOLDS if delta > 0 and CI lower end > 0; DIRECTIONALLY CONSISTENT if delta > 0 otherwise; DOES NOT HOLD if delta <= 0; PRELIMINARY if fewer than 300 persons have a majority

Prediction files: as recorded in fresh_facing_protocol.md (step 98), unchanged.
