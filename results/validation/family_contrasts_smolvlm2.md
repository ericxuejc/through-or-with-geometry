# Step 106: MLP 0% and PTF 100% on HuggingFaceTB/SmolVLM2-2.2B-Instruct (round 39)

F1 (primary) facing vs human (300), PTF 0% - MLP 0%: +27.3 points (95% CI +23.7 to +31.0, n 300) -> HIGHER
F2 facing vs human (300), PTF 100% - PTF 0%: +9.5 points (95% CI +5.8 to +13.3, n 300) -> HIGHER

Report-only:
- PSD-PTF - PTF 100%: QA +0.7 points (95% CI -0.8 to +2.3, n 669); facing vs human +0.0 points (95% CI -2.3 to +2.3, n 300)
- PTF 0% - MLP 0%, QA: +2.6 points (95% CI +0.7 to +4.6, n 669)
- MLP 0% - B* ('best given the target's bearing (8 bins)', 59.0%), facing: -22.8 points (95% CI -26.8 to -18.8, n 300)

| run | QA (%) | facing vs human (%) |
|---|---|---|
| ptf0 | 49.0 | 63.5 |
| mlp0 | 46.4 | 36.2 |
| ptf100 | 52.8 | 73.0 |
| psdptf | 53.6 | 73.0 |
