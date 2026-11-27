# Step 60: training data and the untrained VLM (Qwen3-VL-4B, zero-shot)

data generated on machine A: {"md5": "dc934cc2fa07480577c4210905991691", "images": 4000, "questions": 7332, "direction": 6935, "limb": 397, "oa_label_agrees_with_body": 4959, "stats": {"pairs": 18376, "direction kept": 6935, "off-centre": 5596, "too close": 1168, "limb kept": 397}, "gold_distribution": {"back": 634, "front": 1050, "back-left": 600, "front-right": 1022, "right": 1189, "front-left": 1033, "back-right": 597, "left": 1207}}
data generated on machine B: {"md5": "dc934cc2fa07480577c4210905991691", "images": 4000, "questions": 7332, "direction": 6935, "limb": 397, "oa_label_agrees_with_body": 4959, "stats": {"pairs": 18376, "direction kept": 6935, "off-centre": 5596, "too close": 1168, "limb kept": 397}, "gold_distribution": {"back": 634, "front": 1050, "back-left": 600, "front-right": 1022, "right": 1189, "front-left": 1033, "back-right": 597, "left": 1207}}
data of the two machines: A 7332 vs B 7332 questions; identical (question, options, body label): 7332 (100.0% of A's data)

| seed | arm | training questions | debiased direction (669) | original P-Rel (842) | original direction | limb |
|---|---|---|---|---|---|---|
| - | before training (zero-shot) | - | 24.2 | 38.7 | 29.7 | 73.4 |
