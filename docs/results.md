# Measured results

Synthetic demonstration only. Empty metrics are inapplicable. The manipulation row uses all 160 images. Robustness manipulation rows use 120 probes. Identity rows use 160 pairs.

| Model | Accuracy | Precision | Recall | F1 | AUC | EER | FAR | FRR | APCER | BPCER | ACER | Matrix |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| CNN | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 |  |  |  | [[80, 0], [0, 80]] |
| Graph | 0.6813 | 0.7231 | 0.5875 | 0.6483 | 0.7266 | 0.3250 | 0.2250 | 0.4125 |  |  |  | [[62, 18], [33, 47]] |
| CNN + graph | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 |  |  |  | [[80, 0], [0, 80]] |
| Periodic manipulation | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |  |  | 0.0000 | 0.0000 | 0.0000 | [[120, 0], [0, 40]] |
| Compact V2 | 0.9812 | 0.9873 | 0.9750 | 0.9811 | 0.9992 | 0.0125 | 0.0125 | 0.0250 |  |  |  | [[79, 1], [2, 78]] |
| JPEG 55 identity | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 |  |  |  | [[80, 0], [0, 80]] |
| JPEG 55 spoof | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |  |  | 0.0000 | 0.0000 | 0.0000 | [[80, 0], [0, 40]] |
| Half scale identity | 0.9938 | 1.0000 | 0.9875 | 0.9937 | 1.0000 | 0.0000 | 0.0000 | 0.0125 |  |  |  | [[80, 0], [1, 79]] |
| Half scale spoof | 0.6667 | 0.0000 | 0.0000 | 0.0000 | 0.5066 | 0.5000 |  |  | 1.0000 | 0.0000 | 0.5000 | [[80, 0], [40, 0]] |

Matrices use negative then positive order on both axes. Rows are actual classes. Columns are predictions. EER uses the closest sampled operating point.

Selected epoch 15. The shared checkpoint occupies 0.1871 MB. A two-image neural forward averaged 1.691 ms. Process RSS was 524.5 MB. 2 of 160 test images crossed the anomaly cutoff.

## Acceptance gates

| Condition | Accuracy | Accepted edits / 40 | Rejected matches / 80 |
|---|---:|---:|---:|
|Clean / identity|79.50%|40|1|
|Clean / with texture|99.50%|0|1|
|Clean / with anomaly|78.50%|39|4|
|Clean / all gates|98.00%|0|4|
|JPEG 55 / identity|79.00%|40|2|
|JPEG 55 / with texture|99.00%|0|2|
|JPEG 55 / with anomaly|78.00%|39|5|
|JPEG 55 / all gates|97.50%|0|5|
|Half scale / identity|79.00%|39|3|
|Half scale / with texture|79.00%|39|3|
|Half scale / with anomaly|77.50%|38|7|
|Half scale / all gates|77.50%|38|7|

## Gallery

| Case | Expected | Predicted | Replay | Outcome | ms |
|---|---|---|---|---|---:|
| original | ORIGINAL | ORIGINAL |  | PASS | 17.3 |
| ai_generated | AI-GENERATED | INCONCLUSIVE |  | FAILED | 178.28 |
| fraud | FRAUD | FRAUD |  | PASS | 25.48 |
| replay | REPLAY | ORIGINAL | Exact duplicate | PASS | 18.57 |
| unknown | INCONCLUSIVE | INCONCLUSIVE |  | PASS | 11.43 |
| low_quality | INCONCLUSIVE | INCONCLUSIVE |  | PASS | 10.45 |
| blank | INCONCLUSIVE | INCONCLUSIVE |  | PASS | 12.48 |
| simulation | AI-GENERATED | AI-GENERATED | Possible near duplicate | PASS | 20.13 |

## Training curves

| Epoch | Training | Validation |
|---|---:|---:|
|1|0.79771|0.98259|
|2|0.51466|0.68011|
|3|0.36996|0.43528|
|4|0.26492|0.27196|
|5|0.18811|0.18497|
|6|0.13351|0.13788|
|7|0.10525|0.11798|
|8|0.09304|0.10280|
|9|0.08106|0.09751|
|10|0.07534|0.09338|
|11|0.07132|0.09100|
|12|0.06905|0.08974|
|13|0.06424|0.08760|
|14|0.06291|0.08541|
|15|0.06438|0.08427|
|16|0.06523|0.08514|
|17|0.06489|0.08514|
|18|0.06032|0.08477|
|19|0.06127|0.08457|
|20|0.06177|0.08447|