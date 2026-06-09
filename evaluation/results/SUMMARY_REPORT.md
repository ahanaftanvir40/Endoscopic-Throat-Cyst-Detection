# Comprehensive Model Evaluation Summary

**Number of Models Evaluated:** 9

## Models Compared

1. Proposed (Full Pipeline)
2. Ablation: Encoder Only
3. Ablation: Simple Decoder
4. Ablation: No Multi-Task
5. Ablation: No Knowledge Distil
6. MobileViT-XXS
7. UNetR++
8. Transunet (SOTA baseline)
9. Swinunet (SOTA baseline)

## Resource Comparison

| Model | Parameters | Params Millions | Model Size Mb | Gpu Memory Mb | Inference Time Ms | Fps | Real Time |
|---|---|---|---|---|---|---|---|
| Swinunet (SOTA baseline) | 3,456,369 | 3.456369 | 13.43 | 47.18 | 17.96 | 43.93 | ✓ |
| Ablation: Encoder Only | 4,017,796 | 4.017796 | 15.49 | 53.16 | 12.84 | 64.05 | ✓ |
| Proposed (Full Pipeline) | 4,101,234 | 4.101234 | 15.81 | 52.58 | 24.57 | 41.42 | ✓ |
| Ablation: No Multi-Task | 4,101,234 | 4.101234 | 15.81 | 53.30 | 23.22 | 38.59 | ✓ |
| Ablation: No Knowledge Distil | 4,101,234 | 4.101234 | 15.81 | 52.66 | 24.35 | 44.92 | ✓ |
| MobileViT-XXS | 4,655,601 | 4.655601 | 17.82 | 69.67 | 16.92 | 54.70 | ✓ |
| Ablation: Simple Decoder | 4,721,669 | 4.721669 | 18.17 | 42.11 | 15.90 | 71.28 | ✓ |
| UNetR++ | 10,698,313 | 10.698313 | 40.85 | 439.46 | 44.80 | 21.44 | ✓ |
| Transunet (SOTA baseline) | 14,139,209 | 14.139209 | 53.96 | 372.19 | 34.03 | 27.77 | ✓ |

## Performance Comparison

| Model | Accuracy | Precision | Recall | F1 | Auc | Dice | Iou |
|---|---|---|---|---|---|---|---|
| Proposed (Full Pipeline) | 0.9254 | 0.9107 | 0.9254 | 0.9157 | 0.9918 | 0.4286 | 0.2728 |
| UNetR++ | 0.6835 | 0.5999 | 0.6835 | 0.6243 | 0.8800 | 0.2598 | 0.1493 |
| Ablation: Encoder Only | 0.2661 | 0.3219 | 0.2661 | 0.2880 | 0.4547 | N/A | N/A |
| Ablation: Simple Decoder | 0.0968 | 0.0096 | 0.0968 | 0.0174 | 0.4961 | 0.0000 | 0.0000 |
| Ablation: No Knowledge Distil | 0.0484 | 0.0024 | 0.0484 | 0.0045 | 0.4875 | 0.0000 | 0.0000 |
| MobileViT-XXS | 0.0484 | 0.0116 | 0.0484 | 0.0075 | 0.5044 | N/A | N/A |
| Swinunet (SOTA baseline) | 0.0464 | 0.0022 | 0.0464 | 0.0042 | 0.5483 | 0.0010 | 0.0005 |
| Transunet (SOTA baseline) | 0.0323 | 0.0010 | 0.0323 | 0.0020 | 0.4248 | 0.0000 | 0.0000 |
| Ablation: No Multi-Task | N/A | N/A | N/A | N/A | N/A | 0.0000 | 0.0000 |

## Efficiency Comparison

| Model | Efficiency Score | Performance Score | Resource Cost | Params Score | Memory Score | Time Score |
|---|---|---|---|---|---|---|
| Proposed (Full Pipeline) | 0.5553 | 0.7735 | 1.3928 | 0.2438 | 19.0191 | 40.7043 |
| UNetR++ | 0.1445 | 0.5386 | 3.7275 | 0.0935 | 2.2755 | 22.3205 |
| Ablation: Encoder Only | 0.1417 | 0.1929 | 1.3613 | 0.2489 | 18.8119 | 77.9112 |
| Ablation: Simple Decoder | 0.0276 | 0.0439 | 1.5932 | 0.2118 | 23.7477 | 62.9052 |
| Swinunet (SOTA baseline) | 0.0171 | 0.0201 | 1.1738 | 0.2893 | 21.1971 | 55.6641 |
| Ablation: No Knowledge Distil | 0.0149 | 0.0207 | 1.3927 | 0.2438 | 18.9881 | 41.0730 |
| MobileViT-XXS | 0.0137 | 0.0216 | 1.5807 | 0.2148 | 14.3530 | 59.1009 |
| Transunet (SOTA baseline) | 0.0028 | 0.0135 | 4.8485 | 0.0707 | 2.6868 | 29.3856 |
| Ablation: No Multi-Task | 0.0000 | 0.0000 | 1.3926 | 0.2438 | 18.7601 | 43.0660 |

## Trade-off Analysis

- Best accuracy: Proposed (Full Pipeline) (0.9254)
- Lightest model: Swinunet (SOTA baseline) (3.46M params)
- Fastest inference: Ablation: Encoder Only (12.84 ms)
- Best segmentation: Proposed (Full Pipeline) (Dice: 0.4286)
- Pareto frontier models: Swinunet (SOTA baseline), Ablation: Encoder Only, Proposed (Full Pipeline)

## Statistical Summary

### Classification Accuracy
- Mean: 0.2684 ± 0.3231
- Range: [0.0323, 0.9254]

### Segmentation Dice Score
- Mean: 0.0985 ± 0.1618
- Range: [0.0000, 0.4286]
