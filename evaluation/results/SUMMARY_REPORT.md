# Comprehensive Model Evaluation Summary

**Number of Models Evaluated:** 7

## Models Compared

1. Proposed (Full Pipeline)
2. Ablation: Encoder Only
3. Ablation: Simple Decoder
4. Ablation: No Multi-Task
5. Ablation: No Knowledge Distil
6. MobileViT-XXS
7. UNetR++

## Resource Comparison

| Model | Parameters | Params Millions | Model Size Mb | Gpu Memory Mb | Inference Time Ms | Fps | Real Time |
|---|---|---|---|---|---|---|---|
| Ablation: Encoder Only | 4,017,796 | 4.017796 | 15.49 | 53.16 | 16.62 | 67.82 | ✓ |
| Proposed (Full Pipeline) | 4,101,234 | 4.101234 | 15.81 | 52.58 | 19.52 | 45.28 | ✓ |
| Ablation: No Multi-Task | 4,101,234 | 4.101234 | 15.81 | 53.30 | 19.27 | 46.15 | ✓ |
| Ablation: No Knowledge Distil | 4,101,234 | 4.101234 | 15.81 | 52.66 | 18.07 | 45.29 | ✓ |
| MobileViT-XXS | 4,655,601 | 4.655601 | 17.82 | 69.67 | 13.67 | 61.22 | ✓ |
| Ablation: Simple Decoder | 4,721,669 | 4.721669 | 18.17 | 42.11 | 13.16 | 71.24 | ✓ |
| UNetR++ | 10,698,313 | 10.698313 | 40.85 | 439.46 | 46.09 | 22.11 | ✓ |

## Performance Comparison

| Model | Accuracy | Precision | Recall | F1 | Auc | Dice | Iou |
|---|---|---|---|---|---|---|---|
| Proposed (Full Pipeline) | 0.9254 | 0.9107 | 0.9254 | 0.9157 | 0.9918 | 0.4286 | 0.2727 |
| UNetR++ | 0.6835 | 0.5999 | 0.6835 | 0.6243 | 0.8800 | 0.2598 | 0.1493 |
| Ablation: No Knowledge Distil | 0.5282 | 0.2790 | 0.5282 | 0.3652 | 0.5411 | 0.0000 | 0.0000 |
| Ablation: Simple Decoder | 0.4476 | 0.2711 | 0.4476 | 0.3376 | 0.4962 | 0.0000 | 0.0000 |
| MobileViT-XXS | 0.0968 | 0.0094 | 0.0968 | 0.0171 | 0.5324 | N/A | N/A |
| Ablation: Encoder Only | 0.0806 | 0.0795 | 0.0806 | 0.0530 | 0.4745 | N/A | N/A |
| Ablation: No Multi-Task | N/A | N/A | N/A | N/A | N/A | 0.0000 | 0.0000 |

## Efficiency Comparison

| Model | Efficiency Score | Performance Score | Resource Cost | Params Score | Memory Score | Time Score |
|---|---|---|---|---|---|---|
| Proposed (Full Pipeline) | 0.5560 | 0.7735 | 1.3911 | 0.2438 | 19.0191 | 51.2390 |
| Ablation: No Knowledge Distil | 0.2307 | 0.3208 | 1.3907 | 0.2438 | 18.9881 | 55.3385 |
| Ablation: Simple Decoder | 0.1760 | 0.2803 | 1.5923 | 0.2118 | 23.7477 | 75.9930 |
| UNetR++ | 0.1445 | 0.5386 | 3.7280 | 0.0935 | 2.2755 | 21.6954 |
| Ablation: Encoder Only | 0.0354 | 0.0482 | 1.3625 | 0.2489 | 18.8119 | 60.1538 |
| MobileViT-XXS | 0.0277 | 0.0438 | 1.5796 | 0.2148 | 14.3530 | 73.1298 |
| Ablation: No Multi-Task | 0.0000 | 0.0000 | 1.3913 | 0.2438 | 18.7601 | 51.9026 |

## Trade-off Analysis

- Best accuracy: Proposed (Full Pipeline) (0.9254)
- Lightest model: Ablation: Encoder Only (4.02M params)
- Fastest inference: Ablation: Simple Decoder (13.16 ms)
- Best segmentation: Proposed (Full Pipeline) (Dice: 0.4286)
- Pareto frontier models: Ablation: Encoder Only, Proposed (Full Pipeline)

## Statistical Summary

### Classification Accuracy
- Mean: 0.4603 ± 0.3020
- Range: [0.0806, 0.9254]

### Segmentation Dice Score
- Mean: 0.1377 ± 0.1769
- Range: [0.0000, 0.4286]
