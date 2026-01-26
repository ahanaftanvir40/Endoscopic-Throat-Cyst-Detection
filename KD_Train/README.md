# Knowledge Distillation Training for Throat Cyst Detection

## Overview
This implementation uses **Multi-Teacher Knowledge Distillation** to train a lightweight student model (EfficientNetB0) by transferring knowledge from 3 powerful teacher models simultaneously.

### Architecture
- **Teachers (3 models - frozen during training):**
  - EfficientNetB4 (CNN-based)
  - Swin Transformer Tiny (Vision Transformer)
  - ConvNeXt Base (Hybrid CNN)

- **Student (1 model - trained):**
  - EfficientNetB0 (lightweight CNN)

## Key Features

### 1. **Multi-Teacher Knowledge Fusion**
All 3 teachers contribute knowledge to the student **simultaneously**, not separately:
- Features from all teachers are extracted in parallel
- Student learns averaged knowledge from all teachers
- This creates a more robust student model

### 2. **Feature Projection (Channel Alignment)**
Since teachers and student have different channel dimensions, we use 1x1 convolutions to project teacher features:

```
Student EfficientNetB0 channels: [40, 112, 320]

Teacher → Student projections:
- EfficientNetB4: [160, 272, 448] → [40, 112, 320]
- Swin-T:         [192, 384, 768] → [40, 112, 320]
- ConvNeXt-Base:  [256, 512, 1024] → [40, 112, 320]
```

### 3. **Two Types of Knowledge Transfer**

#### a) Feature Distillation
- Direct MSE loss between student and teacher feature maps
- Forces student to mimic teacher's intermediate representations
- Formula: `L_feat = MSE(student_features, teacher_features)`

#### b) Attention Distillation
- Transfers spatial attention patterns (where the model focuses)
- Attention map: `A = normalize(mean(|features|, dim=channels))`
- Formula: `L_attn = L1(attention_student, attention_teacher)`

### 4. **Total Loss Function**
```
L_total = L_task + α * L_feat + β * L_attn

where:
- L_task: Cross-entropy classification loss
- L_feat: Average feature loss from all 3 teachers
- L_attn: Average attention loss from all 3 teachers
- α, β: Distillation weights (default: 1.0 each)
```

## Data Split
- **Training:** 60% of data
- **Validation:** 20% of data
- **Test (Reserved):** 20% of data (saved for final evaluation)

## Dataset
- **Source:** `unannotated_Processed/` folder
- **Task:** Multi-class classification
- **Classes (8):** cyst, growth, inflammation, lesion, nodules, normal, polyp, swelling
- **Format:** PNG images

## Usage

### Training
```bash
cd KD_Train
python index.py
```

### Configuration
Edit these parameters in `main()` function:
```python
config = {
    'data_root': 'path/to/unannotated_Processed',
    'save_dir': 'path/to/checkpoints',
    'batch_size': 16,
    'num_epochs': 50,
    'learning_rate': 1e-3,
    'alpha': 1.0,  # Feature distillation weight
    'beta': 1.0,   # Attention distillation weight
}
```

### Output
Training produces:
- `checkpoints/best_student.pth` - Best model based on validation accuracy
- `checkpoints/student_epoch_X.pth` - Periodic checkpoints every 10 epochs
- `checkpoints/test_indices.json` - Indices of reserved test samples
- `checkpoints/training_history.json` - Loss and accuracy curves

### Inference Example
```python
import torch
from index import EfficientNetB0_Student

# Load trained model
device = 'cuda' if torch.cuda.is_available() else 'cpu'
student = EfficientNetB0_Student(num_classes=8).to(device)

checkpoint = torch.load('checkpoints/best_student.pth')
student.load_state_dict(checkpoint['student_state_dict'])
student.eval()

# Predict
with torch.no_grad():
    logits, _ = student(image)
    predictions = logits.argmax(dim=1)
```

## Why This Approach Works

1. **Multiple Teachers = Diverse Knowledge:** Each teacher has different inductive biases (CNN vs Transformer), providing complementary knowledge

2. **Attention Transfer:** Student learns not just "what" to predict, but "where" to focus attention

3. **Lightweight Student:** EfficientNetB0 is 5-10x smaller than teachers but achieves comparable accuracy through distillation

4. **Proper Feature Alignment:** 1x1 convolutions preserve spatial structure while matching channels

## Requirements
```bash
pip install torch torchvision timm tqdm pillow
```

## Architecture Verification ✓

### Correctness Checks:
- ✓ All 3 teachers extract features simultaneously
- ✓ Feature projectors correctly align channel dimensions
- ✓ Attention maps computed with proper normalization
- ✓ Losses averaged across all teachers (not concatenated)
- ✓ Only student + projectors are trained (teachers frozen)
- ✓ Spatial dimension mismatches handled with bilinear interpolation
- ✓ Data split: 60/20/20 with reproducible random seed
- ✓ Progress tracking with tqdm
- ✓ Proper train/eval mode switching

## Results
After training, the student model should achieve:
- Comparable accuracy to individual teachers
- Much faster inference (5-10x speedup)
- Significantly smaller model size (~20MB vs 100-300MB)
