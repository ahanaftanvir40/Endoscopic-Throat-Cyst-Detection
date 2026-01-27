# Multi-Task Knowledge Distillation: Classification + Segmentation

## 🎯 Overview

This implementation trains **1 student model** (EfficientNetB0) to perform **both classification AND segmentation** by learning from **3 frozen teacher models** simultaneously.

### Architecture

**Teachers (3 models - FROZEN):**
- EfficientNetB4 (CNN-based)
- Swin Transformer Tiny (Vision Transformer)
- ConvNeXt Base (Hybrid architecture)

**Student (1 model - TRAINABLE):**
- EfficientNetB0 (lightweight, efficient)

**Projectors (TRAINABLE):**
- 1x1 convolutions to align teacher→student feature dimensions

---

## 📁 Dataset Structure

```
/content/
├── unannotated_Processed/    ← Original images (8 classes)
│   ├── cyst/
│   ├── growth/
│   ├── inflammation/
│   ├── lesion/
│   ├── nodules/
│   ├── normal/
│   ├── polyp/
│   └── swelling/
└── segmented/                 ← Segmentation masks (8 classes)
    ├── cyst/
    ├── growth/
    ├── inflammation/
    ├── lesion/
    ├── nodules/
    ├── normal/
    ├── polyp/
    └── swelling/
```

**Key Points:**
- All 8 classes have corresponding masks (including "normal")
- Images and masks must have matching filenames
- Masks are binary (white = disease region, black = background)

---

## 🧠 Multi-Task Learning

### Task 1: Classification (8 classes)
Predict which disease class the throat image belongs to:
- cyst, growth, inflammation, lesion, nodules, normal, polyp, swelling

### Task 2: Segmentation (Binary)
Identify the pixel-level location of disease regions in the image

### Both Tasks Learned Simultaneously
The student learns to:
1. **Classify** what disease is present
2. **Segment** where the disease is located

---

## 🔄 Knowledge Distillation Flow

### Step 1: Teacher Forward Pass (No Gradients)
```python
All 3 teachers (FROZEN):
    Input: Image
    ↓
    Extract Features (encoder)
    ↓
    Output 1: Classification Logits (8 classes)
    Output 2: Segmentation Map (disease region)
    Output 3: Feature Maps (for KD)
```

### Step 2: Feature Projection
```python
Teacher features → 1x1 Conv → Match student dimensions
- EfficientNetB4: [56, 160, 448] → [40, 112, 320]
- Swin-T:         [192, 384, 768] → [40, 112, 320]
- ConvNeXt:       [256, 512, 1024] → [40, 112, 320]
```

### Step 3: Student Forward Pass (With Gradients)
```python
Student (TRAINABLE):
    Input: Same image
    ↓
    Extract Features
    ↓
    Output 1: Classification Logits
    Output 2: Segmentation Map
    Output 3: Feature Maps
```

### Step 4: Knowledge Merging & Loss Computation

#### A. Task Losses (Ground Truth Supervision)
```python
L_classification = CrossEntropy(student_cls, labels)
L_segmentation = BCE(student_seg, mask) + Dice(student_seg, mask)
```

#### B. Knowledge Distillation Losses (Teacher Supervision)

**Feature Distillation:**
```python
For each teacher in [effb4, swin, convnext]:
    L_feat += MSE(student_features, teacher_features_projected)

L_feat /= 3  # Average over 3 teachers
```

**Attention Distillation:**
```python
Attention_map = normalize(mean(|features|, dim=channels))

For each teacher:
    L_attn += L1(attention_student, attention_teacher)

L_attn /= 3  # Average over 3 teachers
```

**Logit Distillation (Classification):**
```python
For each teacher:
    L_cls_kd += KL_div(
        softmax(student_cls / T),
        softmax(teacher_cls / T)
    )

L_cls_kd /= 3  # Average over 3 teachers
```

**Segmentation Distillation:**
```python
For each teacher:
    L_seg_kd += MSE(
        sigmoid(student_seg),
        sigmoid(teacher_seg)
    )

L_seg_kd /= 3  # Average over 3 teachers
```

#### C. Total Loss (Combined)
```python
L_total = β_cls × L_classification
        + β_seg × L_segmentation
        + α_feat × L_feat
        + α_attn × L_attn
        + 0.5 × L_cls_kd
        + 0.5 × L_seg_kd

where:
- β_cls = 1.0  (classification weight)
- β_seg = 1.0  (segmentation weight)
- α_feat = 1.0 (feature KD weight)
- α_attn = 1.0 (attention KD weight)
```

### Step 5: Backpropagation
```python
Only update:
- Student model parameters
- Projector parameters

Teachers remain FROZEN (no gradient updates)
```

---

## 🔑 Key Features

### 1. **Proper Teacher Freezing**
```python
# All teacher parameters frozen
for param in teacher.parameters():
    param.requires_grad = False
teacher.eval()  # Always in eval mode
```

### 2. **Knowledge Merging from 3 Teachers**
- Features from all 3 teachers are extracted in parallel
- Losses are computed for each teacher separately
- **Averaged** before backpropagation (not concatenated!)
- Student learns consensus knowledge from diverse architectures

### 3. **Multi-Task Joint Training**
- Classification and segmentation share the same encoder
- Features learned for one task help the other task
- More efficient than training two separate models

### 4. **Attention Transfer**
- Student learns not just "what" to predict
- But also "where" to focus in the image
- Spatial attention patterns transferred from teachers

---

## 📊 Training Metrics

During training, you'll see:

```
Epoch 10 Summary:
  Train - Cls Acc: 85.3%, Seg Dice: 0.742
    ├─ Cls Loss: 0.3245
    ├─ Seg Loss: 0.2156
    ├─ Feature KD: 0.1834
    └─ Attention KD: 0.0923
  Val   - Cls Acc: 87.1%, Seg Dice: 0.765
  LR: 0.000850
```

**Metrics Explained:**
- **Cls Acc**: Classification accuracy (%)
- **Seg Dice**: Segmentation Dice coefficient (0-1, higher is better)
- **Cls Loss**: Cross-entropy classification loss
- **Seg Loss**: Combined BCE + Dice segmentation loss
- **Feature KD**: Feature distillation loss (averaged over 3 teachers)
- **Attention KD**: Attention transfer loss (averaged over 3 teachers)

---

## 🚀 Usage

### Training
```bash
cd KD_Train
python multitask_index.py
```

### Configuration
Edit paths in `main()` function:
```python
config = {
    'image_root': '/content/unannotated_Processed',
    'mask_root': '/content/segmented',
    'batch_size': 8,  # Reduce to 4 if OOM
    'num_epochs': 50,
    'alpha_feat': 1.0,  # Feature KD weight
    'alpha_attn': 1.0,  # Attention KD weight
    'beta_cls': 1.0,    # Classification weight
    'beta_seg': 1.0,    # Segmentation weight
}
```

### Output Files
After training:
- `best_multitask_student.pth` - Best model checkpoint
- `checkpoint_epoch_10.pth`, `20.pth`, etc. - Periodic checkpoints
- `training_history.json` - Training/validation metrics per epoch
- `test_indices.json` - Reserved test set indices

---

## 🔍 Inference Example

```python
import torch
from multitask_index import EfficientNetB0_MultiTaskStudent
from PIL import Image
from torchvision import transforms

# Load model
device = 'cuda' if torch.cuda.is_available() else 'cpu'
student = EfficientNetB0_MultiTaskStudent(num_classes=8).to(device)

checkpoint = torch.load('checkpoints_multitask/best_multitask_student.pth')
student.load_state_dict(checkpoint['student_state_dict'])
student.eval()

# Prepare image
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

image = Image.open('test_image.png').convert('RGB')
input_tensor = transform(image).unsqueeze(0).to(device)

# Inference
with torch.no_grad():
    cls_logits, seg_logits, _ = student(input_tensor)
    
    # Classification
    class_idx = cls_logits.argmax(1).item()
    classes = ['cyst', 'growth', 'inflammation', 'lesion', 
               'nodules', 'normal', 'polyp', 'swelling']
    predicted_class = classes[class_idx]
    
    # Segmentation
    seg_mask = torch.sigmoid(seg_logits) > 0.5  # Binary mask
    seg_mask = seg_mask.squeeze().cpu().numpy()

print(f"Predicted class: {predicted_class}")
print(f"Segmentation mask shape: {seg_mask.shape}")
```

---

## 💡 Advantages of This Approach

1. **Efficient**: One model performs two tasks
2. **Accurate**: Knowledge from 3 diverse teachers
3. **Lightweight**: Student is 5-10x smaller than teachers
4. **Robust**: Multi-task learning improves generalization
5. **Fast**: Single forward pass for both classification & segmentation

---

## ⚙️ Technical Details

### Loss Function Breakdown

| Component | Formula | Purpose |
|-----------|---------|---------|
| Classification | CrossEntropy | Learn correct class labels |
| Segmentation | BCE + Dice | Learn disease boundaries |
| Feature KD | MSE (averaged) | Match teacher feature representations |
| Attention KD | L1 (averaged) | Match teacher attention patterns |
| Cls Logit KD | KL-divergence | Learn soft probability distributions |
| Seg KD | MSE | Match teacher segmentation predictions |

### Data Split
- **Training**: 60% - Used for multi-task KD training
- **Validation**: 20% - Used for model selection
- **Test**: 20% - Reserved for final evaluation

### Optimization
- **Optimizer**: AdamW (weight decay = 1e-4)
- **Scheduler**: CosineAnnealingLR
- **Learning Rate**: 1e-3 (initial)
- **Batch Size**: 8 (reduce to 4 if GPU memory is limited)

---

## 🆘 Troubleshooting

| Issue | Solution |
|-------|----------|
| "CUDA out of memory" | Reduce `batch_size` to 4 or set `num_workers=0` |
| "No masks found" | Check filenames match between `unannotated_Processed` and `segmented` |
| "Teachers not frozen" | Code automatically freezes teachers; verify with `param.requires_grad = False` |
| Low Dice score | Check that masks are binary (0 or 255), not RGB |
| Slow training | Ensure GPU is being used; check `config['device']` |

---

## ✅ Verification Checklist

Before running, ensure:
- [ ] Both folders (`unannotated_Processed` and `segmented`) have 8 classes
- [ ] Image and mask filenames match exactly
- [ ] Masks are grayscale (not RGB)
- [ ] GPU runtime enabled in Colab
- [ ] Teachers are frozen (automatically handled in code)
- [ ] Knowledge is averaged from 3 teachers (not concatenated)

---

## 📈 Expected Results

After 50 epochs:
- **Classification Accuracy**: 85-92%
- **Segmentation Dice**: 0.70-0.85
- **Student Model Size**: ~20MB (vs 100-300MB for teachers)
- **Inference Speed**: 5-10x faster than teachers

---

**The student model successfully learns both tasks from 3 diverse frozen teachers through proper knowledge distillation!** 🎉
