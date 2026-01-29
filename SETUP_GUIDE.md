# Complete Setup Guide for New PC

This guide explains how to set up and run the entire pipeline from scratch on a new computer.

## 📋 Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended) or CPU
- At least 16GB RAM
- ~50GB free disk space

---

## 🚀 Step-by-Step Execution Order

### **Step 1: Install Dependencies**

```bash
# Install PyTorch (CUDA version - adjust for your GPU)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install other requirements
pip install opencv-python numpy albumentations matplotlib timm pillow tqdm
```

---

### **Step 2: Prepare Your Data**

Place your raw data in the correct folders:

```
data/
├── segmented/          # Ground truth masks (for training)
│   ├── cyst/
│   ├── growth/
│   ├── inflammation/
│   ├── lesion/
│   ├── nodules/
│   ├── normal/
│   ├── polyp/
│   └── swelling/
└── unannotated/        # Raw images (to be preprocessed)
    ├── cyst/
    ├── growth/
    ├── inflammation/
    ├── lesion/
    ├── nodules/
    ├── normal/
    ├── polyp/
    └── swelling/
```

---

### **Step 3: Run Preprocessing** ⚙️

**Purpose**: Convert raw images into training-ready format with augmentation

```bash
python pre-processing/index.py
```

**What it does**:
- Removes black borders
- Resizes to 256x256
- Applies CLAHE illumination correction
- Handles specular highlights
- Generates 10 augmented versions per image

**Output**: Creates `data/unannotated_processed/` folder

**Expected time**: ~30-60 minutes (depends on dataset size)

**Verify**: Check that `data/unannotated_processed/` has 8 class folders with augmented images

---

### **Step 4: Train Encoder (Knowledge Distillation)** 🧠

**Purpose**: Train EfficientNet-B0 encoder using 3 teacher models

```bash
python KD_Train/multitask_index.py
```

**What it does**:
- Loads 3 pre-trained teachers (EfficientNet-B4, Swin-T, ConvNeXt)
- Trains student encoder (EfficientNet-B0) with knowledge distillation
- Learns both classification and segmentation tasks
- Saves trained encoder checkpoint

**Output**: 
- `KD_Train/checkpoints_multitask/best_multitask_student.pth` ← **REQUIRED for Step 5**
- Training history and metrics

**Expected time**: ~2-3 hours on GPU (5 epochs)

**Expected results**:
- Classification accuracy: ~95%
- Segmentation Dice: ~0.35 (simple head, will improve in Step 5)

**Verify**: Check that checkpoint file exists:
```bash
ls -lh KD_Train/checkpoints_multitask/best_multitask_student.pth
```

---

### **Step 5: Train Full Pipeline (Advanced Decoder)** 🎯

**Purpose**: Train BiFPN + U-Net decoder using trained encoder

```bash
python full_pipeline.py
```

**What it does**:
- Loads trained encoder from Step 4 (frozen by default)
- Trains advanced decoder (BiFPN + U-Net + Attention)
- Trains 4 task heads: Classification, Segmentation, Uncertainty, XAI
- Saves complete model

**Output**:
- `full_pipeline_checkpoints/best_full_model.pth` ← **Final trained model**
- Training history and test results

**Expected time**: ~1-2 hours on GPU (20 epochs recommended)

**Expected results**:
- Classification accuracy: ~95% (maintained)
- Segmentation Dice: **0.60-0.75** (major improvement!)

**Verify**: Check final test results:
```bash
cat full_pipeline_checkpoints/test_results.json
```

---

## 📊 Complete Pipeline Summary

| Step | Script | Input | Output | Time |
|------|--------|-------|--------|------|
| 1 | Install dependencies | - | PyTorch, etc. | 5-10 min |
| 2 | Prepare data | Raw images | Organized folders | Manual |
| 3 | `pre-processing/index.py` | `data/unannotated/` | `data/unannotated_processed/` | 30-60 min |
| 4 | `KD_Train/multitask_index.py` | Preprocessed images | Trained encoder | 2-3 hours |
| 5 | `full_pipeline.py` | Encoder + Preprocessed images | Full model | 1-2 hours |

**Total time**: ~4-6 hours

---

## ⚠️ Important Notes

### **Dependency Between Steps**

```
Step 3 → Step 4 → Step 5
   ↓        ↓        ↓
preprocessed → encoder → full model
   images    checkpoint
```

- **Step 4 requires Step 3**: Needs `data/unannotated_processed/`
- **Step 5 requires Step 4**: Needs `KD_Train/checkpoints_multitask/best_multitask_student.pth`

### **Can I skip steps?**

- ❌ **Cannot skip Step 3**: Raw images must be preprocessed
- ❌ **Cannot skip Step 4**: Encoder must be trained first
- ✅ **Can re-run Step 5**: If you want to retrain decoder with different settings

### **What if I already have checkpoints?**

If transferring from another PC with existing checkpoints:

1. Copy these folders:
   - `data/unannotated_processed/` (or re-run Step 3)
   - `data/segmented/` (ground truth masks)
   - `KD_Train/checkpoints_multitask/` (encoder checkpoint)

2. Then directly run Step 5:
   ```bash
   python full_pipeline.py
   ```

---

## 🎛️ Configuration Options

### Preprocessing (Step 3)

Edit `pre-processing/index.py`:
```python
config = PreprocessorConfig(
    target_size=(256, 256),           # Image size
    color_norm_method='standardize',  # or 'reinhard'
    apply_median_filter=True,         # Noise reduction
    output_range='0-1'                # Output format
)

# Augmentation settings
num_augmentations=10,  # Increase for more data
```

### Encoder Training (Step 4)

Edit `KD_Train/multitask_index.py` around line 626:
```python
config = {
    'batch_size': 4,        # Reduce to 2 if OOM
    'num_epochs': 5,        # Increase for better results
    'learning_rate': 1e-3,
}
```

### Full Pipeline Training (Step 5)

Edit `full_pipeline.py` around line 249:
```python
config = {
    'batch_size': 8,          # Reduce to 4 if OOM
    'num_epochs': 20,         # Train longer for better segmentation
    'learning_rate': 1e-4,
    'freeze_encoder': True,   # Set False for end-to-end fine-tuning
    
    # Loss weights
    'alpha_cls': 1.0,         # Classification
    'alpha_seg': 2.0,         # Segmentation (increase if Dice is low)
    'alpha_uncert': 0.5,      # Uncertainty
    'alpha_xai': 0.5,         # XAI/Rationale
}
```

---

## 🐛 Troubleshooting

### Out of Memory (OOM)

**Symptom**: `RuntimeError: CUDA out of memory`

**Solutions**:
1. Reduce batch size:
   - Step 4: Set `batch_size: 2`
   - Step 5: Set `batch_size: 4`

2. Use CPU (slower):
   ```python
   'device': 'cpu'  # Instead of 'cuda'
   ```

### Missing Checkpoint Error

**Symptom**: `FileNotFoundError: KD_Train/checkpoints_multitask/best_multitask_student.pth`

**Solution**: You skipped Step 4. Run encoder training first:
```bash
python KD_Train/multitask_index.py
```

### Low Segmentation Dice (<0.50)

**Symptom**: Validation Dice stays below 0.50 after 20 epochs

**Solutions**:
1. Increase segmentation loss weight:
   ```python
   'alpha_seg': 3.0  # or even 4.0
   ```

2. Train for more epochs:
   ```python
   'num_epochs': 30
   ```

3. Use larger batch size (if memory allows):
   ```python
   'batch_size': 16
   ```

### Import Errors

**Symptom**: `ModuleNotFoundError: No module named 'timm'`

**Solution**: Reinstall dependencies:
```bash
pip install timm opencv-python numpy albumentations matplotlib pillow tqdm
```

---

## ✅ Verification Checklist

After each step, verify:

- [ ] **After Step 1**: Run `python -c "import torch; print(torch.cuda.is_available())"`
  - Should print `True` if GPU available

- [ ] **After Step 3**: Check folder exists and has images
  ```bash
  ls data/unannotated_processed/cyst/ | wc -l  # Should show augmented count
  ```

- [ ] **After Step 4**: Check encoder accuracy
  ```
  Test Classification Accuracy: ~95%
  Checkpoint file exists
  ```

- [ ] **After Step 5**: Check final Dice score
  ```
  Test Segmentation Dice: >0.60
  Full model saved
  ```

---

## 📈 Expected Results Timeline

| Metric | After Step 4 | After Step 5 (5 epochs) | After Step 5 (20 epochs) |
|--------|--------------|-------------------------|--------------------------|
| Classification | 95.07% | 95.23% | ~95-96% |
| Segmentation Dice | 0.357 | 0.390 | **0.60-0.75** |

---

## 🎓 Quick Start Summary

For a brand new PC, run these commands in order:

```bash
# 1. Install dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install opencv-python numpy albumentations matplotlib timm pillow tqdm

# 2. Prepare your data folders (manual step)

# 3. Preprocess images
python pre-processing/index.py

# 4. Train encoder (2-3 hours)
python KD_Train/multitask_index.py

# 5. Train full pipeline (1-2 hours)
python full_pipeline.py

# 6. Check results
cat full_pipeline_checkpoints/test_results.json
```

**Total time**: 4-6 hours + manual data preparation

---

## 💡 Pro Tips

1. **Run overnight**: Steps 4 and 5 take several hours. Start before bed.

2. **Monitor progress**: Training prints progress bars and metrics. Watch for:
   - Steadily decreasing loss
   - Increasing accuracy/Dice
   - No OOM errors

3. **Save checkpoints**: Both scripts auto-save best models. Don't interrupt during training.

4. **GPU monitoring**: Use `nvidia-smi` to check GPU usage and memory

5. **Resume training**: If interrupted, Step 5 can be re-run from checkpoint:
   ```python
   # Edit full_pipeline.py to load from 'latest_checkpoint.pth'
   ```

---

## 📞 Support

If you encounter issues:

1. Check error messages carefully
2. Verify all previous steps completed successfully
3. Check GPU memory with `nvidia-smi`
4. Review configuration settings
5. Check data folder structure matches expected layout

---

**Last Updated**: January 30, 2026  
**Pipeline Version**: Full Multi-Task (Encoder + Decoder)
