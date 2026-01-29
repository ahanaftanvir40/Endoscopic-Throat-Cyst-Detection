# GPU Setup Guide

## Current Status: CPU Only ⚠️

Your PyTorch installation **does not have CUDA support**, which means training will run on CPU and be **very slow** (could take hours/days for this multi-task KD setup).

---

## Option 1: Install PyTorch with CUDA Support (Recommended)

### Step 1: Check if you have an NVIDIA GPU

```bash
nvidia-smi
```

If this command works and shows your GPU, proceed to Step 2.
If it fails, **you don't have an NVIDIA GPU** → Use Option 2 or 3 below.

### Step 2: Uninstall current PyTorch

```bash
pip uninstall torch torchvision torchaudio
```

### Step 3: Install PyTorch with CUDA

Visit: https://pytorch.org/get-started/locally/

**For CUDA 11.8** (most compatible):
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

**For CUDA 12.1**:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

**For CUDA 12.4**:
```bash
pip install torch torchvision torchaudio
```

### Step 4: Verify GPU is detected

```bash
python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"
```

You should see:
```
CUDA Available: True
GPU: [Your GPU Name]
```

---

## Option 2: Use Google Colab (FREE GPU!)

If you don't have an NVIDIA GPU, use Google Colab which provides **free GPU access**.

### Steps:

1. **Upload your code to Google Drive** or GitHub
2. **Open Google Colab**: https://colab.research.google.com/
3. **Enable GPU**: Runtime → Change runtime type → Hardware accelerator → **GPU** → Save
4. **Mount Google Drive** (if using Drive):
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
5. **Run your training**:
   ```bash
   !python KD_Train/multitask_index.py
   ```

**Colab already has PyTorch with CUDA pre-installed!**

---

## Option 3: Train on CPU (Not Recommended - Very Slow)

If you want to proceed with CPU training:

### Reduce model complexity to make it feasible:

Edit `KD_Train/multitask_index.py` and change:

```python
config = {
    ...
    'batch_size': 1,      # Reduce from 4 to 1
    'num_epochs': 2,      # Reduce from 10 to 2 (just for testing)
    'num_workers': 0,     # Change from 2 to 0 for CPU
    ...
}
```

**Warning**: Even with these changes, training will be **extremely slow** (10-100x slower than GPU).

---

## Recommended Solution

1. **If you have NVIDIA GPU**: Install PyTorch with CUDA (Option 1)
2. **If you don't have NVIDIA GPU**: Use Google Colab (Option 2)
3. **CPU training**: Only for quick testing, not full training (Option 3)

---

## Training Time Estimates

| Setup | Time per Epoch | Total (10 epochs) |
|-------|----------------|-------------------|
| **GPU (RTX 3080)** | ~5-10 min | ~50-100 min |
| **GPU (GTX 1060)** | ~15-30 min | ~2.5-5 hours |
| **CPU (8 cores)** | ~2-4 hours | **20-40 hours!** |

With 3 teachers + 1 student + 27,280 images, **GPU is highly recommended**.

---

## Quick Check: Do I Have a GPU?

Run this in Command Prompt:

```bash
nvidia-smi
```

- **If it works**: You have an NVIDIA GPU → Use Option 1
- **If it fails**: No NVIDIA GPU → Use Option 2 (Colab)
