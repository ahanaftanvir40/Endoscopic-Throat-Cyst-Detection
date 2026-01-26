# Google Colab Setup Guide

## Quick Start for Colab

### Step 1: Upload Your Data to Colab

You have several options:

#### Option A: Upload from Local Computer
```python
# In a Colab cell
from google.colab import files
import zipfile

# Upload your data zip file
uploaded = files.upload()

# Extract it
!unzip -q your_data.zip -d /content/
```

#### Option B: Mount Google Drive (Recommended)
```python
# In a Colab cell
from google.colab import drive
drive.mount('/content/drive')

# Then copy your data
!cp -r /content/drive/MyDrive/your_data_folder /content/
```

#### Option C: Upload this entire project folder
Upload the entire `Endoscopic-Throat-Cyst-Detection` folder to Colab's `/content/` directory.

### Step 2: Install Dependencies
```python
# In a Colab cell
!pip install -q torch torchvision timm tqdm Pillow
```

### Step 3: Update Paths in Code

Based on where you uploaded your data, update these paths in the code:

```python
config = {
    # If you uploaded to /content/ directly:
    'data_root': '/content/unannotated_Processed',
    'save_dir': '/content/KD_Train/checkpoints',
    
    # OR if you mounted Google Drive:
    # 'data_root': '/content/drive/MyDrive/Endoscopic-Throat-Cyst-Detection/unannotated_Processed',
    # 'save_dir': '/content/drive/MyDrive/Endoscopic-Throat-Cyst-Detection/KD_Train/checkpoints',
}
```

### Step 4: Run Training
```python
# In a Colab cell
!python /content/KD_Train/index.py
```

Or run directly in notebook:
```python
# Import the module
import sys
sys.path.append('/content/KD_Train')
from index import main

# Run training
main()
```

---

## Complete Colab Notebook Example

Here's a complete notebook you can copy-paste into Colab:

```python
# ============================================================================
# CELL 1: Check GPU
# ============================================================================
!nvidia-smi

# ============================================================================
# CELL 2: Install Dependencies
# ============================================================================
!pip install -q timm tqdm

# ============================================================================
# CELL 3: Mount Google Drive (if using Drive)
# ============================================================================
from google.colab import drive
drive.mount('/content/drive')

# ============================================================================
# CELL 4: Setup Paths
# ============================================================================
# Option A: If files are in current Colab session
DATA_ROOT = '/content/unannotated_Processed'
SAVE_DIR = '/content/checkpoints'

# Option B: If files are in Google Drive
# DATA_ROOT = '/content/drive/MyDrive/Endoscopic-Throat-Cyst-Detection/unannotated_Processed'
# SAVE_DIR = '/content/drive/MyDrive/Endoscopic-Throat-Cyst-Detection/KD_Train/checkpoints'

import os
os.makedirs(SAVE_DIR, exist_ok=True)

# ============================================================================
# CELL 5: Copy Training Script
# ============================================================================
# If you uploaded the entire KD_Train folder, just change directory:
# %cd /content/KD_Train

# Or if you need to modify paths programmatically:
import json

# Read the script
with open('/content/KD_Train/index.py', 'r') as f:
    code = f.read()

# Update paths
code = code.replace(
    "'data_root': '/content/unannotated_Processed'",
    f"'data_root': '{DATA_ROOT}'"
).replace(
    "'save_dir': '/content/KD_Train/checkpoints'",
    f"'save_dir': '{SAVE_DIR}'"
)

# Save modified version
with open('/content/KD_Train/index_colab.py', 'w') as f:
    f.write(code)

# ============================================================================
# CELL 6: Run Training
# ============================================================================
%cd /content/KD_Train
!python index.py

# OR run directly in notebook:
# exec(open('/content/KD_Train/index.py').read())

# ============================================================================
# CELL 7: Download Trained Models (Optional)
# ============================================================================
from google.colab import files

# Download best model
files.download('/content/checkpoints/best_student.pth')

# Download training history
files.download('/content/checkpoints/training_history.json')

# Download test indices
files.download('/content/checkpoints/test_indices.json')
```

---

## Memory Management Tips for Colab

If you encounter **Out of Memory (OOM)** errors:

### 1. Reduce Batch Size
```python
'batch_size': 8,  # Or even 4
```

### 2. Use Mixed Precision Training
Add this before training:
```python
from torch.cuda.amp import autocast, GradScaler
scaler = GradScaler()

# In training loop, wrap forward pass with autocast
with autocast():
    logits, student_feats = student(images)
    # ... calculate losses
```

### 3. Clear Cache Periodically
```python
import gc
import torch

torch.cuda.empty_cache()
gc.collect()
```

### 4. Use Gradient Accumulation
If you need larger effective batch size:
```python
accumulation_steps = 4
# Update optimizer only every N steps
if (batch_idx + 1) % accumulation_steps == 0:
    optimizer.step()
    optimizer.zero_grad()
```

---

## Monitoring Training in Colab

### View Training Progress
The script includes tqdm progress bars that work well in Colab.

### Save to Google Drive
To avoid losing trained models, save to Google Drive:
```python
config = {
    'save_dir': '/content/drive/MyDrive/KD_checkpoints',
    # ...
}
```

### Use TensorBoard (Optional)
Add this to your training script:
```python
from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter('/content/logs')

# In training loop
writer.add_scalar('Loss/train', loss, epoch)
writer.add_scalar('Accuracy/train', accuracy, epoch)
```

Then view in Colab:
```python
%load_ext tensorboard
%tensorboard --logdir /content/logs
```

---

## Folder Structure Expected in Colab

```
/content/
├── unannotated_Processed/
│   ├── cyst/
│   ├── growth/
│   ├── inflammation/
│   ├── lesion/
│   ├── nodules/
│   ├── normal/
│   ├── polyp/
│   └── swelling/
└── KD_Train/
    ├── index.py
    ├── requirements.txt
    └── checkpoints/  (will be created)
```

---

## Troubleshooting

### Issue: "No such file or directory"
**Solution:** Check your paths. Use `!ls /content/` to see what's there.

### Issue: "CUDA out of memory"
**Solution:** Reduce `batch_size` to 8 or 4, and set `num_workers=0`.

### Issue: "Runtime disconnected"
**Solution:** Training takes long. Consider saving checkpoints more frequently or using Google Drive to persist models.

### Issue: Slow training
**Solution:** Make sure you're using GPU runtime (Runtime → Change runtime type → GPU).

---

## Estimated Training Time

- **Free Colab (T4 GPU):** ~4-6 hours for 50 epochs
- **Colab Pro (V100/A100):** ~2-3 hours for 50 epochs

You can reduce `num_epochs` for faster experimentation:
```python
'num_epochs': 20,  # For quick testing
```
