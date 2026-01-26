# 🚀 Quick Start for Google Colab

## Two Ways to Run in Colab:

### Method 1: Use the Notebook (Easiest) ⭐
1. Upload `KD_Training_Colab.ipynb` to Google Colab
2. Open it in Colab
3. Follow the cells step-by-step
4. That's it! 🎉

### Method 2: Run Python Script
1. Upload your entire folder to Colab
2. Run this in a Colab cell:
```python
!python /content/KD_Train/index.py
```

---

## 📁 What to Upload to Colab

Upload these to `/content/` in Colab:

```
/content/
├── unannotated_Processed/     ← Your dataset (8 class folders)
│   ├── cyst/
│   ├── growth/
│   ├── inflammation/
│   ├── lesion/
│   ├── nodules/
│   ├── normal/
│   ├── polyp/
│   └── swelling/
└── KD_Train/                   ← Training code
    ├── index.py
    └── KD_Training_Colab.ipynb
```

---

## ⚡ Quick Setup Commands

Copy-paste this into a Colab cell:

```python
# Install dependencies
!pip install -q timm tqdm

# Check GPU
!nvidia-smi

# If using Google Drive (recommended):
from google.colab import drive
drive.mount('/content/drive')

# Copy your data from Drive
!cp -r /content/drive/MyDrive/your_folder/unannotated_Processed /content/
!cp -r /content/drive/MyDrive/your_folder/KD_Train /content/

# Run training
%cd /content/KD_Train
!python index.py
```

---

## 🎯 Key Points

1. **Use GPU Runtime:** Runtime → Change runtime type → GPU (T4)

2. **Paths in Colab:** The script uses `/content/` as base path by default

3. **Save to Drive:** To avoid losing trained models if session disconnects:
   ```python
   # In index.py, change save_dir to:
   'save_dir': '/content/drive/MyDrive/checkpoints'
   ```

4. **Reduce batch size if OOM:** Edit `index.py`:
   ```python
   'batch_size': 8,  # Instead of 16
   ```

5. **Training Time:** ~4-6 hours on free Colab for 50 epochs

---

## 🆘 Troubleshooting

| Problem | Solution |
|---------|----------|
| "No such file or directory" | Check paths with `!ls /content/` |
| "CUDA out of memory" | Reduce batch_size to 8 or 4 |
| "Runtime disconnected" | Save checkpoints to Google Drive |
| Slow training | Make sure GPU is enabled in runtime settings |

---

## 📥 Files Created After Training

After training completes, these files will be saved:

- `checkpoints/best_student.pth` - Best model (use this for inference)
- `checkpoints/training_history.json` - Loss/accuracy curves
- `checkpoints/test_indices.json` - Which samples were reserved for testing
- `checkpoints/student_epoch_10.pth`, `...20.pth`, etc. - Periodic checkpoints

Download them using:
```python
from google.colab import files
files.download('/content/checkpoints/best_student.pth')
```

---

## ✅ Ready to Go!

Your code is now **100% Colab-compatible**. Just upload and run! 🚀

**Files to use:**
- `index.py` - Main training script (Colab paths configured)
- `KD_Training_Colab.ipynb` - Step-by-step notebook
- `COLAB_SETUP.md` - Detailed setup guide
- `QUICKSTART_COLAB.md` - This file
