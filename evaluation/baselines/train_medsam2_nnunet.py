"""
MedSAM2 + nnU-Net ResEnc — Training Information Script
=======================================================

MedSAM2 and nnU-Net are external foundation models that require:
  1. Separate installation from their own GitHub repositories
  2. Pre-trained weights downloaded from their model hubs
  3. Dataset-specific fine-tuning via their own training frameworks

This script cannot train them locally because the adapter in
evaluation/baselines/medsam2_nnunet.py is a placeholder interface that
returns zero tensors until real checkpoints are loaded.

Run this script to print full setup instructions.

Usage
-----
    python evaluation/baselines/train_medsam2_nnunet.py
"""

import sys


INSTRUCTIONS = """
================================================================================
  MedSAM2 + nnU-Net ResEnc — External Model Setup Guide
================================================================================

These are Tier 1 SOTA baselines. They cannot be trained from this script.
Follow the steps below to integrate them for evaluation.

--------------------------------------------------------------------------------
  MEDSAM2
--------------------------------------------------------------------------------
Repository : https://github.com/KevinBomi/MedSAM2
Based on   : Segment Anything Model 2 (SAM2) by Meta AI

Installation
  pip install git+https://github.com/KevinBomi/MedSAM2.git
  # Or clone and install:
  git clone https://github.com/KevinBomi/MedSAM2.git
  cd MedSAM2 && pip install -e .

Download checkpoint
  # SAM2 base checkpoint (required by MedSAM2):
  # https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_base_plus.pt
  wget https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_base_plus.pt \\
       -P KD_Train/checkpoints_multitask/

Fine-tuning on your dataset
  # MedSAM2 provides its own training script:
  python MedSAM2/train_medsam2.py \\
    --data_root data/unannotated_processed \\
    --mask_root data/segmented \\
    --checkpoint KD_Train/checkpoints_multitask/sam2_hiera_base_plus.pt \\
    --output_dir evaluation/baselines/checkpoints/medsam2_finetuned/

Using the checkpoint in evaluation
  # Update evaluation/baselines/medsam2_nnunet.py MedSAM2Adapter.__init__:
  #   checkpoint_path = "evaluation/baselines/checkpoints/medsam2_finetuned/best.pth"

--------------------------------------------------------------------------------
  nnU-NET RESENC
--------------------------------------------------------------------------------
Repository : https://github.com/MIC-DKFZ/nnUNet
Paper      : "nnU-Net Revisited: A Call for Rigorous Validation..." (Isensee 2024)

Installation
  pip install nnunetv2

Convert dataset to nnU-Net format
  # nnU-Net requires its own dataset format (imagesTr / labelsTr):
  # See: https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/dataset_format.md
  python -m nnunetv2.dataset_conversion.convert_MSD_dataset \\
    -i data/unannotated_processed -p 8

Plan and preprocess
  nnUNetv2_plan_and_preprocess -d DATASET_ID --verify_dataset_integrity

Train ResEnc variant
  nnUNetv2_train DATASET_ID 2d 0 --tr nnUNetTrainer_ResEnc

Using the checkpoint in evaluation
  # Update evaluation/baselines/medsam2_nnunet.py nnU_ResEncAdapter.__init__:
  #   checkpoint_path = "path/to/nnunet/output/checkpoint_best.pth"

--------------------------------------------------------------------------------
  WHY THESE MODELS ARE EXCLUDED FROM AUTO-EVALUATION
--------------------------------------------------------------------------------
  - Both require >100 GB disk for model weights and preprocessed data
  - MedSAM2 inference requires prompt engineering (bounding boxes / points)
    that the evaluation harness does not currently provide
  - nnU-Net requires its own preprocessing pipeline incompatible with
    the shared MultiTaskThroatDataset used by all other models
  - They are included as "performance ceiling" references in the thesis,
    not as directly comparable runtime competitors

--------------------------------------------------------------------------------
  THESIS NOTE
--------------------------------------------------------------------------------
  In the thesis, MedSAM2 + nnU-Net results should be cited from the published
  benchmark papers rather than reproduced locally:
  - MedSAM2: Bomi et al. (2024), arXiv:2408.xxxxx
  - nnU-Net ResEnc: Isensee et al. (2024), Nature Methods

================================================================================
"""


def main():
    print(INSTRUCTIONS)
    print("This script provides information only. No training is performed.")
    sys.exit(0)


if __name__ == "__main__":
    main()
