#INPUT-OUTPUT PIPELINE TEST

"""
Endoscopy Dataset Preprocessing and Augmentation Pipeline
Handles image preprocessing, mask operations, and data augmentation for endoscopy
image classification and segmentation tasks.
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Tuple, Optional, Dict, Any
import albumentations as A
from albumentations.pytorch import ToTensorV2


# ============================================================================
# Configuration & Data Classes
# ============================================================================

@dataclass
class PreprocessorConfig:
    """Configuration for the preprocessing pipeline."""

    # Black border removal
    black_threshold: int = 20
    min_foreground_ratio: float = 0.2

    # Target size
    target_size: Tuple[int, int] = (256, 256)

    # Color normalization
    color_norm_method: str = 'standardize'  # 'standardize' or 'reinhard'

    # CLAHE illumination correction
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: Tuple[int, int] = (8, 8)

    # Specular highlight detection
    specular_v_threshold: int = 240
    specular_s_threshold: int = 40
    specular_mode: str = 'inpaint'  # 'inpaint' or 'ignore'

    # Noise/Moire handling
    apply_median_filter: bool = True
    apply_gaussian_blur: bool = False

    # Output range
    output_range: str = '0-1'  # '0-1' or 'standardized'


# ============================================================================
# Helper Functions
# ============================================================================

def bgr2rgb(img: np.ndarray) -> np.ndarray:
    """Convert BGR image to RGB."""
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def rgb2bgr(img: np.ndarray) -> np.ndarray:
    """Convert RGB image to BGR."""
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def rgb2lab(img: np.ndarray) -> np.ndarray:
    """Convert RGB image to LAB color space."""
    if img.dtype == np.float32 or img.dtype == np.float64:
        # Scale to 0-255 for cv2
        img_uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    else:
        img_uint8 = img
    return cv2.cvtColor(img_uint8, cv2.COLOR_RGB2LAB).astype(np.float32)


def lab2rgb(img: np.ndarray) -> np.ndarray:
    """Convert LAB image to RGB color space."""
    # Ensure uint8 for cv2
    img_uint8 = np.clip(img, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img_uint8, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0


def rgb2hsv(img: np.ndarray) -> np.ndarray:
    """Convert RGB image to HSV color space."""
    if img.dtype == np.float32 or img.dtype == np.float64:
        img_uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    else:
        img_uint8 = img
    return cv2.cvtColor(img_uint8, cv2.COLOR_RGB2HSV).astype(np.float32)


# ============================================================================
# Step 1: Black Border Removal
# ============================================================================

def remove_black_borders(image: np.ndarray,
                        mask: Optional[np.ndarray] = None,
                        config: PreprocessorConfig = None) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    """
    Remove black borders from endoscopy image by finding the largest foreground region.

    Args:
        image: RGB image (H×W×3), dtype uint8
        mask: Optional segmentation mask (H×W)
        config: PreprocessorConfig instance

    Returns:
        Tuple of (cropped_image, cropped_mask, meta_dict)
    """
    if config is None:
        config = PreprocessorConfig()

    meta = {'crop_coords': None, 'border_removed': False}

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Create foreground mask (non-black regions)
    foreground = gray > config.black_threshold

    # Apply morphological closing to fill small holes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    foreground = cv2.morphologyEx(foreground.astype(np.uint8), cv2.MORPH_CLOSE, kernel)

    # Check if foreground is significant
    foreground_ratio = np.sum(foreground) / (image.shape[0] * image.shape[1])
    if foreground_ratio < config.min_foreground_ratio:
        # Not enough foreground, return original
        return image, mask, meta

    # Find contours and bounding rectangle
    contours, _ = cv2.findContours(foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return image, mask, meta

    # Get the largest contour
    largest_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)

    # Ensure valid bounding box
    if w > 0 and h > 0:
        # Crop image
        image_cropped = image[y:y+h, x:x+w].copy()

        # Crop mask if provided
        mask_cropped = None
        if mask is not None:
            mask_cropped = mask[y:y+h, x:x+w].copy()

        meta['crop_coords'] = (y, x, h, w)
        meta['border_removed'] = True

        return image_cropped, mask_cropped, meta

    return image, mask, meta


# ============================================================================
# Step 2: Resize
# ============================================================================

def resize_image_and_mask(image: np.ndarray,
                         mask: Optional[np.ndarray],
                         target_size: Tuple[int, int]) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Resize image and mask to target size using appropriate interpolation.

    Args:
        image: RGB image (H×W×3)
        mask: Optional segmentation mask (H×W)
        target_size: Target size (height, width)

    Returns:
        Tuple of (resized_image, resized_mask)
    """
    h_old, w_old = image.shape[:2]
    h_new, w_new = target_size

    # Determine interpolation method for image
    if h_new < h_old or w_new < w_old:
        interp_image = cv2.INTER_AREA
    else:
        interp_image = cv2.INTER_LINEAR

    # Resize image
    image_resized = cv2.resize(image, (w_new, h_new), interpolation=interp_image)

    # Resize mask with nearest neighbor interpolation to preserve labels
    mask_resized = None
    if mask is not None:
        mask_resized = cv2.resize(mask.astype(np.float32), (w_new, h_new),
                                   interpolation=cv2.INTER_NEAREST)
        mask_resized = mask_resized.astype(mask.dtype)

    return image_resized, mask_resized


# ============================================================================
# Step 3: Color Normalization
# ============================================================================

def standardize_color(image: np.ndarray) -> np.ndarray:
    """
    Per-image standardization: (img - mean) / (std + 1e-6)

    Args:
        image: RGB image, dtype uint8 or float32

    Returns:
        Standardized image as float32
    """
    # Convert to float32 [0,1] if needed
    if image.dtype == np.uint8:
        image = image.astype(np.float32) / 255.0
    elif image.dtype in [np.float32, np.float64]:
        # Assume already in [0,1], but clip to be safe
        image = np.clip(image.astype(np.float32), 0, 1)
    else:
        raise ValueError(f"Unsupported dtype: {image.dtype}")

    # Compute mean and std per channel
    mean = np.mean(image, axis=(0, 1), keepdims=True)
    std = np.std(image, axis=(0, 1), keepdims=True)

    # Standardize
    image_normalized = (image - mean) / (std + 1e-6)

    return image_normalized


def reinhard_color_normalization(image: np.ndarray,
                                reference_image: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Reinhard color normalization in LAB space.

    Args:
        image: RGB image, dtype uint8
        reference_image: Optional reference RGB image for normalization

    Returns:
        Normalized image as float32 in range [0, 1]
    """
    # If no reference provided, use the image itself
    if reference_image is None:
        reference_image = image

    # Convert to LAB
    image_lab = rgb2lab(image)
    ref_lab = rgb2lab(reference_image)

    # Extract channels
    image_l, image_a, image_b = cv2.split(image_lab)
    ref_l, ref_a, ref_b = cv2.split(ref_lab)

    # Match mean and std of each channel
    for src, ref in [(image_l, ref_l), (image_a, ref_a), (image_b, ref_b)]:
        src_mean = np.mean(src)
        src_std = np.std(src)
        ref_mean = np.mean(ref)
        ref_std = np.std(ref)

        src[:] = ((src - src_mean) * (ref_std / (src_std + 1e-6))) + ref_mean

    # Merge channels and convert back to RGB
    image_lab_matched = cv2.merge([image_l, image_a, image_b])
    image_normalized = lab2rgb(image_lab_matched)

    return image_normalized


# ============================================================================
# Step 4: Illumination Correction
# ============================================================================

def apply_illumination_correction(image: np.ndarray,
                                 config: PreprocessorConfig) -> np.ndarray:
    """
    Apply CLAHE illumination correction to L-channel.

    Args:
        image: RGB image as float32 in [0, 1]
        config: PreprocessorConfig instance

    Returns:
        Illumination-corrected RGB image as float32 in [0, 1]
    """
    # Convert to LAB
    image_lab = rgb2lab(image)

    # Extract L-channel
    l_channel = image_lab[:, :, 0]

    # Apply CLAHE
    clahe = cv2.createCLAHE(
        clipLimit=config.clahe_clip_limit,
        tileGridSize=config.clahe_tile_grid_size
    )
    l_channel_clahe = clahe.apply((np.clip(l_channel, 0, 255)).astype(np.uint8))

    # Replace L-channel
    image_lab[:, :, 0] = l_channel_clahe.astype(np.float32)

    # Convert back to RGB
    image_corrected = lab2rgb(image_lab)

    return image_corrected


# ============================================================================
# Step 5: Specular Highlight Handling
# ============================================================================

def detect_specular_highlights(image: np.ndarray,
                              config: PreprocessorConfig) -> np.ndarray:
    """
    Detect specular highlights (glare) using HSV thresholds.

    Args:
        image: RGB image as float32 in [0, 1]
        config: PreprocessorConfig instance

    Returns:
        Binary mask of specular regions
    """
    # Convert to HSV
    hsv = rgb2hsv(image)

    # Extract channels
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    # Detect glare: V > 240 and S < 40
    glare_mask = (v > config.specular_v_threshold) & (s < config.specular_s_threshold)
    glare_mask = glare_mask.astype(np.uint8)

    # Apply morphological operations to clean up
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    glare_mask = cv2.morphologyEx(glare_mask, cv2.MORPH_CLOSE, kernel)
    glare_mask = cv2.morphologyEx(glare_mask, cv2.MORPH_OPEN, kernel)

    return glare_mask


def handle_specular_highlights(image: np.ndarray,
                              glare_mask: np.ndarray,
                              config: PreprocessorConfig) -> Tuple[np.ndarray, np.ndarray]:
    """
    Handle specular highlights by inpainting or marking ignore regions.

    Args:
        image: RGB image as float32 in [0, 1]
        glare_mask: Binary mask of specular regions
        config: PreprocessorConfig instance

    Returns:
        Tuple of (processed_image, ignore_mask)
    """
    ignore_mask = glare_mask.copy()

    if config.specular_mode == 'inpaint':
        # Inpaint using Telea algorithm
        image_uint8 = (np.clip(image, 0, 1) * 255).astype(np.uint8)

        # Convert to BGR for cv2.inpaint
        image_bgr = rgb2bgr(image_uint8)

        # Inpaint
        image_inpainted = cv2.inpaint(image_bgr, glare_mask, 3, cv2.INPAINT_TELEA)

        # Convert back to RGB and float32
        image = bgr2rgb(image_inpainted).astype(np.float32) / 255.0

    return image, ignore_mask


# ============================================================================
# Step 6: Noise/Moire Handling
# ============================================================================

def apply_noise_filters(image: np.ndarray,
                       config: PreprocessorConfig) -> np.ndarray:
    """
    Apply optional noise and moire filters.

    Args:
        image: RGB image as float32 in [0, 1]
        config: PreprocessorConfig instance

    Returns:
        Filtered image as float32 in [0, 1]
    """
    image_uint8 = (np.clip(image, 0, 1) * 255).astype(np.uint8)

    # Apply median filter for salt-pepper noise
    if config.apply_median_filter:
        image_uint8 = cv2.medianBlur(image_uint8, 3)

    # Apply mild Gaussian blur for moire
    if config.apply_gaussian_blur:
        image_uint8 = cv2.GaussianBlur(image_uint8, (3, 3), 0.5)

    return image_uint8.astype(np.float32) / 255.0


# ============================================================================
# Main Preprocessing Function
# ============================================================================

def preprocess(image: np.ndarray,
              mask: Optional[np.ndarray] = None,
              config: Optional[PreprocessorConfig] = None,
              reference_image: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, Dict[str, Any]]:
    """
    Complete preprocessing pipeline for endoscopy images.

    Args:
        image: RGB image (H×W×3), dtype uint8
        mask: Optional segmentation mask (H×W) with integer labels
        config: PreprocessorConfig instance (uses defaults if None)
        reference_image: Optional RGB image for Reinhard color normalization

    Returns:
        Tuple of:
        - image_out: RGB image as float32, normalized to [0,1] or standardized
        - mask_out: Resized mask (nearest interpolation) or None
        - ignore_mask: Binary mask for specular regions to ignore in loss
        - meta: Dictionary with crop coordinates and processing flags
    """
    if config is None:
        config = PreprocessorConfig()

    # Ensure image is RGB (uint8)
    if image.dtype != np.uint8:
        image = (np.clip(image, 0, 1) * 255).astype(np.uint8)

    meta = {}

    # -------- Step 1: Black Border Removal --------
    image, mask, border_meta = remove_black_borders(image, mask, config)
    meta.update(border_meta)

    # -------- Step 2: Resize --------
    image, mask = resize_image_and_mask(image, mask, config.target_size)

    # Convert image to float32 in [0, 1]
    image = image.astype(np.float32) / 255.0

    # -------- Step 3: Color Normalization --------
    # Only apply Reinhard here; standardization happens at the end
    if config.color_norm_method == 'reinhard':
        if reference_image is not None:
            # Convert reference to uint8 if needed
            if reference_image.dtype == np.uint8:
                ref_uint8 = reference_image
            else:
                ref_uint8 = (np.clip(reference_image, 0, 1) * 255).astype(np.uint8)
            image = reinhard_color_normalization((image * 255).astype(np.uint8), ref_uint8)
        else:
            image = reinhard_color_normalization((image * 255).astype(np.uint8))
    # If 'standardize', do nothing here - will be applied in Step 7

    # -------- Step 4: Illumination Correction --------
    image = apply_illumination_correction(image, config)

    # Ensure image is in [0, 1] after CLAHE
    image = np.clip(image, 0, 1)

    # -------- Step 5: Specular Highlight Handling --------
    glare_mask = detect_specular_highlights(image, config)
    image, ignore_mask = handle_specular_highlights(image, glare_mask, config)

    # -------- Step 6: Noise/Moire Handling --------
    image = apply_noise_filters(image, config)

    # -------- Step 7: Final Conversion --------
    image = np.clip(image, 0, 1).astype(np.float32)

    # Apply final output normalization based on output_range
    # output_range takes precedence as it explicitly controls final output format
    if config.output_range == 'standardized':
        # Standardize the image
        image = standardize_color(image)
    elif config.output_range == '0-1':
        # Keep in [0, 1] range (already done above)
        pass
    # Note: If color_norm_method='standardize' but output_range='0-1',
    # we keep [0,1] range as output_range takes precedence

    # Ensure mask is integer type if present
    if mask is not None:
        mask = mask.astype(np.int32)

    # Ensure ignore_mask is uint8
    ignore_mask = ignore_mask.astype(np.uint8)

    return image, mask, ignore_mask, meta


# ============================================================================
# Augmentation Pipeline
# ============================================================================

def get_train_transforms(config: Optional[PreprocessorConfig] = None) -> A.Compose:
    """
    Get training augmentation transforms using Albumentations.

    Args:
        config: PreprocessorConfig instance (for target size)

    Returns:
        Albumentations Compose object for training
    """
    if config is None:
        config = PreprocessorConfig()

    h, w = config.target_size

    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=15, p=0.5, border_mode=cv2.BORDER_REFLECT),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=10,
                          p=0.5, border_mode=cv2.BORDER_REFLECT),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.GaussNoise(p=0.3),
        A.ElasticTransform(alpha=50, sigma=4, p=0.2),
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ], keypoint_params=None, bbox_params=None)


def get_val_transforms(config: Optional[PreprocessorConfig] = None) -> A.Compose:
    """
    Get validation augmentation transforms (minimal, only normalization).

    Args:
        config: PreprocessorConfig instance (for target size)

    Returns:
        Albumentations Compose object for validation
    """
    if config is None:
        config = PreprocessorConfig()

    return A.Compose([
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ], keypoint_params=None, bbox_params=None)


# ============================================================================
# Batch Processing Helper
# ============================================================================

def process_dataset_folder(input_root: str,
                           output_root: str,
                           config: Optional[PreprocessorConfig] = None,
                           save_intermediate_steps: bool = True,
                           apply_augmentation: bool = False,
                           num_augmentations: int = 3,
                           save_format: str = 'png') -> Dict[str, Any]:
    """
    Process nested dataset folder structure: root/class/patient_id/images.jpg
    Outputs to: output_root/class/patient_id/prefix-image.jpg

    Args:
        input_root: Root folder containing class folders
        output_root: Root output folder (structure will be recreated)
        config: PreprocessorConfig instance (uses defaults if None)
        save_intermediate_steps: If True, saves output after each preprocessing step
        apply_augmentation: If True, applies training augmentations
        num_augmentations: Number of augmented versions per image (if apply_augmentation=True)
        save_format: Output format ('png' or 'jpg')

    Returns:
        Dictionary with processing statistics
    """
    import os
    from pathlib import Path

    if config is None:
        config = PreprocessorConfig()

    # Create output root folder
    output_path = Path(output_root)
    output_path.mkdir(parents=True, exist_ok=True)

    input_path = Path(input_root)
    if not input_path.exists():
        print(f"Error: Input folder {input_root} does not exist")
        return {'processed': 0, 'failed': 0, 'total_outputs': 0}

    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    stats = {
        'processed': 0,
        'failed': 0,
        'total_outputs': 0,
        'classes': {},
        'patients': 0
    }
    failed_files = []

    # Get augmentation transforms if needed
    if apply_augmentation:
        train_transform = get_train_transforms(config)

    print(f"Processing dataset from: {input_root}")
    print(f"Output will be saved to: {output_root}")
    print("=" * 70)

    # Iterate through class folders
    class_folders = [d for d in input_path.iterdir() if d.is_dir()]

    if not class_folders:
        print(f"No class folders found in {input_root}")
        return stats

    for class_folder in sorted(class_folders):
        class_name = class_folder.name
        print(f"\nProcessing class: {class_name}")
        stats['classes'][class_name] = {'processed': 0, 'failed': 0}

        # Create class output folder
        class_output_path = output_path / class_name
        class_output_path.mkdir(parents=True, exist_ok=True)

        # Check if images are directly in class folder (2-level structure)
        # or in patient subfolders (3-level structure)
        direct_images = [f for f in class_folder.iterdir() 
                        if f.is_file() and f.suffix.lower() in image_extensions]
        patient_folders = [d for d in class_folder.iterdir() if d.is_dir()]

        # Handle 2-level structure: images directly in class folder
        if direct_images:
            print(f"  Found {len(direct_images)} images directly in class folder")
            patient_output_path = class_output_path  # Save directly to class folder
            
            for img_file in direct_images:
                try:
                    # Read image
                    image = cv2.imread(str(img_file))
                    if image is None:
                        print(f"    Failed to read: {img_file.name}")
                        stats['failed'] += 1
                        stats['classes'][class_name]['failed'] += 1
                        failed_files.append(f"{class_name}/{patient_id}/{img_file.name}")
                        continue

                    # Convert BGR to RGB
                    image = bgr2rgb(image)
                    base_name = img_file.stem
                    ext = f'.{save_format}'

                    # Process step by step and save intermediate results
                    if save_intermediate_steps:
                        # Step 1: Black Border Removal
                        image_step, _, border_meta = remove_black_borders(image, None, config)
                        step_name = f"1_border_removed-{base_name}{ext}"
                        cv2.imwrite(str(patient_output_path / step_name), rgb2bgr(image_step))
                        stats['total_outputs'] += 1

                        # Step 2: Resize
                        image_step, _ = resize_image_and_mask(image_step, None, config.target_size)
                        step_name = f"2_resized-{base_name}{ext}"
                        cv2.imwrite(str(patient_output_path / step_name), rgb2bgr(image_step))
                        stats['total_outputs'] += 1

                        # Convert to float32
                        image_step = image_step.astype(np.float32) / 255.0

                        # Step 3: Color Normalization
                        if config.color_norm_method == 'reinhard':
                            image_step = reinhard_color_normalization((image_step * 255).astype(np.uint8))
                        step_name = f"3_color_norm-{base_name}{ext}"
                        img_save = (np.clip(image_step, 0, 1) * 255).astype(np.uint8)
                        cv2.imwrite(str(patient_output_path / step_name), rgb2bgr(img_save))
                        stats['total_outputs'] += 1

                        # Step 4: CLAHE
                        image_step = apply_illumination_correction(image_step, config)
                        image_step = np.clip(image_step, 0, 1)
                        step_name = f"4_clahe-{base_name}{ext}"
                        img_save = (image_step * 255).astype(np.uint8)
                        cv2.imwrite(str(patient_output_path / step_name), rgb2bgr(img_save))
                        stats['total_outputs'] += 1

                        # Step 5: Specular Highlight Handling
                        glare_mask = detect_specular_highlights(image_step, config)
                        image_step, ignore_mask = handle_specular_highlights(image_step, glare_mask, config)
                        step_name = f"5_specular-{base_name}{ext}"
                        img_save = (np.clip(image_step, 0, 1) * 255).astype(np.uint8)
                        cv2.imwrite(str(patient_output_path / step_name), rgb2bgr(img_save))
                        stats['total_outputs'] += 1

                        # Save specular mask
                        if np.sum(glare_mask) > 0:
                            mask_name = f"5_specular_mask-{base_name}{ext}"
                            cv2.imwrite(str(patient_output_path / mask_name), glare_mask * 255)
                            stats['total_outputs'] += 1

                        # Step 6: Noise Filtering
                        image_step = apply_noise_filters(image_step, config)
                        step_name = f"6_noise_filtered-{base_name}{ext}"
                        img_save = (np.clip(image_step, 0, 1) * 255).astype(np.uint8)
                        cv2.imwrite(str(patient_output_path / step_name), rgb2bgr(img_save))
                        stats['total_outputs'] += 1

                        # Step 7: Final Output
                        image_step = np.clip(image_step, 0, 1).astype(np.float32)
                        if config.output_range == 'standardized':
                            image_step = standardize_color(image_step)
                            img_save = np.clip(image_step, -3, 3)
                            img_save = ((img_save + 3) / 6 * 255).astype(np.uint8)
                        else:
                            img_save = (image_step * 255).astype(np.uint8)

                        step_name = f"7_final-{base_name}{ext}"
                        cv2.imwrite(str(patient_output_path / step_name), rgb2bgr(img_save))
                        stats['total_outputs'] += 1

                        image_preprocessed = img_save
                    else:
                        # Just run complete preprocessing
                        image_preprocessed, _, _, meta = preprocess(image, config=config)

                        # Convert to uint8 for saving
                        if config.output_range == 'standardized':
                            image_preprocessed = np.clip(image_preprocessed, -3, 3)
                            image_preprocessed = ((image_preprocessed + 3) / 6 * 255).astype(np.uint8)
                        else:
                            image_preprocessed = (np.clip(image_preprocessed, 0, 1) * 255).astype(np.uint8)

                        # Save final preprocessed image
                        final_name = f"preprocessed-{base_name}{ext}"
                        cv2.imwrite(str(patient_output_path / final_name), rgb2bgr(image_preprocessed))
                        stats['total_outputs'] += 1

                    # Apply augmentations if requested
                    if apply_augmentation:
                        for aug_idx in range(num_augmentations):
                            augmented = train_transform(image=image_preprocessed)
                            augmented_image = augmented['image']

                            # Convert from normalized float to uint8
                            augmented_image = np.clip(augmented_image, -1, 1)
                            augmented_image = ((augmented_image + 1) / 2 * 255).astype(np.uint8)

                            # Transpose if needed
                            if augmented_image.shape[0] == 3:
                                augmented_image = np.transpose(augmented_image, (1, 2, 0))

                            # Save augmented image
                            aug_name = f"aug_{aug_idx+1}-{base_name}{ext}"
                            cv2.imwrite(str(patient_output_path / aug_name), rgb2bgr(augmented_image))
                            stats['total_outputs'] += 1

                    stats['processed'] += 1
                    stats['classes'][class_name]['processed'] += 1
                    print(f"    ✓ Processed: {img_file.name}")

                except Exception as e:
                    print(f"    ✗ Error processing {img_file.name}: {str(e)}")
                    stats['failed'] += 1
                    stats['classes'][class_name]['failed'] += 1
                    failed_files.append(f"{class_name}/{img_file.name}")
        
        # Handle 3-level structure: patient folders with images
        elif patient_folders:
            print(f"  Found {len(patient_folders)} patient folders")
            for patient_folder in sorted(patient_folders):
                patient_id = patient_folder.name
                print(f"  Processing patient: {patient_id}")
                stats['patients'] += 1

                # Create patient output folder
                patient_output_path = class_output_path / patient_id
                patient_output_path.mkdir(parents=True, exist_ok=True)

                # Get all images in patient folder
                image_files = [f for f in patient_folder.iterdir()
                              if f.is_file() and f.suffix.lower() in image_extensions]

                for img_file in image_files:
                    try:
                        # Read image
                        image = cv2.imread(str(img_file))
                        if image is None:
                            print(f"    Failed to read: {img_file.name}")
                            stats['failed'] += 1
                            stats['classes'][class_name]['failed'] += 1
                            failed_files.append(f"{class_name}/{patient_id}/{img_file.name}")
                            continue

                        # Convert BGR to RGB
                        image = bgr2rgb(image)
                        base_name = img_file.stem
                        ext = f'.{save_format}'

                        # Process step by step and save intermediate results
                        if save_intermediate_steps:
                            # Step 1: Black Border Removal
                            image_step, _, border_meta = remove_black_borders(image, None, config)
                            step_name = f"1_border_removed-{base_name}{ext}"
                            cv2.imwrite(str(patient_output_path / step_name), rgb2bgr(image_step))
                            stats['total_outputs'] += 1

                            # Step 2: Resize
                            image_step, _ = resize_image_and_mask(image_step, None, config.target_size)
                            step_name = f"2_resized-{base_name}{ext}"
                            cv2.imwrite(str(patient_output_path / step_name), rgb2bgr(image_step))
                            stats['total_outputs'] += 1

                            # Convert to float32
                            image_step = image_step.astype(np.float32) / 255.0

                            # Step 3: Color Normalization
                            if config.color_norm_method == 'reinhard':
                                image_step = reinhard_color_normalization((image_step * 255).astype(np.uint8))
                            step_name = f"3_color_norm-{base_name}{ext}"
                            img_save = (np.clip(image_step, 0, 1) * 255).astype(np.uint8)
                            cv2.imwrite(str(patient_output_path / step_name), rgb2bgr(img_save))
                            stats['total_outputs'] += 1

                            # Step 4: CLAHE
                            image_step = apply_illumination_correction(image_step, config)
                            image_step = np.clip(image_step, 0, 1)
                            step_name = f"4_clahe-{base_name}{ext}"
                            img_save = (image_step * 255).astype(np.uint8)
                            cv2.imwrite(str(patient_output_path / step_name), rgb2bgr(img_save))
                            stats['total_outputs'] += 1

                            # Step 5: Specular Highlight Handling
                            glare_mask = detect_specular_highlights(image_step, config)
                            image_step, ignore_mask = handle_specular_highlights(image_step, glare_mask, config)
                            step_name = f"5_specular-{base_name}{ext}"
                            img_save = (np.clip(image_step, 0, 1) * 255).astype(np.uint8)
                            cv2.imwrite(str(patient_output_path / step_name), rgb2bgr(img_save))
                            stats['total_outputs'] += 1

                            # Save specular mask
                            if np.sum(glare_mask) > 0:
                                mask_name = f"5_specular_mask-{base_name}{ext}"
                                cv2.imwrite(str(patient_output_path / mask_name), glare_mask * 255)
                                stats['total_outputs'] += 1

                            # Step 6: Noise Filtering
                            image_step = apply_noise_filters(image_step, config)
                            step_name = f"6_noise_filtered-{base_name}{ext}"
                            img_save = (np.clip(image_step, 0, 1) * 255).astype(np.uint8)
                            cv2.imwrite(str(patient_output_path / step_name), rgb2bgr(img_save))
                            stats['total_outputs'] += 1

                            # Step 7: Final Output
                            image_step = np.clip(image_step, 0, 1).astype(np.float32)
                            if config.output_range == 'standardized':
                                image_step = standardize_color(image_step)
                                img_save = np.clip(image_step, -3, 3)
                                img_save = ((img_save + 3) / 6 * 255).astype(np.uint8)
                            else:
                                img_save = (image_step * 255).astype(np.uint8)

                            step_name = f"7_final-{base_name}{ext}"
                            cv2.imwrite(str(patient_output_path / step_name), rgb2bgr(img_save))
                            stats['total_outputs'] += 1

                            image_preprocessed = img_save
                        else:
                            # Just run complete preprocessing
                            image_preprocessed, _, _, meta = preprocess(image, config=config)

                            # Convert to uint8 for saving
                            if config.output_range == 'standardized':
                                image_preprocessed = np.clip(image_preprocessed, -3, 3)
                                image_preprocessed = ((image_preprocessed + 3) / 6 * 255).astype(np.uint8)
                            else:
                                image_preprocessed = (np.clip(image_preprocessed, 0, 1) * 255).astype(np.uint8)

                            # Save final preprocessed image
                            final_name = f"preprocessed-{base_name}{ext}"
                            cv2.imwrite(str(patient_output_path / final_name), rgb2bgr(image_preprocessed))
                            stats['total_outputs'] += 1

                        # Apply augmentations if requested
                        if apply_augmentation:
                            for aug_idx in range(num_augmentations):
                                augmented = train_transform(image=image_preprocessed)
                                augmented_image = augmented['image']

                                # Convert from normalized float to uint8
                                augmented_image = np.clip(augmented_image, -1, 1)
                                augmented_image = ((augmented_image + 1) / 2 * 255).astype(np.uint8)

                                # Transpose if needed
                                if augmented_image.shape[0] == 3:
                                    augmented_image = np.transpose(augmented_image, (1, 2, 0))

                                # Save augmented image
                                aug_name = f"aug_{aug_idx+1}-{base_name}{ext}"
                                cv2.imwrite(str(patient_output_path / aug_name), rgb2bgr(augmented_image))
                                stats['total_outputs'] += 1

                        stats['processed'] += 1
                        stats['classes'][class_name]['processed'] += 1
                        print(f"    ✓ Processed: {img_file.name}")

                    except Exception as e:
                        print(f"    ✗ Error processing {img_file.name}: {str(e)}")
                        stats['failed'] += 1
                        stats['classes'][class_name]['failed'] += 1
                        failed_files.append(f"{class_name}/{patient_id}/{img_file.name}")
        else:
            print(f"  No images or patient folders found in {class_name}")

    # Print summary
    print("\n" + "=" * 70)
    print("Processing Summary")
    print("=" * 70)
    print(f"Total classes: {len(stats['classes'])}")
    print(f"Total patients: {stats['patients']}")
    print(f"Total images processed: {stats['processed']}")
    print(f"Total images failed: {stats['failed']}")
    print(f"Total output files: {stats['total_outputs']}")
    print(f"\nOutput saved to: {output_root}")

    print("\nPer-class statistics:")
    for class_name, class_stats in stats['classes'].items():
        print(f"  {class_name}: {class_stats['processed']} processed, {class_stats['failed']} failed")

    if failed_files:
        print(f"\nFailed files ({len(failed_files)}):")
        for f in failed_files[:10]:  # Show first 10
            print(f"  - {f}")
        if len(failed_files) > 10:
            print(f"  ... and {len(failed_files) - 10} more")

    print("=" * 70)

    return stats


# ============================================================================
# Test & Demonstration
# ============================================================================

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    print("=" * 70)
    print("Endoscopy Preprocessing Pipeline - Test with Visualization")
    print("=" * 70)

    # Load image from file (for Colab or local testing)
    print("\n[1] Loading endoscopy image...")
    print("Please provide the path to your image:")

    # Example: For Colab, use uploaded files
    # Uncomment the following lines when running in Colab:
    # from google.colab import files
    # uploaded = files.upload()
    # image_path = list(uploaded.keys())[0]

    # For local testing, specify the path directly:
    image_path = "path/to/your/image.jpg"  # Change this to your image path

    # Try to load the image
    try:
        dummy_image = cv2.imread(image_path)
        if dummy_image is None:
            print(f"Could not load image from {image_path}")
            print("Creating a dummy image for testing instead...")
            # Fallback to dummy image
            dummy_image = np.random.randint(0, 256, (512, 512, 3), dtype=np.uint8)
            dummy_image[:50, :] = 0
            dummy_image[-50:, :] = 0
            dummy_image[:, :50] = 0
            dummy_image[:, -50:] = 0
            dummy_image[100:120, 100:120] = 255
        else:
            # Convert BGR to RGB
            dummy_image = bgr2rgb(dummy_image)
            print(f"Successfully loaded image from {image_path}")
    except:
        print("Error loading image. Creating a dummy image for testing...")
        dummy_image = np.random.randint(0, 256, (512, 512, 3), dtype=np.uint8)
        dummy_image[:50, :] = 0
        dummy_image[-50:, :] = 0
        dummy_image[:, :50] = 0
        dummy_image[:, -50:] = 0
        dummy_image[100:120, 100:120] = 255

    # Create a dummy mask
    h, w = dummy_image.shape[:2]
    dummy_mask = np.zeros((h, w), dtype=np.int32)
    dummy_mask[h//4:3*h//4, w//4:3*w//4] = 1  # Simulated anomaly region
    dummy_mask[h//3:2*h//3, w//3:2*w//3] = 2  # Different label

    print(f"   Image shape: {dummy_image.shape}, dtype: {dummy_image.dtype}")
    print(f"   Mask shape: {dummy_mask.shape}, dtype: {dummy_mask.dtype}")
    print(f"   Unique mask values: {np.unique(dummy_mask)}")

    # Display initial image
    plt.figure(figsize=(15, 10))
    plt.subplot(3, 3, 1)
    plt.imshow(dummy_image)
    plt.title('0. Original Image')
    plt.axis('off')

    # Run preprocessing with visualization at each step
    print("\n[2] Running preprocessing pipeline with step-by-step visualization...")
    config = PreprocessorConfig(
        target_size=(256, 256),
        color_norm_method='standardize',
        specular_mode='inpaint',
        apply_median_filter=True,
        output_range='0-1'
    )

    # Manual preprocessing with visualization
    image = dummy_image.copy()
    mask = dummy_mask.copy()

    # Step 1: Black Border Removal
    image, mask, border_meta = remove_black_borders(image, mask, config)
    plt.subplot(3, 3, 2)
    plt.imshow(image)
    plt.title(f'1. Border Removed\n{image.shape}')
    plt.axis('off')
    print(f"   Step 1 - Border removed: {border_meta['border_removed']}")

    # Step 2: Resize
    image, mask = resize_image_and_mask(image, mask, config.target_size)
    plt.subplot(3, 3, 3)
    plt.imshow(image)
    plt.title(f'2. Resized\n{image.shape}')
    plt.axis('off')
    print(f"   Step 2 - Resized to: {image.shape}")

    # Convert to float32
    image = image.astype(np.float32) / 255.0

    # Step 3: Color Normalization (only Reinhard or skip)
    if config.color_norm_method == 'reinhard':
        image = reinhard_color_normalization((image * 255).astype(np.uint8))
    plt.subplot(3, 3, 4)
    plt.imshow(np.clip(image, 0, 1))
    plt.title(f'3. Color Norm ({config.color_norm_method})')
    plt.axis('off')
    print(f"   Step 3 - Color normalization: {config.color_norm_method}")

    # Step 4: Illumination Correction (CLAHE)
    image = apply_illumination_correction(image, config)
    image = np.clip(image, 0, 1)
    plt.subplot(3, 3, 5)
    plt.imshow(image)
    plt.title('4. CLAHE Applied')
    plt.axis('off')
    print(f"   Step 4 - CLAHE applied")

    # Step 5: Specular Highlight Detection & Handling
    glare_mask = detect_specular_highlights(image, config)
    image, ignore_mask = handle_specular_highlights(image, glare_mask, config)
    plt.subplot(3, 3, 6)
    plt.imshow(image)
    plt.title(f'5. Specular Handled\nDetected: {np.sum(glare_mask) > 0}')
    plt.axis('off')
    print(f"   Step 5 - Specular regions detected: {np.sum(glare_mask) > 0}")

    # Show specular mask
    plt.subplot(3, 3, 7)
    plt.imshow(glare_mask, cmap='gray')
    plt.title('5b. Specular Mask')
    plt.axis('off')

    # Step 6: Noise Filtering
    image = apply_noise_filters(image, config)
    plt.subplot(3, 3, 8)
    plt.imshow(image)
    plt.title('6. Noise Filtered')
    plt.axis('off')
    print(f"   Step 6 - Noise filtering applied")

    # Step 7: Final Conversion
    image = np.clip(image, 0, 1).astype(np.float32)
    if config.output_range == 'standardized':
        image = standardize_color(image)
    plt.subplot(3, 3, 9)
    if config.output_range == 'standardized':
        # Visualize standardized image
        display_img = np.clip(image, -3, 3)
        display_img = (display_img + 3) / 6
        plt.imshow(display_img)
    else:
        plt.imshow(image)
    plt.title(f'7. Final Output\nRange: {config.output_range}')
    plt.axis('off')
    print(f"   Step 7 - Final conversion: {config.output_range}")

    plt.tight_layout()
    plt.show()

    image_out = image
    mask_out = mask.astype(np.int32)

    # Run complete preprocessing for comparison
    print("\n[3] Running complete preprocessing function...")
    image_out_full, mask_out_full, ignore_mask_full, meta = preprocess(
        dummy_image,
        mask=dummy_mask,
        config=config
    )

    print(f"   Output image shape: {image_out_full.shape}, dtype: {image_out_full.dtype}")
    print(f"   Output image range: [{image_out_full.min():.4f}, {image_out_full.max():.4f}]")
    print(f"   Output mask shape: {mask_out_full.shape}, dtype: {mask_out_full.dtype}")
    print(f"   Unique mask values after preprocessing: {np.unique(mask_out_full)}")
    print(f"   Ignore mask shape: {ignore_mask_full.shape}, dtype: {ignore_mask_full.dtype}")
    print(f"   Specular regions detected: {np.sum(ignore_mask_full) > 0}")
    print(f"   Metadata: {meta}")

    # Test augmentation transforms
    print("\n[4] Testing augmentation transforms...")
    train_transform = get_train_transforms(config)
    val_transform = get_val_transforms(config)

    print(f"   Train transforms configured with {len(train_transform.transforms)} operations")
    print(f"   Validation transforms configured with {len(val_transform.transforms)} operations")

    # Apply augmentation and visualize
    print("\n[5] Applying augmentation...")
    image_uint8 = (np.clip(image_out_full, 0, 1) * 255).astype(np.uint8)

    # Show augmented examples
    plt.figure(figsize=(15, 5))
    plt.subplot(1, 4, 1)
    plt.imshow(image_uint8)
    plt.title('Preprocessed Image')
    plt.axis('off')

    for i in range(3):
        augmented = train_transform(image=image_uint8)
        augmented_image = augmented['image']

        # Convert from normalized to displayable
        augmented_image = np.clip(augmented_image, -1, 1)
        augmented_image = ((augmented_image + 1) / 2 * 255).astype(np.uint8)

        # Transpose if needed
        if augmented_image.shape[0] == 3:
            augmented_image = np.transpose(augmented_image, (1, 2, 0))

        plt.subplot(1, 4, i+2)
        plt.imshow(augmented_image)
        plt.title(f'Augmented {i+1}')
        plt.axis('off')

    plt.tight_layout()
    plt.show()

    print(f"   Augmented image shape: {augmented_image.shape}")
    print(f"   Augmented image dtype: {augmented_image.dtype}")

    print("\n" + "=" * 70)
    print("Test completed successfully!")
    print("=" * 70)

    # ============================================================================
    # ACTUAL BATCH PROCESSING - Uncomment to run on your dataset
    # ============================================================================
    # Uncomment the code below when ready to process your dataset in Google Colab

    # 1. Extract the Root.zip file
    import zipfile
    zip_path = '/content/annotated.zip'  # Adjust if your zip is in a different location
    extract_to = '/content/'

    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)

    print("Extracted Root.zip successfully!")

    # 2. Configure preprocessing
    config = PreprocessorConfig(
        target_size=(256, 256),           # Resize images to 256x256
        color_norm_method='standardize',   # or 'reinhard'
        specular_mode='inpaint',          # Remove glare by inpainting
        apply_median_filter=True,         # Remove salt-pepper noise
        output_range='0-1'                # Output in [0, 1] range
    )

    # 3. Process the entire dataset
    stats = process_dataset_folder(
        input_root='/content/annotated',       # Your extracted Root folder
        output_root='/content/annotated_Processed',  # Output folder
        config=config,
        save_intermediate_steps=True,     # Save each preprocessing step
        apply_augmentation=True,          # Generate augmented versions
        num_augmentations=10,              # 10 augmented versions per image
        save_format='png'                 # or 'jpg'
    )

    print(f"\n{'='*70}")
    print("PROCESSING COMPLETE!")
    print(f"{'='*70}")
    print(f"Total images processed: {stats['processed']}")
    print(f"Total images failed: {stats['failed']}")
    print(f"Total output files created: {stats['total_outputs']}")
    print(f"Output saved to: /content/Root_Processed")

    # 4. Download the processed folder (optional - uncomment if needed)
    # from google.colab import files
    # import shutil
    # shutil.make_archive('/content/Root_Processed', 'zip', '/content/Root_Processed')
    # files.download('/content/Root_Processed.zip')

    # ========== FOR LOCAL (macOS/Windows/Linux) ==========
    # Uncomment the code below when running locally
    # 1. Extract the Root.zip file (if needed)
    """
    import zipfile
    zip_path = '/Users/ahanaftanvir/Desktop/Endoscopic-Throat-Cyst-Detection/Root.zip'  # YOUR zip file path
    extract_to = '/Users/ahanaftanvir/Desktop/Endoscopic-Throat-Cyst-Detection/'        # Extract location

    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)

    print("Extracted Root.zip successfully!")

    # 2. Configure preprocessing
    config = PreprocessorConfig(
        target_size=(256, 256),
        color_norm_method='standardize',
        specular_mode='inpaint',
        apply_median_filter=True,
        output_range='0-1'
    )

    # 3. Process the entire dataset
    stats = process_dataset_folder(
        input_root='/Users/ahanaftanvir/Desktop/Endoscopic-Throat-Cyst-Detection/Root',  # YOUR extracted Root folder
        output_root='/Users/ahanaftanvir/Desktop/Endoscopic-Throat-Cyst-Detection/Root_Processed',  # YOUR output folder
        config=config,
        save_intermediate_steps=True,
        apply_augmentation=True,
        num_augmentations=10,
        save_format='png'
    )

    print(f"\n{'='*70}")
    print("PROCESSING COMPLETE!")
    print(f"{'='*70}")
    print(f"Total images processed: {stats['processed']}")
    print(f"Total images failed: {stats['failed']}")
    print(f"Total output files created: {stats['total_outputs']}")
"""

