"""
Test script to verify image-mask matching before training.
This script will:
1. Load the dataset
2. Check how many images have corresponding masks
3. Show examples of matched and unmatched files
4. Visualize a few image-mask pairs
"""

import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

# Import the dataset class
from multitask_index import MultiTaskThroatDataset

def visualize_samples(dataset, num_samples=6):
    """Visualize some image-mask pairs."""
    print("\n" + "="*80)
    print("VISUALIZING SAMPLE IMAGE-MASK PAIRS")
    print("="*80)
    
    fig, axes = plt.subplots(num_samples, 3, figsize=(12, num_samples*3))
    
    # Get samples from different classes
    samples_to_show = []
    classes_shown = set()
    
    for sample in dataset.samples:
        class_name = sample['class_name']
        if class_name not in classes_shown and sample['mask_path']:
            samples_to_show.append(sample)
            classes_shown.add(class_name)
            if len(samples_to_show) >= num_samples:
                break
    
    # If we don't have enough samples with masks, fill with any samples
    if len(samples_to_show) < num_samples:
        for sample in dataset.samples:
            if sample not in samples_to_show:
                samples_to_show.append(sample)
                if len(samples_to_show) >= num_samples:
                    break
    
    for idx, sample in enumerate(samples_to_show):
        # Load image
        img = Image.open(sample['image_path']).convert('RGB')
        img_array = np.array(img)
        
        # Load mask
        if sample['mask_path'] and Path(sample['mask_path']).exists():
            mask = Image.open(sample['mask_path']).convert('L')
            mask_array = np.array(mask)
            has_mask = True
        else:
            mask_array = np.zeros((img_array.shape[0], img_array.shape[1]))
            has_mask = False
        
        # Create overlay
        overlay = img_array.copy()
        if has_mask and mask_array.max() > 0:
            # Create red overlay where mask is present
            mask_binary = (mask_array > 127).astype(np.uint8)
            overlay[:, :, 0] = np.where(mask_binary, 
                                       np.minimum(overlay[:, :, 0] + 100, 255),
                                       overlay[:, :, 0])
        
        # Plot
        axes[idx, 0].imshow(img_array)
        axes[idx, 0].set_title(f"{sample['class_name']}\n{Path(sample['image_path']).name[:30]}...", 
                              fontsize=8)
        axes[idx, 0].axis('off')
        
        axes[idx, 1].imshow(mask_array, cmap='gray')
        axes[idx, 1].set_title(f"{'✓ Mask' if has_mask else '✗ No Mask'}", 
                              fontsize=8, color='green' if has_mask else 'red')
        axes[idx, 1].axis('off')
        
        axes[idx, 2].imshow(overlay)
        axes[idx, 2].set_title("Overlay", fontsize=8)
        axes[idx, 2].axis('off')
    
    plt.tight_layout()
    save_path = Path(__file__).parent / 'dataset_verification.png'
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    print(f"\n✓ Saved visualization to: {save_path}")
    print("  (Red overlay = segmented region)")


def analyze_matching(dataset):
    """Analyze and report matching statistics."""
    print("\n" + "="*80)
    print("DETAILED MATCHING ANALYSIS")
    print("="*80)
    
    stats_per_class = {}
    
    for sample in dataset.samples:
        class_name = sample['class_name']
        if class_name not in stats_per_class:
            stats_per_class[class_name] = {
                'total': 0,
                'matched': 0,
                'unmatched': 0,
                'matched_examples': [],
                'unmatched_examples': []
            }
        
        stats_per_class[class_name]['total'] += 1
        
        if sample['mask_path'] and Path(sample['mask_path']).exists():
            stats_per_class[class_name]['matched'] += 1
            if len(stats_per_class[class_name]['matched_examples']) < 3:
                img_name = Path(sample['image_path']).name
                mask_name = Path(sample['mask_path']).name
                stats_per_class[class_name]['matched_examples'].append({
                    'image': img_name,
                    'mask': mask_name
                })
        else:
            stats_per_class[class_name]['unmatched'] += 1
            if len(stats_per_class[class_name]['unmatched_examples']) < 3:
                img_name = Path(sample['image_path']).name
                stats_per_class[class_name]['unmatched_examples'].append(img_name)
    
    # Print statistics
    total_images = 0
    total_matched = 0
    
    for class_name in sorted(stats_per_class.keys()):
        stats = stats_per_class[class_name]
        total_images += stats['total']
        total_matched += stats['matched']
        
        match_rate = (stats['matched'] / stats['total'] * 100) if stats['total'] > 0 else 0
        
        print(f"\n{class_name.upper()}")
        print(f"  Total Images: {stats['total']}")
        print(f"  Matched:      {stats['matched']} ({match_rate:.1f}%)")
        print(f"  Unmatched:    {stats['unmatched']}")
        
        if stats['matched_examples']:
            print(f"\n  ✓ Matched Examples:")
            for ex in stats['matched_examples']:
                print(f"    • Image: {ex['image'][:50]}")
                print(f"      Mask:  {ex['mask'][:50]}")
        
        if stats['unmatched_examples']:
            print(f"\n  ✗ Unmatched Examples:")
            for img_name in stats['unmatched_examples']:
                print(f"    • {img_name[:60]}")
    
    # Overall statistics
    print("\n" + "="*80)
    print("OVERALL STATISTICS")
    print("="*80)
    print(f"Total Images:        {total_images}")
    print(f"Matched with Masks:  {total_matched} ({total_matched/total_images*100:.1f}%)")
    print(f"Missing Masks:       {total_images - total_matched} ({(total_images-total_matched)/total_images*100:.1f}%)")
    
    if total_matched / total_images >= 0.5:
        print("\n✅ GOOD: More than 50% of images have corresponding masks!")
    else:
        print("\n⚠️  WARNING: Less than 50% of images have masks. Check naming patterns.")


def main():
    print("="*80)
    print("DATASET MATCHING VERIFICATION TEST")
    print("="*80)
    
    # Configuration
    image_root = 'data/unannotated_processed'
    mask_root = 'data/segmented'
    
    print(f"\nImage Root: {image_root}")
    print(f"Mask Root:  {mask_root}")
    
    # Load dataset
    print("\nLoading dataset...")
    try:
        dataset = MultiTaskThroatDataset(
            image_root=image_root,
            mask_root=mask_root,
            transform=None,
            mask_transform=None
        )
        
        print("\n✓ Dataset loaded successfully!")
        
        # Analyze matching
        analyze_matching(dataset)
        
        # Visualize samples
        print("\nCreating visualizations...")
        visualize_samples(dataset, num_samples=6)
        
        print("\n" + "="*80)
        print("VERIFICATION COMPLETE!")
        print("="*80)
        print("\nNext steps:")
        print("1. Check 'dataset_verification.png' to see image-mask pairs")
        print("2. If matching looks good, run: python KD_Train/multitask_index.py")
        print("3. If matching issues exist, review the unmatched examples above")
        
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == '__main__':
    exit(main())
