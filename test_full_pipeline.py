"""
Quick test script to verify the full pipeline works correctly.
Tests model loading, forward pass, and output shapes.
"""

import torch
import sys

sys.path.append('Decoder')
from decoder import FullMultiTaskModel

def test_model():
    print("=" * 80)
    print("Testing Full Multi-Task Model")
    print("=" * 80)
    
    # Configuration
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    encoder_checkpoint = 'KD_Train/checkpoints_multitask/best_multitask_student.pth'
    
    print(f"Device: {device}")
    print(f"Encoder checkpoint: {encoder_checkpoint}")
    
    # Initialize model
    print("\n1. Initializing model...")
    try:
        model = FullMultiTaskModel(
            num_classes=8,
            encoder_checkpoint=encoder_checkpoint,
            freeze_encoder=True
        ).to(device)
        print("✓ Model initialized successfully")
    except Exception as e:
        print(f"✗ Model initialization failed: {e}")
        return False
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    
    print(f"\nParameter Count:")
    print(f"  Total: {total_params:,}")
    print(f"  Trainable (Decoder): {trainable_params:,}")
    print(f"  Frozen (Encoder): {frozen_params:,}")
    
    # Test forward pass
    print("\n2. Testing forward pass...")
    batch_size = 2
    input_shape = (batch_size, 3, 224, 224)
    
    try:
        # Create dummy input
        dummy_input = torch.randn(*input_shape).to(device)
        
        # Forward pass
        model.eval()
        with torch.no_grad():
            outputs = model(dummy_input)
        
        print("✓ Forward pass successful")
        
        # Check outputs
        print("\n3. Verifying outputs...")
        expected_outputs = {
            'classification': (batch_size, 8),
            'segmentation': (batch_size, 1, 224, 224),
            'uncertainty': (batch_size, 1, 224, 224),
            'rationale': (batch_size, 1, 224, 224)
        }
        
        all_correct = True
        for key, expected_shape in expected_outputs.items():
            if key not in outputs:
                print(f"✗ Missing output: {key}")
                all_correct = False
                continue
            
            actual_shape = tuple(outputs[key].shape)
            if actual_shape == expected_shape:
                print(f"✓ {key}: {actual_shape}")
            else:
                print(f"✗ {key}: Expected {expected_shape}, got {actual_shape}")
                all_correct = False
        
        if all_correct:
            print("\n" + "=" * 80)
            print("✓ All tests passed! Model is ready for training.")
            print("=" * 80)
            print("\nNext steps:")
            print("1. Run: python full_pipeline.py")
            print("2. Monitor training progress")
            print("3. Check outputs in: full_pipeline_checkpoints/")
            print("=" * 80)
            return True
        else:
            print("\n✗ Some tests failed. Check the errors above.")
            return False
            
    except Exception as e:
        print(f"✗ Forward pass failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == '__main__':
    success = test_model()
    exit(0 if success else 1)
