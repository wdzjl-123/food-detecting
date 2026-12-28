import os
import sys

import torch
from loss import XHeadLoss
from model import XHeadModel


def run_unit_test():
    print("Running X-Head unit test...")

    # 1. Model Instantiation
    # Using default parameters for a quick test
    # Adjust backbone_name if you have a specific one installed
    model = XHeadModel(
        backbone_name="swin_tiny_patch4_window7_224",  # Use a smaller backbone for faster testing
        pretrained=False,  # No need to download weights for a unit test
        num_classes=104,
        fpn_out=192,
        ssp_out=256,
        tgc_out=256,
        fuse_out=256,
        head_mid=256,
        proto_k=2,
        sync_bn=False,
    )
    model.eval()  # Set to eval mode
    print("Model instantiated successfully.")

    # 2. Dummy Input
    batch_size = 2
    img_size = 224  # Smaller size for quick test
    dummy_input = torch.randn(batch_size, 3, img_size, img_size)
    print(f"Dummy input shape: {dummy_input.shape}")

    # 3. Forward Pass
    with torch.no_grad():
        seg_logits, boundary_logits, aux_logits, explain = model(dummy_input)
    print("Forward pass completed.")

    # 4. Assert Output Shapes
    expected_output_size = (img_size, img_size)
    assert seg_logits.shape == (batch_size, 104, *expected_output_size), (
        f"Seg logits shape mismatch: {seg_logits.shape}"
    )
    assert boundary_logits.shape == (batch_size, 1, *expected_output_size), (
        f"Boundary logits shape mismatch: {boundary_logits.shape}"
    )
    assert aux_logits.shape == (batch_size, 104, *expected_output_size), (
        f"Aux logits shape mismatch: {aux_logits.shape}"
    )
    print("Output shapes asserted successfully.")

    # 5. Inspect Explain Dictionary
    print("\nExplain dictionary contents:")
    for key, value in explain.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: Tensor shape {value.shape}, dtype {value.dtype}")
        elif isinstance(value, list):
            print(f"  {key}: List of length {len(value)}")
            if key == "top_prototypes" and value:
                print(f"    Example top_prototypes for batch 0: {value[0]}")
        else:
            print(f"  {key}: {type(value)}")

    # Optional: Test Loss Function
    print("\nTesting XHeadLoss...")
    dummy_targets = torch.randint(0, 104, (batch_size, img_size, img_size), dtype=torch.long)
    # Set some ignore_index pixels
    dummy_targets[0, 0, 0] = 255

    loss_fn = XHeadLoss(
        lambda_bnd=1.0,
        lambda_aux=0.4,
        lambda_scale_entropy=0.01,
        lambda_proto=0.1,
        num_classes=104,
        ignore_index=255,
        proto_k=2,
    )
    total_loss, loss_dict = loss_fn(seg_logits, boundary_logits, aux_logits, explain, dummy_targets)
    print(f"Loss function computed. Total Loss: {total_loss.item():.4f}")
    print(f"Loss components: {loss_dict}")

    print("\nX-Head unit test completed successfully!")


if __name__ == "__main__":
    # Ensure timm is installed for the backbone
    try:
        import timm
    except ImportError:
        print("timm library not found. Please install it: pip install timm")
        sys.exit()

    # Change current working directory to x_head for relative imports to work
    original_cwd = os.getcwd()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)

    try:
        run_unit_test()
    finally:
        os.chdir(original_cwd)  # Change back to original directory
