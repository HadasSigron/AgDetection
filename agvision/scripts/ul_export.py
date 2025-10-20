# scripts/ul_export.py
"""
Export a ResNet-style .pth (state_dict) to ONNX.
- Loads checkpoint robustly (weights_only=False for legacy .tar-style files).
- Instantiates torchvision.models.resnet18 and loads state_dict.
- Exports to ONNX and prints the resulting path and existence flag.
Run: python scripts/ul_export.py
"""

from pathlib import Path
import torch
from torchvision import models

def main():
    checkpoint = Path(r"C:\Users\user1\Downloads\resnet18-5c106cde.pth")
    onnx_out = Path(r"C:\Users\user1\Downloads\resnet18-5c106cde.onnx")
    device = torch.device("cpu")

    # Security note: only set trust_file=True if you trust the checkpoint source.
    trust_file = True

    # Load checkpoint; allow legacy format if trusted
    if trust_file:
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    else:
        ckpt = torch.load(checkpoint, map_location=device)  # default weights-only behaviour

    print("Loaded checkpoint type:", type(ckpt))
    if isinstance(ckpt, dict):
        print("Checkpoint keys (sample):", list(ckpt.keys())[:20])

    # Build model architecture
    model = models.resnet18(pretrained=False)
    model = model.to(device)
    model.eval()

    # Extract state_dict
    state = None
    if isinstance(ckpt, dict):
        if "state_dict" in ckpt:
            state = ckpt["state_dict"]
        elif "model_state_dict" in ckpt:
            state = ckpt["model_state_dict"]
        else:
            # heuristic: keys that look like param names -> treat as state_dict
            sample_keys = list(ckpt.keys())[:10]
            if sample_keys and all(isinstance(k, str) for k in sample_keys) and any("." in k for k in sample_keys):
                state = ckpt
            else:
                raise RuntimeError(f"Unknown checkpoint layout. Keys: {list(ckpt.keys())[:50]}")
    elif hasattr(ckpt, "state_dict") and callable(ckpt.state_dict):
        state = ckpt.state_dict()

    if state is None:
        raise RuntimeError("Could not extract state_dict from checkpoint.")

    # Strip common 'module.' prefix from state_dict keys saved from DataParallel
    new_state = {}
    for k, v in state.items():
        new_key = k[len("module."):] if k.startswith("module.") else k
        new_state[new_key] = v
    model.load_state_dict(new_state)
    print("Loaded state_dict into model successfully.")

    # Export to ONNX
    imgsz = 224  # ResNet standard size; change only if you know model expects other size
    dummy = torch.randn(1, 3, imgsz, imgsz, device=device)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_out),
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )
    print("Export finished.")
    print("ONNX path:", onnx_out)
    print("ONNX exists?:", onnx_out.exists())

if __name__ == "__main__":
    main()
