"""Export to ONNX placeholder."""
"""Export to ONNX utility."""

import torch
from pathlib import Path
from agvision.core.logging_config import get_logger

logger = get_logger("scripts.export_onnx")

def export_to_onnx(model_path: str, onnx_path: str, input_size=(1, 3, 224, 224)) -> None:
    """
    Export a PyTorch model to ONNX format.

    Args:
        model_path (str): Path to the PyTorch model file (.pt or .pth).
        onnx_path (str): Path to save the ONNX model.
        input_size (tuple): Input tensor size (default: (1, 3, 224, 224)).
    """
    model_path = Path(model_path)
    onnx_path = Path(onnx_path)

    # Load the PyTorch model
    model = torch.load(model_path)
    model.eval()

    # Create a dummy input tensor
    dummy_input = torch.randn(*input_size)

    # Export the model to ONNX
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        export_params=True,
        opset_version=11,  # Adjust opset version if needed
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"]
    )
    logger.info(f"Model exported to ONNX: {onnx_path}")