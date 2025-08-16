import argparse

import torch
from bdd100k_dataset import BDD_CLASSES
from transformers import SegformerForSemanticSegmentation

NUM_LABELS = len(BDD_CLASSES)


def main(args):
    # --- Load Model Architecture and Fine-Tuned Weights ---
    print(f"Loading model architecture from checkpoint: {args.model_checkpoint}")
    model = SegformerForSemanticSegmentation.from_pretrained(
        args.model_checkpoint, num_labels=NUM_LABELS, ignore_mismatched_sizes=True
    )

    print(f"Loading fine-tuned weights from: {args.finetuned_checkpoint}")
    state_dict = torch.load(args.finetuned_checkpoint, map_location="cpu")
    model.load_state_dict(state_dict)

    # Set the model to evaluation mode
    model.eval()
    print("Model set to evaluation mode.")

    # --- Create a Dummy Input Tensor ---
    # The shape must match the model's expected input: (batch, channels, height, width)
    dummy_input = torch.randn(1, 3, 640, 640, requires_grad=False)
    print(f"Created dummy input tensor of shape: {dummy_input.shape}")

    # --- Export to ONNX ---
    print(f"Exporting model to ONNX at: {args.onnx_output_path}")
    torch.onnx.export(
        model,
        dummy_input,
        args.onnx_output_path,
        # dynamo=True,  # new torch.export-based ONNX exporter
        export_params=True,
        opset_version=11,  # A commonly supported version
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},  # Variable batch size for input
            "output": {0: "batch_size"},  # Variable batch size for output
        },
    )
    print("ONNX export complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export fine-tuned SegFormer to ONNX.")
    parser.add_argument(
        "--model_checkpoint",
        type=str,
        default="nvidia/segformer-b5-finetuned-ade-640-640",
        help="Base Hugging Face model checkpoint.",
    )
    parser.add_argument(
        "--finetuned_checkpoint",
        type=str,
        default="models/segformer_bdd100k_finetuned.pth",
        help="Path to the fine-tuned.pth file.",
    )
    parser.add_argument(
        "--onnx_output_path",
        type=str,
        default="models/segformer.onnx",
        help="Path to save the output ONNX file.",
    )

    args = parser.parse_args()
    main(args)
