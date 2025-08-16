import cv2
import numpy as np
import torch
from bdd100k_dataset import BDD_COLOR_MAP
from benchmark import MODEL_CHECKPOINT, TRT_INT8_ENGINE_PATH, load_trt_engine
from PIL import Image
from transformers import SegformerImageProcessor

IMAGE_ID = "8fd046f2-93dc0000"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def postprocess_mask(logits_tensor):
    """Converts model output logits to a colorized segmentation mask."""
    # The SegFormer output needs to be upsampled to the original image size
    upsampled_logits = torch.nn.functional.interpolate(
        logits_tensor, size=(640, 640), mode="bilinear", align_corners=False
    )
    pred_seg = upsampled_logits.argmax(dim=1).cpu().numpy()
    color_seg = np.zeros(pred_seg.shape + (3,), dtype=np.uint8)
    for label, color in enumerate(BDD_COLOR_MAP):
        color_seg[pred_seg == label, :] = color

    return color_seg


def generate_visualization(image_path, ground_truth_path, predicted_mask, output_path):
    """Creates a side-by-side visualization of input, ground truth, and prediction."""
    original_image = cv2.imread(image_path)
    original_image = cv2.resize(original_image, (640, 640))

    gt_mask_raw = cv2.imread(ground_truth_path, cv2.IMREAD_GRAYSCALE)
    gt_mask_color = np.zeros((640, 640, 3), dtype=np.uint8)
    for label, color in enumerate(BDD_COLOR_MAP):
        gt_mask_color[cv2.resize(gt_mask_raw, (640, 640)) == label, :] = color

    # Blend predicted mask with original image for better visualization
    predicted_overlay = cv2.addWeighted(original_image, 0.2, predicted_mask, 0.8, 0)

    # Create titles for each panel
    font = cv2.FONT_HERSHEY_SIMPLEX

    def add_title(img, text):
        cv2.putText(img, text, (20, 40), font, 1, (255, 255, 255), 2, cv2.LINE_AA)
        return img

    original_image = add_title(original_image, "Original Image")
    gt_mask_color = add_title(gt_mask_color, "Ground Truth")
    predicted_overlay = add_title(predicted_overlay, "Prediction (TRT INT8)")

    # Combine images into a single frame
    combined_image = np.concatenate(
        (original_image, gt_mask_color, predicted_overlay), axis=1
    )

    cv2.imwrite(output_path, combined_image)
    print(f"Visualization saved to {output_path}")


def visualization():
    # --- Generate Final Visualization ---
    print("\n--- Generating Visualization ---")
    # Use the fastest engine for visualization
    trt_int8_engine, _ = load_trt_engine(TRT_INT8_ENGINE_PATH)

    # Load a real validation image for a meaningful visualization
    val_image_path = f"data/bdd100k/images/10k/val/{IMAGE_ID}.jpg"
    gt_mask_path = f"data/bdd100k/labels/sem_seg/masks/val/{IMAGE_ID}_train_id.png"

    image_processor = SegformerImageProcessor.from_pretrained(MODEL_CHECKPOINT)
    pil_image = Image.open(val_image_path).convert("RGB")

    # Preprocess the image
    pixel_values = image_processor(images=pil_image, return_tensors="pt")[
        "pixel_values"
    ].to(device)

    # Run inference
    logits = trt_int8_engine.infer(pixel_values)

    # Postprocess to get the color mask
    predicted_color_mask = postprocess_mask(logits)

    # Generate and save the composite image
    generate_visualization(
        val_image_path,
        gt_mask_path,
        predicted_color_mask[0],
        f"./visual_result_{IMAGE_ID}.jpg",
    )


if __name__ == "__main__":
    visualization()
