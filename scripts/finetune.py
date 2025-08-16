import argparse
import os

import evaluate
import torch
import torch.nn.functional as F
from bdd100k_dataset import (
    BDD_CLASSES,
    Bdd100kDataset,
    create_transform,
    id2label,
    label2id,
)  # Import the custom Dataset class
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor


def main(args):
    # --- Setup Device, Model Configuration, and TensorBoard ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    writer = SummaryWriter(log_dir=args.log_dir)
    print(f"TensorBoard logs will be saved to: {args.log_dir}")

    num_labels = len(BDD_CLASSES)

    # --- Load Model and Image Processor ---
    image_processor = SegformerImageProcessor.from_pretrained(args.model_checkpoint)
    model = SegformerForSemanticSegmentation.from_pretrained(
        args.model_checkpoint,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )
    model.to(device)
    print(f"Model '{args.model_checkpoint}' loaded and moved to {device}.")

    # --- Prepare Datasets and DataLoaders ---
    train_dataset = Bdd100kDataset(
        root_dir=args.data_path,
        split="train",
        transform=create_transform(is_train=True, image_processor=image_processor),
    )
    val_dataset = Bdd100kDataset(
        root_dir=args.data_path,
        split="val",
        transform=create_transform(is_train=False, image_processor=image_processor),
    )

    # For a quick fine-tuning run, we can use a subset of the data
    train_subset = torch.utils.data.Subset(train_dataset, range(args.train_subset_size))
    val_subset = torch.utils.data.Subset(val_dataset, range(args.val_subset_size))

    train_loader = DataLoader(
        train_subset, batch_size=args.batch_size, shuffle=True, num_workers=4
    )
    val_loader = DataLoader(val_subset, batch_size=args.batch_size, num_workers=4)
    print(
        f"DataLoaders created. Training on {len(train_subset)} images, validating on {len(val_subset)} images."
    )

    # --- Training and Validation Setup ---

    # Conditionally freeze the encoder
    if args.freeze_encoder:
        for name, param in model.named_parameters():
            if name.startswith("segformer.encoder"):
                param.requires_grad = False
        print("Encoder weights frozen. Only the segmentation head will be trained.")

    # Create a list of parameters to optimize
    params_to_update = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params_to_update, lr=args.lr)

    metric = evaluate.load("mean_iou")

    # --- Training and Validation Loop ---
    global_step = 0
    for epoch in range(args.epochs):
        print(f"\n--- Epoch {epoch + 1}/{args.epochs} ---")

        model.train()
        train_loss = 0
        for pixel_values, labels in tqdm(train_loader, desc="Training"):
            pixel_values = pixel_values.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(pixel_values=pixel_values, labels=labels)
            loss = outputs.loss

            loss.backward()
            optimizer.step()

            train_loss += loss.item()

            writer.add_scalar("Loss/train_batch", loss.item(), global_step)
            global_step += 1

        avg_train_loss = train_loss / len(train_loader)
        print(f"Average Training Loss: {avg_train_loss:.4f}")

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for pixel_values, labels in tqdm(val_loader, desc="Validating"):
                pixel_values = pixel_values.to(device)
                labels = labels.to(device)

                outputs = model(pixel_values=pixel_values, labels=labels)
                loss = outputs.loss
                val_loss += loss.item()

                # Upsample logits to match label size for metric calculation
                upsampled_logits = F.interpolate(
                    outputs.logits,
                    size=labels.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
                predicted = upsampled_logits.argmax(dim=1)

                metric.add_batch(
                    predictions=predicted.detach().cpu().numpy(),
                    references=labels.detach().cpu().numpy(),
                )

        avg_val_loss = val_loss / len(val_loader)

        metrics = metric.compute(
            num_labels=num_labels,
            ignore_index=255,
            reduce_labels=False,  # BDD100K does not have a background class to reduce
        )
        mean_iou = metrics["mean_iou"]
        mean_accuracy = metrics["mean_accuracy"]

        print(f"Average Validation Loss: {avg_val_loss:.4f}")
        print(f"Mean IoU: {mean_iou:.4f}")
        print(f"Mean Accuracy: {mean_accuracy:.4f}")

        # --- Log to TensorBoard ---
        writer.add_scalar("Loss/train_epoch", avg_train_loss, epoch)
        writer.add_scalar("Loss/validation", avg_val_loss, epoch)
        writer.add_scalar("Performance/validation/mIoU", mean_iou, epoch)
        writer.add_scalar("Performance/validation/Accuracy", mean_accuracy, epoch)

        # --- Save the Fine-Tuned Model at each epoch ---
        os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
        output_path = args.output_path.split(".")[0] + f"_epoch{(epoch + 1):0>3}.pth"
        torch.save(model.state_dict(), output_path)
        print(
            f"Fine-tuned model state_dict at epoch {epoch + 1} saved to {output_path}"
        )

    writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune SegFormer on BDD100K.")
    parser.add_argument(
        "--data_path",
        type=str,
        default="data/bdd100k",
        help="Path to the BDD100K dataset root.",
    )
    parser.add_argument(
        "--model_checkpoint",
        type=str,
        default="nvidia/segformer-b5-finetuned-ade-640-640",
        help="Hugging Face model checkpoint.",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="models/segformer_bdd100k_finetuned.pth",
        help="Path to save the fine-tuned model.",
    )
    parser.add_argument(
        "--log_dir",
        type=str,
        default="runs/segformer_finetuning",
        help="Directory for TensorBoard logs.",
    )
    parser.add_argument(
        "--epochs", type=int, default=10, help="Number of training epochs."
    )
    parser.add_argument(
        "--batch_size", type=int, default=4, help="Training batch size."
    )
    parser.add_argument("--lr", type=float, default=6e-5, help="Learning rate.")
    parser.add_argument(
        "--train_subset_size",
        type=int,
        default=7000,
        help="Number of training images to use.",
    )
    parser.add_argument(
        "--val_subset_size",
        type=int,
        default=1000,
        help="Number of validation images to use.",
    )
    parser.add_argument(
        "--test_subset_size",
        type=int,
        default=2000,
        help="Number of test images to use.",
    )
    parser.add_argument(
        "--freeze-encoder",
        action="store_true",
        help="If set, freezes the encoder weights and only trains the head.",
    )

    args = parser.parse_args()
    if args.freeze_encoder:
        args.output_path = args.output_path.split(".")[0] + "_headonly.pth"
        args.output_path = args.output_path + "_headonly"
    main(args)
