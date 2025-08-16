import time

import evaluate
import torch
from bdd100k_dataset import (
    BDD_CLASSES,
    Bdd100kDataset,
    create_transform,
    id2label,
    label2id,
)
from tensorrt_wrapper import TensorRTInfer  # Import the wrapper
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

# --- Configuration ---
DATA_PATH = "data/bdd100k"
SUFFIX = ""
# SUFFIX = "_headonly"
PYTORCH_MODEL_PATH = f"models/segformer_bdd100k_finetuned{SUFFIX}.pth"
TRT_FP32_ENGINE_PATH = f"models/segformer_fp32{SUFFIX}.engine"
TRT_FP16_ENGINE_PATH = f"models/segformer_fp16{SUFFIX}.engine"
TRT_INT8_ENGINE_PATH = f"models/segformer_int8{SUFFIX}.engine"
MODEL_CHECKPOINT = "nvidia/segformer-b5-finetuned-ade-640-640"
NUM_LABELS = len(BDD_CLASSES)
INPUT_SHAPE = (1, 3, 640, 640)
EVAL_BATCH_SIZE = 4  # Batch size for accuracy evaluation
EVAL_SUBSET_SIZE = 400  # Number of validation images to use for accuracy benchmark
WARMUP_RUNS = 20
TIMED_RUNS = 200  # Number of validation images to use for performance benchmark


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --- Helper Functions ---
def measure_performance(inference_func, dummy_input):
    """Measures latency and throughput of an inference function."""
    print("Evaluating Accuracy Warm-up...")
    # Warm-up
    for _ in range(WARMUP_RUNS):
        _ = inference_func(dummy_input)
    torch.cuda.synchronize()

    print("Evaluating Accuracy...")
    # Timed runs
    start_time = time.perf_counter()
    for _ in range(TIMED_RUNS):
        _ = inference_func(dummy_input)
    torch.cuda.synchronize()
    end_time = time.perf_counter()

    total_time = end_time - start_time
    avg_latency_ms = (total_time / TIMED_RUNS) * 1000
    throughput_fps = TIMED_RUNS / total_time

    return avg_latency_ms, throughput_fps


def measure_memory(model_loader_func):
    """Measures peak GPU memory usage for loading and running a model."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model, dummy_input = model_loader_func()

    # Run one inference pass
    if isinstance(model, TensorRTInfer):
        _ = model.infer(dummy_input)
    else:
        with torch.no_grad():
            _ = model(dummy_input)

    peak_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    return peak_memory_mb


def evaluate_model(model, dataloader):
    """
    Evaluates a model on the validation dataset and returns accuracy metrics.
    """
    metric = evaluate.load("mean_iou")
    model_is_pytorch = isinstance(model, torch.nn.Module)

    if model_is_pytorch:
        model.eval()

    with torch.no_grad():
        for pixel_values, labels in tqdm(dataloader, desc="Evaluating Accuracy"):
            pixel_values = pixel_values.to(device)
            labels = labels.to(device)

            if model_is_pytorch:
                logits = model(pixel_values=pixel_values, labels=None).logits
            else:
                logits = model.infer(pixel_values)

            # Upsample logits to match label size
            upsampled_logits = torch.nn.functional.interpolate(
                logits, size=labels.shape[-2:], mode="bilinear", align_corners=False
            )
            predicted = upsampled_logits.argmax(dim=1)

            metric.add_batch(
                predictions=predicted.detach().cpu().numpy(),
                references=labels.detach().cpu().numpy(),
            )

    metrics = metric.compute(
        num_labels=NUM_LABELS, ignore_index=255, reduce_labels=False
    )

    return metrics["mean_iou"], metrics["mean_accuracy"]


def load_pytorch_model():
    model = SegformerForSemanticSegmentation.from_pretrained(
        MODEL_CHECKPOINT,
        num_labels=NUM_LABELS,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )
    model.load_state_dict(torch.load(PYTORCH_MODEL_PATH, map_location=device))
    model.to(device).eval()
    dummy_input = torch.randn(INPUT_SHAPE, device=device)
    return model, dummy_input


def load_trt_engine(engine_path):
    trt_engine = TensorRTInfer(engine_path)
    dummy_input = torch.randn(INPUT_SHAPE, device=device)
    return trt_engine, dummy_input


def benchmark():
    print("--- Starting Performance Benchmark ---")
    dummy_input = torch.randn(INPUT_SHAPE, device=device)
    results = {}

    # --- Prepare Validation Dataloader for Accuracy Measurement ---
    print(f"\nPreparing validation dataloader with {EVAL_SUBSET_SIZE} samples...")
    image_processor = SegformerImageProcessor.from_pretrained(MODEL_CHECKPOINT)
    val_dataset = Bdd100kDataset(
        root_dir=DATA_PATH,
        split="val",
        transform=create_transform(is_train=False, image_processor=image_processor),
    )
    val_subset = torch.utils.data.Subset(val_dataset, range(EVAL_SUBSET_SIZE))
    val_loader = DataLoader(val_subset, batch_size=EVAL_BATCH_SIZE, num_workers=4)

    # --- Benchmark Each Model ---
    models_to_benchmark = {
        "PyTorch (FP32)": (load_pytorch_model, None),
        "TensorRT (FP32)": (load_trt_engine, TRT_FP32_ENGINE_PATH),
        "TensorRT (FP16)": (load_trt_engine, TRT_FP16_ENGINE_PATH),
        "TensorRT (INT8)": (load_trt_engine, TRT_INT8_ENGINE_PATH),
    }

    for name, (loader_fn, path) in models_to_benchmark.items():
        print(f"\n--- Benchmarking {name} ---")

        # Load model/engine
        model, _ = loader_fn(path) if path else loader_fn()

        # 1. Performance
        def infer_func(x):
            if isinstance(model, TensorRTInfer):
                return model.infer(x)
            else:
                with torch.no_grad():
                    return model(x)

        lat, fps = measure_performance(infer_func, dummy_input)

        # 2. Memory
        mem = measure_memory(lambda: loader_fn(path) if path else loader_fn())

        # 3. Accuracy
        miou, macc = evaluate_model(model, val_loader)

        results[name] = {
            "Latency (ms)": lat,
            "Throughput (FPS)": fps,
            "Memory (MB)": mem,
            "mIoU": miou,
            "Mean Accuracy": macc,
        }
        del model  # Free memory

    # --- Print Results Table ---
    print("\n--- Benchmark Results ---")
    header = "| Metric | PyTorch (FP32) | TensorRT (FP32) | TensorRT (FP16) | TensorRT (INT8) |"
    separator = "|--------------------|----------------|-----------------|-----------------|-----------------|"
    print(header)
    print(separator)
    for metric in [
        "Latency (ms)",
        "Throughput (FPS)",
        "Memory (MB)",
        "mIoU",
        "Mean Accuracy",
    ]:
        pt_val = results["PyTorch (FP32)"][metric]
        trt32_val = results["TensorRT (FP32)"][metric]
        trt16_val = results["TensorRT (FP16)"][metric]
        trt8_val = results["TensorRT (INT8)"][metric]
        print(
            f"| {metric:<18} | {pt_val:>14.2f} | {trt32_val:>15.2f} | {trt16_val:>15.2f} | {trt8_val:>15.2f} |"
        )


if __name__ == "__main__":
    benchmark()
