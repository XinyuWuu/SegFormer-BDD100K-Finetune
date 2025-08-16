import argparse

import tensorrt as trt
import torch
from bdd100k_dataset import Bdd100kDataset, create_transform
from calibrator import SegformerCalibrator
from torch.utils.data import DataLoader
from transformers import SegformerImageProcessor

TRT_LOGGER = trt.Logger(trt.Logger.VERBOSE)


def build_engine(
    onnx_path, output_path, use_fp16=False, use_int8=False, calibration_data_path=None
):
    """
    Builds a TensorRT engine from an ONNX file.
    """
    with (
        trt.Builder(TRT_LOGGER) as builder,
        builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        ) as network,
        trt.OnnxParser(network, TRT_LOGGER) as parser,
    ):
        # --- Configure the Builder ---
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1 GB

        # Define Optimization Profile for Dynamic Shapes
        profile = builder.create_optimization_profile()
        profile.set_shape(
            "input",
            min=(1, 3, 640, 640),
            opt=(args.dynamic_opt, 3, 640, 640),
            max=(args.dynamic_max, 3, 640, 640),
        )
        config.add_optimization_profile(profile)
        print("Optimization profile for dynamic batch size created.")

        # --- Parse the ONNX model ---
        print(f"Loading ONNX file from: {onnx_path}")
        with open(onnx_path, "rb") as model:
            if not parser.parse(model.read()):
                print("ERROR: Failed to parse the ONNX file.")
                for error in range(parser.num_errors):
                    print(parser.get_error(error))
                return None
        print("ONNX file parsed successfully.")

        # --- Set Precision and Quantization ---
        if use_fp16:
            print("Building with FP16 precision.")
            config.set_flag(trt.BuilderFlag.FP16)

        if use_int8:
            print("Building with INT8 precision.")
            config.set_flag(trt.BuilderFlag.INT8)

            image_processor = SegformerImageProcessor.from_pretrained(
                args.model_checkpoint
            )
            calib_dataset = Bdd100kDataset(
                root_dir=calibration_data_path,
                split="val",
                transform=create_transform(
                    is_train=False, image_processor=image_processor
                ),
            )
            calib_subset = torch.utils.data.Subset(
                calib_dataset, range(200)
            )  # Use 200 images
            calib_loader = DataLoader(calib_subset, batch_size=1, shuffle=False)

            config.int8_calibrator = SegformerCalibrator(
                calib_loader, cache_file="./models/calibration.cache"
            )
            print("INT8 Calibrator created.")

        # --- Build and Serialize the Engine ---
        print("Building the TensorRT engine. This may take a few minutes...")
        serialized_engine = builder.build_serialized_network(network, config)

        if serialized_engine is None:
            print("ERROR: Failed to build the engine.")
            return None

        print("Engine built successfully.")
        with open(output_path, "wb") as f:
            f.write(serialized_engine)
        print(f"Engine saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build TensorRT engines for SegFormer."
    )
    parser.add_argument(
        "--model_checkpoint",
        type=str,
        default="nvidia/segformer-b5-finetuned-ade-640-640",
        help="Base Hugging Face model checkpoint.",
    )
    parser.add_argument(
        "--onnx",
        type=str,
        default="models/segformer.onnx",
        help="Path to the input ONNX model.",
    )
    parser.add_argument(
        "--fp32_output_path",
        type=str,
        default="models/segformer_fp32.engine",
        help="Path to save the output fp32 engine.",
    )
    parser.add_argument(
        "--fp16_output_path",
        type=str,
        default="models/segformer_fp16.engine",
        help="Path to save the output fp16 engine.",
    )
    parser.add_argument(
        "--int8_output_path",
        type=str,
        default="models/segformer_int8.engine",
        help="Path to save the output int8 engine.",
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="data/bdd100k",
        help="Path to BDD100K data for INT8 calibration.",
    )
    parser.add_argument(
        "--dynamic_opt",
        type=int,
        default=4,
        help="Optimal batch size for the input.",
    )
    parser.add_argument(
        "--dynamic_max",
        type=int,
        default=8,
        help="Max batch size for the input.",
    )
    parser.add_argument(
        "--headonly",
        action="store_true",
        help="If set, add headonly to the filename of input output file path",
    )

    args = parser.parse_args()
    if args.headonly:
        args.onnx = args.onnx.split(".")[0] + "_headonly." + args.onnx.split(".")[1]
        args.fp32_output_path = (
            args.fp32_output_path.split(".")[0]
            + "_headonly."
            + args.fp32_output_path.split(".")[1]
        )
        args.fp16_output_path = (
            args.fp16_output_path.split(".")[0]
            + "_headonly."
            + args.fp16_output_path.split(".")[1]
        )
        args.int8_output_path = (
            args.int8_output_path.split(".")[0]
            + "_headonly."
            + args.int8_output_path.split(".")[1]
        )

    # Build FP32 Engine
    build_engine(args.onnx, args.fp32_output_path)

    # Build FP16 Engine
    build_engine(args.onnx, args.fp16_output_path, use_fp16=True)

    # Build INT8 Engine
    build_engine(
        args.onnx,
        args.int8_output_path,
        use_fp16=True,
        use_int8=True,
        calibration_data_path=args.data_path,
    )
