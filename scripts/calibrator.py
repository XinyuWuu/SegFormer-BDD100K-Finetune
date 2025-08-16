import os

import tensorrt as trt
import torch


class SegformerCalibrator(trt.IInt8EntropyCalibrator2):
    """
    INT8 Calibrator for SegFormer.
    This class feeds preprocessed validation data to TensorRT for INT8 calibration.
    """

    def __init__(self, dataloader, cache_file="calibration.cache"):
        trt.IInt8EntropyCalibrator2.__init__(self)
        self.dataloader = dataloader
        self.cache_file = cache_file

        # We need to allocate GPU memory for the calibration data
        self.device_input = torch.zeros(
            self.dataloader.batch_size, 3, 640, 640, device="cuda"
        )

        self.data_iterator = iter(self.dataloader)

        print(f"Using {len(self.dataloader.dataset)} images for calibration.")

    def get_batch_size(self):
        return self.dataloader.batch_size

    def get_batch(self, names):
        try:
            batch_pixel_values, _ = next(self.data_iterator)
            batch_pixel_values = batch_pixel_values.to("cuda")

            # Copy the data to our pre-allocated device input buffer
            self.device_input[: batch_pixel_values.size(0)].copy_(batch_pixel_values)

            return [self.device_input.data_ptr()]
        except StopIteration:
            # If the iterator is exhausted, return None to signal the end
            return None

    def read_calibration_cache(self):
        # Read the calibration cache if it exists
        if os.path.exists(self.cache_file):
            with open(self.cache_file, "rb") as f:
                return f.read()

    def write_calibration_cache(self, cache):
        # Write the calibration cache to a file
        with open(self.cache_file, "wb") as f:
            f.write(cache)
