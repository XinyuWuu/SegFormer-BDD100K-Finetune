import sys

import tensorrt as trt
import torch
import transformers

print(f"Python Version: {sys.version}")
print(f"PyTorch Version: {torch.__version__}")
print(f"Transformers Version: {transformers.__version__}")
print(f"TensorRT Version: {trt.__version__}")

# Verify PyTorch can access the GPU
is_cuda_available = torch.cuda.is_available()
print(f"PyTorch CUDA Available: {is_cuda_available}")

if is_cuda_available:
    print(f"GPU Device Name: {torch.cuda.get_device_name(0)}")
    print(f"CUDA Version (PyTorch): {torch.version.cuda}")

# Verify TensorRT can be initialized
try:
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    print("TensorRT Logger Initialized Successfully.")
except Exception as e:
    print(f"Error initializing TensorRT Logger: {e}")
