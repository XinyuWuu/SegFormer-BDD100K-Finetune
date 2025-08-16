import numpy as np
import tensorrt as trt
import torch

# Initialize the TensorRT logger
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)


class TensorRTInfer:
    """
    Implements inference for a TensorRT engine. Assume single input/output.
    """

    def __init__(self, engine_path):
        """
        Args:
            engine_path (str): The path to the serialized TensorRT engine file.
        """
        self.engine_path = engine_path
        self.logger = TRT_LOGGER
        self.runtime = trt.Runtime(self.logger)

        # Load and deserialize the engine from the file
        with open(self.engine_path, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())

        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()


        self.input_names = []
        self.output_names = []
        self.buffers = {}  # Use a dictionary to map tensor names to their buffers

        trt_dtype_to_torch_dtype = {
            trt.DataType.FLOAT: torch.float32,
            trt.DataType.HALF: torch.float16,
            trt.DataType.INT8: torch.int8,
            trt.DataType.INT32: torch.int32,
        }

        # --- Automatically determine max_batch_size from engine profile ---
        # Get the name of the first input tensor
        first_input_name = [
            self.engine.get_tensor_name(i)
            for i in range(self.engine.num_io_tensors)
            if self.engine.get_tensor_mode(self.engine.get_tensor_name(i))
            == trt.TensorIOMode.INPUT
        ][0]
        # Get the max shape from the profile (profile 0, max shape is at index 2)
        max_shape = self.engine.get_tensor_profile_shape(first_input_name, 0)[2]
        self.max_batch_size = max_shape[0]
        print(f"Detected max_batch_size: {self.max_batch_size} from engine profile.")

        # Iterate over all IO tensors in the engine by name
        for i in range(self.engine.num_io_tensors):
            tensor_name = self.engine.get_tensor_name(i)
            shape_from_engine = self.engine.get_tensor_shape(tensor_name)
            alloc_shape = list(shape_from_engine)
            # If a dimension is dynamic (-1), replace it with the max batch size for allocation
            if alloc_shape[0] == -1:
                alloc_shape[0] = self.max_batch_size

            dtype = self.engine.get_tensor_dtype(tensor_name)
            torch_dtype = trt_dtype_to_torch_dtype[dtype]
            # Allocate device memory
            device_mem = torch.empty(
                size=tuple(alloc_shape), dtype=torch_dtype, device="cuda"
            )
            self.buffers[tensor_name] = device_mem
            if self.engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.INPUT:
                self.input_names.append(tensor_name)
            else:
                self.output_names.append(tensor_name)

        # Assume single input/output for this specific model
        self.input_name = self.input_names[0]
        self.output_name = self.output_names[0]

    def infer(self, input_tensor):
        """
        Runs inference on a single input tensor.

        Args:
            input_tensor (torch.Tensor): The input tensor to the model.

        Returns:
            torch.Tensor: The model's output tensor.
        """
        # Ensure the input tensor is on the GPU and is contiguous
        input_tensor = input_tensor.to("cuda").contiguous()

        # Set the context's input shape for the actual input size
        self.context.set_input_shape(self.input_name, input_tensor.shape)

        # Copy the input tensor data to the allocated device buffer
        self.buffers[self.input_name][: input_tensor.shape[0]].copy_(input_tensor)

        # Set Tensor Addresses
        for name in self.input_names + self.output_names:
            self.context.set_tensor_address(name, self.buffers[name].data_ptr())

        # Run inference asynchronously using the modern v3 API
        self.context.execute_async_v3(stream_handle=self.stream.cuda_stream)

        # Synchronize the stream to wait for the inference to complete
        self.stream.synchronize()

        # Get the actual output shape from the context
        output_shape = tuple(self.context.get_tensor_shape(self.output_name))

        # Get the full output buffer
        output_buffer = self.buffers[self.output_name]

        # Slice the buffer to the actual output size and reshape
        # This is necessary because the buffer was allocated for the max batch size
        num_elements = np.prod(output_shape)
        output_data = output_buffer.flatten()[:num_elements]

        return output_data.reshape(output_shape)
