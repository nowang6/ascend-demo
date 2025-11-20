# Minimal AscendCL inference for Qwen3 0.6B embedding model
import numpy as np
import acl

# Constants
ACL_SUCCESS = 0
ACL_MEM_MALLOC_HUGE_FIRST = 0
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2

def check_ret(msg, ret):
    if ret != ACL_SUCCESS:
        raise Exception(f"{msg} failed: {ret}")

class AscendEmbeddingModel:
    def __init__(self, device_id, model_path):
        self.device_id = device_id
        self.model_path = model_path
        self.model_id = None
        self.context = None
        self.model_desc = None
        self.input_buffers = []
        self.output_buffers = []
        self.input_dataset = None
        self.output_dataset = None
        self._init_resource()

    def _init_resource(self):
        ret = acl.init()
        check_ret("acl.init", ret)

        ret = acl.rt.set_device(self.device_id)
        check_ret("acl.rt.set_device", ret)

        self.context, ret = acl.rt.create_context(self.device_id)
        check_ret("acl.rt.create_context", ret)

        self.model_id, ret = acl.mdl.load_from_file(self.model_path)
        check_ret("acl.mdl.load_from_file", ret)

        self.model_desc = acl.mdl.create_desc()
        ret = acl.mdl.get_desc(self.model_desc, self.model_id)
        check_ret("acl.mdl.get_desc", ret)

        # Allocate input/output buffers
        input_size = acl.mdl.get_num_inputs(self.model_desc)
        output_size = acl.mdl.get_num_outputs(self.model_desc)

        for i in range(input_size):
            buffer_size = acl.mdl.get_input_size_by_index(self.model_desc, i)
            buffer, ret = acl.rt.malloc(buffer_size, ACL_MEM_MALLOC_HUGE_FIRST)
            check_ret("acl.rt.malloc input", ret)
            self.input_buffers.append({"buffer": buffer, "size": buffer_size})

        for i in range(output_size):
            buffer_size = acl.mdl.get_output_size_by_index(self.model_desc, i)
            buffer, ret = acl.rt.malloc(buffer_size, ACL_MEM_MALLOC_HUGE_FIRST)
            check_ret("acl.rt.malloc output", ret)
            self.output_buffers.append({"buffer": buffer, "size": buffer_size})

    def infer(self, token_ids):
        # Prepare inputs: token_ids [batch_size=3, seq_len] + seq_lengths [batch_size=3]
        seq_len = len(token_ids)
        max_len = 5  # Model limit

        # Pad/truncate to max_len
        if seq_len > max_len:
            token_ids = token_ids[:max_len]
            seq_len = max_len
        elif seq_len < max_len:
            token_ids = token_ids + [0] * (max_len - seq_len)

        # Create batch inputs
        token_array = np.array(token_ids, dtype=np.int64)
        batch_tokens = np.tile(token_array, (3, 1))  # batch_size=3
        batch_lengths = np.array([seq_len] * 3, dtype=np.int64)

        # Copy to device
        inputs = [batch_tokens, batch_lengths]
        for i, (data, buffer_info) in enumerate(zip(inputs, self.input_buffers)):
            bytes_data = data.tobytes()
            ptr = acl.util.bytes_to_ptr(bytes_data)
            ret = acl.rt.memcpy(buffer_info["buffer"], buffer_info["size"],
                               ptr, buffer_info["size"], ACL_MEMCPY_HOST_TO_DEVICE)
            check_ret("acl.rt.memcpy input", ret)

        # Create datasets
        self.input_dataset = acl.mdl.create_dataset()
        self.output_dataset = acl.mdl.create_dataset()

        for buffer_info in self.input_buffers:
            data_buffer = acl.create_data_buffer(buffer_info["buffer"], buffer_info["size"])
            acl.mdl.add_dataset_buffer(self.input_dataset, data_buffer)

        for buffer_info in self.output_buffers:
            data_buffer = acl.create_data_buffer(buffer_info["buffer"], buffer_info["size"])
            acl.mdl.add_dataset_buffer(self.output_dataset, data_buffer)

        # Execute
        ret = acl.mdl.execute(self.model_id, self.input_dataset, self.output_dataset)
        check_ret("acl.mdl.execute", ret)

        # Get results
        result = []
        for i, buffer_info in enumerate(self.output_buffers):
            host_buffer, ret = acl.rt.malloc_host(buffer_info["size"])
            check_ret("acl.rt.malloc_host", ret)

            ret = acl.rt.memcpy(host_buffer, buffer_info["size"],
                               buffer_info["buffer"], buffer_info["size"],
                               ACL_MEMCPY_DEVICE_TO_HOST)
            check_ret("acl.rt.memcpy output", ret)

            # Parse output
            dims, _ = acl.mdl.get_cur_output_dims(self.model_desc, i)
            out_shape = dims['dims']

            bytes_data = acl.util.ptr_to_bytes(host_buffer, buffer_info["size"])
            data = np.frombuffer(bytes_data, dtype=np.float32)

            # Handle shape mismatch
            expected_size = np.prod(out_shape)
            if data.size != expected_size:
                actual_seq_len = data.size // (out_shape[0] * out_shape[2])
                data = data.reshape((out_shape[0], actual_seq_len, out_shape[2]))
            else:
                data = data.reshape(out_shape)

            result.append(data)
            acl.rt.free_host(host_buffer)

        # Cleanup datasets
        acl.mdl.destroy_dataset(self.input_dataset)
        acl.mdl.destroy_dataset(self.output_dataset)
        self.input_dataset = None
        self.output_dataset = None

        return result[0]  # Return embeddings

    def release(self):
        if self.model_id:
            acl.mdl.unload(self.model_id)
        if self.model_desc:
            acl.mdl.destroy_desc(self.model_desc)
        for buffer_info in self.input_buffers + self.output_buffers:
            acl.rt.free(buffer_info["buffer"])
        if self.context:
            acl.rt.destroy_context(self.context)
        acl.rt.reset_device(self.device_id)
        acl.finalize()

def main():
    # Test inference
    model = AscendEmbeddingModel(device_id=0, model_path="output/qwen3_0.6B_embedding.om")

    token_ids = [101, 234, 567, 890, 123, 456]
    print(f"Input token IDs: {token_ids}")

    embeddings = model.infer(token_ids)
    print(f"Output shape: {embeddings.shape}")
    print(f"First token embedding: {embeddings[0, 0, :10]}")
    print(f"Last token embedding: {embeddings[0, min(len(token_ids), embeddings.shape[1])-1, :10]}")

    model.release()

if __name__ == "__main__":
    main()