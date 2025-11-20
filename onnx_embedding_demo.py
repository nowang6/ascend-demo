"""
Simple ONNX embedding inference demo using fixed token IDs
No tokenizer required - uses predefined token IDs
"""

import numpy as np
import onnxruntime as ort
from pathlib import Path

def simple_onnx_embedding_demo():
    """Simple demo of ONNX embedding inference with fixed token IDs"""

    # Path to the ONNX model (assuming it was exported already)
    onnx_model_path = Path("output/qwen3_0.6B_embedding.onnx")

    if not onnx_model_path.exists():
        print(f"ONNX model not found at {onnx_model_path}")
        print("Please run embeeding_text.py first to export the model")
        return

    # Fixed token IDs (example: these could represent any text)
    # Using a simple sequence of token IDs
    fixed_token_ids = [101, 234, 567, 890, 123, 456]  # Example token IDs

    print("Simple ONNX Embedding Demo")
    print("=" * 40)
    print(f"Using fixed token IDs: {fixed_token_ids}")
    print(f"Token count: {len(fixed_token_ids)}")

    # Load ONNX model
    print(f"\nLoading ONNX model from {onnx_model_path}...")
    session = ort.InferenceSession(str(onnx_model_path))

    # Get input/output info
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    print(f"Input name: {input_name}")
    print(f"Output name: {output_name}")
    print(f"Model input shape: {session.get_inputs()[0].shape}")
    print(f"Model output shape: {session.get_outputs()[0].shape}")

    # Prepare input - add batch dimension
    input_data = np.array([fixed_token_ids], dtype=np.int64)
    print(f"\nInput shape: {input_data.shape}")
    print(f"Input dtype: {input_data.dtype}")

    # Run inference
    print("\nRunning ONNX inference...")
    outputs = session.run([output_name], {input_name: input_data})
    embeddings = outputs[0]

    print(f"Output shape: {embeddings.shape}")
    print(f"Output dtype: {embeddings.dtype}")

    # Print some embedding values
    print(f"\nFirst token embedding (first 10 values): {embeddings[0, 0, :10]}")
    print(f"Last token embedding (first 10 values): {embeddings[0, -1, :10]}")

    # Calculate embedding statistics
    print(f"\nEmbedding statistics:")
    print(f"  Mean: {np.mean(embeddings):.6f}")
    print(f"  Std:  {np.std(embeddings):.6f}")
    print(f"  Min:  {np.min(embeddings):.6f}")
    print(f"  Max:  {np.max(embeddings):.6f}")

    return embeddings

def batch_inference_demo():
    """Demo with multiple sequences in batch"""

    onnx_model_path = Path("output/qwen3_0.6B_embedding.onnx")

    if not onnx_model_path.exists():
        print(f"ONNX model not found at {onnx_model_path}")
        return

    print("\n" + "=" * 40)
    print("Batch Inference Demo")
    print("=" * 40)

    # Multiple sequences of different lengths
    batch_token_ids = [
        [101, 234, 567],           # Sequence 1: 3 tokens
        [890, 123, 456, 789],      # Sequence 2: 4 tokens
        [111, 222, 333, 444, 555]  # Sequence 3: 5 tokens
    ]

    # Pad sequences to same length for batch processing
    max_length = max(len(seq) for seq in batch_token_ids)
    padded_sequences = []

    for seq in batch_token_ids:
        padded_seq = seq + [0] * (max_length - len(seq))  # Pad with 0
        padded_sequences.append(padded_seq)

    # Convert to numpy array
    batch_input = np.array(padded_sequences, dtype=np.int64)

    print(f"Batch input shape: {batch_input.shape}")
    print(f"Original sequences lengths: {[len(seq) for seq in batch_token_ids]}")
    print(f"Padded sequences: {padded_sequences}")

    # Load model and run inference
    session = ort.InferenceSession(str(onnx_model_path))
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    outputs = session.run([output_name], {input_name: batch_input})
    batch_embeddings = outputs[0]

    print(f"\nBatch output shape: {batch_embeddings.shape}")
    print(f"Batch embeddings per sequence: {batch_embeddings.shape[2]} dimensions")

    # Show embeddings for each sequence
    for i, (orig_len, embeddings) in enumerate(zip([len(seq) for seq in batch_token_ids], batch_embeddings)):
        print(f"\nSequence {i+1} (original length: {orig_len}):")
        print(f"  Embedding shape: {embeddings.shape}")
        print(f"  First token embedding (first 5 values): {embeddings[0, :5]}")
        print(f"  Last token embedding (first 5 values): {embeddings[orig_len-1, :5]}")

    return batch_embeddings

if __name__ == "__main__":
    # Run simple demo
    embeddings = simple_onnx_embedding_demo()

    # Run batch demo
    batch_embeddings = batch_inference_demo()

    print("\n" + "=" * 40)
    print("Demo completed successfully!")
    print("=" * 40)