# Local Transformer Inference Optimization Pipeline

A production-ready framework to compile, evaluate, and compress deep learning language models for low-latency, edge, or CPU-bound server architectures. This project takes a baseline PyTorch DistilBERT model, converts it to an agnostic ONNX graph, and applies dynamic INT8 quantization to achieve significant performance improvements.

## 🚀 Key Achievements & Core Impact Metrics
* **Latency Reduction:** Slashed model processing time by **19.05%** via ONNX C++ runtime inference vectorization.
* **Storage Compression:** Compressed model binary footprint by **~73%** (255MB down to 67MB) using INT8 dynamic quantization.
* **Accuracy Retention:** Maintained **94.0%** evaluation accuracy on the SST-2 dataset post-quantization, demonstrating minimal performance degradation.

## 📊 Performance Benchmarks
Here is the performance trade-off chart generated automatically via our benchmarking toolchain:

![Model Benchmarks](model_performance_comparison.png)

## 🛠️ Project Repository Architecture
* `evaluate_pytorch.py`: Establishes the baseline accuracy matrix over the local data split.
* `evaluate_onnx.py`: Verifies mathematical parity of the uncompressed ONNX graph.
* `quantize_onnx.py`: Drops model weight precision from FP32 to dynamic INT8.
* `evaluate_quantized_onnx.py`: Audits accuracy retention and tracks optimized processing speed.
* `plot_benchmark.py`: Runs a micro-benchmark suite and plots the dual-axis chart.

## 💻 Local Replication Guide
1. Clone the repository and initialize the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the full validation evaluation chain:
   ```bash
   python plot_benchmark.py
   ```
