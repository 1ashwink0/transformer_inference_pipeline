import os
# Force environment variables to stop the backend from pinging the internet
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from transformers import AutoTokenizer
from optimum.onnxruntime import ORTModelForSequenceClassification

def main():
    local_pytorch_model_path = "./distilbert_sst2"
    output_onnx_directory = "./distilbert_onnx"
    
    print(f"Reading local PyTorch model properties from: {local_pytorch_model_path}")
    if not os.path.exists(local_pytorch_model_path):
        raise FileNotFoundError(f"Missing folder '{local_pytorch_model_path}'.")

    print("Converting PyTorch computational graph layers into standard ONNX operators...")
    
    # Passing local_files_only=True completely shuts down network requirements
    onnx_model = ORTModelForSequenceClassification.from_pretrained(
        local_pytorch_model_path, 
        export=True,
        local_files_only=True
    )
    
    tokenizer = AutoTokenizer.from_pretrained(
        local_pytorch_model_path,
        local_files_only=True
    )

    print(f"Saving compiled ONNX model graph structure to disk: {output_onnx_directory}")
    onnx_model.save_pretrained(output_onnx_directory)
    tokenizer.save_pretrained(output_onnx_directory)
    
    print("\n================ SUCCESS ================")
    print(f"ONNX Model built successfully! Target: '{output_onnx_directory}'")
    print("=========================================")

if __name__ == "__main__":
    main()
