import os
import time
import pandas as pd
from datasets import Dataset
from transformers import pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report

def main():
    # --- STEP 1: LOAD DATASET ---
    print("Loading local SST-2 validation file...")
    if not os.path.exists("sst2_val.parquet"):
        raise FileNotFoundError("Missing 'sst2_val.parquet' in the working directory.")
        
    df = pd.read_parquet("sst2_val.parquet")
    dataset = Dataset.from_pandas(df)
    
    # Select the exact 100 samples evaluated previously
    test_samples = dataset.select(range(100))
    texts = [str(text) for text in test_samples["sentence"]]
    ground_truths = [int(label) for label in test_samples["label"]]

    # --- STEP 2: LOAD MODEL ---
    print("Initializing local pipeline...")
    classifier = pipeline(
        task="sentiment-analysis", 
        model="./distilbert_sst2",      
        tokenizer="./distilbert_sst2",  
        device=-1                       
    )

    # --- STEP 3: RUN INFERENCE ---
    print(f"Processing {len(texts)} samples...")
    start_time = time.time()
    predictions = classifier(texts, batch_size=16) 
    elapsed_time = time.time() - start_time
    print(f"Inference complete in {elapsed_time:.2f} seconds.")

    # --- STEP 4: PARSE PREDICTIONS & GROUND TRUTHS ---
    # Convert model text labels ('NEGATIVE'/'POSITIVE') to integers (0/1) to match SST-2
    # Hugging Face labels for this model are specifically uppercase strings
    pred_labels_mapped = []
    confidence_scores = []
    
    for pred in predictions:
        label_str = pred["label"].upper()
        confidence_scores.append(pred["score"])
        
        if "POSITIVE" in label_str or "LABEL_1" in label_str:
            pred_labels_mapped.append(1)
        else:
            pred_labels_mapped.append(0)

    # --- STEP 5: COMPUTE METRICS ---
    accuracy = accuracy_score(ground_truths, pred_labels_mapped)
    # Use binary average since SST-2 is a 2-class dataset
    f1 = f1_score(ground_truths, pred_labels_mapped, average="binary")
    
    print("\n================ EVALUATION SUMMARY ================")
    print(f"Total Samples Evaluated : {len(texts)}")
    print(f"Overall Accuracy       : {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"F1-Score (Binary)      : {f1:.4f}")
    print("====================================================")
    
    # Detailed class breakdown (Precision, Recall per class)
    print("\nDetailed Classification Report:")
    print(classification_report(ground_truths, pred_labels_mapped, target_names=["Negative", "Positive"]))

    # --- STEP 6: SAVE TO CSV FOR STAKEHOLDERS ---
    output_df = pd.DataFrame({
        "Text": texts,
        "Ground_Truth_Label": ground_truths,
        "Predicted_Label": pred_labels_mapped,
        "Confidence_Score": confidence_scores,
        "Is_Correct": [g == p for g, p in zip(ground_truths, pred_labels_mapped)]
    })
    
    csv_filename = "model_evaluation_results.csv"
    output_df.to_csv(csv_filename, index=False)
    print(f"SUCCESS: Evaluation log saved to clean CSV -> '{csv_filename}'")

if __name__ == "__main__":
    main()
