import pandas as pd

comparison = pd.DataFrame({
    "Model": ["TF-IDF + Logistic Regression", "DistilBERT"],
    "Accuracy": [0.84, 1.00],
    "Macro F1": [0.83, 1.00],
    "Training Time (seconds)": ["Enter Task 3 time", 224.6],
    "Inference Time (seconds)": ["Enter Task 3 time", "Measure separately"]
})

print(comparison)

comparison.to_csv("comparison.csv", index=False)

print("Comparison table saved!")