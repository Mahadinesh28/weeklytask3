import pandas as pd
import numpy as np

from datasets import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score


# 1. Load dataset

df = pd.read_csv("dataset.csv")

df = df.dropna(subset=["text", "label"])

df["label"] = df["label"].str.lower()

label_map = {
    "positive": 0,
    "negative": 1,
    "neutral": 2
}

df["label"] = df["label"].map(label_map)

df = df.dropna(subset=["label"])
df["label"] = df["label"].astype(int)


# 2. Split dataset

train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)


# 3. Convert to Dataset

train_data = Dataset.from_pandas(
    train_df.reset_index(drop=True)
)

val_data = Dataset.from_pandas(
    val_df.reset_index(drop=True)
)


# 4. Load tokenizer

model_name = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)


# 5. Tokenization

def tokenize_data(batch):

    return tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=128
    )


train_data = train_data.map(
    tokenize_data,
    batched=True
)

val_data = val_data.map(
    tokenize_data,
    batched=True
)


# 6. Set format

train_data.set_format(
    "torch",
    columns=["input_ids", "attention_mask", "label"]
)

val_data.set_format(
    "torch",
    columns=["input_ids", "attention_mask", "label"]
)

train_data = train_data.rename_column("label", "labels")
val_data = val_data.rename_column("label", "labels")


# 7. Load model

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=3
)


# 8. Metrics

def compute_metrics(eval_pred):

    predictions, labels = eval_pred

    predictions = np.argmax(predictions, axis=1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(
            labels,
            predictions,
            average="macro"
        )
    }


# 9. Training arguments

training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=2,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    eval_strategy="epoch",
    save_strategy="epoch",
    report_to="none"
)


# 10. Trainer

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_data,
    eval_dataset=val_data,
    compute_metrics=compute_metrics
)


# 11. Train

print("Training started")

trainer.train()


# 12. Evaluate

results = trainer.evaluate()

print("Accuracy:", results["eval_accuracy"])
print("Macro F1:", results["eval_f1"])


# 13. Save model

trainer.save_model("./saved_model")

tokenizer.save_pretrained("./saved_model")

print("Model saved successfully!")