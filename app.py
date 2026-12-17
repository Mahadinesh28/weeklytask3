from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

app = FastAPI()

# Load saved model once
tokenizer = AutoTokenizer.from_pretrained("./saved_model")

model = AutoModelForSequenceClassification.from_pretrained(
    "./saved_model"
)

model.eval()

labels = {
    0: "POSITIVE",
    1: "NEGATIVE",
    2: "NEUTRAL"
}

class TextInput(BaseModel):
    text: str = Field(min_length=1)

@app.post("/predict")
def predict(data: TextInput):

    inputs = tokenizer(
        data.text,
        return_tensors="pt",
        truncation=True,
        padding=True
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(
        outputs.logits, dim=1
    )

    confidence, prediction = torch.max(
        probabilities, dim=1
    )

    return {
        "text": data.text,
        "label": labels[prediction.item()],
        "confidence": round(confidence.item(), 4)
    }