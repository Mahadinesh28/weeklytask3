from transformers import pipeline, AutoTokenizer

model_name = "distilbert-base-uncased"

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Two sentences
sentences = [
    "I love this product",
    "This product is very bad"
]

# Tokenizer output
tokens = tokenizer(
    sentences,
    padding=True,
    truncation=True,
    return_tensors="pt"
)

print("Tokens:", tokenizer.convert_ids_to_tokens(tokens["input_ids"][0]))
print("Input IDs:", tokens["input_ids"])
print("Attention Mask:", tokens["attention_mask"])

# Sentiment Analysis
sentiment = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

print("\nSentiment Analysis:")
print(sentiment([
    "I love this movie",
    "This is a wonderful product",
    "I hate this service"
]))

# Named Entity Recognition
ner = pipeline(
    "ner",
    aggregation_strategy="simple"
)

print("\nNER Results:")
print(ner([
    "Ravi lives in Chennai",
    "Google is a big company",
    "Virat Kohli plays cricket"
]))