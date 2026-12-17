import pandas as pd

positive_items = [
    "movie", "food", "phone", "service", "product",
    "hotel", "book", "music", "camera", "computer"
]

negative_items = positive_items.copy()
neutral_items = positive_items.copy()

positive_templates = [
    "I love the {}",
    "The {} is excellent",
    "I really like the {}",
    "The {} is amazing",
    "I am happy with the {}",
    "The {} is wonderful",
    "The {} is fantastic",
    "I enjoyed the {}",
    "The {} is perfect",
    "The {} is very good"
]

negative_templates = [
    "I hate the {}",
    "The {} is terrible",
    "I dislike the {}",
    "The {} is horrible",
    "I am unhappy with the {}",
    "The {} is disappointing",
    "The {} is awful",
    "I regret buying the {}",
    "The {} is very bad",
    "The {} is poor"
]

neutral_templates = [
    "I saw the {}",
    "The {} is available",
    "I purchased the {}",
    "The {} is on the table",
    "I use the {}",
    "The {} is in the shop",
    "I received the {}",
    "The {} is new",
    "I checked the {}",
    "The {} is ready"
]

texts = []
labels = []

for item in positive_items:
    for template in positive_templates:
        texts.append(template.format(item))
        labels.append("positive")

for item in negative_items:
    for template in negative_templates:
        texts.append(template.format(item))
        labels.append("negative")

for item in neutral_items:
    for template in neutral_templates:
        texts.append(template.format(item))
        labels.append("neutral")

df = pd.DataFrame({
    "text": texts,
    "label": labels
})

df.to_csv("dataset.csv", index=False)

print("Dataset created successfully!")
print("Total sentences:", len(df))
print(df.head())
print(df["label"].value_counts())