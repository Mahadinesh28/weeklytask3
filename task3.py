import pandas as pd
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

positive_items = [
    "movie", "food", "phone", "service", "product",
    "hotel", "book", "music", "camera", "computer"
]

negative_items = [
    "movie", "food", "phone", "service", "product",
    "hotel", "book", "music", "camera", "computer"
]

neutral_items = [
    "movie", "food", "phone", "service", "product",
    "hotel", "book", "music", "camera", "computer"
]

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

print("Total sentences:", len(df))
print(df.head())

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

df["text"] = df["text"].apply(clean_text)


X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["label"],
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000))
])

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\nTF-IDF RESULTS")

print("Accuracy:",
      accuracy_score(y_test, predictions))

print("Macro F1:",
      f1_score(y_test, predictions, average="macro"))

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))


vectorizer = model.named_steps["tfidf"]
classifier = model.named_steps["classifier"]

words = vectorizer.get_feature_names_out()

print("\nIMPORTANT WORDS")

for i, class_name in enumerate(classifier.classes_):

    top_words = classifier.coef_[i].argsort()[-10:][::-1]

    print("\nClass:", class_name)

    for index in top_words:
        print(words[index])

import gensim.downloader as api

glove = api.load("glove-wiki-gigaword-50")

print("\n5 NEAREST WORDS")

print("Happy:", glove.most_similar("happy", topn=5))

print("King:", glove.most_similar("king", topn=5))

result = glove.most_similar(
    positive=["king", "woman"],
    negative=["man"],
    topn=1
)

print("\nKing - Man + Woman =", result)

import numpy as np

def sentence_vector(sentence):

    vectors = []

    for word in sentence.split():

        if word in glove:
            vectors.append(glove[word])

    if len(vectors) == 0:
        return np.zeros(50)

    return np.mean(vectors, axis=0)


X_train_vectors = np.array([
    sentence_vector(text) for text in X_train
])

X_test_vectors = np.array([
    sentence_vector(text) for text in X_test
])

embedding_model = LogisticRegression(max_iter=1000)

embedding_model.fit(X_train_vectors, y_train)

embedding_predictions = embedding_model.predict(X_test_vectors)

tfidf_accuracy = accuracy_score(y_test, predictions)

embedding_accuracy = accuracy_score(
    y_test, embedding_predictions
)

print("\nFINAL COMPARISON")

print("TF-IDF Accuracy:", tfidf_accuracy)

print("GloVe Accuracy:", embedding_accuracy)

print("TF-IDF Macro F1:",
      f1_score(y_test, predictions, average="macro"))

print("GloVe Macro F1:",
      f1_score(y_test, embedding_predictions, average="macro"))