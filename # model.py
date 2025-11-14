# model.py
"""
Sentiment Analysis using Machine Learning
Author: B. Arun
Description: Python script to train a Logistic Regression model
             for classifying text sentiment as positive or negative.
"""

import pandas as pd
import string
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Download stopwords
nltk.download('stopwords')
stop_words = stopwords.words('english')

# -----------------------------
# 1. Load Dataset
# -----------------------------
# Replace with your dataset path
data = pd.read_csv("../data/dataset.csv")  # Ensure columns: 'text', 'sentiment'

# -----------------------------
# 2. Text Preprocessing
# -----------------------------
def preprocess_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = ' '.join([word for word in text.split() if word not in stop_words])
    return text

data['clean_text'] = data['text'].apply(preprocess_text)

# -----------------------------
# 3. Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    data['clean_text'], data['sentiment'], test_size=0.2, random_state=42
)

# -----------------------------
# 4. Vectorization
# -----------------------------
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# -----------------------------
# 5. Train Model
# -----------------------------
model = LogisticRegression()
model.fit(X_train_vec, y_train)

# -----------------------------
# 6. Evaluate Model
# -----------------------------
y_pred = model.predict(X_test_vec)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# -----------------------------
# 7. Predict New Text
# -----------------------------
def predict_sentiment(text):
    """Predict sentiment of a new text input"""
    text = preprocess_text(text)
    vect = vectorizer.transform([text])
    return model.predict(vect)[0]

if __name__ == "__main__":
    sample_text = "I love using this product!"
    prediction = predict_sentiment(sample_text)
    print(f"\nSample Text: {sample_text}")
    print(f"Predicted Sentiment: {prediction}")
