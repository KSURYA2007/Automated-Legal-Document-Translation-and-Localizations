import pandas as pd
import numpy as np
import re
import string
import joblib
import os
import json
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import LabelEncoder

# Create models directory if it doesn't exist
os.makedirs("models", exist_ok=True)

# 1. Load Data
print("Loading data...")
try:
    df = pd.read_csv("Data set\legal_documents.csv")
except FileNotFoundError:
    print("Error: Could not find dataset at ../Data set/legal_documents.csv")
    exit(1)

print(f"Dataset shape: {df.shape}")

# 2. Preprocessing
def preprocess_text(text):
    text = text.lower()
    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

print("Preprocessing text...")
df['clean_text'] = df['text'].apply(preprocess_text)

# Encode labels
label_encoder = LabelEncoder()
df['label_encoded'] = label_encoder.fit_transform(df['label'])

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(df['clean_text'], df['label_encoded'], test_size=0.2, random_state=42)

# 3. Feature Engineering
print("Extracting features with TF-IDF...")
vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# 4. Model Training and Evaluation
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM": SVC(kernel='linear', probability=True, random_state=42)
}

results = {}
best_model_name = None
best_f1 = 0
best_model = None

print("Training models...")
for name, model in models.items():
    model.fit(X_train_tfidf, y_train)
    y_pred = model.predict(X_test_tfidf)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    results[name] = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    }
    
    print(f"{name} - F1: {f1:.4f}")
    
    if f1 > best_f1:
        best_f1 = f1
        best_model_name = name
        best_model = model

print(f"\nBest Model: {best_model_name} with F1-Score: {best_f1:.4f}")

# 5. Save the best model, vectorizer, and label encoder
print("Saving best model and artifacts...")
joblib.dump(best_model, f"models/best_model.joblib")
joblib.dump(vectorizer, f"models/tfidf_vectorizer.joblib")
joblib.dump(label_encoder, f"models/label_encoder.joblib")
joblib.dump(results, f"models/metrics.joblib")

# Also save metrics as json for easy reading
with open("models/metrics.json", "w") as f:
    json.dump(results, f, indent=4)

print("Training complete! Model and vectorizer saved in 'models' directory.")
