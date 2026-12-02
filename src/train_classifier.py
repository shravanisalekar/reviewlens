import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

os.makedirs("models", exist_ok=True)

def train_and_save_model():
    print("Loading cleaned real review dataset...")
    df = pd.read_csv("data/reviews_dataset.csv")

    X = df["review_text"].astype(str)
    y = df["is_real"]  # 1 = Genuine Human Review, 0 = Fake/Bot Review

    # 80% Training, 20% Unseen Testing (stratified so both splits keep exact 50/50 balance)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print("Extracting TF-IDF word & phrase features...")
    vectorizer = TfidfVectorizer(
        max_features=15000,
        ngram_range=(1, 2),
        stop_words="english"
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    print("Training Logistic Regression classifier...")
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train_vec, y_train)

    # Evaluate on unseen 20% test split
    preds = clf.predict(X_test_vec)
    acc = accuracy_score(y_test, preds) * 100

    print("\n=== REVIEWLENS — FAKE REVIEW CLASSIFIER EVALUATION ===")
    print(f"Training Samples : {len(X_train)}")
    print(f"Unseen Test Set  : {len(X_test)}")
    print(f"Test Accuracy    : {acc:.2f}%\n")
    print(classification_report(y_test, preds, target_names=["Fake/Bot (0)", "Genuine (1)"]))

    # Save trained bundle for instant inference in Streamlit
    model_bundle = {
        "vectorizer": vectorizer,
        "classifier": clf,
        "test_accuracy": round(acc, 2)
    }
    joblib.dump(model_bundle, "models/fake_review_model.joblib")
    print("Saved trained model -> models/fake_review_model.joblib")

if __name__ == "__main__":
    train_and_save_model()
