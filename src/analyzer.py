import os
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from groq import Groq
except ImportError:
    Groq = None


def load_model():
    return joblib.load("models/fake_review_model.joblib")


def analyze_product_reviews(df: pd.DataFrame):
    """Filters fake reviews using trained ML model and computes Verified True Rating."""
    bundle = load_model()
    vectorizer = bundle["vectorizer"]
    clf = bundle["classifier"]

    texts = df["review_text"].astype(str).tolist()
    X_vec = vectorizer.transform(texts)

    preds = clf.predict(X_vec)          # 1 = Genuine, 0 = Fake/Bot
    probs = clf.predict_proba(X_vec)    # [prob_fake, prob_real]

    result_df = df.copy()
    result_df["predicted_real"] = preds
    result_df["authenticity_confidence"] = np.round(probs[:, 1] * 100, 1)
    result_df["status"] = np.where(preds == 1, "Genuine", "Suspected Bot/Fake")

    listed_rating = round(float(result_df["rating"].mean()), 2)
    genuine_df = result_df[result_df["predicted_real"] == 1]

    if len(genuine_df) > 0:
        true_rating = round(float(genuine_df["rating"].mean()), 2)
    else:
        true_rating = listed_rating

    fake_count = int((result_df["predicted_real"] == 0).sum())
    fake_pct = round((fake_count / len(result_df)) * 100, 1)
    rating_drop = round(listed_rating - true_rating, 2)

    # Clear Buy / Caution / Skip Decision Logic
    if true_rating >= 4.0 and fake_pct < 35:
        verdict = "BUY"
        verdict_reason = f"Strong verified rating ({true_rating}/5) backed by authentic buyer feedback."
    elif true_rating >= 3.3 and fake_pct < 55:
        verdict = "CAUTION"
        verdict_reason = (
            f"Moderate verified rating ({true_rating}/5) with {fake_pct}% suspected bot/fake reviews detected."
        )
    else:
        verdict = "SKIP"
        verdict_reason = (
            f"Low verified rating ({true_rating}/5) or heavy review manipulation ({fake_pct}% suspected fake)."
        )

    return {
        "df": result_df,
        "genuine_df": genuine_df,
        "total_reviews": len(result_df),
        "genuine_count": len(genuine_df),
        "fake_count": fake_count,
        "fake_pct": fake_pct,
        "listed_rating": listed_rating,
        "true_rating": true_rating,
        "rating_drop": rating_drop,
        "verdict": verdict,
        "verdict_reason": verdict_reason,
    }


def extract_pros_cons(genuine_df: pd.DataFrame, top_n: int = 6):
    """Extracts top recurring themes from genuine positive vs. negative reviews."""
    pos_texts = genuine_df[genuine_df["rating"] >= 4]["review_text"].astype(str).tolist()
    neg_texts = genuine_df[genuine_df["rating"] <= 2]["review_text"].astype(str).tolist()

    def top_phrases(texts):
        if len(texts) < 2:
            return ["Not enough verified reviews in this bracket"]
        vec = TfidfVectorizer(max_features=500, ngram_range=(1, 2), stop_words="english")
        mat = vec.fit_transform(texts)
        scores = np.asarray(mat.mean(axis=0)).ravel()
        terms = vec.get_feature_names_out()
        top_idx = scores.argsort()[::-1][:top_n]
        return [terms[i] for i in top_idx]

    return {
        "pros": top_phrases(pos_texts),
        "cons": top_phrases(neg_texts),
    }


def ask_reviews_rag(genuine_df: pd.DataFrame, question: str, top_k: int = 5):
    """Retrieves top matching genuine reviews via TF-IDF cosine similarity and generates an answer."""
    if len(genuine_df) == 0:
        return "No verified genuine reviews available to answer this question.", []

    corpus = genuine_df["review_text"].astype(str).tolist()
    ratings = genuine_df["rating"].tolist()

    retriever = TfidfVectorizer(stop_words="english")
    doc_vectors = retriever.fit_transform(corpus)
    query_vec = retriever.transform([question])

    similarities = cosine_similarity(query_vec, doc_vectors).ravel()
    top_indices = similarities.argsort()[::-1][:top_k]

    retrieved = []
    for idx in top_indices:
        if similarities[idx] > 0.01:
            retrieved.append({
                "rating": ratings[idx],
                "similarity": round(float(similarities[idx]), 3),
                "text": corpus[idx],
            })

    if not retrieved:
        return "None of the verified genuine reviews specifically mention that topic.", []

    context_block = "\n".join(
        [f"- [{r['rating']}/5 Stars]: {r['text'][:300]}" for r in retrieved]
    )

    api_key = os.getenv("GROQ_API_KEY")
    if api_key and Groq is not None:
        try:
            client = Groq(api_key=api_key)
            prompt = (
                "You are ReviewLens, an honest shopping assistant. Answer the buyer's question using ONLY "
                "the verified genuine reviews below. Keep it concise (3-4 sentences) and objective.\n\n"
                f"Buyer Question: {question}\n\n"
                f"Verified Reviews:\n{context_block}"
            )
            resp = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=200,
            )
            return resp.choices[0].message.content.strip(), retrieved
        except Exception:
            pass

    # Clean deterministic fallback when offline or no API key is provided
    avg_topic_rating = round(np.mean([r["rating"] for r in retrieved]), 1)
    summary = (
        f"Based on {len(retrieved)} verified genuine reviews mentioning this topic "
        f"(average rating: {avg_topic_rating}/5), buyers report: \"{retrieved[0]['text'][:220]}...\""
    )
    return summary, retrieved
