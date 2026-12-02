# ReviewLens — E-Commerce Review Authenticity & RAG Decision Engine

A machine learning and Retrieval-Augmented Generation (RAG) application that filters out computer-generated product reviews, recalculates verified product ratings, and enables grounded question answering over authentic buyer feedback.

## Key Features

- **Fake Review Classification:** Uses TF-IDF vectorization (1–2 n-grams) and Logistic Regression trained on 32,420 real labeled e-commerce reviews, achieving **89.09% test accuracy** across 8,106 unseen samples.
- **Verified Rating Recalculation:** Separates authentic reviews from flagged entries to compute the Verified True Rating alongside a clear BUY, CAUTION, or SKIP recommendation.
- **Recurring Theme Extraction:** Identifies top positive and negative phrases exclusively from verified 4–5 star and 1–2 star buyer reviews.
- **Grounded RAG Question Answering:** Retrieves the most relevant verified reviews via TF-IDF cosine similarity and synthesizes evidence-backed responses using Groq (Llama-3.3) with an offline deterministic fallback.

## Setup and Usage

1. **Install dependencies:** `pip install -r requirements.txt`
2. **Prepare the dataset:** `py src/load_dataset.py`
3. **Train and evaluate the classifier:** `py src/train_classifier.py`
4. **Run the web dashboard:** `py -m streamlit run app.py`
