import os
import pandas as pd
from datasets import load_dataset

os.makedirs("data", exist_ok=True)

def fetch_and_prepare_data():
    print("Loading real Fake Reviews dataset from Hugging Face cache...")
    ds = load_dataset("theArijitDas/Fake-Reviews-Dataset", split="train")
    df = ds.to_pandas()

    print("Detected columns:", list(df.columns))
    text_col = "text_" if "text_" in df.columns else "text"

    df = df.rename(columns={
        "category": "category",
        "rating": "rating",
        "label": "raw_label",
        text_col: "review_text"
    })

    df = df.dropna(subset=["review_text", "raw_label", "rating"]).copy()
    df["review_text"] = df["review_text"].astype(str).str.strip()
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df = df.dropna(subset=["rating"])

    print("Unique raw labels found:", df["raw_label"].unique().tolist())

    # Handle OR/CG, Real/Fake, or 1/0 automatically
    def map_label(val):
        s = str(val).strip().upper()
        if s in ["OR", "REAL", "1", "GENUINE", "TRUE"]:
            return 1
        elif s in ["CG", "FAKE", "0", "FALSE"]:
            return 0
        return None

    df["is_real"] = df["raw_label"].apply(map_label)
    df = df.dropna(subset=["is_real"])
    df["is_real"] = df["is_real"].astype(int)

    df.to_csv("data/reviews_dataset.csv", index=False)
    print(f"Saved full dataset: {len(df)} real labeled reviews -> data/reviews_dataset.csv")

    print("Available categories:", df["category"].unique().tolist())

    # Pick top 3 real categories automatically for dashboard demo slices
    top_cats = df["category"].value_counts().head(3).index.tolist()
    for cat_name in top_cats:
        subset = df[df["category"] == cat_name]
        sample_df = subset.sample(n=min(200, len(subset)), random_state=42)
        clean_name = "".join(c if c.isalnum() else "_" for c in str(cat_name).lower()).strip("_")
        out_path = f"data/{clean_name}_reviews.csv"
        sample_df[["category", "rating", "review_text", "is_real"]].to_csv(out_path, index=False)
        print(f"Saved category sample ({len(sample_df)} reviews) -> {out_path}")

if __name__ == "__main__":
    fetch_and_prepare_data()
