import os
import glob
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from src.analyzer import analyze_product_reviews, extract_pros_cons, ask_reviews_rag

load_dotenv()

st.set_page_config(
    page_title="ReviewLens | Review Authenticity & RAG Audit",
    layout="wide"
)

# Clean, understated header
st.title("ReviewLens")
st.caption(
    "Automated fake-review detection, verified rating recalculation, and grounded RAG Q&A on e-commerce product reviews."
)

# Sidebar
with st.sidebar:
    st.subheader("Data Source")
    data_source = st.radio(
        "Input Mode",
        ["Category Sample", "Upload Custom CSV"],
        label_visibility="collapsed"
    )

    df = None
    dataset_label = ""

    if data_source == "Category Sample":
        sample_files = sorted(glob.glob("data/*_reviews.csv"))
        if sample_files:
            display_map = {
                os.path.basename(p).replace("_reviews.csv", "").replace("_", " ").title(): p
                for p in sample_files
            }
            chosen_label = st.selectbox("Select Category", list(display_map.keys()))
            df = pd.read_csv(display_map[chosen_label])
            dataset_label = chosen_label
        else:
            st.error("No category files found in data/. Run `py src/load_dataset.py` first.")
    else:
        uploaded_csv = st.file_uploader(
            "Upload CSV (`rating`, `review_text`)",
            type=["csv"]
        )
        if uploaded_csv is not None:
            df = pd.read_csv(uploaded_csv)
            dataset_label = uploaded_csv.name

    st.divider()
    st.subheader("Model Details")
    st.markdown(
        "- **Model:** TF-IDF + Logistic Regression\n"
        "- **Training Set:** 32,420 labeled reviews\n"
        "- **Test Accuracy:** 89.09% (8,106 samples)"
    )

if df is not None:
    if "rating" not in df.columns or "review_text" not in df.columns:
        st.error("CSV must contain `rating` and `review_text` columns.")
        st.stop()

    results = analyze_product_reviews(df)
    themes = extract_pros_cons(results["genuine_df"])

    st.divider()

    # Native bordered metric cards (automatically match dark/light mode cleanly)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Listed Rating", f"{results['listed_rating']} / 5.0", f"{results['total_reviews']} reviews")
    m2.metric(
        "Verified Rating",
        f"{results['true_rating']} / 5.0",
        f"{-results['rating_drop']:+.2f} vs listed"
    )
    m3.metric(
        "Suspected Fake",
        f"{results['fake_pct']}%",
        f"{results['fake_count']} flagged",
        delta_color="inverse"
    )
    m4.metric("Assessment", results["verdict"], dataset_label)

    # Concise status line
    verdict = results["verdict"]
    if verdict == "BUY":
        st.success(f"**Assessment — BUY:** {results['verdict_reason']}")
    elif verdict == "CAUTION":
        st.warning(f"**Assessment — CAUTION:** {results['verdict_reason']}")
    else:
        st.error(f"**Assessment — SKIP:** {results['verdict_reason']}")

    st.divider()

    # Clean tabs
    tab_overview, tab_rag, tab_audit = st.tabs([
        "Rating Distribution & Key Terms",
        "Ask Verified Reviews (RAG)",
        "Review Audit Table"
    ])

    with tab_overview:
        col_left, col_right = st.columns([1.2, 1])

        with col_left:
            st.subheader("Rating Distribution")
            all_counts = results["df"]["rating"].round().value_counts().reindex([1, 2, 3, 4, 5], fill_value=0)
            gen_counts = results["genuine_df"]["rating"].round().value_counts().reindex([1, 2, 3, 4, 5], fill_value=0)
            chart_df = pd.DataFrame({
                "All Reviews": all_counts,
                "Verified Genuine": gen_counts
            })
            st.bar_chart(chart_df, height=280)

        with col_right:
            st.subheader("Recurring Terms (Genuine Reviews)")
            st.markdown("**Positive Reviews (4–5 Stars)**")
            st.write(", ".join(themes["pros"]))

            st.markdown("**Negative Reviews (1–2 Stars)**")
            st.write(", ".join(themes["cons"]))

    with tab_rag:
        st.subheader("Query Verified Reviews")
        st.caption("Retrieves relevant genuine reviews using TF-IDF cosine similarity to generate a grounded response.")

        user_q = st.text_input(
            "Question",
            placeholder="Ask about quality, durability, value, or common issues..."
        )

        if user_q.strip():
            answer, sources = ask_reviews_rag(results["genuine_df"], user_q)
            st.info(answer)
            if sources:
                with st.expander(f"Source Reviews ({len(sources)} retrieved)"):
                    for i, src in enumerate(sources, 1):
                        st.markdown(f"**{i}. [{src['rating']}/5 | Similarity: {src['similarity']}]** {src['text']}")

    with tab_audit:
        st.subheader("Classification Log")
        filter_choice = st.selectbox(
            "Filter",
            ["All Reviews", "Genuine Only", "Suspected Bot/Fake Only"]
        )
        audit_df = results["df"].copy()
        if filter_choice == "Genuine Only":
            audit_df = audit_df[audit_df["status"] == "Genuine"]
        elif filter_choice == "Suspected Bot/Fake Only":
            audit_df = audit_df[audit_df["status"] == "Suspected Bot/Fake"]

        st.dataframe(
            audit_df[["status", "authenticity_confidence", "rating", "review_text"]],
            use_container_width=True,
            height=380
        )
