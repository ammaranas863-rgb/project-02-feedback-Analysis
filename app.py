import streamlit as st
import pandas as pd
from transformers import pipeline


st.set_page_config(
    page_title="Al Customer Feedback Analyzer",
    page_icon=":speech_balloon:",
)

st.title("Al Customer Feedback Analyzer")
st.write("Enter a customer review to find out whether the feedback is positive or negative.")


@st.cache_resource
def load_sentiment_model():
    return pipeline(
        "sentiment-analysis",
        model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    )


review = st.text_area(
    "Customer review",
    placeholder="Example: The delivery was fast and the product works perfectly!",
)

if st.button("Analyze", type="primary"):
    cleaned_review = review.strip()

    if not cleaned_review:
        st.warning("Please enter a customer review before analyzing.")
    else:
        try:
            analyzer = load_sentiment_model()
            result = analyzer(cleaned_review)[0]

            sentiment = result["label"].title()
            confidence = result["score"] * 100

            if sentiment == "Positive":
                st.success(f"**Sentiment:** {sentiment}")
            else:
                st.error(f"**Sentiment:** {sentiment}")

            st.metric("Confidence Score", f"{confidence:.2f}%")
        except Exception as error:
            st.error(f"Could not analyze the review: {error}")


st.divider()
st.subheader("Analyze a CSV File")

uploaded_file = st.file_uploader(
    "Upload a CSV file",
    type=["csv"],
)

if uploaded_file is not None:
    if st.button("Analyze CSV", type="primary"):
        try:
            df = pd.read_csv(uploaded_file)

            if "review" not in df.columns:
                st.warning("The CSV must contain a column named 'review'.")
            else:
                df = df[df["review"].notna()].copy()
                df = df[df["review"].astype(str).str.strip() != ""].copy()

                if df.empty:
                    st.warning("The CSV has no reviews to analyze.")
                else:
                    analyzer = load_sentiment_model()
                    sentiments = []
                    confidence_scores = []

                    for review_text in df["review"].astype(str):
                        result = analyzer(review_text.strip())[0]
                        sentiments.append(result["label"].title())
                        confidence_scores.append(round(result["score"] * 100, 2))

                    df["sentiment"] = sentiments
                    df["confidence"] = confidence_scores

                    total_reviews = len(df)
                    positive_reviews = (df["sentiment"] == "Positive").sum()
                    negative_reviews = (df["sentiment"] == "Negative").sum()

                    total_column, positive_column, negative_column = st.columns(3)
                    total_column.metric("Total Reviews", total_reviews)
                    positive_column.metric("Positive Reviews", positive_reviews)
                    negative_column.metric("Negative Reviews", negative_reviews)

                    st.dataframe(df, use_container_width=True)
        except Exception as error:
            st.error(f"Could not analyze the CSV file: {error}")