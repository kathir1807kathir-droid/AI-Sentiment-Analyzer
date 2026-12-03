import streamlit as st
import pandas as pd
import plotly.express as px
from sentiment import analyze_text
from database import init_db, save_analysis, get_history

st.set_page_config(page_title="AI Sentiment Analyzer", page_icon="💬", layout="wide")
init_db()
st.title("💬 AI-Based Sentiment Analyzer")
st.caption("Analyze a review or comment as positive, negative, or neutral.")

with st.sidebar:
    st.header("About")
    st.write("Uses a pretrained Hugging Face transformer model. The first analysis may take longer while the model downloads.")
    st.warning("Model predictions are estimates, not facts about a person's intent.")

tab1, tab2 = st.tabs(["Analyze text", "Analysis history"])
with tab1:
    text = st.text_area("Enter a product review, comment, or feedback", height=180,
                        placeholder="Example: The product quality is excellent and delivery was quick.")
    if st.button("Analyze sentiment", type="primary", disabled=not text.strip()):
        with st.spinner("Loading model and analyzing text..."):
            try:
                result = analyze_text(text)
                st.subheader("Result")
                col1, col2 = st.columns(2)
                col1.metric("Predicted sentiment", result["label"].title())
                col2.metric("Confidence", f'{result["score"]:.1%}')
                st.progress(float(result["score"]))
                st.write("Model:", result["model"])
                save_analysis(text, result["label"], result["score"], result["model"])
            except Exception as exc:
                st.error(f"Analysis failed: {exc}")
                st.info("Check your internet connection and install the requirements.")
with tab2:
    rows = get_history()
    if rows:
        df = pd.DataFrame(rows, columns=["ID", "Text", "Sentiment", "Confidence", "Model", "Created"])
        counts = df["Sentiment"].value_counts().rename_axis("Sentiment").reset_index(name="Count")
        st.plotly_chart(px.bar(counts, x="Sentiment", y="Count", title="Sentiment distribution"), use_container_width=True)
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button("Download history CSV", df.to_csv(index=False).encode("utf-8"),
                           "sentiment_history.csv", "text/csv")
    else:
        st.info("No analyses yet. Analyze some text first.")
