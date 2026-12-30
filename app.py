"""
AI-Based Smart Website (Streamlit)
----------------------------------
A 100% free, local, open-source smart website powered by Python, Streamlit,
scikit-learn, pandas, and Plotly—no paid API keys required.

Key Modules:
1. Smart AI Assistant: TF-IDF + cosine similarity FAQ chatbot over local JSON.
2. Content Recommender: Personalized item recommendations based on interests/topics.
3. Smart Contact & Sentiment: ML-based sentiment classifier (LogisticRegression)
   that auto-tags priority and logs submissions to CSV.
4. Analytics Dashboard: Live metrics, sentiment charts, and CSV export.
"""

import json
import os
from datetime import datetime

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline

# -----------------------------
# Configuration & Paths
# -----------------------------
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
KB_FILE = os.path.join(DATA_DIR, "knowledge_base.json")
CATALOG_FILE = os.path.join(DATA_DIR, "content_catalog.csv")
FEEDBACK_TRAIN_FILE = os.path.join(DATA_DIR, "feedback_samples.csv")
CONTACT_LOG_FILE = os.path.join(DATA_DIR, "contact_log.csv")

st.set_page_config(
    page_title="AI-Based Smart Website",
    page_icon="🤖",
    layout="wide",
)

# -----------------------------
# Cached Data & ML Loaders
# -----------------------------
@st.cache_data
def load_knowledge_base() -> list:
    """Load FAQ intent entries from JSON."""
    with open(KB_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_catalog() -> pd.DataFrame:
    """Load content catalog CSV for the recommender engine."""
    return pd.read_csv(CATALOG_FILE)


@st.cache_resource
def build_faq_retriever(kb: list):
    """Fit a TF-IDF vectorizer on the knowledge base questions."""
    corpus = [item["question"] + " " + item["answer"] for item in kb]
    vec = TfidfVectorizer(stop_words="english")
    matrix = vec.fit_transform(corpus)
    return vec, matrix


@st.cache_resource
def build_sentiment_model() -> Pipeline:
    """Train a lightweight local sentiment classifier using scikit-learn."""
    train_df = pd.read_csv(FEEDBACK_TRAIN_FILE)
    model = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=500)),
    ])
    model.fit(train_df["text"], train_df["sentiment"])
    return model


def load_contact_log() -> pd.DataFrame:
    """Read logged contact submissions from CSV."""
    cols = ["log_id", "name", "email", "message", "sentiment", "priority", "timestamp"]
    if not os.path.exists(CONTACT_LOG_FILE) or os.path.getsize(CONTACT_LOG_FILE) == 0:
        return pd.DataFrame(columns=cols)
    return pd.read_csv(CONTACT_LOG_FILE)


def append_contact_log(name: str, email: str, message: str, sentiment: str, priority: str) -> None:
    """Save a new contact form submission to the local CSV log."""
    df = load_contact_log()
    next_id = int(df["log_id"].max()) + 1 if not df.empty else 1
    new_row = pd.DataFrame([{
        "log_id": next_id,
        "name": name.strip() or "Visitor",
        "email": email.strip() or "not-provided",
        "message": message.strip(),
        "sentiment": sentiment,
        "priority": priority,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }])
    df = pd.concat([df, new_row], ignore_index=True)
    df.to_csv(CONTACT_LOG_FILE, index=False)


# -----------------------------
# Load Assets
# -----------------------------
kb = load_knowledge_base()
catalog_df = load_catalog()
faq_vec, faq_matrix = build_faq_retriever(kb)
sentiment_model = build_sentiment_model()

# -----------------------------
# Sidebar Navigation
# -----------------------------
st.sidebar.title("🤖 Smart Website")
page = st.sidebar.radio(
    "Navigate",
    [
        "Home & AI Assistant",
        "Smart Recommender",
        "Smart Contact & Sentiment",
        "Analytics Dashboard",
    ],
)
st.sidebar.markdown("---")
st.sidebar.caption("100% Local & Open-Source • Python + Streamlit + scikit-learn")


# -----------------------------
# Page 1: Home & AI Assistant
# -----------------------------
if page == "Home & AI Assistant":
    st.title("Welcome to the AI-Based Smart Website")
    st.write(
        "A modular, locally-run smart web platform combining **NLP search/chat**, "
        "**content recommendations**, **automated sentiment triage**, and **live analytics**."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Knowledge Base Intents", len(kb))
    c2.metric("Catalog Articles", len(catalog_df))
    c3.metric("Logged Inquiries", len(load_contact_log()))

    st.markdown("---")
    st.subheader("Ask the Local AI Assistant")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {"role": "assistant", "content": "Hi! Ask me about our services, pricing, privacy, recommender engine, or tech stack."}
        ]

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    user_query = st.chat_input("Type your question here...")
    if user_query:
        st.session_state.chat_history.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.write(user_query)

        q_vec = faq_vec.transform([user_query])
        sims = cosine_similarity(q_vec, faq_matrix).flatten()
        best_idx = sims.argmax()
        best_score = float(sims[best_idx])

        if best_score >= 0.15:
            reply = f"{kb[best_idx]['answer']}  
*(Matched intent: `{kb[best_idx]['intent']}` • confidence: {best_score:.2f})*"
        else:
            reply = (
                "I'm not fully sure about that yet. Try asking about **services**, **pricing**, "
                "**privacy**, **tech stack**, or use the **Smart Contact & Sentiment** tab to reach out!"
            )

        st.session_state.chat_history.append({"role": "assistant", "content": reply})
        with st.chat_message("assistant"):
            st.write(reply)


# -----------------------------
# Page 2: Smart Recommender
# -----------------------------
elif page == "Smart Recommender":
    st.title("Personalized Content Recommender")
    st.write("Select a topic or type your interests to get similarity-ranked recommendations.")

    combined_text = (
        catalog_df["title"] + " " + catalog_df["category"] + " " +
        catalog_df["tags"] + " " + catalog_df["summary"]
    )
    rec_vec = TfidfVectorizer(stop_words="english")
    rec_matrix = rec_vec.fit_transform(combined_text)

    mode = st.radio("Recommend by:", ["Custom Interest Query", "Similar to an Article"], horizontal=True)
    top_k = st.slider("Number of recommendations", 1, min(6, len(catalog_df)), 3)

    if mode == "Custom Interest Query":
        interest = st.text_input("What do you want to learn or explore?", value="nlp chatbot streamlit")
        if interest.strip():
            scores = cosine_similarity(rec_vec.transform([interest]), rec_matrix).flatten()
            top_indices = scores.argsort()[::-1][:top_k]
            st.subheader("Recommended For You")
            for idx in top_indices:
                row = catalog_df.iloc[idx]
                with st.container(border=True):
                    st.markdown(f"**{row['title']}**  `{row['category']}`")
                    st.write(row["summary"])
                    st.caption(f"Relevance score: **{scores[idx]:.2f}** | Tags: {row['tags']}")
    else:
        chosen_title = st.selectbox("Choose an article you liked:", catalog_df["title"].tolist())
        base_idx = catalog_df.index[catalog_df["title"] == chosen_title][0]
        scores = cosine_similarity(rec_matrix[base_idx], rec_matrix).flatten()
        scores[base_idx] = -1  # exclude self
        top_indices = scores.argsort()[::-1][:top_k]
        st.subheader(f"Because you viewed *{chosen_title}*")
        for idx in top_indices:
            row = catalog_df.iloc[idx]
            with st.container(border=True):
                st.markdown(f"**{row['title']}**  `{row['category']}`")
                st.write(row["summary"])
                st.caption(f"Similarity score: **{scores[idx]:.2f}** | Tags: {row['tags']}")


# -----------------------------
# Page 3: Smart Contact & Sentiment
# -----------------------------
elif page == "Smart Contact & Sentiment":
    st.title("Smart Contact Form & Sentiment Analyzer")
    st.write("Messages are automatically classified by sentiment and assigned a support priority.")

    with st.form("contact_form", clear_on_submit=True):
        c1, c2 = st.columns(2)
        with c1:
            name = st.text_input("Your Name", placeholder="Jane Doe")
        with c2:
            email = st.text_input("Email (optional)", placeholder="jane@example.com")
        message = st.text_area("Message / Feedback", placeholder="Share feedback or ask for help...")
        submitted = st.form_submit_button("Analyze & Submit", type="primary")

    if submitted:
        if not message.strip():
            st.error("Please enter a message before submitting.")
        else:
            pred = sentiment_model.predict([message])[0]
            priority_map = {"Negative": "High", "Neutral": "Medium", "Positive": "Low"}
            priority = priority_map.get(pred, "Medium")
            append_contact_log(name, email, message, pred, priority)

            st.success(f"Submitted! Detected Sentiment: **{pred}** | Assigned Priority: **{priority}**")

    st.subheader("Recent Inquiries Log")
    log_df = load_contact_log()
    if not log_df.empty:
        st.dataframe(log_df.sort_values(by="log_id", ascending=False), use_container_width=True, hide_index=True)


# -----------------------------
# Page 4: Analytics Dashboard
# -----------------------------
elif page == "Analytics Dashboard":
    st.title("Smart Website Analytics Dashboard")
    log_df = load_contact_log()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Inquiries", len(log_df))
    c2.metric("Positive", int((log_df["sentiment"] == "Positive").sum()) if not log_df.empty else 0)
    c3.metric("Neutral", int((log_df["sentiment"] == "Neutral").sum()) if not log_df.empty else 0)
    c4.metric("High Priority", int((log_df["priority"] == "High").sum()) if not log_df.empty else 0)

    col_left, col_right = st.columns(2)
    with col_left:
        if not log_df.empty:
            sent_counts = log_df["sentiment"].value_counts().reset_index()
            sent_counts.columns = ["Sentiment", "Count"]
            fig_sent = px.pie(
                sent_counts,
                names="Sentiment",
                values="Count",
                title="Feedback Sentiment Breakdown",
                hole=0.4,
            )
            st.plotly_chart(fig_sent, use_container_width=True)
    with col_right:
        cat_counts = catalog_df["category"].value_counts().reset_index()
        cat_counts.columns = ["Category", "Articles"]
        fig_cat = px.bar(
            cat_counts,
            x="Category",
            y="Articles",
            title="Content Catalog by Category",
            color="Category",
        )
        st.plotly_chart(fig_cat, use_container_width=True)

    if not log_df.empty:
        csv_bytes = log_df.to_csv(index=False).encode("utf-8")
        st.download_button("Download Contact Log CSV", csv_bytes, "contact_log.csv", "text/csv")
