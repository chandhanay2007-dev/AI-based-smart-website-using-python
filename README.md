# AI-Based Smart Website

A clean, interactive **AI-Based Smart Website** built with Python and Streamlit. It runs 100% locally with zero paid API keys, combining NLP-powered search/chat, content recommendations, automated sentiment analysis, and an analytics dashboard.

## Features
- **Home & AI Assistant**: Local FAQ chatbot powered by TF-IDF vectorization and cosine similarity (`scikit-learn`).
- **Smart Recommender**: Content-based recommendation engine suggesting articles by custom interest query or item similarity.
- **Smart Contact & Sentiment**: Contact form that runs a locally trained `LogisticRegression` sentiment classifier to auto-assign support priority and log inquiries.
- **Analytics Dashboard**: Interactive Plotly visualizations for feedback sentiment and content categories, with one-click CSV export.

## Tech Stack
- **Python 3.9+**
- **Streamlit** (Web UI & State Management)
- **scikit-learn** (TF-IDF, Cosine Similarity, Sentiment Classification)
- **Pandas** (Data Processing & Local CSV Storage)
- **Plotly** (Interactive Charts)

## Project Structure
```text
ai_smart_website/
├── app.py                     # Main Streamlit application
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation
└── data/
    ├── knowledge_base.json    # FAQ intents for the AI assistant
    ├── content_catalog.csv    # Articles catalog for the recommender
    ├── feedback_samples.csv   # Training data for the sentiment model
    └── contact_log.csv        # Logged submissions (auto-updated)
```

## Setup & Run Commands
```bash
# 1. Unzip and navigate into the project folder
cd ai_smart_website

# 2. (Optional) Create and activate a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the application
streamlit run app.py
```
