import pickle
import re
import string
import nltk
import numpy as np
import streamlit as st
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Deep Learning Email Spam Classifier",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for a cleaner, more professional dashboard look
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #6c757d;
        margin-bottom: 1.5rem;
    }
    .result-card {
        padding: 1.5rem;
        border-radius: 10px;
        margin-top: 1rem;
        margin-bottom: 1rem;
    }
    .spam-card {
        background-color: #ffe5e5;
        border-left: 6px solid #d93025;
        color: #7f1d1d;
    }
    .ham-card {
        background-color: #e6f4ea;
        border-left: 6px solid #1e8e3e;
        color: #14532d;
    }
    .result-title {
        font-size: 1.6rem;
        font-weight: 700;
        margin: 0;
    }
    .result-subtitle {
        font-size: 1rem;
        margin-top: 0.4rem;
        margin-bottom: 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# FILE PATHS (ROBUST DEPLOYMENT PATHS)
# ==========================================
from pathlib import Path

# Get the directory where app.py is located
BASE_DIR = Path(__file__).resolve().parent

# Model and supporting artifact paths
MODEL_PATH = BASE_DIR / "GRU_model.keras"
TOKENIZER_PATH = BASE_DIR / "tokenizer.pickle"
CONFIG_PATH = BASE_DIR / "config.pkl"
LABELS_PATH = BASE_DIR / "label_mapping.pkl"



# ==========================================
# CACHED LOADERS
# ==========================================
@st.cache_resource
def load_artifacts():
    """Load the Keras model, tokenizer, config, and label mapping."""

    # Verify that all required files exist
    required_files = [
        MODEL_PATH,
        TOKENIZER_PATH,
        CONFIG_PATH,
        LABELS_PATH,
    ]

    missing_files = [
        str(path.name) for path in required_files
        if not path.is_file()
    ]

    if missing_files:
        raise FileNotFoundError(
            f"Missing model artifacts: {', '.join(missing_files)}"
            f"\nExpected directory: {BASE_DIR}"
        )

    # Load trained GRU model
    model = load_model(str(MODEL_PATH))

    # Load tokenizer
    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)

    # Load configuration
    with open(CONFIG_PATH, "rb") as f:
        config = pickle.load(f)

    # Load label mapping
    with open(LABELS_PATH, "rb") as f:
        labels = pickle.load(f)

    return model, tokenizer, config, labels



@st.cache_resource
def load_artifacts():
    """Load the Keras model, tokenizer, config, and label mapping."""
    model = load_model(MODEL_PATH)

    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)

    try:
        with open(CONFIG_PATH, "rb") as f:
            config = pickle.load(f)
    except FileNotFoundError:
        config = {"max_features": 5000, "embedding_length": 32, "max_length": 500}

    try:
        with open(LABELS_PATH, "rb") as f:
            labels = pickle.load(f)
    except FileNotFoundError:
        labels = {0: "Ham", 1: "Spam"}

    return model, tokenizer, config, labels


# ==========================================
# PREPROCESSING (Matches Training Notebook)
# ==========================================
def preprocess_text(text: str, stop_words: set) -> str:
    # 1. Lowercase
    text = text.lower()
    # 2. Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))
    # 3. Tokenize & remove stopwords
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words]
    text = " ".join(tokens)
    # 4. Remove hyperlinks
    text = re.sub(r"http\S+", "", text)
    return text.strip()


def predict_email(text: str, model, tokenizer, max_length: int, stop_words: set):
    cleaned = preprocess_text(text, stop_words)
    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=max_length)
    spam_prob = float(model.predict(padded, verbose=0)[0][0])
    return spam_prob, cleaned, seq[0]


# ==========================================
# NLTK SETUP
# ==========================================
@st.cache_resource
def setup_nltk():
    """Ensure required NLTK datasets are available."""

    for resource, path in [
        ("stopwords", "corpora/stopwords"),
        ("punkt", "tokenizers/punkt"),
        ("punkt_tab", "tokenizers/punkt_tab"),
    ]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(resource, quiet=True)

    return set(stopwords.words("english"))


# ==========================================
# INITIALIZE APP
# ==========================================
stop_words = setup_nltk()

try:
    model, tokenizer, config, labels = load_artifacts()
    max_length = int(config.get("max_length", 500))
    max_features = int(config.get("max_features", 5000))
    embedding_length = int(config.get("embedding_length", 32))
except Exception as e:
    st.error(
        f"⚠️ Could not load model artifacts. Make sure `{MODEL_PATH}`, `{TOKENIZER_PATH}`, "
        f"`{CONFIG_PATH}`, and `{LABELS_PATH}` are in the same folder as `app.py`.\n\n**Error:** {e}"
    )
    st.stop()

# ==========================================
# SIDEBAR
# ==========================================
with st.sidebar:
    st.title("⚙️ Model Settings")
    threshold = st.slider(
        "Spam Decision Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Emails with a spam probability equal to or above this value are flagged as Spam.",
    )

    st.divider()
    st.subheader("🧠 Model Architecture")
    st.markdown(
        f"""
        - **Type:** Sequential GRU (RNN)
        - **Vocab Size (`max_features`):** `{max_features:,}`
        - **Embedding Dim:** `{embedding_length}`
        - **Max Sequence Length:** `{max_length}`
        - **GRU Units:** `64`
        - **Output Layer:** `Dense(1, sigmoid)`
        - **Loss / Optimizer:** Binary Crossentropy / Adam
        """
    )

    st.divider()
    st.subheader("ℹ️ About")
    st.caption(
        "Trained on 83,448 labeled emails (`0`: Ham, `1`: Spam). "
        "Preprocessing uses lowercasing, punctuation stripping, NLTK stopword removal, and hyperlink filtering."
    )

# ==========================================
# MAIN INTERFACE
# ==========================================
st.markdown('<div class="main-header">🛡️ E-Mail Spam Classification</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Deep Learning NLP classifier powered by a GRU Recurrent Neural Network</div>',
    unsafe_allow_html=True,
)

# Sample buttons for quick testing
sample_emails = {
    "Spam Example": (
        "CONGRATULATIONS! You have been selected to receive a $1,000,000 lottery prize award. "
        "Visit http://claim-prize-now.com immediately to get your cheap medications and pills online!"
    ),
    "Ham (Safe) Example": (
        "Hi team, thanks for the update on last week's database migration. "
        "Please find the attached meeting notes and let me know if you have any questions before Monday."
    ),
}

if "email_input" not in st.session_state:
    st.session_state["email_input"] = ""

col_s1, col_s2, col_s3 = st.columns([1, 1, 3])
with col_s1:
    if st.button("Load Spam Sample", use_container_width=True):
        st.session_state["email_input"] = sample_emails["Spam Example"]
with col_s2:
    if st.button("Load Ham Sample", use_container_width=True):
        st.session_state["email_input"] = sample_emails["Ham (Safe) Example"]
with col_s3:
    if st.button("Clear", use_container_width=False):
        st.session_state["email_input"] = ""

# Text input area
email_text = st.text_area(
    "Paste the email content below:",
    key="email_input",
    height=200,
    placeholder="Enter or paste an email subject and body to analyze...",
)

# Classify button
analyze_btn = st.button("🔍 Analyze Email", type="primary")

if analyze_btn:
    if not email_text.strip():
        st.warning("Please enter some email text before analyzing.")
    else:
        with st.spinner("Running preprocessing and GRU inference..."):
            spam_prob, cleaned_text, token_seq = predict_email(
                email_text, model, tokenizer, max_length, stop_words
            )
            ham_prob = 1.0 - spam_prob
            is_spam = spam_prob >= threshold
            predicted_label = labels.get(1 if is_spam else 0, "Spam" if is_spam else "Ham")
            confidence = spam_prob if is_spam else ham_prob

        # Result Banner
        if is_spam:
            st.markdown(
                f"""
                <div class="result-card spam-card">
                    <p class="result-title">🚨 Prediction: {predicted_label.upper()} Detected</p>
                    <p class="result-subtitle">This email exhibits patterns strongly associated with spam ({confidence:.2%} confidence).</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="result-card ham-card">
                    <p class="result-title">✅ Prediction: {predicted_label.upper()} (Legitimate Email)</p>
                    <p class="result-subtitle">This email appears safe and legitimate ({confidence:.2%} confidence).</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Probability Metrics
        m1, m2, m3 = st.columns(3)
        m1.metric("Spam Probability", f"{spam_prob:.2%}")
        m2.metric("Ham Probability", f"{ham_prob:.2%}")
        m3.metric("Tokens Recognized", f"{len(token_seq)} / {max_length}")

        st.progress(spam_prob, text=f"Spam Risk Score: {spam_prob:.1%}")

        # Expandable Preprocessing Inspector
        with st.expander("🔬 View Preprocessing & Tokenization Details"):
            st.markdown("**Cleaned Text (after lowercasing, punctuation, stopwords & URL removal):**")
            st.code(cleaned_text if cleaned_text else "(empty after cleaning)", language="text")

            st.markdown("**Token ID Sequence (first 50 tokens):**")
            st.write(token_seq[:50] if token_seq else "No tokens matched the training vocabulary.")
