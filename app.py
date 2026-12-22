import html
import pickle
import re
import string

import nltk
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# set_page_config must be the first Streamlit command
st.set_page_config(page_title="SMS Spam Detector", page_icon="📧", layout="centered")

# ---------------------------------------------------------------
# Setup
# ---------------------------------------------------------------
EXAMPLES = {
    "🎁 Prize scam": "Congratulations! You have won a $1000 gift card. Click http://claim-now.biz to claim your FREE prize today!",
    "🏦 Bank alert": "URGENT: Your account has been suspended. Verify your details now at http://secure-bank-login.com or lose access.",
    "💬 Friend message": "Hey, are we still meeting for lunch tomorrow? Let me know what time works for you.",
    "📚 Study message": "Please bring your notebook and the assignment to the lab on Monday morning.",
}


@st.cache_resource
def setup_nltk():
    for pkg in ("punkt", "punkt_tab", "stopwords"):
        nltk.download(pkg, quiet=True)
    return set(stopwords.words("english")), PorterStemmer()


STOP_WORDS, PS = setup_nltk()


@st.cache_resource
def load_model():
    with open("vectorizer.pkl", "rb") as f:
        tfidf = pickle.load(f)
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    return tfidf, model


tfidf, model = load_model()


# ---------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------
def transform_text(text):
    tokens = nltk.word_tokenize(text.lower())
    tokens = [t for t in tokens if t.isalnum()]
    tokens = [t for t in tokens if t not in STOP_WORDS and t not in string.punctuation]
    return " ".join(PS.stem(t) for t in tokens)


def spam_probability(transformed):
    vector = tfidf.transform([transformed]).toarray()
    spam_col = list(model.classes_).index(1)
    return float(model.predict_proba(vector)[0][spam_col])


def word_scores(transformed):
    """How strongly each word in the message points to spam (positive) or not spam (negative)."""
    spam_col = list(model.classes_).index(1)
    ham_col = 1 - spam_col
    vocab = tfidf.vocabulary_
    scores = []
    for w in set(transformed.split()):
        if w in vocab:
            i = vocab[w]
            scores.append((w, model.feature_log_prob_[spam_col][i] - model.feature_log_prob_[ham_col][i]))
    return sorted(scores, key=lambda x: -x[1])


def set_example(text):
    st.session_state["sms"] = text


# ---------------------------------------------------------------
# Styling
# ---------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 760px;}
    .hero {text-align: center; padding: 0.5rem 0 1rem 0;}
    .hero h1 {margin-bottom: 0.2rem;}
    .hero p {color: #6b7280; margin-top: 0;}
    .result {padding: 1.1rem 1.4rem; border-radius: 14px; margin: 0.8rem 0; border-left: 8px solid;}
    .result h3 {margin: 0 0 0.2rem 0;}
    .result p {margin: 0;}
    .spam {background: #fdecea; border-color: #d93025; color: #7a1610;}
    .ham {background: #e6f4ea; border-color: #1e8e3e; color: #0d4a1f;}
    .chip {display: inline-block; padding: 0.15rem 0.65rem; margin: 0.15rem 0.2rem 0.15rem 0;
           border-radius: 999px; font-size: 0.85rem; font-weight: 600;}
    .chip-spam {background: #fdecea; color: #b3261e;}
    .chip-ham {background: #e6f4ea; color: #1e6b36;}
    @media (prefers-color-scheme: dark) {
        .spam {background: #3b1714; color: #f5b5ae;}
        .ham {background: #14301d; color: #a6dbb4;}
        .chip-spam {background: #3b1714; color: #f5b5ae;}
        .chip-ham {background: #14301d; color: #a6dbb4;}
        .hero p {color: #9ca3af;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------
with st.sidebar:
    st.header("About")
    st.write("This app classifies an SMS as **Spam** or **Not Spam** using a "
             "Multinomial Naive Bayes model with TF-IDF features.")

    st.subheader("How it works")
    st.markdown(
        "1. Text is lowercased and tokenized\n"
        "2. Stop words and symbols are removed\n"
        "3. Words are stemmed\n"
        "4. TF-IDF converts words to numbers\n"
        "5. The model predicts spam probability"
    )

    st.subheader("Try an example")
    for label, text in EXAMPLES.items():
        st.button(label, on_click=set_example, args=(text,), use_container_width=True)

    st.subheader("Settings")
    threshold = st.slider("Spam threshold", 0.10, 0.90, 0.50, 0.05,
                          help="A message is marked as spam when its spam probability is above this value.")

# ---------------------------------------------------------------
# Main page
# ---------------------------------------------------------------
st.markdown(
    '<div class="hero"><h1>📧 SMS Spam Detector</h1>'
    "<p>Paste a message below and find out if it is spam.</p></div>",
    unsafe_allow_html=True,
)

input_sms = st.text_area("Your message", key="sms", height=150,
                         placeholder="Type or paste an SMS here...")
st.caption(f"{len(input_sms)} characters")

if "history" not in st.session_state:
    st.session_state.history = []

if st.button("🔍 Check message", type="primary", use_container_width=True):
    if not input_sms.strip():
        st.warning("Please enter a message first.")
    else:
        with st.spinner("Analyzing..."):
            transformed = transform_text(input_sms)
            prob = spam_probability(transformed)
            scores = word_scores(transformed)

        is_spam = prob >= threshold
        confidence = prob if is_spam else 1 - prob

        if is_spam:
            st.markdown(
                f'<div class="result spam"><h3>🚨 Spam detected</h3>'
                f"<p>This message looks like spam ({confidence:.0%} confident).</p></div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="result ham"><h3>✅ Looks safe</h3>'
                f"<p>This message does not look like spam ({confidence:.0%} confident).</p></div>",
                unsafe_allow_html=True,
            )

        st.write("**Spam probability**")
        st.progress(prob, text=f"{prob:.1%}")

        c1, c2, c3 = st.columns(3)
        c1.metric("Words", len(input_sms.split()))
        c2.metric("Links", len(re.findall(r"https?://|www\.", input_sms.lower())))
        c3.metric("Digits", sum(ch.isdigit() for ch in input_sms))

        with st.expander("Why this result? (words that influenced the model)"):
            spammy = [w for w, s in scores if s > 0][:8]
            safe = [w for w, s in scores if s < 0][-8:]
            if spammy:
                st.write("Words pointing to **spam**:")
                st.markdown("".join(f'<span class="chip chip-spam">{html.escape(w)}</span>' for w in spammy),
                            unsafe_allow_html=True)
            if safe:
                st.write("Words pointing to **not spam**:")
                st.markdown("".join(f'<span class="chip chip-ham">{html.escape(w)}</span>' for w in safe),
                            unsafe_allow_html=True)
            if not scores:
                st.write("No known words were found in this message.")
            st.caption("Words are shown in their stemmed form, for example 'claiming' becomes 'claim'.")

        st.session_state.history.insert(0, {
            "Message": input_sms[:60] + ("..." if len(input_sms) > 60 else ""),
            "Result": "Spam" if is_spam else "Not spam",
            "Spam probability": f"{prob:.1%}",
        })

if st.session_state.history:
    st.divider()
    left, right = st.columns([4, 1])
    left.subheader("Recent checks")
    if right.button("Clear"):
        st.session_state.history = []
        st.rerun()
    st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)

st.divider()
st.caption("Built with Streamlit and scikit-learn. This is a student project, so results may not always be correct.")