
import re
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS

st.set_page_config(page_title="OpinionLens | Customer Sentiment", page_icon="📊", layout="wide")

ORDER = ["Positive", "Neutral", "Negative"]
COLORS = {"Positive": "#1e9e5a", "Neutral": "#e0a100", "Negative": "#d64545"}
ICON = {"Positive": "🟢", "Neutral": "🟡", "Negative": "🔴"}
PAGES = ["Overview", "Single Review", "Bulk Analysis"]

# ====================== STYLE ======================
st.markdown("""
<style>
.stApp {background: #f4f7fb;}
[data-testid="stSidebar"] {background: #0b1f3a;}
[data-testid="stSidebar"] * {color: #e8eef7 !important;}
.hero {background: linear-gradient(135deg, #0b1f3a 0%, #14407a 100%); padding: 40px 44px;
       border-radius: 18px; margin-bottom: 26px;}
.hero .tag {color: #7fb2ff; font-size: 0.8rem; font-weight: 700; letter-spacing: 2px;}
.hero h1 {color: #ffffff; font-size: 2.5rem; margin: 10px 0 8px 0;}
.hero p {color: #cfe0f5; font-size: 1.05rem; margin: 0;}
.card {background: #ffffff; border: 1px solid #e3e8ef; border-radius: 14px; padding: 22px 24px;
       box-shadow: 0 2px 8px rgba(15, 35, 70, 0.06); min-height: 150px;}
.card h3 {margin: 6px 0 8px 0; color: #0b1f3a; font-size: 1.25rem;}
.card p {color: #5b6b82; margin: 0; font-size: 0.95rem;}
.card .step {color: #1a73e8; font-weight: 700; letter-spacing: 1px;}
.section {color: #0b1f3a; font-size: 1.4rem; font-weight: 700; margin: 8px 0 4px 0;}
.sub {color: #5b6b82; margin-bottom: 14px;}
.kpi {background: #ffffff; border: 1px solid #e3e8ef; border-radius: 14px; padding: 16px 20px;
      box-shadow: 0 2px 8px rgba(15, 35, 70, 0.06);}
.kpi .label {color: #5b6b82; font-size: 0.85rem; font-weight: 600;}
.kpi .value {color: #0b1f3a; font-size: 2rem; font-weight: 800; line-height: 1.2;}
.kpi .note {color: #7b8aa0; font-size: 0.8rem;}
.result {border-radius: 16px; padding: 26px; text-align: center; color: #ffffff;}
.result .small {font-size: 0.9rem; opacity: 0.9; letter-spacing: 1px;}
.result .big {font-size: 2.4rem; font-weight: 800; margin: 4px 0;}
.footer {color: #7b8aa0; text-align: center; font-size: 0.85rem; margin-top: 40px;}
div.stButton > button {width: 100%; border-radius: 10px; font-weight: 600;}
</style>
""", unsafe_allow_html=True)

# ====================== MODEL + TEXT CLEANING ======================
@st.cache_resource
def load_files():
    return (joblib.load("sentiment_model.pkl"), joblib.load("tfidf_vectorizer.pkl"),
            joblib.load("label_encoder.pkl"))

model, tfidf, le = load_files()

MODEL_NAMES = {"LogisticRegression": "Logistic Regression", "LinearSVC": "Linear SVM",
               "CalibratedClassifierCV": "Calibrated Linear SVM", "MultinomialNB": "Naive Bayes",
               "RandomForestClassifier": "Random Forest", "GradientBoostingClassifier": "Gradient Boosting"}
MODEL_NAME = MODEL_NAMES.get(type(model).__name__, type(model).__name__)

@st.cache_resource
def load_lemmatizer():
    try:
        import nltk
        from nltk.stem import WordNetLemmatizer
        lem = WordNetLemmatizer()
        try:
            lem.lemmatize("tests")
        except LookupError:
            nltk.download("wordnet", quiet=True)
            lem.lemmatize("tests")
        return lem
    except Exception:
        return None

lemmatizer = load_lemmatizer()

negations = {"not", "no", "nor", "never", "nothing", "none", "cannot", "neither", "nobody", "nowhere"}
stop_words = (set(ENGLISH_STOP_WORDS) - negations) | {"phone", "mobile", "samsung", "amazon"}

def preprocess(text):
    text = re.sub(r"http\S+|www\S+", " ", str(text).lower())
    text = re.sub(r"n't", " not", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    words = [w for w in text.split() if w not in stop_words and len(w) > 1]
    if lemmatizer:
        words = [lemmatizer.lemmatize(w) for w in words]
    return " ".join(words)

def score(vec):
    """Probability-like scores for every class (works for any saved model)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(vec)
    d = model.decision_function(vec)
    e = np.exp(d - d.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def predict_many(texts):
    cleaned = [preprocess(t) for t in texts]
    vec = tfidf.transform(cleaned)
    labels = list(le.inverse_transform(model.predict(vec)))
    conf = score(vec).max(axis=1)
    labels = [l if c.strip() else "Unknown" for l, c in zip(labels, cleaned)]
    return labels, cleaned, conf

# ====================== CHARTS ======================
def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

def bar_pie_chart(counts):
    fig = Figure(figsize=(11, 4))
    ax1, ax2 = fig.subplots(1, 2)
    ax1.bar(ORDER, [counts[o] for o in ORDER], color=[COLORS[o] for o in ORDER])
    for i, o in enumerate(ORDER):
        ax1.text(i, counts[o], str(int(counts[o])), ha="center", va="bottom")
    ax1.set_title("Number of reviews")
    style_axes(ax1)
    ax2.pie([counts[o] for o in ORDER], labels=ORDER, autopct="%1.1f%%", startangle=90,
            colors=[COLORS[o] for o in ORDER])
    ax2.set_title("Sentiment share")
    fig.tight_layout()
    return fig

def vs_rating_chart(pred_counts, act_counts):
    fig = Figure(figsize=(7, 4))
    ax = fig.subplots()
    x = np.arange(len(ORDER))
    ax.bar(x - 0.2, [act_counts[o] for o in ORDER], width=0.4, label="From star rating", color="#3b82f6")
    ax.bar(x + 0.2, [pred_counts[o] for o in ORDER], width=0.4, label="Predicted by model", color="#8b5cf6")
    ax.set_xticks(x)
    ax.set_xticklabels(ORDER)
    ax.set_title("Star-rating sentiment vs model prediction")
    ax.legend()
    style_axes(ax)
    fig.tight_layout()
    return fig

def top_words_chart(cleaned_texts, labels):
    fig = Figure(figsize=(11, 4))
    axes = fig.subplots(1, 2)
    for ax, sent in zip(axes, ["Positive", "Negative"]):
        texts = [t for t, l in zip(cleaned_texts, labels) if l == sent]
        if not texts:
            ax.set_title(f"No {sent} reviews")
            continue
        cv = CountVectorizer(stop_words=["not", "no"])
        X = cv.fit_transform(texts)
        freq = X.sum(axis=0).A1
        top = sorted(zip(cv.get_feature_names_out(), freq), key=lambda p: p[1], reverse=True)[:10][::-1]
        ax.barh([w for w, _ in top], [int(f) for _, f in top], color=COLORS[sent])
        ax.set_title(f"Most used words - {sent} reviews")
        style_axes(ax)
    fig.tight_layout()
    return fig

def prob_chart(probs):
    fig = Figure(figsize=(6, 2.6))
    ax = fig.subplots()
    vals = [probs[o] * 100 for o in ORDER]
    ax.barh(ORDER[::-1], vals[::-1], color=[COLORS[o] for o in ORDER[::-1]])
    for i, v in enumerate(vals[::-1]):
        ax.text(v + 1, i, f"{v:.1f}%", va="center")
    ax.set_xlim(0, 115)
    ax.set_title("Sentiment probability distribution")
    style_axes(ax)
    fig.tight_layout()
    return fig

def kpi(label, value, note, color):
    return (f'<div class="kpi" style="border-top: 4px solid {color};"><div class="label">{label}</div>'
            f'<div class="value">{value}</div><div class="note">{note}</div></div>')

# ====================== NAVIGATION ======================
if "page" not in st.session_state:
    st.session_state["page"] = "Overview"

def go(page):
    st.session_state["page"] = page

with st.sidebar:
    st.markdown("## 📊 OpinionLens")
    st.caption("Customer Sentiment Intelligence")
    st.markdown("---")
    st.markdown("**NAVIGATION**")
    st.radio("Navigation", PAGES, key="page", label_visibility="collapsed")
    st.markdown("---")
    st.markdown("**MODEL INFORMATION**")
    st.write(f"• {MODEL_NAME}")
    st.write("• TF-IDF feature extraction")
    st.write("• Three sentiment classes")
    st.markdown("---")
    st.caption("P728 · NLP Sentiment Analysis")

# ====================== PAGE 1: OVERVIEW ======================
def page_overview():
    st.markdown("""<div class="hero"><div class="tag">AI-POWERED CUSTOMER INTELLIGENCE</div>
        <h1>Understand what your customers feel.</h1>
        <p>Turn customer reviews into clear, actionable sentiment insights.</p></div>""",
                unsafe_allow_html=True)
    st.markdown('<div class="section">Your sentiment workspace</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub">Analyse one review or upload a whole dataset to discover sentiment patterns.</div>',
                unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""<div class="card"><div style="font-size:1.8rem">📝</div><h3>Single review analysis</h3>
            <p>Predict Positive, Neutral or Negative sentiment and see the probability of each class.</p></div>""",
                    unsafe_allow_html=True)
        st.button("Analyse a review →", on_click=go, args=("Single Review",), key="b1")
    with c2:
        st.markdown("""<div class="card"><div style="font-size:1.8rem">📂</div><h3>Bulk review analysis</h3>
            <p>Upload a CSV or Excel file, explore sentiment trends and download the predictions.</p></div>""",
                    unsafe_allow_html=True)
        st.button("Analyse a dataset →", on_click=go, args=("Bulk Analysis",), key="b2")

    st.markdown('<div class="section" style="margin-top:28px">How OpinionLens works</div>', unsafe_allow_html=True)
    s1, s2, s3 = st.columns(3)
    steps = [("01", "Input reviews", "Type a review or upload a CSV / Excel file."),
             ("02", "AI prediction", f"The trained {MODEL_NAME} model analyses every review."),
             ("03", "Explore insights", "See sentiment counts, charts, top words and download reports.")]
    for col, (n, t, d) in zip([s1, s2, s3], steps):
        col.markdown(f'<div class="card"><div class="step">{n}</div><h3>{t}</h3><p>{d}</p></div>',
                     unsafe_allow_html=True)
    st.markdown('<div class="footer">OpinionLens · P728 NLP Sentiment Analysis · TF-IDF + '
                f'{MODEL_NAME}<br>Probability values are model estimates and do not guarantee correctness.</div>',
                unsafe_allow_html=True)

# ====================== PAGE 2: SINGLE REVIEW ======================
def set_example(text):
    st.session_state["review_text"] = text

def page_single():
    st.markdown('<div class="section">Single review analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub">Type a mobile phone review and see the predicted sentiment.</div>',
                unsafe_allow_html=True)
    st.session_state.setdefault("review_text", "")
    examples = {"Try a positive review": "Battery life is amazing and the display is superb",
                "Try a negative review": "Worst phone ever, camera is poor and it hangs all the time",
                "Try a neutral review": "Phone is okay, nothing special for this price"}
    cols = st.columns(3)
    for col, (name, text) in zip(cols, examples.items()):
        col.button(name, on_click=set_example, args=(text,), key=name)

    review = st.text_area("Review text", key="review_text", height=130,
                          placeholder="Example: Good phone but battery drains fast")
    if st.button("Analyse sentiment", type="primary", key="analyse_single"):
        cleaned = preprocess(review)
        if cleaned.strip() == "":
            st.warning("Please type a review first.")
            return
        vec = tfidf.transform([cleaned])
        label = le.inverse_transform(model.predict(vec))[0]
        probs = dict(zip(le.classes_, score(vec)[0]))
        left, right = st.columns([1, 1.4])
        left.markdown(f'<div class="result" style="background:{COLORS[label]}">'
                      f'<div class="small">PREDICTED SENTIMENT</div>'
                      f'<div class="big">{ICON[label]} {label}</div>'
                      f'<div class="small">Confidence {probs[label]*100:.1f}%</div></div>',
                      unsafe_allow_html=True)
        right.pyplot(prob_chart(probs))
        if probs[label] < 0.5:
            st.info("Low confidence: this review may contain mixed opinions.")

# ====================== PAGE 3: BULK ANALYSIS ======================
def page_bulk():
    st.markdown('<div class="section">Bulk review analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub">Upload a CSV or Excel file that has a review text column.</div>',
                unsafe_allow_html=True)
    file = st.file_uploader("Upload dataset", type=["xlsx", "xls", "csv"])
    if file is None:
        return
    data = pd.read_csv(file) if file.name.lower().endswith(".csv") else pd.read_excel(file)
    st.markdown(f"**{len(data):,} rows** and **{len(data.columns)} columns** loaded.")
    st.dataframe(data.head())

    cols = list(data.columns)
    col = st.selectbox("Which column has the review text?", cols, index=cols.index("body") if "body" in cols else 0)
    use_title = False
    if "title" in cols and col != "title":
        use_title = st.checkbox("Also use the 'title' column", value=True)

    if st.button("Analyse dataset", type="primary", key="analyse_bulk"):
        texts = data[col].astype(str)
        if use_title:
            texts = data["title"].astype(str) + " " + texts
        with st.spinner("Analysing reviews..."):
            labels, cleaned, conf = predict_many(texts)
            result = data.copy()
            result["predicted_sentiment"] = labels
            result["confidence_%"] = (conf * 100).round(1)
        st.session_state["bulk"] = {"file": file.name, "result": result, "cleaned": cleaned}

    bulk = st.session_state.get("bulk")
    if not bulk or bulk["file"] != file.name:
        return
    result, cleaned = bulk["result"], bulk["cleaned"]
    counts = result["predicted_sentiment"].value_counts().reindex(ORDER).fillna(0).astype(int)
    total = int(counts.sum())
    pct = {o: (100 * counts[o] / total if total else 0) for o in ORDER}

    st.markdown('<div class="section" style="margin-top:20px">Sentiment summary</div>', unsafe_allow_html=True)
    k = st.columns(4)
    k[0].markdown(kpi("Total reviews", f"{len(result):,}", "analysed", "#3b82f6"), unsafe_allow_html=True)
    for c, o in zip(k[1:], ORDER):
        c.markdown(kpi(f"{ICON[o]} {o}", f"{int(counts[o]):,}", f"{pct[o]:.1f}% of reviews", COLORS[o]),
                   unsafe_allow_html=True)
    top = max(ORDER, key=lambda o: counts[o])
    st.info(f"Most reviews are **{top}** ({pct[top]:.1f}%). "
            f"Negative reviews are {pct['Negative']:.1f}% of the total.")

    st.markdown('<div class="section">Charts</div>', unsafe_allow_html=True)
    st.pyplot(bar_pie_chart(counts))
    if "rating" in result.columns:
        actual = pd.to_numeric(result["rating"], errors="coerce").dropna()
        actual = actual.apply(lambda r: "Negative" if r <= 2 else "Neutral" if r == 3 else "Positive")
        act_counts = actual.value_counts().reindex(ORDER).fillna(0).astype(int)
        same = (result.loc[actual.index, "predicted_sentiment"] == actual).mean() * 100
        a, b = st.columns([1.2, 1])
        a.pyplot(vs_rating_chart(counts, act_counts))
        b.markdown(kpi("Agreement with star ratings", f"{same:.1f}%",
                       "Most of these reviews were also used for training, so new data will score lower.",
                       "#8b5cf6"), unsafe_allow_html=True)
    st.pyplot(top_words_chart(cleaned, list(result["predicted_sentiment"])))

    unknown = int((result["predicted_sentiment"] == "Unknown").sum())
    if unknown:
        st.caption(f"{unknown} reviews were empty after cleaning and are marked 'Unknown'.")

    st.markdown('<div class="section">Detailed results</div>', unsafe_allow_html=True)
    choice = st.selectbox("Filter by sentiment", ["All"] + ORDER)
    shown = result if choice == "All" else result[result["predicted_sentiment"] == choice]
    st.dataframe(shown)
    st.download_button("Download prediction report (CSV)", result.to_csv(index=False).encode("utf-8"),
                       file_name="sentiment_report.csv", mime="text/csv")

# ====================== ROUTER ======================
{"Overview": page_overview, "Single Review": page_single, "Bulk Analysis": page_bulk}[st.session_state["page"]]()
