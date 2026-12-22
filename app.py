import joblib
import pandas as pd
import streamlit as st
from PIL import Image
from sentiment import predict_sentiment
from image_model import preprocess

st.set_page_config(page_title="Smart Toy Analyzer", page_icon="🧸", layout="centered")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"], .stApp {
        font-family: 'Inter', sans-serif !important;
    }
    .stApp { background: #F7F8FA; }
    #MainMenu, footer { visibility: hidden; }

    .hero {
        background: white;
        border: 1px solid #E5E7EB;
        border-left: 6px solid #4338CA;
        border-radius: 12px;
        padding: 28px 30px;
        margin-bottom: 26px;
    }
    .hero .label {
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 1.5px;
        color: #4338CA;
        margin-bottom: 6px;
    }
    .hero h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
        color: #111827;
        letter-spacing: -0.5px;
    }
    .hero p { margin: 8px 0 0 0; font-size: 1rem; color: #6B7280; }
    .card {
        background: white;
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 18px 24px;
        margin-top: 16px;
        box-shadow: 0 1px 3px rgba(17, 24, 39, 0.05);
    }
    .card h4 { margin: 0 0 8px 0; font-size: 0.95rem; font-weight: 600; color: #111827; }
    .card ul { margin: 0; padding-left: 20px; color: #374151; }
    [data-testid="stMetric"] {
        background: white;
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 14px 18px;
    }
    .stButton > button, .stDownloadButton > button {
        background: #4338CA;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 26px;
        font-weight: 600;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        background: #3730A3;
        color: white;
    }
    button[data-baseweb="tab"] { font-weight: 600; }
    [data-testid="stFileUploader"] section {
        border-radius: 12px;
        border: 1.5px dashed #9CA3AF;
        background: white;
    }
    textarea { border-radius: 8px !important; }
    .footer-note {
        margin-top: 40px;
        padding-top: 14px;
        border-top: 1px solid #E5E7EB;
        font-size: 0.8rem;
        color: #9CA3AF;
        text-align: center;
    }
    </style>
    <div class="hero">
        <div class="label">AI TOY ANALYSIS PLATFORM</div>
        <h1>Smart Toy Analyzer</h1>
        <p>Toy recognition from photos and customer review sentiment analysis.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

RECOMMENDATIONS = {
    "teddy_bear": ["Panda plush", "Bunny plush", "Soft elephant plush"],
    "toy_car": ["Remote control car", "Toy truck", "Racing car set"],
    "lego": ["Lego city set", "Building blocks", "Mini brick set"],
    "doll": ["Baby doll", "Doll house", "Fashion doll"],
    "other": ["Building blocks", "Puzzle set", "Soft plush toy", "Remote control car"],
}

SAMPLE_REVIEWS = {
    "Write my own": "",
    "Positive example": "My daughter loves this doll, so cute and well made!",
    "Negative example": "Terrible toy, it broke after one day.",
    "Mixed example": "The car looks nice but the quality is poor.",
}


@st.cache_resource
def load_model():
    return joblib.load("toy_model.joblib")


def classify(img):
    model = load_model()
    probs = model.predict_proba(preprocess(img).reshape(1, -1))[0]
    return dict(zip(model.classes_, probs))


def pretty(name):
    return "Other" if name == "other" else name.replace("_", " ").title()


# ---------- Sidebar ----------
with st.sidebar:
    st.header("Settings")
    min_conf = st.slider("Minimum confidence (%)", 0, 100, 50, 5)
    st.caption("If the model is less sure than this, it will say it is not sure.")
    st.divider()
    st.subheader("Categories")
    st.write("Teddy bear, Toy car, Lego, Doll, Other")

tab1, tab2, tab3 = st.tabs(["Toy Image Classifier", "Review Sentiment", "About Project"])

# ---------- Tab 1: image ----------
with tab1:
    mode = st.radio("Input method", ["Upload a photo", "Take a photo"], horizontal=True)
    if mode == "Upload a photo":
        file = st.file_uploader("Upload a toy photo", type=["jpg", "jpeg", "png"])
    else:
        file = st.camera_input("Take a photo of the toy")

    if file is not None:
        img = Image.open(file)
        scores = classify(img)
        category = max(scores, key=scores.get)
        confidence = float(scores[category])
        sure = confidence * 100 >= min_conf

        col1, col2 = st.columns(2)
        with col1:
            st.image(img, caption="Your toy", use_container_width=True)
        with col2:
            st.metric("Predicted category", pretty(category) if sure else "Not sure")
            st.metric("Confidence", f"{confidence:.0%}")
            st.progress(confidence)

        if not sure:
            st.warning("The model is not sure about this photo. Try a clearer picture or a plain background.")
            rec_key = "other"
        elif category == "other":
            st.info("This toy is not one of the four main categories. Showing general suggestions.")
            rec_key = "other"
        else:
            rec_key = category

        st.subheader("How sure is the model about each category?")
        chart = pd.DataFrame(
            {"Category": [pretty(k) for k in scores], "Probability": [float(v) for v in scores.values()]}
        ).set_index("Category")
        st.bar_chart(chart)

        items = "".join(f"<li>{toy}</li>" for toy in RECOMMENDATIONS[rec_key])
        st.markdown(
            f'<div class="card"><h4>Similar toys you may like</h4><ul>{items}</ul></div>',
            unsafe_allow_html=True,
        )

# ---------- Tab 2: sentiment ----------
with tab2:
    mode2 = st.radio("Mode", ["Single review", "Many reviews at once"], horizontal=True)

    if mode2 == "Single review":
        choice = st.selectbox("Try a sample review", list(SAMPLE_REVIEWS.keys()))
        review = st.text_area(
            "Customer review", value=SAMPLE_REVIEWS[choice], height=120,
            placeholder="Paste a customer toy review here...",
        )
        if st.button("Analyze Sentiment"):
            if review.strip() == "":
                st.warning("Please paste a review first.")
            else:
                cleaned, label, confidence = predict_sentiment(review)
                c1, c2 = st.columns(2)
                c1.metric("Sentiment", label)
                c2.metric("Confidence", f"{confidence:.0%}")
                st.progress(float(confidence))
                st.markdown(
                    f'<div class="card"><h4>Cleaned text</h4>{cleaned}</div>',
                    unsafe_allow_html=True,
                )
    else:
        many = st.text_area(
            "Paste reviews, one per line", height=200,
            placeholder="Great toy, my son loves it\nBroke after one day\nSoft and cute",
        )
        if st.button("Analyze All"):
            lines = [x.strip() for x in many.splitlines() if x.strip()]
            if not lines:
                st.warning("Please paste at least one review.")
            else:
                rows = []
                for text in lines:
                    cleaned, label, confidence = predict_sentiment(text)
                    rows.append({"Review": text, "Sentiment": label, "Confidence": f"{confidence:.0%}"})
                df = pd.DataFrame(rows)
                pos = int((df["Sentiment"] == "Positive").sum())
                neg = int((df["Sentiment"] == "Negative").sum())
                c1, c2, c3 = st.columns(3)
                c1.metric("Total reviews", len(df))
                c2.metric("Positive", pos)
                c3.metric("Negative", neg)
                st.dataframe(df, use_container_width=True)
                st.download_button(
                    "Download results (CSV)",
                    df.to_csv(index=False).encode("utf-8"),
                    "review_results.csv",
                    "text/csv",
                )

# ---------- Tab 3: about ----------
with tab3:
    st.subheader("About this project")
    st.write(
        "Smart Toy Analyzer is a Python and Streamlit web app with two parts: "
        "it recognises a toy from a photo and suggests similar toys, and it "
        "decides whether a customer review is positive or negative."
    )
    st.markdown("**How the image part works**")
    st.write(
        "The photo is resized to 32 x 32 pixels and turned into numbers between 0 and 1 "
        "(preprocessing). A small neural network (MLP from scikit-learn) then picks one of "
        "five groups: teddy bear, toy car, Lego, doll, or other."
    )
    st.markdown("**How the review part works**")
    st.write(
        "The text is cleaned (lowercase, symbols removed), converted to numbers with TF-IDF, "
        "and classified by logistic regression."
    )
    st.markdown("**Limitations**")
    st.write(
        "- The image model was trained on a small dataset of about 130 photos.\n"
        "- It only knows five groups, and high confidence does not always mean a correct answer.\n"
        "- The sentiment model learned from a small set of short example reviews."
    )

st.markdown(
    '<div class="footer-note">Image model: MLP neural network (scikit-learn) &nbsp;|&nbsp; '
    'Sentiment model: TF-IDF + Logistic Regression</div>',
    unsafe_allow_html=True,
)