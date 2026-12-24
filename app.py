import joblib
import pandas as pd
import streamlit as st
from PIL import Image
from sentiment import predict_sentiment
from image_model import preprocess, CATEGORIES

st.set_page_config(page_title="Smart Toy Analyzer", page_icon="🧸", layout="wide")

N_CATEGORIES = len(CATEGORIES)

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Jost:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Jost', sans-serif !important; }
.stApp { background: #FFFFFF; }
#MainMenu, footer { visibility: hidden; }
.block-container { max-width: 1100px; padding-top: 1.5rem; }

.topbar {
    display: flex; justify-content: space-between; align-items: center;
    flex-wrap: wrap; gap: 8px; padding: 6px 4px 18px 4px;
}
.brand { font-size: 1.5rem; font-weight: 700; color: #1E1E1E; letter-spacing: 0.5px; }
.brand span { color: #E8503A; }
.topbar .tag { font-size: 0.85rem; color: #6B7280; letter-spacing: 1px; text-transform: uppercase; }

.hero {
    background: #F7D9DE; border-radius: 14px; padding: 44px 48px;
    display: flex; align-items: center; justify-content: space-between;
    flex-wrap: wrap; gap: 24px;
}
.hero-art { font-size: 7rem; line-height: 1; }
.hero-text { max-width: 520px; }
.eyebrow { font-size: 0.75rem; font-weight: 600; letter-spacing: 3px; text-transform: uppercase; color: #6B7280; }
.hero h1 { margin: 10px 0 12px 0; font-size: 3rem; font-weight: 700; line-height: 1.1; color: #1E1E1E; }
.hero p { margin: 0 0 18px 0; font-size: 1.05rem; color: #4B5563; }
.pill {
    display: inline-block; border: 1.5px solid #1E1E1E; border-radius: 4px;
    padding: 8px 22px; font-size: 0.8rem; font-weight: 600; letter-spacing: 2px;
}

.promos { display: flex; gap: 20px; margin: 24px 0 8px 0; flex-wrap: wrap; }
.promo { flex: 1; min-width: 260px; border-radius: 12px; padding: 30px 32px; color: white; }
.promo .eyebrow { color: rgba(255,255,255,0.85); }
.promo h3 { margin: 8px 0 8px 0; font-size: 1.7rem; font-weight: 600; color: white; }
.promo p { margin: 0; font-size: 1rem; color: rgba(255,255,255,0.95); }
.promo.pink { background: #EF7C97; }
.promo.teal { background: #4FB0C0; }

.section-title {
    text-align: center; font-size: 1.05rem; font-weight: 600; letter-spacing: 2.5px;
    text-transform: uppercase; margin: 36px 0 6px 0; color: #1E1E1E;
}
.section-title::after {
    content: ""; display: block; width: 44px; height: 3px; background: #E8A33D; margin: 8px auto 0 auto;
}
.section-sub { text-align: center; color: #6B7280; font-size: 0.9rem; margin-bottom: 18px; }

div[data-baseweb="tab-list"] { justify-content: center; gap: 28px; }
button[data-baseweb="tab"] { font-weight: 600; letter-spacing: 0.5px; }

.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 16px; margin-top: 8px; }
.tile { background: #F3F4F6; border-radius: 10px; padding: 28px 10px 16px 10px; text-align: center; }
.tile-emoji { font-size: 3.2rem; line-height: 1.1; }
.tile-name { font-weight: 600; font-size: 0.95rem; margin-top: 10px; color: #1E1E1E; }
.tile-tag { font-size: 0.75rem; font-weight: 600; letter-spacing: 1.5px; color: #E8A33D; margin-top: 4px; }

[data-testid="stMetric"] { background: white; border: 1px solid #ECEEF1; border-radius: 10px; padding: 14px 18px; }
.stButton > button, .stDownloadButton > button {
    background: #1E1E1E; color: white; border: none; border-radius: 4px;
    padding: 10px 28px; font-weight: 600; letter-spacing: 1.5px; text-transform: uppercase; font-size: 0.85rem;
}
.stButton > button:hover, .stDownloadButton > button:hover { background: #E8503A; color: white; }
[data-testid="stFileUploader"] section { border-radius: 10px; border: 1.5px dashed #C7CCD4; background: #FAFAFB; }
textarea { border-radius: 8px !important; }
.card { background: white; border: 1px solid #ECEEF1; border-radius: 10px; padding: 16px 22px; margin-top: 14px; }
.card h4 { margin: 0 0 6px 0; font-size: 0.95rem; font-weight: 600; }

.features {
    background: #EAF2FB; border-radius: 14px; padding: 34px 36px; margin-top: 44px;
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 24px;
}
.feature .f-icon { font-size: 1.8rem; }
.feature h5 { margin: 6px 0 4px 0; font-size: 1.05rem; font-weight: 600; color: #1F3A8A; }
.feature p { margin: 0; font-size: 0.9rem; color: #6B7280; }
.footer-note {
    margin-top: 28px; padding-top: 14px; border-top: 1px solid #ECEEF1;
    font-size: 0.8rem; color: #9CA3AF; text-align: center;
}
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)

HEADER = """<div class="topbar"><div class="brand">Smart <span>Toy</span> Analyzer</div><div class="tag">Smart picks for happy playtime</div></div>
<div class="hero"><div class="hero-text"><div class="eyebrow">AI Toy Analysis</div><h1>Discover Any Toy<br>in Seconds</h1><p>Upload a photo to identify the toy and find similar ones, or paste a customer review to see how people really feel.</p><div class="pill">TRY IT BELOW</div></div><div class="hero-art">🧸🎁</div></div>
<div class="promos"><div class="promo pink"><div class="eyebrow">Toy recognition</div><h3>Identify a Toy</h3><p>Photo in, category and similar toys out.</p></div><div class="promo teal"><div class="eyebrow">Review insights</div><h3>Read the Reviews</h3><p>See if customers are happy or not, one review or many.</p></div></div>
<div class="section-title">Try it now</div>
<div class="section-sub">Choose a tool below</div>"""
st.markdown(HEADER, unsafe_allow_html=True)

RECOMMENDATIONS = {
    "teddy_bear": [("🐼", "Panda plush"), ("🐰", "Bunny plush"), ("🐘", "Soft elephant plush")],
    "toy_car": [("🏎️", "Remote control car"), ("🚚", "Toy truck"), ("🏁", "Racing car set")],
    "lego": [("🏙️", "Lego city set"), ("🧱", "Building blocks"), ("🔧", "Mini brick set")],
    "doll": [("👶", "Baby doll"), ("🏠", "Doll house"), ("👗", "Fashion doll")],
    "puzzle": [("🧩", "Jigsaw puzzle"), ("🎲", "Rubik's cube"), ("🧠", "Brain teaser set")],
    "ball": [("⚽", "Football"), ("🏀", "Basketball"), ("🎾", "Bouncy ball set")],
    "robot": [("🤖", "Transforming robot"), ("🔋", "Remote control robot"), ("🛠️", "Build-a-robot kit")],
    "train": [("🚂", "Toy train set"), ("🛤️", "Train track set"), ("🚃", "Wooden train")],
    "dinosaur": [("🦖", "T-Rex figure"), ("🦕", "Dinosaur playset"), ("🥚", "Dino egg kit")],
    "action_figure": [("🦸", "Superhero figure"), ("🥷", "Ninja figure"), ("🛡️", "Knight set")],
    "kitchen_set": [("🍳", "Toy kitchen set"), ("🥕", "Play food set"), ("☕", "Tea party set")],
    "board_game": [("🎲", "Ludo"), ("🃏", "Card game"), ("♟️", "Family board game")],
    "musical_toy": [("🥁", "Toy drum"), ("🎹", "Toy piano"), ("🎸", "Toy guitar")],
    "airplane": [("✈️", "Toy airplane"), ("🚁", "Toy helicopter"), ("🚀", "Toy rocket")],
    "other": [("🧱", "Building blocks"), ("🧩", "Puzzle set"), ("🧸", "Soft plush toy"), ("🏎️", "Remote control car")],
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


def tiles(items):
    html = "".join(
        f'<div class="tile"><div class="tile-emoji">{e}</div>'
        f'<div class="tile-name">{n}</div><div class="tile-tag">SIMILAR PICK</div></div>'
        for e, n in items
    )
    return f'<div class="tiles">{html}</div>'


# ---------- Sidebar ----------
with st.sidebar:
    st.header("Settings")
    min_conf = st.slider("Minimum confidence (%)", 0, 100, 50, 5)
    st.caption("If the model is less sure than this, it will say it is not sure.")
    st.divider()
    st.subheader(f"{N_CATEGORIES} categories")
    st.write(", ".join(pretty(c) for c in CATEGORIES))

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
            st.info("This toy does not match any of the main categories. Showing general suggestions.")
            rec_key = "other"
        else:
            rec_key = category

        st.markdown('<div class="section-title">Similar toys you may like</div>', unsafe_allow_html=True)
        st.markdown(tiles(RECOMMENDATIONS[rec_key]), unsafe_allow_html=True)

        st.markdown('<div class="section-title">Model confidence by category</div>', unsafe_allow_html=True)
        chart = pd.DataFrame(
            {"Category": [pretty(k) for k in scores], "Probability": [float(v) for v in scores.values()]}
        ).set_index("Category")
        st.bar_chart(chart)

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
        f"(preprocessing). A small neural network (MLP from scikit-learn) then picks one of "
        f"{N_CATEGORIES} groups: " + ", ".join(pretty(c).lower() for c in CATEGORIES) + "."
    )
    st.markdown("**How the review part works**")
    st.write(
        "The text is cleaned (lowercase, symbols removed), converted to numbers with TF-IDF, "
        "and classified by logistic regression."
    )
    st.markdown("**Limitations**")
    st.write(
        "- The image model was trained on a small dataset of toy photos, roughly 20 per category.\n"
        f"- It only knows {N_CATEGORIES} groups, and high confidence does not always mean a correct answer.\n"
        "- The sentiment model learned from a small set of short example reviews."
    )

FEATURES = f"""<div class="features">
<div class="feature"><div class="f-icon">⚡</div><h5>Instant Results</h5><p>Get a prediction as soon as you upload a photo.</p></div>
<div class="feature"><div class="f-icon">🗂️</div><h5>{N_CATEGORIES} Categories</h5><p>Teddy bears, cars, Lego, dolls, puzzles, robots and more.</p></div>
<div class="feature"><div class="f-icon">💬</div><h5>Review Insights</h5><p>Positive or negative, for one review or many.</p></div>
<div class="feature"><div class="f-icon">🧸</div><h5>Similar Toys</h5><p>Suggestions based on what the model sees.</p></div>
</div>"""
st.markdown(FEATURES, unsafe_allow_html=True)

st.markdown(
    '<div class="footer-note">Image model: MLP neural network (scikit-learn) &nbsp;|&nbsp; '
    'Sentiment model: TF-IDF + Logistic Regression</div>',
    unsafe_allow_html=True,
)