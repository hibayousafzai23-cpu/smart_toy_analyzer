import streamlit as st
from PIL import Image
from sentiment import predict_sentiment
from image_model import predict_toy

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
    .hero p {
        margin: 8px 0 0 0;
        font-size: 1rem;
        color: #6B7280;
    }
    .card {
        background: white;
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 18px 24px;
        margin-top: 16px;
        box-shadow: 0 1px 3px rgba(17, 24, 39, 0.05);
    }
    .card h4 {
        margin: 0 0 8px 0;
        font-size: 0.95rem;
        font-weight: 600;
        color: #111827;
    }
    .card ul { margin: 0; padding-left: 20px; color: #374151; }
    [data-testid="stMetric"] {
        background: white;
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 14px 18px;
    }
    .stButton > button {
        background: #4338CA;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 26px;
        font-weight: 600;
    }
    .stButton > button:hover { background: #3730A3; color: white; }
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

tab1, tab2 = st.tabs(["Toy Image Classifier", "Review Sentiment"])

with tab1:
    uploaded = st.file_uploader("Upload a toy photo", type=["jpg", "jpeg", "png"])

    if uploaded is not None:
        img = Image.open(uploaded)
        category, confidence = predict_toy(img)

        col1, col2 = st.columns([1, 1])
        with col1:
            st.image(img, caption="Uploaded toy", use_container_width=True)
        with col2:
            name = "Other" if category == "other" else category.replace("_", " ").title()
            st.metric("Predicted category", name)
            st.metric("Confidence", f"{confidence:.0%}")
            st.progress(float(confidence))

        if category == "other":
            st.info("This toy does not belong to the four main categories. Showing general suggestions instead.")

        items = "".join(f"<li>{toy}</li>" for toy in RECOMMENDATIONS[category])
        st.markdown(
            f'<div class="card"><h4>Similar toys you may like</h4><ul>{items}</ul></div>',
            unsafe_allow_html=True,
        )

with tab2:
    review = st.text_area("Customer review", placeholder="Paste a customer toy review here...")

    if st.button("Analyze Sentiment"):
        if review.strip() == "":
            st.warning("Please paste a review first.")
        else:
            cleaned, label, confidence = predict_sentiment(review)
            col1, col2 = st.columns(2)
            col1.metric("Sentiment", label)
            col2.metric("Confidence", f"{confidence:.0%}")
            st.progress(float(confidence))
            st.markdown(
                f'<div class="card"><h4>Cleaned text</h4>{cleaned}</div>',
                unsafe_allow_html=True,
            )

st.markdown(
    '<div class="footer-note">Image model: MLP neural network (scikit-learn) &nbsp;|&nbsp; '
    'Sentiment model: TF-IDF + Logistic Regression</div>',
    unsafe_allow_html=True,
)