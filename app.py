import streamlit as st
from PIL import Image
from sentiment import predict_sentiment
from image_model import predict_toy

st.set_page_config(page_title="Smart Toy Analyzer", page_icon="🧸", layout="centered")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

    html, body, [class*="css"], .stApp {
        font-family: 'Inter', sans-serif !important;
    }
    .stApp {
        background: #F4F6FB;
    }
    .hero {
        background: linear-gradient(120deg, #1F3A5F, #3C6CB0);
        padding: 34px 28px;
        border-radius: 16px;
        color: white;
        margin-bottom: 24px;
    }
    .hero h1 {
        margin: 0;
        font-size: 2.1rem;
        font-weight: 700;
        color: white;
        letter-spacing: -0.5px;
    }
    .hero p {
        margin: 8px 0 0 0;
        font-size: 1rem;
        color: #D6E2F5;
    }
    .card {
        background: white;
        border: 1px solid #E1E6F0;
        border-radius: 12px;
        padding: 16px 22px;
        margin-top: 14px;
        box-shadow: 0 2px 8px rgba(31, 58, 95, 0.06);
    }
    .card ul { margin: 8px 0 0 0; }
    .stButton > button {
        background: #1F3A5F;
        color: white;
        border: none;
        border-radius: 10px;
        padding: 10px 24px;
        font-weight: 600;
    }
    .stButton > button:hover { background: #3C6CB0; color: white; }
    button[data-baseweb="tab"] { font-weight: 600; }
    [data-testid="stFileUploader"] section {
        border-radius: 12px;
        border: 1.5px dashed #3C6CB0;
        background: white;
    }
    textarea { border-radius: 10px !important; }
    </style>
    <div class="hero">
        <h1>Smart Toy Analyzer</h1>
        <p>AI-powered toy recognition and customer review sentiment analysis</p>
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
        st.image(img, caption="Uploaded toy", width=300)
        category, confidence = predict_toy(img)
        if category == "other":
            st.warning(f"This toy is not in the four main categories ({confidence:.0%} sure). Here are some general toys you may like.")
        else:
            st.success(f"Detected: {category.replace('_', ' ')} ({confidence:.0%} confident)")
        items = "".join(f"<li>{toy}</li>" for toy in RECOMMENDATIONS[category])
        st.markdown(
            f'<div class="card"><b>Similar toys you may like</b><ul>{items}</ul></div>',
            unsafe_allow_html=True,
        )

with tab2:
    review = st.text_area("Paste a customer toy review here")

    if st.button("Analyze Sentiment"):
        if review.strip() == "":
            st.warning("Please paste a review first.")
        else:
            cleaned, label, confidence = predict_sentiment(review)
            st.write("**Cleaned text:**", cleaned)
            if label == "Positive":
                st.success(f"Positive ({confidence:.0%} confident)")
            else:
                st.error(f"Negative ({confidence:.0%} confident)")