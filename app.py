import streamlit as st
from PIL import Image
from sentiment import predict_sentiment
from image_model import predict_toy

st.set_page_config(page_title="Smart Toy Analyzer", page_icon="🍭", layout="centered")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@400;600&display=swap');

    html, body, [class*="css"], .stApp {
        font-family: 'Fredoka', sans-serif !important;
    }
    .stApp {
        background: linear-gradient(135deg, #FFD1E8 0%, #E3C8FF 50%, #C8F1FF 100%);
    }
    .bubble {
        position: fixed;
        bottom: -80px;
        border-radius: 50%;
        animation: floatUp 14s infinite ease-in;
        z-index: 0;
        border: 3px solid white;
    }
    .b1 { left: 8%;  width: 40px; height: 40px; background: #FF8FAB; animation-delay: 0s; }
    .b2 { left: 25%; width: 70px; height: 70px; background: #B79CFF; animation-delay: 3s; }
    .b3 { left: 50%; width: 30px; height: 30px; background: #7FD8FF; animation-delay: 6s; }
    .b4 { left: 70%; width: 60px; height: 60px; background: #FFD86B; animation-delay: 2s; }
    .b5 { left: 90%; width: 45px; height: 45px; background: #8EE3B0; animation-delay: 8s; }
    @keyframes floatUp {
        0%   { transform: translateY(0) rotate(0deg);        opacity: 0; }
        10%  { opacity: 0.85; }
        100% { transform: translateY(-110vh) rotate(360deg); opacity: 0; }
    }
    .hero {
        background: linear-gradient(90deg, #FF8FAB, #B79CFF, #7FD8FF);
        padding: 26px;
        border-radius: 40px;
        text-align: center;
        color: white;
        margin-bottom: 20px;
        border: 5px solid white;
        box-shadow: 0 8px 0 rgba(183, 156, 255, 0.5);
    }
    .hero h1 { margin: 0; font-size: 2.5rem; color: white; }
    .hero p { margin: 6px 0 0 0; font-size: 1.15rem; }
    .card {
        background: white;
        border: 4px solid #B79CFF;
        border-radius: 30px;
        padding: 16px 22px;
        margin-top: 12px;
        box-shadow: 0 6px 0 rgba(183, 156, 255, 0.6);
    }
    .stButton > button {
        background: #FF8FAB;
        color: white;
        border: 3px solid white;
        border-radius: 999px;
        padding: 10px 28px;
        font-size: 1.1rem;
        font-weight: 600;
        box-shadow: 0 5px 0 #D96A8C;
    }
    .stButton > button:hover { background: #FF6F9A; color: white; }
    button[data-baseweb="tab"] { font-size: 1.1rem; font-weight: 600; }
    [data-testid="stFileUploader"] section {
        border-radius: 25px;
        border: 3px dashed #B79CFF;
        background: rgba(255, 255, 255, 0.75);
    }
    textarea { border-radius: 20px !important; }
    </style>
    <div class="bubble b1"></div>
    <div class="bubble b2"></div>
    <div class="bubble b3"></div>
    <div class="bubble b4"></div>
    <div class="bubble b5"></div>
    <div class="hero">
        <h1>🍭 Smart Toy Analyzer 🍬</h1>
        <p>Sweet! Show me a toy or tell me a review. 🧁🍩</p>
    </div>
    """,
    unsafe_allow_html=True,
)

RECOMMENDATIONS = {
    "teddy_bear": ["🐼 Panda plush", "🐰 Bunny plush", "🐘 Soft elephant plush"],
    "toy_car": ["🏎️ Remote control car", "🚚 Toy truck", "🏁 Racing car set"],
    "lego": ["🏙️ Lego city set", "🧱 Building blocks", "🔧 Mini brick set"],
    "doll": ["👶 Baby doll", "🏠 Doll house", "👗 Fashion doll"],
    "other": ["🧱 Building blocks", "🧩 Puzzle set", "🧸 Soft plush toy", "🏎️ Remote control car"],
}

tab1, tab2 = st.tabs(["📸 Toy Image Classifier", "💬 Review Sentiment"])

with tab1:
    uploaded = st.file_uploader("Upload a toy photo 🎁", type=["jpg", "jpeg", "png"])

    if uploaded is not None:
        img = Image.open(uploaded)
        st.image(img, caption="Your toy", width=300)
        category, confidence = predict_toy(img)
        if category == "other":
            st.warning(f"🤔 This toy is not in my four categories ({confidence:.0%} sure). Here are some general toys you may like.")
        else:
            st.success(f"🎉 Detected: {category.replace('_', ' ')} ({confidence:.0%} confident)")
        items = "".join(f"<li>{toy}</li>" for toy in RECOMMENDATIONS[category])
        st.markdown(
            f'<div class="card"><b>Similar toys you may like:</b><ul>{items}</ul></div>',
            unsafe_allow_html=True,
        )

with tab2:
    review = st.text_area("Paste a customer toy review here ✏️")

    if st.button("✨ Analyze Sentiment"):
        if review.strip() == "":
            st.warning("Please paste a review first.")
        else:
            cleaned, label, confidence = predict_sentiment(review)
            st.write("**Cleaned text:**", cleaned)
            if label == "Positive":
                st.success(f"😄 Positive ({confidence:.0%} confident)")
            else:
                st.error(f"😞 Negative ({confidence:.0%} confident)")