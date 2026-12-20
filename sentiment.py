import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Small training data (you can add more lines later)
reviews = [
    "my son loves this toy, great quality",
    "amazing teddy bear, so soft and cute",
    "very good car toy, my kids enjoy it",
    "excellent lego set, worth the price",
    "beautiful doll, my daughter is very happy",
    "perfect gift, children love it",
    "fantastic toy, strong and fun",
    "love it, highly recommend",
    "terrible toy, broke after one day",
    "very bad quality, waste of money",
    "the doll is ugly and cheap",
    "disappointed, the car stopped working",
    "poor lego set, pieces are missing",
    "my child hated it, not good at all",
    "worst toy ever, do not buy",
    "awful quality and very expensive",
]
labels = [1] * 8 + [0] * 8   # 1 = positive, 0 = negative


def clean_text(text):
    text = text.lower()                       # make lowercase
    text = re.sub(r"[^a-z\s]", "", text)      # remove symbols and numbers
    text = re.sub(r"\s+", " ", text).strip()  # remove extra spaces
    return text


# Train the model once when the file loads
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform([clean_text(r) for r in reviews])
model = LogisticRegression()
model.fit(X, labels)


def predict_sentiment(text):
    cleaned = clean_text(text)
    X_new = vectorizer.transform([cleaned])
    prediction = model.predict(X_new)[0]
    confidence = model.predict_proba(X_new)[0][prediction]
    label = "Positive" if prediction == 1 else "Negative"
    return cleaned, label, confidence