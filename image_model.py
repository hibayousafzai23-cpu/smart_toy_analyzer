import numpy as np
import joblib
from PIL import Image

CATEGORIES = [
    "teddy_bear", "toy_car", "lego", "doll",
    "puzzle", "ball", "robot", "train", "dinosaur",
    "action_figure", "kitchen_set", "board_game",
    "musical_toy", "airplane", "other",
]
SIZE = (32, 32)


def preprocess(img):
    img = img.convert("RGB").resize(SIZE)
    return np.array(img).flatten() / 255.0


def predict_toy(img):
    model = joblib.load("toy_model.joblib")
    x = preprocess(img).reshape(1, -1)
    probs = model.predict_proba(x)[0]
    best = probs.argmax()
    return model.classes_[best], probs[best]