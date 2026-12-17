import pickle
from pathlib import Path

import numpy as np
import tensorflow as tf

from tensorflow.keras.preprocessing.sequence import pad_sequences

from services.preprocessing import TextPreprocessor

MAX_LEN = 100
BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "models" / "bilstm"


class BiLSTMClassifier:

    def __init__(self):

        print("Loading BiLSTM Model...")

        self.model = tf.keras.models.load_model(
            str(MODEL_DIR / "bilstm_student_adaptive.keras"),
            compile=False
        )

        with open(MODEL_DIR / "tokenizer.pkl", "rb") as f:
            self.tokenizer = pickle.load(f)

        with open(MODEL_DIR / "label_encoder.pkl", "rb") as f:
            self.label_encoder = pickle.load(f)

        self.preprocessor = TextPreprocessor()

        print("BiLSTM Loaded Successfully")

    def predict(self, text):

        cleaned_text = self.preprocessor.clean_text(text)

        sequence = self.tokenizer.texts_to_sequences([cleaned_text])

        padded = pad_sequences(
            sequence,
            maxlen=MAX_LEN,
            padding="post",
            truncating="post"
        )

        probabilities = self.model.predict(
            padded,
            verbose=0
        )[0]

        predicted_index = np.argmax(probabilities)

        predicted_emotion = self.label_encoder.inverse_transform(
            [predicted_index]
        )[0]

        confidence = float(probabilities[predicted_index])

        scores = {}

        for i, emotion in enumerate(self.label_encoder.classes_):
            scores[emotion] = float(probabilities[i])

        adjusted_scores = self.preprocessor.boost_relationship_emotion_scores(
            cleaned_text,
            scores
        )

        adjusted_probabilities = np.array([
            adjusted_scores.get(emotion, 0.0)
            for emotion in self.label_encoder.classes_
        ], dtype=float)

        if adjusted_probabilities.sum() > 0:
            adjusted_probabilities = adjusted_probabilities / adjusted_probabilities.sum()
        else:
            adjusted_probabilities = probabilities

        predicted_index = int(np.argmax(adjusted_probabilities))
        predicted_emotion = self.label_encoder.inverse_transform([predicted_index])[0]
        confidence = float(adjusted_probabilities[predicted_index])

        return {

            "emotion": predicted_emotion,

            "confidence": confidence,

            "scores": adjusted_scores,

            "cleaned_text": cleaned_text

        }