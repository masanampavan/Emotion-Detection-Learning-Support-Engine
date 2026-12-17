from pathlib import Path

import torch
import numpy as np

from transformers import BertTokenizer
from transformers import BertForSequenceClassification

from services.preprocessing import TextPreprocessor
from services.keyword_boost import EMOTION_KEYWORDS


BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "models" / "bert" / "base"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class BERTClassifier:

    def __init__(self):

        print("Loading BERT Model...")

        self.tokenizer = BertTokenizer.from_pretrained(
            str(MODEL_DIR)
        )

        self.model = BertForSequenceClassification.from_pretrained(
            str(MODEL_DIR)
        )

        self.model.to(DEVICE)

        self.model.eval()

        self.preprocessor = TextPreprocessor()

        self.labels = [
            "sadness",
            "joy",
            "love",
            "anger",
            "fear",
            "surprise"
        ]

        print("BERT Loaded Successfully")

    def keyword_adjustment(self, text, probabilities):

        tokens = text.split()

        baseline = dict(zip(self.labels, probabilities))
        adjusted = self.preprocessor.boost_relationship_emotion_scores(text, baseline)

        for emotion, words in EMOTION_KEYWORDS.items():

            if emotion not in self.labels:
                continue

            index = self.labels.index(emotion)

            for word in words:

                if word in tokens:
                    adjusted[emotion] += 0.10

        probabilities = np.array([
            adjusted.get(label, 0.0) for label in self.labels
        ], dtype=float)

        if probabilities.sum() > 0:
            probabilities = probabilities / probabilities.sum()

        return probabilities

    def predict(self, text):

        cleaned = self.preprocessor.clean_text(text)

        encoded = self.tokenizer(
            cleaned,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        )

        encoded = {
            key: value.to(DEVICE)
            for key, value in encoded.items()
        }

        with torch.no_grad():

            outputs = self.model(**encoded)

            logits = outputs.logits

            probabilities = torch.softmax(
                logits,
                dim=1
            ).cpu().numpy()[0]

        probabilities = self.keyword_adjustment(
            cleaned,
            probabilities
        )

        prediction = np.argmax(probabilities)

        emotion = self.labels[prediction]

        confidence = float(probabilities[prediction])

        scores = {}

        for i, label in enumerate(self.labels):
            scores[label] = float(probabilities[i])

        return {

            "emotion": emotion,

            "confidence": confidence,

            "scores": scores,

            "cleaned_text": cleaned

        }