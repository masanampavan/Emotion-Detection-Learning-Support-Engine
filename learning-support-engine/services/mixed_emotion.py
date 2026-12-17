class MixedEmotionDetector:

    def __init__(self, threshold=0.15):
        self.threshold = threshold

    @staticmethod
    def normalize_scores(scores):
        normalized = {emotion: float(score) for emotion, score in scores.items()}
        total = sum(normalized.values())

        if total <= 0:
            return normalized

        return {
            emotion: value / total
            for emotion, value in normalized.items()
        }

    def detect(self, prediction):

        scores = self.normalize_scores(prediction["scores"])

        primary_emotion = max(scores, key=scores.get)
        primary_confidence = scores.get(primary_emotion, 0.0)

        secondary_emotions = []

        for emotion, score in scores.items():

            if emotion == primary_emotion:
                continue

            if score >= self.threshold:

                secondary_emotions.append({

                    "emotion": emotion,

                    "confidence": float(score)

                })

        secondary_emotions.sort(

            key=lambda x: x["confidence"],

            reverse=True

        )

        return {

            "primary_emotion": primary_emotion,

            "primary_confidence": primary_confidence,

            "secondary_emotions": secondary_emotions,

            "scores": scores,

            "cleaned_text": prediction["cleaned_text"]

        }