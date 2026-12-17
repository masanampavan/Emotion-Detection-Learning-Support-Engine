import re
import ssl

import nltk

from nltk.tokenize import word_tokenize
from services.keyword_boost import EMOTION_KEYWORDS, RELATIONSHIP_BETRAYAL_PATTERNS

try:
    ssl._create_default_https_context = ssl._create_unverified_context
except AttributeError:
    pass

for resource in ("punkt", "punkt_tab"):
    try:
        nltk.data.find(f"tokenizers/{resource}")
    except LookupError:
        try:
            nltk.download(resource, quiet=True)
        except Exception:
            pass


class TextPreprocessor:

    def __init__(self):

        self.skip_words = {
            "the",
            "a",
            "an"
        }

    def clean_text(self, text: str) -> str:

        text = str(text).lower()

        # Keep letters, spaces, apostrophes, ! and ?
        text = re.sub(r"[^a-zA-Z!?'\s]", " ", text)

        tokens = word_tokenize(text)

        tokens = [
            token
            for token in tokens
            if token not in self.skip_words
            and token.strip()
        ]

        cleaned = " ".join(tokens)

        cleaned = re.sub(r"\s+", " ", cleaned).strip()

        return cleaned

    def boost_relationship_emotion_scores(self, text, scores):

        boosted = dict(scores)
        lowered = str(text).lower()

        betrayal_hit = any(
            pattern in lowered
            for pattern_list in RELATIONSHIP_BETRAYAL_PATTERNS.values()
            for pattern in pattern_list
        )

        if betrayal_hit:
            for emotion, patterns in RELATIONSHIP_BETRAYAL_PATTERNS.items():
                if any(pattern in lowered for pattern in patterns):
                    boosted[emotion] = boosted.get(emotion, 0) + 20

            if "slept with" in lowered or "another guy" in lowered or "another girl" in lowered or "cheat" in lowered or "betray" in lowered:
                boosted["anger"] = boosted.get("anger", 0) + 18
                boosted["sadness"] = boosted.get("sadness", 0) + 14
                boosted["fear"] = boosted.get("fear", 0) + 8
                boosted["joy"] = max(0, boosted.get("joy", 0) - 12)
                boosted["love"] = max(0, boosted.get("love", 0) - 10)

        return boosted

    def keyword_scores(self, text):

        tokens = text.split()

        scores = {}

        for emotion, words in EMOTION_KEYWORDS.items():

            score = 0

            for word in words:

                if word in tokens:
                    score += 10

            scores[emotion] = score

        scores = self.boost_relationship_emotion_scores(text, scores)

        return scores