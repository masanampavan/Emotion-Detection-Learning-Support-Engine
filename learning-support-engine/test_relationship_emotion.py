from services.preprocessing import TextPreprocessor


preprocessor = TextPreprocessor()


def test_betrayal_phrase_prioritizes_negative_emotions():
    text = "my lover slept with another guy"
    scores = preprocessor.keyword_scores(text)

    assert scores["anger"] > 0
    assert scores["sadness"] > 0
    assert scores["anger"] >= scores["joy"]
    assert scores["sadness"] >= scores["joy"]
