import os
import pickle
from typing import List
from features import sentence_features

with open(os.path.join(os.path.dirname(__file__), "trained_model.pkl"), "rb") as f:
    VEC, MODEL = pickle.load(f)


def tag_language(tokens: List[str]) -> List[str]:
    if not tokens:
        return []
    X = VEC.transform(sentence_features(tokens))
    return [str(t) for t in MODEL.predict(X)]


if __name__ == "__main__":
    example_tokens = ["Love", "kita", "."]
    print("Tokens:", example_tokens)
    print("Tags:", tag_language(example_tokens))
