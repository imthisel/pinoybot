# PinoyBot

A word-level language identifier for Filipino-English code-switched text. Each token is tagged `ENG` (English), `FIL` (Filipino) or `OTH` (names, abbreviations, numbers, punctuation).

```
['Love', 'kita', '.']  ->  ['ENG', 'FIL', 'OTH']
```

## How it works

- **Features:** 31 hand-crafted features per token, covering affixes, infixes, reduplication, letter patterns, casing and neighboring tokens. No dictionary lookup.
- **Model:** scikit-learn decision tree.
- **Data:** 7,515 tokens labeled by majority vote of three annotations, split 70-15-15 by sentence so no sentence appears in two sets.

## Results (test set)

Accuracy: **92.3%**

| Label | Precision | Recall | F1 |
|---|---|---|---|
| ENG | 0.83 | 0.89 | 0.86 |
| FIL | 0.97 | 0.94 | 0.96 |
| OTH | 0.88 | 0.89 | 0.88 |

## Usage

```
pip install -r requirements.txt
python pinoybot.py
```

```python
from pinoybot import tag_language

tag_language(["Love", "kita", "."])
```

## Files

| File | Purpose |
|---|---|
| `pinoybot.py` | Loads the model and tags tokens |
| `features.py` | Feature extraction |
| `train.py` | Training and evaluation |
| `trained_model.pkl` | Trained model |

The dataset is not included, so `train.py` needs your own `final_dataset.csv` with the columns `sentence_id`, `word`, `Group 1`, `Group 2` and `Group 3`.

Built as a group project for CSINTSY at De La Salle University.
