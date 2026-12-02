import os
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from features import sentence_features

FOLDER = os.path.dirname(os.path.abspath(__file__))

df = pd.read_csv(os.path.join(FOLDER, "final_dataset.csv"), keep_default_na=False)
df["label"] = df[["Group 1", "Group 2", "Group 3"]].mode(axis=1)[0]
df = df.drop(columns=["Group 1", "Group 2", "Group 3"])

# X = features, y = labels, grps = sentence ids
X = []
y = []
grps = []
for sentenceId, sentenceWord in df.groupby("sentence_id"):
    words = sentenceWord["word"].tolist()
    labels = sentenceWord["label"].tolist()
    X.extend(sentence_features(words))
    y.extend(labels)
    grps.extend([sentenceId] * len(words))

X = np.array(X, dtype=object)
y = np.array(y)
grps = np.array(grps)

gss = GroupShuffleSplit(n_splits = 1, train_size = 0.7, random_state = 42)# just assigning a seed to get reproduceable results
trainId, tempId = next(gss.split(X, y, grps))

gss2 = GroupShuffleSplit(n_splits = 1, train_size = 0.5, random_state = 42)
tempVal, tempTest = next(gss2.split(X[tempId], y[tempId], grps[tempId]))
valId, testId = tempId[tempVal], tempId[tempTest]

vec = DictVectorizer()
XTrain = vec.fit_transform(X[trainId].tolist())
XVal = vec.transform(X[valId].tolist())
XTest = vec.transform(X[testId].tolist())
yTrain = y[trainId]
yVal = y[valId]
yTest = y[testId]

dtc = DecisionTreeClassifier(random_state=42)
dtc.fit(XTrain, yTrain)

# helps see actual numbers for validation set
pred = dtc.predict(XVal)
print("\nVALIDATION SET")
print("Accuracy:", accuracy_score(yVal, pred))
print(classification_report(yVal, pred))

labelOrder = ["ENG", "FIL", "OTH"]
cm = confusion_matrix(yVal, pred, labels=labelOrder)
print(pd.DataFrame(cm, index=["true " + i for i in labelOrder], columns=["pred " + i for i in labelOrder]))

# helps see actual numbers for testing set
testPred = dtc.predict(XTest)
print("\nTEST SET")
print("Accuracy:", accuracy_score(yTest, testPred))
print(classification_report(yTest, testPred))

cmTest = confusion_matrix(yTest, testPred, labels=labelOrder)
print(pd.DataFrame(cmTest, index=["true " + i for i in labelOrder], columns=["pred " + i for i in labelOrder]))

with open(os.path.join(FOLDER, "trained_model.pkl"), "wb") as f:
    pickle.dump((vec, dtc), f)
print("\nSaved trained_model.pkl")