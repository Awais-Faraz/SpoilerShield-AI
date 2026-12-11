"""Dataset cleaning, training, evaluation and prediction. Run: python ml.py"""
import json, joblib, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
from nlp import preprocess

LABELS = ["SAFE", "POTENTIAL_SPOILER", "CONFIRMED_SPOILER"]

def load_data(path="dataset/sample_dataset.csv"):
    df = pd.read_csv(path).dropna(subset=["text", "label"])
    df = df[df.label.isin(LABELS)]
    return df.loc[~df.text.str.strip().str.lower().duplicated()]

def train(path="dataset/sample_dataset.csv"):
    df = load_data(path)
    Xtr, Xte, ytr, yte = train_test_split(df.text, df.label, test_size=0.25,
                                          stratify=df.label, random_state=42)
    models = {"Logistic Regression": LogisticRegression(C=5, max_iter=2000),
              "Linear SVM": CalibratedClassifierCV(LinearSVC(), cv=3),
              "Random Forest": RandomForestClassifier(300, random_state=42)}
    results, fitted = {}, {}
    for name, clf in models.items():
        pipe = make_pipeline(TfidfVectorizer(preprocessor=preprocess, ngram_range=(1, 2)), clf)
        cv = cross_val_score(pipe, Xtr, ytr, cv=5, scoring="f1_macro").mean()
        pred = pipe.fit(Xtr, ytr).predict(Xte)
        rep = classification_report(yte, pred, labels=LABELS, output_dict=True, zero_division=0)
        results[name] = {"cv_f1": cv, "accuracy": float((pred == yte).mean()),
                         **{k: rep["macro avg"][k] for k in ("precision", "recall", "f1-score")}}
        fitted[name] = (pipe, pred)
    best = max(results, key=lambda n: results[n]["cv_f1"])   # chosen on training data only
    joblib.dump(fitted[best][0], "models/best.joblib")
    plt.figure(figsize=(5, 4))
    sns.heatmap(confusion_matrix(yte, fitted[best][1], labels=LABELS), annot=True, cmap="Purples",
                xticklabels=["Safe", "Potential", "Confirmed"], yticklabels=["Safe", "Potential", "Confirmed"])
    plt.title(best); plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.tight_layout()
    plt.savefig("static/confusion.png"); plt.close()
    out = {"best": best, "rows": len(df), "test_rows": len(yte),
           "distribution": df.label.value_counts().to_dict(), "models": results}
    json.dump(out, open("models/metrics.json", "w"), indent=2)
    return out

def predict(texts):
    model = joblib.load("models/best.joblib")
    return [(model.classes_[p.argmax()], float(p.max())) for p in model.predict_proba(texts)]

if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
