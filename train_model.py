import joblib
import numpy as np
import pandas as pd

from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


print("=" * 70)
print("PHISHING URL DETECTION - FINAL MODEL")
print("=" * 70)


# ---------------------------------------------------------
# 1. LOAD DATASET
# ---------------------------------------------------------

print("\nLOADING PHIUSIIL DATASET")
print("=" * 70)

dataset = fetch_ucirepo(id=967)

df = dataset.data.features.copy()
df["label"] = dataset.data.targets.iloc[:, 0].values

print("Original dataset shape:", df.shape)


# ---------------------------------------------------------
# 2. REMOVE EXACT DUPLICATE URLs
# ---------------------------------------------------------

before = len(df)

df = df.drop_duplicates(subset=["URL"]).reset_index(drop=True)

after = len(df)

print("Removed duplicate URLs:", before - after)
print("Remaining URLs:", after)


# ---------------------------------------------------------
# 3. PREPARE URL + LABEL
# ---------------------------------------------------------

urls = df["URL"].astype(str)
y = df["label"].astype(int)


# ---------------------------------------------------------
# 4. EXTRACT DOMAIN FOR DOMAIN-AWARE SPLIT
# ---------------------------------------------------------

def extract_domain(url):
    url = str(url).lower().strip()

    url = url.replace("https://", "")
    url = url.replace("http://", "")

    domain = url.split("/")[0]
    domain = domain.split("?")[0]
    domain = domain.split("#")[0]

    return domain


domains = urls.apply(extract_domain)


# ---------------------------------------------------------
# 5. CREATE UNSEEN-DOMAIN TRAIN / TEST SPLIT
# ---------------------------------------------------------

print("\nCREATING UNSEEN-DOMAIN TRAIN/TEST SPLIT")
print("=" * 70)

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(
        urls,
        y,
        groups=domains
    )
)

X_train_urls = urls.iloc[train_idx]
X_test_urls = urls.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

train_domains = set(domains.iloc[train_idx])
test_domains = set(domains.iloc[test_idx])

print("Training URLs:", len(train_idx))
print("Testing URLs:", len(test_idx))
print("Training domains:", len(train_domains))
print("Testing domains:", len(test_domains))
print(
    "Domain overlap:",
    len(train_domains.intersection(test_domains))
)


# ---------------------------------------------------------
# 6. TF-IDF
# ---------------------------------------------------------

print("\nTRAINING TF-IDF")
print("=" * 70)

vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    min_df=2,
    max_features=100000,
    lowercase=True,
    sublinear_tf=True
)

X_train = vectorizer.fit_transform(X_train_urls)
X_test = vectorizer.transform(X_test_urls)

print("TF-IDF training shape:", X_train.shape)
print("TF-IDF testing shape:", X_test.shape)


# ---------------------------------------------------------
# 7. LOGISTIC REGRESSION
# ---------------------------------------------------------

print("\nTRAINING LOGISTIC REGRESSION")
print("=" * 70)

model = LogisticRegression(
    C=5.0,
    max_iter=1000,
    class_weight="balanced",
    solver="liblinear",
    random_state=42
)

model.fit(X_train, y_train)


# ---------------------------------------------------------
# 8. UNSEEN-DOMAIN EVALUATION
# ---------------------------------------------------------

print("\nUNSEEN-DOMAIN EVALUATION")
print("=" * 70)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print(f"\nAccuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        target_names=[
            "PHISHING (0)",
            "LEGITIMATE (1)"
        ]
    )
)

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))


# ---------------------------------------------------------
# 9. RETRAIN FINAL MODEL ON ALL AVAILABLE DATA
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("TRAINING FINAL PRODUCTION MODEL")
print("=" * 70)

print("\nUsing all unique URLs for final training...")

final_vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    min_df=2,
    max_features=100000,
    lowercase=True,
    sublinear_tf=True
)

X_all = final_vectorizer.fit_transform(urls)

print("Final TF-IDF shape:", X_all.shape)


final_model = LogisticRegression(
    C=5.0,
    max_iter=1000,
    class_weight="balanced",
    solver="liblinear",
    random_state=42
)

final_model.fit(X_all, y)

print("Final model trained successfully.")


# ---------------------------------------------------------
# 10. SAVE MODEL
# ---------------------------------------------------------

print("\nSAVING MODEL FILES")
print("=" * 70)

joblib.dump(final_model, "model.pkl")
joblib.dump(final_vectorizer, "vectorizer.pkl")

print("\nSaved:")
print("  model.pkl")
print("  vectorizer.pkl")


# ---------------------------------------------------------
# 11. FINAL SUMMARY
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("TRAINING COMPLETE")
print("=" * 70)

print("\nFinal approach:")
print("  URL")
print("   ↓")
print("  Character TF-IDF")
print("   ↓")
print("  Logistic Regression")
print("   ↓")
print("  PHISHING / LEGITIMATE")

print("\nImportant:")
print("  No trusted-domain whitelist")
print("  No website-specific rules")
print("  No user correction system")
print("  No hard-coded website decisions")
print("  Unseen-domain evaluation used")

print("\nModel is ready for prediction.")