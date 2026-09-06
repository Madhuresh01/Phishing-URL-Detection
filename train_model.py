import pandas as pd
import re
import joblib

from urllib.parse import urlparse
from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from scipy.sparse import csr_matrix, hstack


# ============================================================
# LOAD DATASET
# ============================================================

dataset = fetch_ucirepo(id=967)

data = dataset.data.features.copy()
target = dataset.data.targets.values.ravel()

print("Dataset loaded successfully!")
print("Total URLs:", len(data))


# ============================================================
# FIND URL COLUMN
# ============================================================

url_column = None

for column in data.columns:

    if column.lower() == "url":
        url_column = column
        break


if url_column is None:
    raise ValueError("URL column not found in dataset.")


urls = (
    data[url_column]
    .astype(str)
    .str.strip()
)


# ============================================================
# NUMERIC FEATURE EXTRACTION
# ============================================================

def extract_features(url):

    parsed = urlparse(
        url if "://" in url else "http://" + url
    )

    domain = (
        parsed.netloc
        .split("@")[-1]
        .split(":")[0]
        .lower()
    )

    url_length = len(url)
    domain_length = len(domain)

    is_https = int(
        parsed.scheme.lower() == "https"
    )

    is_domain_ip = int(
        re.fullmatch(
            r"\d+\.\d+\.\d+\.\d+",
            domain
        ) is not None
    )

    no_of_subdomain = max(
        0,
        domain.count(".") - 1
    )

    no_of_letters = sum(
        c.isalpha()
        for c in url
    )

    no_of_digits = sum(
        c.isdigit()
        for c in url
    )

    no_of_equals = url.count("=")

    no_of_qmark = url.count("?")

    no_of_ampersand = url.count("&")

    no_of_other_special_chars = sum(
        not c.isalnum() and c not in "=?&"
        for c in url
    )

    special_char_count = sum(
        not c.isalnum()
        for c in url
    )

    special_char_ratio = (
        special_char_count / url_length
        if url_length > 0
        else 0
    )

    letter_ratio = (
        no_of_letters / url_length
        if url_length > 0
        else 0
    )

    digit_ratio = (
        no_of_digits / url_length
        if url_length > 0
        else 0
    )

    tld = (
        domain.rsplit(".", 1)[-1].lower()
        if "." in domain
        else ""
    )

    tld_length = len(tld)

    return {
        "URLLength": url_length,
        "DomainLength": domain_length,
        "IsDomainIP": is_domain_ip,
        "NoOfSubDomain": no_of_subdomain,
        "NoOfLettersInURL": no_of_letters,
        "NoOfDegitsInURL": no_of_digits,
        "NoOfEqualsInURL": no_of_equals,
        "NoOfQMarkInURL": no_of_qmark,
        "NoOfAmpersandInURL": no_of_ampersand,
        "IsHTTPS": is_https,
        "NoOfOtherSpecialCharsInURL": no_of_other_special_chars,
        "SpacialCharRatioInURL": special_char_ratio,
        "LetterRatioInURL": letter_ratio,
        "DegitRatioInURL": digit_ratio,
        "TLDLength": tld_length
    }


# ============================================================
# FEATURE NAMES
# ============================================================

feature_names = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "NoOfSubDomain",
    "NoOfLettersInURL",
    "NoOfDegitsInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "IsHTTPS",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "LetterRatioInURL",
    "DegitRatioInURL",
    "TLDLength"
]


# ============================================================
# CREATE NUMERIC FEATURES
# ============================================================

print()
print("Creating URL features...")

numeric_features = (
    urls
    .apply(extract_features)
)

X_numeric = pd.DataFrame(
    numeric_features.tolist()
)[feature_names]

print("Numeric features created!")
print("Numeric feature shape:", X_numeric.shape)


# ============================================================
# TARGET
# ============================================================

y = target.astype(int)

print("Target shape:", y.shape)

print()
print("Class distribution:")
print("Phishing (0):", (y == 0).sum())
print("Legitimate (1):", (y == 1).sum())


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

print()
print("Splitting dataset...")

(
    urls_train,
    urls_test,
    X_numeric_train,
    X_numeric_test,
    y_train,
    y_test
) = train_test_split(
    urls,
    X_numeric,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print("Training samples:", len(urls_train))
print("Testing samples:", len(urls_test))


# ============================================================
# TF-IDF
# ============================================================

print()
print("Creating character-level TF-IDF features...")
print("This may take some time...")


vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    min_df=2,
    max_features=100000,
    lowercase=True,
    sublinear_tf=True
)


X_tfidf_train = vectorizer.fit_transform(
    urls_train
)

X_tfidf_test = vectorizer.transform(
    urls_test
)


print("TF-IDF created successfully!")

print(
    "TF-IDF training shape:",
    X_tfidf_train.shape
)

print(
    "TF-IDF testing shape:",
    X_tfidf_test.shape
)


# ============================================================
# SCALE NUMERIC FEATURES
# ============================================================

print()
print("Scaling numeric features...")

scaler = StandardScaler()

X_numeric_train_scaled = scaler.fit_transform(
    X_numeric_train
)

X_numeric_test_scaled = scaler.transform(
    X_numeric_test
)


X_numeric_train_sparse = csr_matrix(
    X_numeric_train_scaled
)

X_numeric_test_sparse = csr_matrix(
    X_numeric_test_scaled
)


# ============================================================
# COMBINE TF-IDF + NUMERIC FEATURES
# ============================================================

print()
print("Combining TF-IDF and URL features...")


X_train = hstack(
    [
        X_tfidf_train,
        X_numeric_train_sparse
    ],
    format="csr"
)


X_test = hstack(
    [
        X_tfidf_test,
        X_numeric_test_sparse
    ],
    format="csr"
)


print("Combined training shape:", X_train.shape)
print("Combined testing shape:", X_test.shape)


# ============================================================
# CREATE LOGISTIC REGRESSION MODEL
# ============================================================

print()
print("Creating Logistic Regression model...")


model = LogisticRegression(
    C=5.0,
    max_iter=1000,
    class_weight="balanced",
    solver="liblinear",
    random_state=42
)


# ============================================================
# TRAIN MODEL
# ============================================================

print()
print("Training Logistic Regression model...")
print("Please wait...")


model.fit(
    X_train,
    y_train
)


print()
print("Model trained successfully!")


# ============================================================
# PREDICTIONS
# ============================================================

print()
print("Generating predictions...")


y_pred = model.predict(
    X_test
)


# ============================================================
# PROBABILITIES
# ============================================================

probabilities = model.predict_proba(
    X_test
)


# ============================================================
# MODEL EVALUATION
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)


report = classification_report(
    y_test,
    y_pred
)


matrix = confusion_matrix(
    y_test,
    y_pred
)


# ============================================================
# SAVE MODEL
# ============================================================

joblib.dump(
    model,
    "model.pkl"
)


joblib.dump(
    vectorizer,
    "vectorizer.pkl"
)


joblib.dump(
    scaler,
    "scaler.pkl"
)


joblib.dump(
    feature_names,
    "features.pkl"
)


# ============================================================
# OUTPUT RESULTS
# ============================================================

print()
print("============================================================")
print("                 MODEL EVALUATION")
print("============================================================")

print()

print(
    f"Model accuracy: {accuracy:.2%}"
)

print()

print("Classification Report:")
print(report)

print("Confusion Matrix:")
print(matrix)

print()

print("============================================================")
print("                  FILES SAVED")
print("============================================================")

print()
print("model.pkl")
print("vectorizer.pkl")
print("scaler.pkl")
print("features.pkl")

print()
print("Training completed successfully!")