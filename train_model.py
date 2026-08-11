import pandas as pd
import re
import joblib

from urllib.parse import urlparse
from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import train_test_split
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# LOAD DATASET
# ============================================================

dataset = fetch_ucirepo(id=967)

data = dataset.data.features.copy()
target = dataset.data.targets.values.ravel()

print("Dataset loaded successfully!")


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(url):

    parsed = urlparse(
        url if "://" in url else "http://" + url
    )

    domain = parsed.netloc.split("@")[-1].split(":")[0]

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
# FIND URL COLUMN
# ============================================================

url_column = None

for column in data.columns:

    if column.lower() == "url":
        url_column = column
        break


if url_column is None:
    raise ValueError("URL column not found in dataset.")


# ============================================================
# CREATE FEATURES
# ============================================================

training_features = (
    data[url_column]
    .astype(str)
    .apply(extract_features)
)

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

X = pd.DataFrame(
    training_features.tolist()
)[feature_names]

y = target.astype(int)


print("Features created successfully!")
print("Feature shape:", X.shape)
print("Target shape:", y.shape)


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ============================================================
# CREATE MODEL
# ============================================================

model = ExtraTreesClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)


# ============================================================
# TRAIN MODEL
# ============================================================

model.fit(
    X_train,
    y_train
)


# ============================================================
# PREDICTIONS
# ============================================================

y_pred = model.predict(X_test)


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
# SAVE MODEL AND FEATURES
# ============================================================

joblib.dump(
    model,
    "model.pkl"
)

joblib.dump(
    feature_names,
    "features.pkl"
)


# ============================================================
# OUTPUT
# ============================================================

print()

print("Model trained successfully!")

print(
    f"Model accuracy: {accuracy:.2%}"
)

print()

print("Classification Report:")
print(report)

print("Confusion Matrix:")
print(matrix)

print()

print("Model saved as: model.pkl")
print("Features saved as: features.pkl")