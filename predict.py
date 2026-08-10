import pandas as pd
import re
from urllib.parse import urlparse
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score

dataset = fetch_ucirepo(id=967)

data = dataset.data.features.copy()
target = dataset.data.targets.values.ravel()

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

url_column = None

for column in data.columns:
    if column.lower() == "url":
        url_column = column
        break

if url_column is None:
    raise ValueError("URL column not found in dataset.")

training_features = data[url_column].astype(str).apply(extract_features)

X = pd.DataFrame(
    training_features.tolist()
)[feature_names]

y = target.astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = ExtraTreesClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

model.fit(
    X_train,
    y_train
)

accuracy = accuracy_score(
    y_test,
    model.predict(X_test)
)

print()
print("Model trained successfully!")
print(f"Model accuracy: {accuracy:.2%}")

url = input("Enter a URL: ").strip()

if not url:
    print("Please enter a valid URL.")
    raise SystemExit

url_values = extract_features(url)

url_features = pd.DataFrame(
    [[url_values[name] for name in feature_names]],
    columns=feature_names
)

prediction = int(
    model.predict(url_features)[0]
)

probabilities = model.predict_proba(
    url_features
)[0]

phishing_probability = probabilities[
    list(model.classes_).index(0)
]

legitimate_probability = probabilities[
    list(model.classes_).index(1)
]

print()
print("URL:", url)

if prediction == 0:
    print("Prediction: Phishing")
    print(f"Confidence: {phishing_probability:.2%}")
else:
    print("Prediction: Legitimate")
    print(f"Confidence: {legitimate_probability:.2%}")