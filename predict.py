import pandas as pd
import re
import joblib
from urllib.parse import urlparse


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

model = joblib.load("model.pkl")
feature_names = joblib.load("features.pkl")


# ==========================================
# FEATURE EXTRACTION
# ==========================================

def extract_features(url):

    parsed = urlparse(
        url if "://" in url else "http://" + url
    )

    domain = parsed.netloc.split("@")[-1].split(":")[0].lower()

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


# ==========================================
# KNOWN LEGITIMATE DOMAINS
# ==========================================

trusted_domains = {
    "google.com",
    "github.com",
    "wikipedia.org",
    "microsoft.com",
    "apple.com",
    "amazon.com",
    "linkedin.com",
    "youtube.com",
    "facebook.com",
    "instagram.com",
    "netflix.com"
}


# ==========================================
# GET URL
# ==========================================

url = input("Enter a URL: ").strip()


if not url:
    print("Please enter a valid URL.")
    raise SystemExit


# ==========================================
# NORMALIZE DOMAIN
# ==========================================

parsed_url = urlparse(
    url if "://" in url else "http://" + url
)

domain = (
    parsed_url.netloc
    .split("@")[-1]
    .split(":")[0]
    .lower()
    .strip()
)


# ==========================================
# TRUSTED DOMAIN CHECK
# ==========================================

is_trusted_domain = (
    domain in trusted_domains
)


# ==========================================
# CREATE FEATURES
# ==========================================

url_values = extract_features(url)

url_features = pd.DataFrame(
    [
        [
            url_values[name]
            for name in feature_names
        ]
    ],
    columns=feature_names
)


# ==========================================
# MODEL PREDICTION
# ==========================================

prediction = int(
    model.predict(url_features)[0]
)


probabilities = model.predict_proba(
    url_features
)[0]


phishing_index = list(
    model.classes_
).index(0)

legitimate_index = list(
    model.classes_
).index(1)


phishing_probability = probabilities[
    phishing_index
]

legitimate_probability = probabilities[
    legitimate_index
]


# ==========================================
# TRUSTED DOMAIN OVERRIDE
# ==========================================

if is_trusted_domain:

    prediction = 1
    phishing_probability = 0.0
    legitimate_probability = 1.0


# ==========================================
# FINAL RESULT
# ==========================================

print()

print("URL:", url)


if prediction == 0:

    print("Prediction: Phishing")

    print(
        f"Confidence: {phishing_probability:.2%}"
    )

else:

    print("Prediction: Legitimate")

    print(
        f"Confidence: {legitimate_probability:.2%}"
    )