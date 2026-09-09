import joblib
import numpy as np


# ---------------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------------

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

print("Model loaded successfully!")


# ---------------------------------------------------------
# GET URL
# ---------------------------------------------------------

url = input("\nEnter a URL: ").strip()

if not url:
    print("Please enter a valid URL.")
    exit()


# ---------------------------------------------------------
# TF-IDF TRANSFORMATION
# ---------------------------------------------------------

X = vectorizer.transform([url])


# ---------------------------------------------------------
# PREDICTION
# ---------------------------------------------------------

prediction = model.predict(X)[0]

probabilities = model.predict_proba(X)[0]

phishing_probability = probabilities[0]
legitimate_probability = probabilities[1]


# ---------------------------------------------------------
# DISPLAY RESULT
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("PHISHING URL DETECTOR")
print("=" * 60)

print(f"\nURL: {url}")

print("\nPrediction:")

if prediction == 0:

    print("PHISHING")

    print(
        f"Phishing probability: "
        f"{phishing_probability:.2%}"
    )

    print(
        f"Legitimate probability: "
        f"{legitimate_probability:.2%}"
    )

else:

    print("LEGITIMATE")

    print(
        f"Legitimate probability: "
        f"{legitimate_probability:.2%}"
    )

    print(
        f"Phishing probability: "
        f"{phishing_probability:.2%}"
    )

print("=" * 60)