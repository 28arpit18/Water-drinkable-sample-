"""
Water Disease Detection System
================================
An educational Python + AI/ML mini-project that predicts water-borne
disease risk from water quality parameters, paired with an AIML
(rule-based) chatbot for plain-language Q&A.

Author: Arpit
"""

import os
import random
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ----------------------------------------------------------------------
# 1. SYNTHETIC TRAINING DATA
# ----------------------------------------------------------------------
# In a real deployment you'd load a labeled CSV of actual water-testing
# records here instead. For a college mini-project, generating
# physically-plausible synthetic data keeps things reproducible and lets
# the whole thing run without needing an external dataset.

FEATURES = ["ph", "turbidity", "tds", "temperature", "dissolved_oxygen", "coliform"]

DISEASES = ["Safe", "Cholera", "Typhoid", "Dysentery", "Hepatitis A"]


def generate_training_data(n_samples=1500, seed=42):
    """Generate synthetic-but-realistic water quality data with disease labels.

    The relationships below are simplified rules of thumb from public
    health guidance, not clinical fact — good enough for an educational
    model, not for real diagnosis.
    """
    rng = np.random.default_rng(seed)
    rows = []

    for _ in range(n_samples):
        ph = rng.normal(7.0, 1.2)
        turbidity = rng.exponential(4)
        tds = rng.normal(400, 250)
        temperature = rng.normal(22, 6)
        dissolved_oxygen = rng.normal(6.5, 2.0)
        coliform = rng.exponential(30)

        ph = np.clip(ph, 4.0, 11.0)
        turbidity = max(0, turbidity)
        tds = max(0, tds)
        temperature = np.clip(temperature, 5, 40)
        dissolved_oxygen = max(0, dissolved_oxygen)
        coliform = max(0, coliform)

        # Simple scoring heuristic to assign a plausible label
        risk_score = 0
        risk_score += 1 if (ph < 6.5 or ph > 8.5) else 0
        risk_score += 1 if turbidity > 5 else 0
        risk_score += 1 if tds > 500 else 0
        risk_score += 1 if dissolved_oxygen < 5 else 0
        risk_score += 2 if coliform > 50 else (1 if coliform > 10 else 0)

        if risk_score <= 1:
            label = "Safe"
        elif coliform > 80 and turbidity > 8:
            label = "Cholera"
        elif coliform > 50 and tds > 500:
            label = "Typhoid"
        elif turbidity > 10 and dissolved_oxygen < 4:
            label = "Dysentery"
        elif risk_score >= 3:
            label = "Hepatitis A"
        else:
            label = "Safe"

        rows.append([ph, turbidity, tds, temperature, dissolved_oxygen, coliform, label])

    df = pd.DataFrame(rows, columns=FEATURES + ["label"])
    return df


# ----------------------------------------------------------------------
# 2. MODEL TRAINING
# ----------------------------------------------------------------------

def train_model():
    df = generate_training_data()
    X = df[FEATURES]
    y = df["label"]

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    model = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42)
    model.fit(X_train, y_train)

    accuracy = model.score(X_test, y_test)
    print(f"[Model trained. Validation accuracy: {accuracy * 100:.1f}%]\n")

    return model, encoder


def risk_level_from_label(label):
    return {
        "Safe": "Safe",
        "Hepatitis A": "Moderate",
        "Typhoid": "High",
        "Dysentery": "High",
        "Cholera": "High",
    }.get(label, "Unknown")


def predict_sample(model, encoder, sample: dict):
    X = pd.DataFrame([[sample[f] for f in FEATURES]], columns=FEATURES)
    pred_encoded = model.predict(X)[0]
    probs = model.predict_proba(X)[0]
    label = encoder.inverse_transform([pred_encoded])[0]
    confidence = max(probs) * 100
    return label, confidence


def print_sample(sample, label, confidence):
    print("  Readings:")
    print(f"    pH               : {sample['ph']:.2f}")
    print(f"    Turbidity (NTU)  : {sample['turbidity']:.2f}")
    print(f"    TDS (mg/L)       : {sample['tds']:.1f}")
    print(f"    Temperature (°C) : {sample['temperature']:.1f}")
    print(f"    Dissolved O2     : {sample['dissolved_oxygen']:.2f} mg/L")
    print(f"    Coliform count   : {sample['coliform']:.1f} CFU/100mL")
    print(f"  --> Prediction: {label}  (Risk: {risk_level_from_label(label)}, "
          f"Confidence: {confidence:.1f}%)")
    print("-" * 55)


# ----------------------------------------------------------------------
# 3. MODE 1 — RANDOM SAMPLE GENERATOR
# ----------------------------------------------------------------------

def run_random_samples(model, encoder, n=5):
    print(f"\nGenerating {n} random water samples...\n")
    rng = np.random.default_rng(random.randint(0, 10_000))
    for i in range(n):
        sample = {
            "ph": float(np.clip(rng.normal(7.0, 1.3), 4.0, 11.0)),
            "turbidity": float(max(0, rng.exponential(4))),
            "tds": float(max(0, rng.normal(400, 250))),
            "temperature": float(np.clip(rng.normal(22, 6), 5, 40)),
            "dissolved_oxygen": float(max(0, rng.normal(6.5, 2.0))),
            "coliform": float(max(0, rng.exponential(30))),
        }
        label, confidence = predict_sample(model, encoder, sample)
        print(f"Sample {i + 1}:")
        print_sample(sample, label, confidence)


# ----------------------------------------------------------------------
# 4. MODE 2 — USER INPUT
# ----------------------------------------------------------------------

def get_float_input(prompt, low=None, high=None):
    while True:
        try:
            value = float(input(prompt))
            if low is not None and value < low:
                print(f"  Value seems too low (< {low}); please re-check.")
                continue
            if high is not None and value > high:
                print(f"  Value seems too high (> {high}); please re-check.")
                continue
            return value
        except ValueError:
            print("  Please enter a valid number.")


def run_user_input(model, encoder):
    print("\nEnter your water quality readings:\n")
    sample = {
        "ph": get_float_input("  pH (0-14): ", 0, 14),
        "turbidity": get_float_input("  Turbidity in NTU (0+): ", 0),
        "tds": get_float_input("  TDS in mg/L (0+): ", 0),
        "temperature": get_float_input("  Temperature in °C (0-50): ", 0, 50),
        "dissolved_oxygen": get_float_input("  Dissolved Oxygen in mg/L (0+): ", 0),
        "coliform": get_float_input("  Coliform count in CFU/100mL (0+): ", 0),
    }
    label, confidence = predict_sample(model, encoder, sample)
    print()
    print_sample(sample, label, confidence)


# ----------------------------------------------------------------------
# 5. MODE 3 — AIML CHATBOT (with graceful fallback)
# ----------------------------------------------------------------------

def load_chatbot():
    """Try to load the real AIML engine; fall back to a simple
    keyword matcher reading the same .aiml file if python-aiml
    isn't installed, so the demo never breaks."""
    aiml_dir = os.path.join(os.path.dirname(__file__), "aiml_files")

    try:
        import aiml  # python-aiml package

        kernel = aiml.Kernel()
        brain_file = os.path.join(aiml_dir, "water_bot.brn")
        if os.path.exists(brain_file):
            kernel.bootstrap(brainFile=brain_file)
        else:
            startup = os.path.join(aiml_dir, "std-startup.xml")
            kernel.bootstrap(learnFiles=startup, commands="load aiml b")
            kernel.saveBrain(brain_file)
        return ("aiml", kernel)
    except Exception:
        # Fallback: parse the .aiml file ourselves with a tiny matcher
        return ("fallback", _load_fallback_patterns(aiml_dir))


def _load_fallback_patterns(aiml_dir):
    import re
    path = os.path.join(aiml_dir, "water_bot.aiml")
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    categories = re.findall(
        r"<category>\s*<pattern>(.*?)</pattern>\s*<template>(.*?)</template>\s*</category>",
        content, re.DOTALL,
    )
    return [(p.strip().upper(), t.strip()) for p, t in categories]


def chatbot_respond(engine, user_input):
    kind, backend = engine
    if kind == "aiml":
        return backend.respond(user_input)

    # fallback matcher: exact match, then wildcard '*' patterns, then default
    query = user_input.strip().upper()
    for pattern, template in backend:
        if pattern == query:
            return template
    for pattern, template in backend:
        if "*" in pattern and pattern != "*":
            prefix = pattern.split("*")[0].strip()
            if prefix and query.startswith(prefix):
                return template
    for pattern, template in backend:
        if pattern == "*":
            return template
    return "I didn't understand that. Try asking about a disease, pH, turbidity, TDS, or coliform."


def run_chatbot():
    print("\nWater Safety Assistant (type 'bye' to exit)")
    print("-" * 55)
    engine = load_chatbot()
    while True:
        user_input = input("You: ")
        if user_input.strip().lower() in ("bye", "exit", "quit"):
            print("Bot: Goodbye! Stay safe and drink clean water.")
            break
        response = chatbot_respond(engine, user_input)
        print(f"Bot: {response}")


# ----------------------------------------------------------------------
# 6. MAIN MENU
# ----------------------------------------------------------------------

def main():
    print("=" * 46)
    print(" WATER DISEASE DETECTION SYSTEM")
    print("=" * 46)

    model, encoder = train_model()

    while True:
        print("=" * 46)
        print("1. Generate random water samples (auto-test)")
        print("2. Enter my own water quality readings")
        print("3. Chat with the Water Safety Assistant (AIML)")
        print("4. Exit")
        print("=" * 46)
        choice = input("Choose an option (1-4): ").strip()

        if choice == "1":
            run_random_samples(model, encoder)
        elif choice == "2":
            run_user_input(model, encoder)
        elif choice == "3":
            run_chatbot()
        elif choice == "4":
            print("Goodbye!")
            break
        else:
            print("Please enter 1, 2, 3, or 4.\n")


if __name__ == "__main__":
    main()
