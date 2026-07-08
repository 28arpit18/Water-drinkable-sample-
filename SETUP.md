# ⚙️ Setup Guide

## 1. Requirements

- Python 3.9 or higher
- pip

## 2. Install dependencies

```bash
cd water-disease-detection-aiml
pip install -r requirements.txt
```

This installs:
- `numpy`, `pandas` — data handling
- `scikit-learn` — the ML model (Random Forest)
- `python-aiml` — the AIML chatbot engine

> **Note:** `python-aiml` can be finicky on some Windows/Python 3.11+ setups.
> If `pip install python-aiml` fails, the project still runs fine — `main.py`
> falls back to a built-in simple pattern-matcher so the chatbot mode never
> breaks your demo (see `main.py`, function `load_chatbot()`).

## 3. Run the program

```bash
python main.py
```

You'll see a menu:

```
==============================================
 WATER DISEASE DETECTION SYSTEM
==============================================
1. Generate random water samples (auto-test)
2. Enter my own water quality readings
3. Chat with the Water Safety Assistant (AIML)
4. Exit
==============================================
```

- **Option 1** — instantly generates 5 random samples and classifies each
  one. Great for a quick demo without typing anything.
- **Option 2** — prompts you for pH, turbidity, TDS, temperature, dissolved
  oxygen, and coliform count, then gives a prediction.
- **Option 3** — opens the AIML chatbot. Try asking:
  - `What is cholera?`
  - `How can I purify water?`
  - `What does high turbidity mean?`
  - `Is boiling water enough?`

## 4. Retraining the model (optional)

The model trains itself automatically on synthetic data the first time you
run `main.py` (see `train_model()`), so there's no separate dataset file to
manage. If you want to make it train on a real dataset later, replace the
`generate_training_data()` function with a `pandas.read_csv(...)` call using
your own labeled water-quality data.

## 5. Common issues

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: sklearn` | Run `pip install scikit-learn` |
| `python-aiml` fails to install | Safe to skip — chatbot uses fallback mode automatically |
| Chatbot gives generic replies | Add more `<category>` patterns to `aiml_files/water_bot.aiml` |
