# 💧 Water Disease Detection System (Python + AIML)

An educational mini-project that predicts the **risk of water-borne diseases**
(Cholera, Typhoid, Diarrhea, Hepatitis A, Dysentery) from water quality
parameters, using a **Machine Learning model** and a companion **AIML
(Artificial Intelligence Markup Language) chatbot** that answers questions
about water safety in plain language.

The name is a deliberate double meaning:
- **AI/ML** → the machine learning model that classifies disease risk.
- **AIML** → the markup language (`.aiml` files) that powers the chatbot.

Combining both in one project is what makes it stand out from typical
"just train a model" student submissions.

---

## 🎯 What the project does

1. Takes water quality parameters as input — pH, turbidity, Total Dissolved
   Solids (TDS), temperature, dissolved oxygen, and coliform bacteria count.
2. Runs them through a trained **Random Forest classifier** to estimate the
   risk level (Safe / Low / Moderate / High) and the most likely disease.
3. Lets you either:
   - Generate **random synthetic samples** automatically (good for demos), or
   - **Type in your own readings** interactively.
4. A lightweight **AIML chatbot** sits alongside the model so a user (or your
   teacher) can ask things like *"What causes cholera?"* or *"Is my water
   safe?"* and get an explanation, not just a number.

---

## 🗂️ Project structure

```
water-disease-detection-aiml/
├── README.md              ← you are here
├── SETUP.md               ← installation & running instructions
├── PRESENTATION.md        ← how to present this to your teacher/panel
├── requirements.txt        ← Python dependencies
├── main.py                 ← main application (ML + random/user input modes)
├── aiml_files/
│   ├── std-startup.xml     ← AIML bootstrap file
│   └── water_bot.aiml      ← chatbot knowledge patterns
└── docs/
    └── explanation.md      ← how the model & parameters work (for viva/Q&A)
```

---

## 🧪 Parameters used

| Parameter | Safe range | Why it matters |
|---|---|---|
| pH | 6.5 – 8.5 | Outside this range indicates contamination or corrosion risk |
| Turbidity (NTU) | < 5 | High turbidity can shield pathogens from disinfection |
| TDS (mg/L) | < 500 | High TDS suggests industrial/chemical contamination |
| Temperature (°C) | 10 – 25 | Warmer water accelerates bacterial growth |
| Dissolved Oxygen (mg/L) | > 5 | Low DO often means high organic pollution |
| Coliform count (CFU/100mL) | 0 | Direct indicator of fecal contamination |

---

## 🚀 Quick start

```bash
pip install -r requirements.txt
python main.py
```

See `SETUP.md` for full details, and `PRESENTATION.md` for how to explain
this to your teacher.
