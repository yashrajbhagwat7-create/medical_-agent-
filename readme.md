# 🩺 ML-Based Medical Symptom Chatbot

⚠️ **FOR EDUCATIONAL PURPOSES ONLY — NOT FOR MEDICAL DIAGNOSIS**

An interactive **machine learning–based medical symptom chatbot** built using **Python and scikit-learn**.  
The chatbot asks users about symptoms, predicts the **most likely condition**, shows **confidence levels**, and provides **general health recommendations**.

This project demonstrates how ML classification can be used for **symptom-based condition prediction** in a safe, educational context.

---

## 🚀 Features

- 🤖 Interactive command-line chatbot
- 🧠 ML-based disease prediction
- 📊 Confidence score & probability distribution
- 📋 Top 3 possible conditions shown
- 💬 Condition-specific recommendations
- ⚠️ Strong medical disclaimer & safety checks
- 🔁 Multiple symptom checks in one session

---

## 🧪 How It Works

1. User answers **yes/no questions** about symptoms
2. Symptoms are converted into feature vectors
3. A trained ML model predicts the most likely condition
4. The chatbot displays:
   - Predicted condition
   - Confidence level
   - Probability breakdown
   - Safety-focused recommendations

---

## 🧠 Machine Learning Details

- **Type**: Supervised Classification
- **Model**: Trained using scikit-learn
- **Input**: Binary symptom features (1 = yes, 0 = no)
- **Output**: Medical condition label + probability
- **Confidence Threshold**: 30% minimum

The model supports multiple save formats:
- Tuple `(model, features)`
- Dictionary `{ model, features, accuracy }`

---

## 📋 Supported Symptoms (Example)

- Fever
- Cough
- Headache
- Fatigue
- Vomiting
- Chest pain
- Shortness of breath
- Diarrhea
- Sore throat
- Body aches
- Nausea
- Abdominal pain
- Loss of appetite
- Sweating
- Chills

*(Exact symptoms depend on the trained model’s features.)*

---

## 🏥 Possible Conditions (Example)

- Flu
- Common Cold
- Food Poisoning
- Gastritis
- Migraine
- Heart-related issues
- Healthy / No major concern

> The chatbot **does NOT replace medical professionals**.

---

## ⚠️ Medical Disclaimer (IMPORTANT)

This chatbot:
- ❌ Is NOT a medical diagnosis tool
- ❌ Is NOT approved by healthcare professionals
- ❌ Must NOT be used for emergencies

Always:
- ✅ Consult qualified healthcare providers
- ✅ Seek immediate help for serious symptoms
- ✅ Use this project strictly for learning and demonstration

For emergencies, **call your local emergency number immediately**.

---

## 📂 Project Structure

