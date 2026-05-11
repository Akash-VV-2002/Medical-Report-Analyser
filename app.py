import streamlit as st
import re
import joblib
import numpy as np

# -------------------------------
# Load Model & Scaler
# -------------------------------
model = joblib.load("diabetes_model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="AI Health Chatbot", layout="centered")

st.title("💬 AI Health Assistant Chatbot")
st.write("Upload or paste your medical report and ask questions")

# -------------------------------
# Session State
# -------------------------------
if "report_data" not in st.session_state:
    st.session_state.report_data = {}

# -------------------------------
# 📄 Extract Medical Values
# -------------------------------
def extract_values(text):
    data = {}

    text = text.lower()

    def find(pattern, default):
        match = re.search(pattern, text)
        return float(match.group(1)) if match else default

    data["Pregnancies"] = 1
    data["Glucose"] = find(r'glucose[:\s]*(\d+)', 100)
    data["BloodPressure"] = find(r'blood pressure[:\s]*(\d+)', 70)
    data["SkinThickness"] = find(r'skin thickness[:\s]*(\d+)', 20)
    data["Insulin"] = find(r'insulin[:\s]*(\d+)', 80)
    data["BMI"] = find(r'bmi[:\s](\d+\.?\d)', 25)
    data["DiabetesPedigreeFunction"] = 0.5
    data["Age"] = find(r'age[:\s]*(\d+)', 30)

    return data

# -------------------------------
# 📄 Input Report
# -------------------------------
report = st.text_area("📄 Paste Medical Report Here")

if st.button("🔍 Analyze Report"):
    if report.strip():
        st.session_state.report_data = extract_values(report)
        st.success("Report analyzed successfully!")
        st.json(st.session_state.report_data)
    else:
        st.warning("Please enter a report")

# -------------------------------
# 🤖 Chatbot Logic
# -------------------------------
def chatbot_response(query, data):
    query = query.lower()

    if not data:
        return "Please analyze your report first."

    # Glucose
    if "glucose" in query:
        val = data["Glucose"]
        return f"Your glucose level is {val}. " + ("High ⚠️" if val > 140 else "Normal ✅")

    # Blood Pressure
    elif "bp" in query or "blood pressure" in query:
        val = data["BloodPressure"]
        return f"Your blood pressure is {val}. " + ("High ⚠️" if val > 90 else "Normal ✅")

    # BMI
    elif "bmi" in query:
        val = data["BMI"]
        return f"Your BMI is {val}. " + ("Overweight ⚠️" if val > 30 else "Normal ✅")

    # Diabetes Risk Prediction
    elif "risk" in query or "diabetes" in query:
        input_data = np.array([list(data.values())])

        # Apply scaling (IMPORTANT)
        input_scaled = scaler.transform(input_data)

        pred = model.predict(input_scaled)[0]
        prob = model.predict_proba(input_scaled)[0][1]

        if pred == 1:
            return f"⚠️ High Diabetes Risk ({prob*100:.2f}%)"
        else:
            return f"✅ Low Diabetes Risk ({prob*100:.2f}%)"

    # General Advice
    elif "healthy" in query or "advice" in query:
        return "Maintain a balanced diet, exercise regularly, sleep well, and consult a doctor."

    else:
        return "I can help with glucose, BP, BMI, and diabetes risk."

# -------------------------------
# 💬 Chat Interface
# -------------------------------
st.subheader("💬 Chat with AI")

user_input = st.text_input("Ask a question")

if user_input:
    response = chatbot_response(user_input, st.session_state.report_data)
    st.write("🤖", response)