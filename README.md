# AI Health Assistant Chatbot with Medical Report Analysis

## Project Overview
AI Health Assistant Chatbot is a Machine Learning and NLP-based healthcare project that analyzes medical reports and predicts disease risks. The system extracts important medical values such as glucose level, blood pressure, and BMI from reports and provides intelligent chatbot responses with simple health explanations.

---

## Features

- Medical report analysis
- AI chatbot interaction
- Diabetes risk prediction using Machine Learning
- Health parameter extraction
- User-friendly interface using Streamlit
- Real-time prediction and response

---

## Technologies Used

- Python
- Streamlit
- Scikit-learn
- Pandas
- NumPy
- Joblib
- Regex

---

## Project Structure

AI_Health_Chatbot/

│── app.py

│── train_model.py

│── diabetes.csv

│── model.pkl

│── requirements.txt

│── README.md

---

## Dataset

The project uses the Pima Indians Diabetes Dataset.

Features:
- Glucose
- Blood Pressure
- BMI
- Insulin
- Age

---


## Run the Project

### Train the Model

python train_model.py

### Run Streamlit App

python -m streamlit run app.py

---

## Sample Input

Glucose: 178

Blood Pressure: 95

BMI: 31.8

---

## Sample Questions

- Is my glucose level high?
- Do I have diabetes risk?
- Is my BP normal?
- Am I healthy?

---

## Future Enhancements

- Multi-disease prediction
- PDF upload
- Voice chatbot
- Mobile application

---

## Disclaimer

This project is for educational purposes only and should not replace professional medical advice.

---

## Author

Akash VV


git commit -m "Initial commit"

git branch -M main

git remote add origin https://github.com/your-username/AI_Health_Chatbot.git

git push -u origin main
