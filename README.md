
# 🎓 **Student Performance Predictor**

### *Machine Learning + Neural Network Web Application*

An intelligent web-based tool that predicts a student's **Performance Index** using Machine Learning, Neural Networks, and interactive UI built with Streamlit.

---

## 📌 **About the Project**

This project aims to provide students with a **smart, data-driven assistant** that helps them understand and improve their academic performance.

The model analyzes several behavioral and academic factors:

* ⏳ **Daily study hours**
* 📊 **Previous academic performance**
* 😴 **Sleep duration & quality**
* 🎭 **Extracurricular activities**
* 📄 **Number of sample papers practiced**

It combines multiple ML models to deliver a highly accurate prediction and offers a clean, intuitive web interface.

---

## 🔧 **Technologies Used**

### 🧠 Machine Learning & Deep Learning

* TensorFlow / Keras Neural Networks
* Decision Tree Regression
* Random Forest Regression
* Linear & Multiple Regression
* Feature Scaling (StandardScaler)
* Hyperparameter Tuning
* Model Evaluation & Metrics

### ⚡ Enhancements & Optimization Techniques

* EarlyStopping
* Learning Rate Scheduler
* Dropout Layers
* Adam, SGD, RMSProp Optimizers
* ModelCheckpoint (auto-save best model)

### 🎨 UI & Deployment

* Streamlit Web Interface
* Interactive Inputs & Live Prediction
* Joblib for model/scaler storage
* NumPy, Pandas for data handling
* Clean, responsive UI with custom styling

---

## 📁 **Project Structure**

```
student-performance-predictor/
│
├── streamlit_app.py            # Main Streamlit web UI  
├── student_nn_model.keras      # Trained Neural Network  
├── best_student_model.keras    # Best model via checkpoint  
├── scaler.pkl                  # StandardScaler object  
├── requirements.txt            # Project dependencies  
├── README.md                   # Documentation  
└── data/                       # (Optional) Dataset folder  
```

---

## 🚀 **Running the Project Locally**

### 1️⃣ Clone the repository

```bash
git clone https://github.com/EngMoazHany/student-performance-predictor.git
cd student-performance-predictor
```

### 2️⃣ Create & activate a virtual environment

```bash
python -m venv venv
venv\Scripts\activate
```

### 3️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Run the Streamlit app

```bash
streamlit run streamlit_app.py
```

---

## 🔮 **Features**

* 🎯 **Real-time performance prediction**
* 📊 Supports **multiple machine learning models**
* 🎚 Automatic feature scaling
* 🎨 Modern, clean user interface
* ⚡ Optimized neural network with callbacks
* 📦 Best model auto-saving
* 🧩 Extensible and easy to experiment with

---

## ⭐ **Support the Project**

If you like this project, please:

* ⭐ **Star the repository**
* 🔀 **Fork it**
* 📣 **Share it with others**
* 🤝 **Contribute improvements**

---
👨‍💻 Developed by Moaz Hany

🔥 Passionate Machine Learning Developer
🎨 Building smart tools with beautiful UI
💡 Always learning — Always improving

