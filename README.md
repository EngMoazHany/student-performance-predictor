🎓 Student Performance Predictor

A Machine Learning + Neural Network Web App using Streamlit

📌 About the Project

This interactive web application predicts a student's academic Performance Index using Machine Learning and Neural Networks.
The model analyzes multiple behavioral and academic factors such as:

⏳ Daily study hours

📊 Previous academic performance

😴 Sleep duration & quality

🎭 Extracurricular involvement

📄 Number of practiced sample papers

The goal of this project is to provide students with a smart, intuitive tool that offers data-driven insights to help them improve their study efficiency, time management, and overall academic achievement.

🔧 Technologies Used
🧠 Machine Learning

Neural Networks (TensorFlow / Keras)

Decision Tree Regression

Random Forest Regression

Linear & Multiple Regression Models

Feature Scaling (StandardScaler)

Hyperparameter Tuning

🛠 Enhancements & Optimization

EarlyStopping

Learning Rate Scheduler

Dropout Layers

Adam, SGD, RMSProp Optimizers

ModelCheckpoint (Best Model Saving)

🎨 UI / Deployment

Streamlit Web Interface

Interactive Inputs & Live Prediction

Joblib for Model & Scaler Saving

NumPy / Pandas for data handling

📁 Project Structure
student-performance-predictor/
│
├── streamlit_app.py            # Main web UI
├── student_nn_model.keras      # Trained Neural Network model
├── best_student_model.keras    # Best model saved by checkpoint
├── scaler.pkl                  # StandardScaler object
├── requirements.txt            # Project dependencies
├── README.md                   # Documentation
└── data/                       # (Optional) dataset

🚀 Running the Project Locally
1️⃣ Clone the repository
git clone https://github.com/EngMoazHany/student-performance-predictor.git
cd student-performance-predictor

2️⃣ Create & activate virtual environment
python -m venv venv
venv\Scripts\activate

3️⃣ Install dependencies
pip install -r requirements.txt

4️⃣ Run the Streamlit app
streamlit run streamlit_app.py

🔮 Features

🎯 Real-time student performance prediction

📉 Supports multiple regression models

🎚 Automatic feature scaling

🎨 Modern, clean, responsive UI

⚡ Optimized neural network with callbacks

📦 Saves best model automatically

🧩 Easy to extend and experiment with ML models



⭐ Support the Project

If you like this project:

⭐ Star the repository
🔀 Fork it
📣 Share it