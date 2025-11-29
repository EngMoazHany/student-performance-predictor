import customtkinter as ctk
import numpy as np
import joblib
from tensorflow.keras.models import load_model

# Load model & scaler
model = load_model("student_nn_model.keras")
scaler = joblib.load("scaler.pkl")

# App settings
ctk.set_appearance_mode("dark")  # "dark" لو عايز مود أسود
ctk.set_default_color_theme("dark-blue")  # blue, dark-blue, green

app = ctk.CTk()
app.title("Student Performance Predictor")
app.geometry("500x620")


# Predict function
def predict():
    try:
        hours = float(entry_hours.get())
        prev = float(entry_prev.get())
        extra = 1 if entry_extra.get() == "Yes" else 0
        sleep = float(entry_sleep.get())
        papers = float(entry_papers.get())

        data = np.array([[hours, prev, extra, sleep, papers]])
        data_scaled = scaler.transform(data)
        pred = model.predict(data_scaled)[0][0]

        result_label.configure(text=f"Predicted Performance Index: {pred:.2f}")

    except:
        result_label.configure(text="Invalid input!", text_color="red")


# Frame Container
frame = ctk.CTkFrame(app, corner_radius=15)
frame.pack(pady=20, padx=20, fill="both")

title = ctk.CTkLabel(frame, text="Student Performance Predictor",
                     font=("Arial", 22, "bold"))
title.pack(pady=20)

# Inputs
entry_hours = ctk.CTkEntry(frame, placeholder_text="Hours Studied")
entry_hours.pack(pady=10)

entry_prev = ctk.CTkEntry(frame, placeholder_text="Previous Scores")
entry_prev.pack(pady=10)

entry_extra = ctk.CTkOptionMenu(frame, values=["Yes", "No"])
entry_extra.pack(pady=10)

entry_sleep = ctk.CTkEntry(frame, placeholder_text="Sleep Hours")
entry_sleep.pack(pady=10)

entry_papers = ctk.CTkEntry(frame, placeholder_text="Sample Papers Practiced")
entry_papers.pack(pady=10)

predict_btn = ctk.CTkButton(app, text="Predict", command=predict, font=("Arial", 18))
predict_btn.pack(pady=20)

result_label = ctk.CTkLabel(app, text="", font=("Arial", 18))
result_label.pack(pady=10)

app.mainloop()
