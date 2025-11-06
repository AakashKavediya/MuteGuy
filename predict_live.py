import joblib
import read_serial  # your existing ESP32 serial reading script

# -----------------------------
# 1️⃣ Load the trained model & label encoder
# -----------------------------
model = joblib.load("xgboost_word_model.pkl")
le = joblib.load("label_encoder.pkl")
print("✅ Model and Label Encoder loaded successfully!")

# -----------------------------
# 2️⃣ Function to predict word
# -----------------------------
def predict_word_from_esp():
    """
    Reads latest sensor values from ESP32 and predicts the word.
    """
    reading, err = read_serial.get_latest_reading()
    if err:
        print(f"❌ Error reading from ESP32: {err}")
        return None
    
    # Combine features into a single list: 5 flex + 3 accel + 3 gyro
    sensor_values = reading["flex"] + reading["accel"] + reading["gyro"]
    
    if len(sensor_values) != 11:
        print(f"❌ Invalid sensor length: {len(sensor_values)}")
        return None
    
    # Predict the word
    pred_encoded = model.predict([sensor_values])
    pred_word = le.inverse_transform(pred_encoded)[0]
    return pred_word

# -----------------------------
# 3️⃣ Real-time prediction loop
# -----------------------------
if __name__ == "__main__":
    print("\n🔹 Press Ctrl+C to stop. Predicting words from ESP32 in real-time...\n")
    try:
        while True:
            word = predict_word_from_esp()
            if word:
                print(f"🖐️ Predicted Word: {word}")
    except KeyboardInterrupt:
        print("\n🛑 Stopped real-time prediction.")
        read_serial.close_serial()
