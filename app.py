from flask import Flask, request, render_template
import numpy as np
import pickle
import os

# Initialize Flask app
app = Flask(__name__)

# Secret key for session messages (useful for flashing errors)
app.secret_key = "your_secret_key"

# Load the trained model and scaler
try:
    model_path = "model.pkl"
    scaler_path = "standscaler.pkl"
    accuracy_path = "accuracy.pkl"  # Load accuracy if stored

    if os.path.exists(model_path) and os.path.exists(scaler_path):
        model = pickle.load(open(model_path, "rb"))
        scaler = pickle.load(open(scaler_path, "rb"))
        
        # Load accuracy if available
        if os.path.exists(accuracy_path):
            accuracy = pickle.load(open(accuracy_path, "rb"))
        else:
            accuracy = None
    else:
        raise FileNotFoundError("Model or scaler file not found.")
except Exception as e:
    print(f"Error loading model or scaler: {str(e)}")
    model, scaler, accuracy = None, None, None

# Crop dictionary mapping
crop_dict = {
    0: "Rice", 1: "Maize", 2: "Jute", 3: "Cotton",
    4: "Coconut", 5: "Papaya", 6: "Orange", 7: "Apple",
    8: "Muskmelon", 9: "Watermelon", 10: "Grapes", 11: "Mango",
    12: "Banana", 13: "Pomegranate", 14: "Lentil",
    15: "Blackgram", 16: "Mungbean", 17: "Mothbeans",
    18: "Pigeonpeas", 19: "Kidneybeans", 20: "Chickpea",
    21: "Coffee"
}


@app.route('/')
def index():
    return render_template("index.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/contact")
def contact():
    return render_template("contact.html")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Ensure model is loaded
        if model is None or scaler is None:
            return render_template("index.html", result="Error: Model or Scaler not found.")

        # Get user inputs
        N = float(request.form['Nitrogen'])
        P = float(request.form['Phosporus'])
        K = float(request.form['Potassium'])
        temp = float(request.form['Temperature'])
        humidity = float(request.form['Humidity'])
        ph = float(request.form['Ph'])
        rainfall = float(request.form['Rainfall'])

        # Prepare features for model prediction
        feature_list = np.array([[N, P, K, temp, humidity, ph, rainfall]])  
        scaled_features = scaler.transform(feature_list)  

        # Make prediction
        prediction = model.predict(scaled_features)[0]  

        if isinstance(prediction, (np.int64, int)):  # Check if prediction is an integer
            predicted_crop = crop_dict.get(int(prediction), "Unknown Crop")
        elif isinstance(prediction, str):  # If it's already a string, use it directly
            predicted_crop = prediction
        else:
            predicted_crop = "Prediction Error"  # Handle unexpected cases

        return render_template("index.html", result=predicted_crop, accuracy=accuracy)
    
    except Exception as e:
        return render_template("index.html", result=f"Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)
