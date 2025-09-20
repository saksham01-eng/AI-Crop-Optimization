from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd
import os

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Load model and encoder
MODEL_DIR = "model"
model = joblib.load(os.path.join(MODEL_DIR, "yield_model.pkl"))
encoder = joblib.load(os.path.join(MODEL_DIR, "onehot_encoder.pkl"))
feature_order = joblib.load(os.path.join(MODEL_DIR, "feature_order.pkl"))

# Numerical columns (for reference)
numerical_cols = ["rainfall_mm", "fertilizer_kg_per_ha"]

@app.route("/")
def home():
    return jsonify({"message": "AI Crop Yield Prediction API is running 🚀"})


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        # Extract inputs
        soil_type = data["Soil_Type"]
        crop = data["Crop"]
        location = data["Location"]
        rainfall = float(data["Rainfall_mm"])
        fertilizer = float(data["Fertilizer_kg_per_ha"])

        # Prepare categorical input dataframe
        cat_df = pd.DataFrame([[soil_type, crop, location]], 
                              columns=["soil_type", "crop", "location"])

        # Transform using OneHotEncoder (handles unseen categories automatically)
        cat_encoded = encoder.transform(cat_df)
        cat_encoded_df = pd.DataFrame(cat_encoded, columns=encoder.get_feature_names_out())

        # Combine with numerical features
        num_df = pd.DataFrame([[rainfall, fertilizer]], columns=numerical_cols)
        input_df = pd.concat([cat_encoded_df, num_df], axis=1)

        # Reorder columns to match training
        input_df = input_df.reindex(columns=feature_order, fill_value=0)

        # Predict yield
        predicted_yield = model.predict(input_df)[0]

        return jsonify({
            "Soil_Type": soil_type,
            "Crop": crop,
            "Location": location,
            "Rainfall_mm": rainfall,
            "Fertilizer_kg_per_ha": fertilizer,
            "Predicted_Yield_quintals_per_acre": round(predicted_yield, 2)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
