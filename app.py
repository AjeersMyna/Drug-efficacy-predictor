import joblib
import numpy as np
import io
import csv
from flask import Flask, request, jsonify, render_template
import shap
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)

# Load the trained model
try:
    model = joblib.load('tuned_random_forest_model.joblib')
except FileNotFoundError:
    print("Error: tuned_random_forest_model.joblib not found. Please ensure it's in the same directory.")
    model = None

# We need a scaler to transform the new data.
dummy_scaler = StandardScaler()
dummy_scaler.fit(np.random.randn(100, 50)) 

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded. Check server logs.'})
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file part in the request.'})

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file.'})

    if file:
        try:
            stream = io.StringIO(file.stream.read().decode("UTF8"))
            csv_reader = csv.reader(stream)
            features = next(csv_reader)
            
            features_array = np.array([float(f) for f in features]).reshape(1, -1)
            scaled_features = dummy_scaler.transform(features_array)
            
            prediction = model.predict(scaled_features)
            result = 'Effective' if prediction[0] == 1 else 'Not Effective'

            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(scaled_features)
            
            if isinstance(shap_values, list) and len(shap_values) == 2:
                prediction_index = int(prediction[0])
                shap_values_for_prediction = shap_values[prediction_index].tolist()[0]
            else:
                shap_values_for_prediction = shap_values.tolist()[0]
            
            return jsonify({
                'prediction': result,
                'shap_values': shap_values_for_prediction
            })
            
        except Exception as e:
            return jsonify({'error': str(e)})

@app.route('/feature_importance', methods=['GET'])
def get_feature_importance():
    if model is None:
        return jsonify({'error': 'Model not loaded.'})
    
    try:
        importances = model.feature_importances_.tolist()
        return jsonify({'importances': importances})
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(port=5000, debug=True)