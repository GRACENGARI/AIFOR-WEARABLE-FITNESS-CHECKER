from flask import Flask, render_template, request, jsonify
from activity_classifier import predict_activity, train_models
import os

app = Flask(__name__)

# Train models on startup if they don't exist
if not os.path.exists('decision_tree_model.pkl'):
    print("Training models...")
    train_models()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        steps = int(data.get('steps', 0))
        age = int(data.get('age', 30))
        weight = int(data.get('weight', 70))
        height = int(data.get('height', 170))
        model_type = data.get('model_type', 'decision_tree')
        
        if steps <= 0:
            return jsonify({'error': 'Steps must be greater than 0'}), 400
        
        # Get prediction
        result = predict_activity(steps, age, weight, height, model_type)
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/compare', methods=['POST'])
def compare():
    try:
        data = request.get_json()
        
        steps = int(data.get('steps', 0))
        age = int(data.get('age', 30))
        weight = int(data.get('weight', 70))
        height = int(data.get('height', 170))
        
        if steps <= 0:
            return jsonify({'error': 'Steps must be greater than 0'}), 400
        
        # Get predictions from both models
        dt_result = predict_activity(steps, age, weight, height, 'decision_tree')
        lr_result = predict_activity(steps, age, weight, height, 'logistic_regression')
        
        return jsonify({
            'decision_tree': dt_result,
            'logistic_regression': lr_result
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
