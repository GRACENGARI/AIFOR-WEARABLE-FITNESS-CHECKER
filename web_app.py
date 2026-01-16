from flask import Flask, request, jsonify
from activity_classifier import predict_activity, train_models
import os
import json
from datetime import datetime

app = Flask(__name__)

# Train models on startup if they don't exist
if not os.path.exists('decision_tree_model.pkl'):
    print("Training models...")
    train_models()

# Store history
HISTORY_FILE = 'activity_history.json'

def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, 'r') as f:
            return json.load(f)
    return []

def save_history(entry):
    history = load_history()
    history.append(entry)
    # Keep only last 30 entries
    history = history[-30:]
    with open(HISTORY_FILE, 'w') as f:
        json.dump(history, f)

def get_health_insights(steps):
    insights = []
    
    # Calorie estimation (rough estimate: 0.04 calories per step)
    calories = int(steps * 0.04)
    insights.append(f"🔥 Estimated calories burned: {calories} kcal")
    
    # Distance estimation (average: 0.762 meters per step)
    distance_km = round((steps * 0.762) / 1000, 2)
    insights.append(f"📍 Distance covered: {distance_km} km")
    
    # Time estimation (average: 100 steps per minute)
    time_minutes = int(steps / 100)
    hours = time_minutes // 60
    minutes = time_minutes % 60
    if hours > 0:
        insights.append(f"⏱️ Active time: {hours}h {minutes}m")
    else:
        insights.append(f"⏱️ Active time: {minutes} minutes")
    
    # WHO guidelines comparison
    if steps >= 10000:
        insights.append("✅ Exceeds WHO recommended activity level")
    elif steps >= 7500:
        insights.append("👍 Meets WHO recommended activity level")
    else:
        remaining = 10000 - steps
        insights.append(f"📈 {remaining:,} steps away from WHO goal")
    
    return insights

HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Fitness Activity Classifier</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container { max-width: 800px; margin: 0 auto; }
        .header { text-align: center; color: white; margin-bottom: 30px; }
        .header h1 { font-size: 2.5em; margin-bottom: 10px; }
        .header p { font-size: 1.1em; opacity: 0.9; }
        .card {
            background: white;
            border-radius: 20px;
            padding: 30px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            margin-bottom: 20px;
        }
        .input-group { margin-bottom: 20px; }
        .input-group label {
            display: block;
            margin-bottom: 8px;
            color: #333;
            font-weight: 600;
        }
        .input-group input {
            width: 100%;
            padding: 12px;
            border: 2px solid #e0e0e0;
            border-radius: 10px;
            font-size: 16px;
            transition: border-color 0.3s;
        }
        .input-group input:focus { outline: none; border-color: #667eea; }
        .toggle-advanced {
            color: #667eea;
            cursor: pointer;
            text-decoration: underline;
            margin-bottom: 15px;
            display: inline-block;
        }
        .advanced-inputs { display: none; }
        .advanced-inputs.show { display: block; }
        .button-group { display: flex; gap: 10px; margin-top: 25px; }
        button {
            flex: 1;
            padding: 15px;
            border: none;
            border-radius: 10px;
            font-size: 16px;
            font-weight: 600;
            cursor: pointer;
            transition: transform 0.2s, box-shadow 0.2s;
        }
        button:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        }
        .btn-primary {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
        }
        .btn-secondary {
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            color: white;
        }
        .results { display: none; margin-top: 20px; }
        .results.show { display: block; }
        .result-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 25px;
            border-radius: 15px;
            margin-bottom: 15px;
        }
        .result-card h3 { margin-bottom: 15px; font-size: 1.3em; }
        .activity-level { font-size: 2em; font-weight: bold; margin: 15px 0; }
        .recommendation {
            background: rgba(255,255,255,0.2);
            padding: 15px;
            border-radius: 10px;
            margin-top: 15px;
        }
        .comparison { display: grid; grid-template-columns: 1fr 1fr; gap: 15px; }
        .model-result { background: white; color: #333; padding: 20px; border-radius: 10px; }
        .model-result h4 { color: #667eea; margin-bottom: 10px; }
        .loading { display: none; text-align: center; padding: 20px; }
        .loading.show { display: block; }
        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 0 auto;
        }
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        .error {
            background: #ff4444;
            color: white;
            padding: 15px;
            border-radius: 10px;
            margin-top: 15px;
            display: none;
        }
        .error.show { display: block; }
        .insights {
            background: #f8f9fa;
            padding: 20px;
            border-radius: 10px;
            margin-top: 15px;
        }
        .insights h4 {
            color: #667eea;
            margin-bottom: 15px;
            font-size: 1.1em;
        }
        .insights ul {
            list-style: none;
            padding: 0;
        }
        .insights li {
            padding: 8px 0;
            color: #333;
            font-size: 0.95em;
        }
        .history-btn {
            background: #667eea;
            color: white;
            padding: 10px 20px;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            margin-top: 15px;
            font-size: 14px;
        }
        .history-btn:hover {
            background: #5568d3;
        }
        .history-section {
            display: none;
            margin-top: 20px;
            background: #f8f9fa;
            padding: 20px;
            border-radius: 10px;
        }
        .history-section.show {
            display: block;
        }
        .history-item {
            background: white;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 10px;
            border-left: 4px solid #667eea;
        }
        .history-item .date {
            color: #666;
            font-size: 0.85em;
            margin-bottom: 5px;
        }
        .history-item .steps-count {
            font-size: 1.2em;
            font-weight: bold;
            color: #667eea;
        }
        .chart-container {
            margin-top: 20px;
            background: white;
            padding: 20px;
            border-radius: 10px;
        }
        @media (max-width: 768px) {
            .comparison {
                grid-template-columns: 1fr;
            }
            .header h1 {
                font-size: 1.8em;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🏃 Fitness Activity Classifier</h1>
            <p>AI-powered activity level prediction, just like your fitness wearable</p>
        </div>
        <div class="card">
            <form id="activityForm">
                <div class="input-group">
                    <label for="steps">📊 Steps per Day *</label>
                    <input type="number" id="steps" name="steps" placeholder="e.g., 10000" required min="0">
                </div>
                <span class="toggle-advanced" onclick="toggleAdvanced()">
                    ⚙️ Advanced Options (Age, Weight, Height)
                </span>
                <div class="advanced-inputs" id="advancedInputs">
                    <div class="input-group">
                        <label for="age">👤 Age</label>
                        <input type="number" id="age" name="age" placeholder="e.g., 30" value="30" min="1" max="120">
                    </div>
                    <div class="input-group">
                        <label for="weight">⚖️ Weight (kg)</label>
                        <input type="number" id="weight" name="weight" placeholder="e.g., 70" value="70" min="1" max="300">
                    </div>
                    <div class="input-group">
                        <label for="height">📏 Height (cm)</label>
                        <input type="number" id="height" name="height" placeholder="e.g., 170" value="170" min="1" max="300">
                    </div>
                </div>
                <div class="button-group">
                    <button type="submit" class="btn-primary">🔮 Predict Activity</button>
                    <button type="button" class="btn-secondary" onclick="compareModels()">📊 Compare Models</button>
                </div>
            </form>
            <div class="loading" id="loading">
                <div class="spinner"></div>
                <p style="margin-top: 10px;">Analyzing your activity...</p>
            </div>
            <div class="error" id="error"></div>
            <div class="results" id="results"></div>
            <button class="history-btn" onclick="toggleHistory()">📊 View History</button>
            <div class="history-section" id="historySection">
                <h4 style="color: #667eea; margin-bottom: 15px;">Recent Activity History</h4>
                <div id="historyList"></div>
            </div>
        </div>
    </div>
    <script>
        function toggleAdvanced() {
            document.getElementById('advancedInputs').classList.toggle('show');
        }
        function showLoading() {
            document.getElementById('loading').classList.add('show');
            document.getElementById('results').classList.remove('show');
            document.getElementById('error').classList.remove('show');
        }
        function hideLoading() {
            document.getElementById('loading').classList.remove('show');
        }
        function showError(message) {
            const errorDiv = document.getElementById('error');
            errorDiv.textContent = '❌ ' + message;
            errorDiv.classList.add('show');
        }
        function getFormData() {
            return {
                steps: document.getElementById('steps').value,
                age: document.getElementById('age').value,
                weight: document.getElementById('weight').value,
                height: document.getElementById('height').value
            };
        }
        document.getElementById('activityForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            showLoading();
            const data = getFormData();
            data.model_type = 'decision_tree';
            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(data)
                });
                const result = await response.json();
                hideLoading();
                if (response.ok) {
                    displaySingleResult(result);
                } else {
                    showError(result.error || 'Prediction failed');
                }
            } catch (error) {
                hideLoading();
                showError('Network error. Please try again.');
            }
        });
        async function compareModels() {
            showLoading();
            const data = getFormData();
            try {
                const response = await fetch('/compare', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(data)
                });
                const result = await response.json();
                hideLoading();
                if (response.ok) {
                    displayComparison(result);
                } else {
                    showError(result.error || 'Comparison failed');
                }
            } catch (error) {
                hideLoading();
                showError('Network error. Please try again.');
            }
        }
        function displaySingleResult(result) {
            const resultsDiv = document.getElementById('results');
            
            let insightsHTML = '';
            if (result.insights && result.insights.length > 0) {
                insightsHTML = `
                    <div class="insights">
                        <h4>💡 Health Insights</h4>
                        <ul>
                            ${result.insights.map(insight => `<li>${insight}</li>`).join('')}
                        </ul>
                    </div>
                `;
            }
            
            resultsDiv.innerHTML = `
                <div class="result-card">
                    <h3>🎯 ${result.model_used}</h3>
                    <div class="activity-level">${result.activity_level}</div>
                    <p><strong>Steps:</strong> ${result.steps.toLocaleString()} per day</p>
                    <div class="recommendation">
                        <strong>💡 Recommendation:</strong><br>
                        ${result.recommendation}
                    </div>
                    ${insightsHTML}
                </div>
            `;
            resultsDiv.classList.add('show');
            
            // Save to history
            saveToHistory(result);
        }
        function displayComparison(result) {
            const resultsDiv = document.getElementById('results');
            
            let insightsHTML = '';
            if (result.decision_tree.insights && result.decision_tree.insights.length > 0) {
                insightsHTML = `
                    <div class="insights">
                        <h4>💡 Health Insights</h4>
                        <ul>
                            ${result.decision_tree.insights.map(insight => `<li>${insight}</li>`).join('')}
                        </ul>
                    </div>
                `;
            }
            
            resultsDiv.innerHTML = `
                <h3 style="margin-bottom: 15px; color: #333;">📊 Model Comparison</h3>
                <div class="comparison">
                    <div class="model-result">
                        <h4>🌳 Decision Tree</h4>
                        <p style="font-size: 1.5em; font-weight: bold; margin: 10px 0;">
                            ${result.decision_tree.activity_level}
                        </p>
                    </div>
                    <div class="model-result">
                        <h4>📈 Logistic Regression</h4>
                        <p style="font-size: 1.5em; font-weight: bold; margin: 10px 0;">
                            ${result.logistic_regression.activity_level}
                        </p>
                    </div>
                </div>
                <div class="result-card" style="margin-top: 15px;">
                    <div class="recommendation">
                        <strong>💡 Recommendation:</strong><br>
                        ${result.decision_tree.recommendation}
                    </div>
                    ${insightsHTML}
                </div>
            `;
            resultsDiv.classList.add('show');
            
            // Save to history
            saveToHistory(result.decision_tree);
        }
        
        function saveToHistory(result) {
            fetch('/save_history', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(result)
            });
        }
        
        function toggleHistory() {
            const historySection = document.getElementById('historySection');
            historySection.classList.toggle('show');
            
            if (historySection.classList.contains('show')) {
                loadHistory();
            }
        }
        
        async function loadHistory() {
            try {
                const response = await fetch('/get_history');
                const history = await response.json();
                
                const historyList = document.getElementById('historyList');
                
                if (history.length === 0) {
                    historyList.innerHTML = '<p style="color: #666;">No history yet. Make your first prediction!</p>';
                    return;
                }
                
                historyList.innerHTML = history.reverse().map(item => `
                    <div class="history-item">
                        <div class="date">${item.timestamp}</div>
                        <div class="steps-count">${item.steps.toLocaleString()} steps</div>
                        <div style="color: #333; margin-top: 5px;">${item.activity_level}</div>
                    </div>
                `).join('');
            } catch (error) {
                console.error('Failed to load history:', error);
            }
        }
    </script>
</body>
</html>
'''

@app.route('/')
def index():
    return HTML_TEMPLATE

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
        
        result = predict_activity(steps, age, weight, height, model_type)
        
        # Add health insights
        result['insights'] = get_health_insights(steps)
        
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
        
        dt_result = predict_activity(steps, age, weight, height, 'decision_tree')
        lr_result = predict_activity(steps, age, weight, height, 'logistic_regression')
        
        # Add health insights
        insights = get_health_insights(steps)
        dt_result['insights'] = insights
        lr_result['insights'] = insights
        
        return jsonify({
            'decision_tree': dt_result,
            'logistic_regression': lr_result
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/save_history', methods=['POST'])
def save_history_route():
    try:
        data = request.get_json()
        entry = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'steps': data.get('steps'),
            'activity_level': data.get('activity_level'),
            'model_used': data.get('model_used')
        }
        save_history(entry)
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/get_history', methods=['GET'])
def get_history():
    try:
        history = load_history()
        return jsonify(history)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
