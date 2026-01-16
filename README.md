# 🏃 Fitness Activity Classifier

A lightweight ML model that classifies activity levels based on daily steps, just like fitness wearables (Fitbit, Apple Watch).

## 🎯 Features

- **Two ML Models**: Decision Tree & Logistic Regression
- **Simple Input**: Just steps per day (optional: age, weight, height)
- **Smart Output**: 
  - Activity level classification (Sedentary, Lightly Active, Moderately Active, Very Active)
  - Personalized health recommendations

## 📊 Activity Levels

- **Sedentary**: < 5,000 steps/day
- **Lightly Active**: 5,000 - 8,000 steps/day
- **Moderately Active**: 8,000 - 12,000 steps/day
- **Very Active**: > 12,000 steps/day

## 🚀 Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Run the App

```bash
python app.py
```

### Use as Module

```python
from activity_classifier import predict_activity

# Simple prediction (steps only)
result = predict_activity(steps_per_day=10000)

# Advanced prediction (with personal data)
result = predict_activity(
    steps_per_day=10000,
    age=30,
    weight=70,
    height=175,
    model_type='decision_tree'  # or 'logistic_regression'
)

print(f"Activity Level: {result['activity_level']}")
print(f"Recommendation: {result['recommendation']}")
```

## 📁 Files

- `activity_classifier.py` - Core ML models and prediction logic
- `app.py` - Interactive command-line interface
- `requirements.txt` - Python dependencies
- `decision_tree_model.pkl` - Trained Decision Tree model (generated)
- `logistic_regression_model.pkl` - Trained Logistic Regression model (generated)

## 🧪 Example Output

```
📱 Input: 10,000 steps/day | Age: 30 | Weight: 70kg | Height: 175cm
   🌳 Decision Tree: Moderately Active
   📊 Logistic Regression: Moderately Active
   💡 You're meeting WHO activity guidelines! Keep it up
```

## 🎓 Models

Both models are trained on synthetic data that mirrors real-world activity patterns:
- **Decision Tree**: Fast, interpretable, good for rule-based classification
- **Logistic Regression**: Smooth probability-based predictions

Typical accuracy: 95%+

## 💡 Health Recommendations

The system provides smart recommendations based on your activity:
- Sedentary: Suggests step increase targets
- Lightly Active: Encourages progression
- Moderately Active: Confirms WHO guidelines compliance
- Very Active: Reminds about recovery
