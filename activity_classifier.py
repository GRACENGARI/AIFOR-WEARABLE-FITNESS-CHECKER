import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Generate synthetic training data
def generate_training_data(n_samples=1000):
    np.random.seed(42)
    
    data = []
    for _ in range(n_samples):
        age = np.random.randint(18, 80)
        weight = np.random.randint(50, 120)
        height = np.random.randint(150, 200)
        
        # Generate steps based on activity level
        activity = np.random.choice([0, 1, 2, 3])  # 0=Sedentary, 1=Lightly, 2=Moderately, 3=Very Active
        
        if activity == 0:  # Sedentary
            steps = np.random.randint(0, 5000)
        elif activity == 1:  # Lightly Active
            steps = np.random.randint(5000, 8000)
        elif activity == 2:  # Moderately Active
            steps = np.random.randint(8000, 12000)
        else:  # Very Active
            steps = np.random.randint(12000, 25000)
        
        data.append([steps, age, weight, height, activity])
    
    df = pd.DataFrame(data, columns=['steps_per_day', 'age', 'weight', 'height', 'activity_level'])
    return df

# Activity level labels
ACTIVITY_LABELS = {
    0: "Sedentary",
    1: "Lightly Active",
    2: "Moderately Active",
    3: "Very Active"
}

# Generate recommendations
def get_recommendation(steps, activity_level):
    recommendations = {
        0: f"⚠️ Increase daily walking by {5000 - steps:,} steps to reach light activity level",
        1: "💡 Good start! Try adding 3,000 more steps to reach moderate activity",
        2: "✅ You're meeting WHO activity guidelines! Keep it up",
        3: "🌟 Excellent! Consider rest and recovery today to avoid overtraining"
    }
    
    if steps < 5000:
        return recommendations[0]
    elif steps < 8000:
        return recommendations[1]
    elif steps < 12000:
        return recommendations[2]
    else:
        return recommendations[3]

# Train models
def train_models():
    print("🔄 Generating training data...")
    df = generate_training_data(1000)
    
    X = df[['steps_per_day', 'age', 'weight', 'height']]
    y = df['activity_level']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Decision Tree Model
    print("\n🌳 Training Decision Tree...")
    dt_model = DecisionTreeClassifier(max_depth=5, random_state=42)
    dt_model.fit(X_train, y_train)
    dt_pred = dt_model.predict(X_test)
    dt_accuracy = accuracy_score(y_test, dt_pred)
    
    # Logistic Regression Model
    print("📊 Training Logistic Regression...")
    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(X_train, y_train)
    lr_pred = lr_model.predict(X_test)
    lr_accuracy = accuracy_score(y_test, lr_pred)
    
    print(f"\n✅ Decision Tree Accuracy: {dt_accuracy:.2%}")
    print(f"✅ Logistic Regression Accuracy: {lr_accuracy:.2%}")
    
    # Save models
    joblib.dump(dt_model, 'decision_tree_model.pkl')
    joblib.dump(lr_model, 'logistic_regression_model.pkl')
    
    print("\n💾 Models saved successfully!")
    return dt_model, lr_model

# Predict activity level
def predict_activity(steps_per_day, age=30, weight=70, height=170, model_type='decision_tree'):
    try:
        if model_type == 'decision_tree':
            model = joblib.load('decision_tree_model.pkl')
        else:
            model = joblib.load('logistic_regression_model.pkl')
    except:
        print("⚠️ Models not found. Training new models...")
        dt_model, lr_model = train_models()
        model = dt_model if model_type == 'decision_tree' else lr_model
    
    # Prepare input
    input_data = np.array([[steps_per_day, age, weight, height]])
    
    # Predict
    prediction = model.predict(input_data)[0]
    activity_label = ACTIVITY_LABELS[prediction]
    recommendation = get_recommendation(steps_per_day, prediction)
    
    return {
        'steps': steps_per_day,
        'activity_level': activity_label,
        'recommendation': recommendation,
        'model_used': model_type.replace('_', ' ').title()
    }

if __name__ == "__main__":
    # Train models
    train_models()
    
    # Test predictions
    print("\n" + "="*60)
    print("🧪 TESTING PREDICTIONS")
    print("="*60)
    
    test_cases = [
        (2000, 25, 70, 175),
        (6500, 35, 80, 180),
        (10000, 45, 75, 170),
        (15000, 30, 65, 165)
    ]
    
    for steps, age, weight, height in test_cases:
        print(f"\n📱 Input: {steps:,} steps/day | Age: {age} | Weight: {weight}kg | Height: {height}cm")
        
        # Decision Tree prediction
        dt_result = predict_activity(steps, age, weight, height, 'decision_tree')
        print(f"   🌳 Decision Tree: {dt_result['activity_level']}")
        
        # Logistic Regression prediction
        lr_result = predict_activity(steps, age, weight, height, 'logistic_regression')
        print(f"   📊 Logistic Regression: {lr_result['activity_level']}")
        print(f"   💡 {dt_result['recommendation']}")
