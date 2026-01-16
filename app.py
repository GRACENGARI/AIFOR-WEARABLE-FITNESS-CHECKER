from activity_classifier import predict_activity, train_models
import os

def main():
    print("🏃 FITNESS ACTIVITY CLASSIFIER")
    print("="*60)
    
    # Check if models exist, if not train them
    if not os.path.exists('decision_tree_model.pkl'):
        print("Training models for the first time...\n")
        train_models()
    
    print("\n" + "="*60)
    print("Enter your daily activity data:")
    print("="*60)
    
    # Get user input
    try:
        steps = int(input("\n📊 Steps per day: "))
        
        use_advanced = input("Use advanced features? (age, weight, height) [y/n]: ").lower()
        
        if use_advanced == 'y':
            age = int(input("👤 Age: "))
            weight = int(input("⚖️  Weight (kg): "))
            height = int(input("📏 Height (cm): "))
        else:
            age, weight, height = 30, 70, 170  # Default values
        
        print("\n" + "="*60)
        print("🔮 PREDICTIONS")
        print("="*60)
        
        # Get predictions from both models
        dt_result = predict_activity(steps, age, weight, height, 'decision_tree')
        lr_result = predict_activity(steps, age, weight, height, 'logistic_regression')
        
        print(f"\n🌳 Decision Tree Model:")
        print(f"   Activity Level: {dt_result['activity_level']}")
        
        print(f"\n📊 Logistic Regression Model:")
        print(f"   Activity Level: {lr_result['activity_level']}")
        
        print(f"\n💡 RECOMMENDATION:")
        print(f"   {dt_result['recommendation']}")
        
        print("\n" + "="*60)
        
    except ValueError:
        print("❌ Invalid input. Please enter numeric values.")
    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!")

if __name__ == "__main__":
    main()
