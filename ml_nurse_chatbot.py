"""
ML-Based Medical Symptom Chatbot
⚠️ FOR EDUCATIONAL PURPOSES ONLY - NOT FOR ACTUAL MEDICAL DIAGNOSIS
"""

import joblib
import pandas as pd
import sys
from pathlib import Path

# ============================================================================
# CONFIGURATION
# ============================================================================

MODEL_FILE = "nurse_model2.pkl"
MIN_CONFIDENCE = 0.3  # Minimum confidence threshold (30%)

# ============================================================================
# LOAD MODEL
# ============================================================================

def load_model():
    """Load the trained model and feature names from file."""
    try:
        # Check if model file exists
        if not Path(MODEL_FILE).exists():
            print(f"❌ Error: Model file '{MODEL_FILE}' not found!")
            print("Please train the model first using the training script.")
            sys.exit(1)
        
        # Load model data
        model_data = joblib.load(MODEL_FILE)
        
        # Handle different save formats
        if isinstance(model_data, tuple):
            # Old format: (model, features)
            model, features = model_data
            print("✓ Model loaded (tuple format)")
        elif isinstance(model_data, dict):
            # New format: dictionary with model, features, etc.
            model = model_data['model']
            features = model_data['features']
            print("✓ Model loaded (dictionary format)")
            
            # Show additional info if available
            if 'accuracy' in model_data:
                print(f"  Model accuracy: {model_data['accuracy']:.2f}%")
        else:
            print("❌ Error: Unknown model format!")
            sys.exit(1)
        
        return model, features
    
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        sys.exit(1)

# Load model at startup
model, FEATURE_NAMES = load_model()

# ============================================================================
# USER INPUT FUNCTIONS
# ============================================================================

def get_yes_no(question):
    """
    Ask a yes/no question and return 1 for yes, 0 for no.
    
    Args:
        question (str): The question to ask
    
    Returns:
        int: 1 if yes, 0 if no
    """
    while True:
        # Add space before (yes/no) for better readability
        ans = input(f"{question} (yes/no): ").strip().lower()
        
        # Accept various forms of yes/no
        if ans in ("yes", "y", "yeah", "yep"):
            return 1
        elif ans in ("no", "n", "nope"):
            return 0
        else:
            print("⚠️  Please type 'yes' or 'no'")

def collect_symptoms():
    """
    Collect symptoms from user based on model's expected features.
    
    Returns:
        list: List of symptom values (1 or 0)
    """
    print("\n📋 Please answer the following questions:")
    print("-" * 50)
    
    symptoms = []
    
    # Map feature names to user-friendly questions
    question_map = {
        "fever": "Do you have a fever?",
        "cough": "Do you have a cough?",
        "headache": "Do you have a headache?",
        "vomiting": "Are you vomiting?",
        "chest_pain": "Do you have chest pain?",
        "fatigue": "Do you feel fatigued or very tired?",
        "diarrhea": "Do you have diarrhea?",
        "shortness_of_breath": "Do you have shortness of breath?",
        "nausea": "Do you feel nauseous?",
        "body_aches": "Do you have body aches?",
        "runny_nose": "Do you have a runny nose?",
        "sore_throat": "Do you have a sore throat?",
        "chills": "Do you have chills?",
        "loss_of_appetite": "Have you lost your appetite?",
        "abdominal_pain": "Do you have abdominal pain?",
        "sweating": "Are you sweating excessively?",
    }
    
    # Ask questions for each feature the model expects
    for feature in FEATURE_NAMES:
        # Get question from map, or create generic question
        question = question_map.get(
            feature, 
            f"Do you have {feature.replace('_', ' ')}?"
        )
        
        answer = get_yes_no(question)
        symptoms.append(answer)
    
    return symptoms

# ============================================================================
# RESPONSE GENERATION
# ============================================================================

def chatbot_response(condition, confidence):
    """
    Generate appropriate response based on predicted condition.
    
    Args:
        condition (str): Predicted condition
        confidence (float): Confidence level (0-1)
    
    Returns:
        str: Response message
    """
    
    # Normalize condition name (handle underscores and case)
    condition = condition.strip().lower().replace("_", " ")
    
    responses = {
        "flu": (
            "You may be experiencing flu-like symptoms.\n\n"
            "💊 Recommendations:\n"
            "  ✔ Get plenty of rest (7-9 hours of sleep)\n"
            "  ✔ Drink warm fluids (water, herbal tea, soup)\n"
            "  ✔ Monitor your temperature regularly\n"
            "  ✔ Avoid contact with others to prevent spreading\n\n"
            "⚠️  If symptoms worsen or last more than 3-5 days, consult a doctor."
        ),

        "cold": (
            "Your symptoms are consistent with a common cold.\n\n"
            "💊 Recommendations:\n"
            "  ✔ Rest well\n"
            "  ✔ Drink warm fluids (especially with honey and lemon)\n"
            "  ✔ Steam inhalation may help nasal congestion\n"
            "  ✔ Avoid cold environments\n\n"
            "⚠️  Medical attention is usually not required unless symptoms worsen\n"
            "    or persist beyond 7-10 days."
        ),

        "food poisoning": (
            "Your symptoms may indicate food poisoning.\n\n"
            "💊 Recommendations:\n"
            "  ✔ Take small sips of water frequently (prevent dehydration)\n"
            "  ✔ Avoid solid foods for a few hours\n"
            "  ✔ When ready, start with bland foods (rice, toast, bananas)\n"
            "  ✔ Rest well\n"
            "  ✔ Avoid dairy, caffeine, and alcohol\n\n"
            "⚠️  Seek medical care if:\n"
            "    • Vomiting continues for more than 2 days\n"
            "    • You see blood in vomit or stool\n"
            "    • Severe dehydration (very dark urine, dizziness)\n"
            "    • High fever (above 101.5°F / 38.6°C)"
        ),

        "gastritis": (
            "Your symptoms may be due to gastritis or indigestion.\n\n"
            "💊 Recommendations:\n"
            "  ✔ Eat small, light meals throughout the day\n"
            "  ✔ Avoid spicy, acidic, or fried foods\n"
            "  ✔ Don't lie down immediately after eating (wait 2-3 hours)\n"
            "  ✔ Drink warm water\n"
            "  ✔ Avoid alcohol and caffeine\n\n"
            "⚠️  Consult a doctor if:\n"
            "    • Discomfort continues for more than a week\n"
            "    • You experience severe pain\n"
            "    • You notice blood in vomit or stool"
        ),

        "migraine": (
            "Your symptoms suggest a migraine or severe headache.\n\n"
            "💊 Recommendations:\n"
            "  ✔ Rest in a dark, quiet room\n"
            "  ✔ Avoid bright lights, loud sounds, and screens\n"
            "  ✔ Apply a cold compress to your forehead\n"
            "  ✔ Stay hydrated\n"
            "  ✔ Try relaxation techniques (deep breathing)\n\n"
            "⚠️  Seek medical advice if:\n"
            "    • Migraines are frequent (more than twice per week)\n"
            "    • Headaches are severe or worsening\n"
            "    • You experience vision changes or confusion\n"
            "    • This is the worst headache you've ever had"
        ),

        "heart issue": (
            "🚨 URGENT: Your symptoms may indicate a SERIOUS CARDIAC CONDITION\n\n"
            "⚠️  DO NOT WAIT - TAKE ACTION NOW:\n"
            "  🚑 Call emergency services (911 in US, 112 in EU, local emergency number)\n"
            "  🚑 Or go to the nearest emergency room IMMEDIATELY\n"
            "  🚑 Do not drive yourself - have someone take you or call ambulance\n\n"
            "While waiting for help:\n"
            "  • Sit down and try to stay calm\n"
            "  • Loosen tight clothing\n"
            "  • If you have aspirin and are not allergic, chew one tablet\n"
            "  • Do not eat or drink anything\n\n"
            "⚠️  Chest pain, shortness of breath, and related symptoms can be\n"
            "    life-threatening. Every minute counts!"
        ),

        "healthy": (
            "✅ You do not appear to have any concerning symptoms at this time.\n\n"
            "💪 To maintain good health:\n"
            "  ✔ Maintain a balanced diet with fruits and vegetables\n"
            "  ✔ Stay physically active (30 minutes daily)\n"
            "  ✔ Get 7-9 hours of sleep per night\n"
            "  ✔ Drink 8 glasses of water daily\n"
            "  ✔ Manage stress through relaxation techniques\n"
            "  ✔ Avoid smoking and limit alcohol\n\n"
            "💡 Regular check-ups with your doctor are still important!"
        )
    }
    
    # Get response for this condition
    response = responses.get(
        condition,
        (
            "⚠️  Your symptoms don't clearly match a known pattern.\n\n"
            "This could mean:\n"
            "  • Your condition requires professional diagnosis\n"
            "  • Symptoms are unusual or complex\n"
            "  • More information is needed\n\n"
            "🏥 Please consult a healthcare professional for proper evaluation."
        )
    )
    
    return response

# ============================================================================
# PREDICTION AND DISPLAY
# ============================================================================

def pretty_label(label):
    """
    Convert model label to human-readable format.
    
    Args:
        label (str): Raw label from model
    
    Returns:
        str: Formatted label
    """
    return label.replace("_", " ").title()

def make_prediction(symptoms):
    """
    Make prediction using the trained model.
    
    Args:
        symptoms (list): List of symptom values
    
    Returns:
        tuple: (prediction, probabilities, confidence)
    """
    try:
        # Create DataFrame with correct feature names
        input_df = pd.DataFrame([symptoms], columns=FEATURE_NAMES)
        
        # Validate input
        if len(symptoms) != len(FEATURE_NAMES):
            raise ValueError(
                f"Expected {len(FEATURE_NAMES)} symptoms, got {len(symptoms)}"
            )
        
        # Make prediction
        prediction = model.predict(input_df)[0]
        
        # Get probabilities
        probabilities = model.predict_proba(input_df)[0]
        
        # Get confidence (highest probability)
        confidence = max(probabilities)
        
        return prediction, probabilities, confidence
    
    except Exception as e:
        print(f"❌ Error making prediction: {e}")
        sys.exit(1)

def display_results(prediction, probabilities, confidence):
    """
    Display prediction results to user.
    
    Args:
        prediction (str): Predicted condition
        probabilities (array): Probability for each class
        confidence (float): Highest probability
    """
    
    print("\n" + "=" * 60)
    print("🤖 DIAGNOSIS RESULTS")
    print("=" * 60)
    
    # Normalize prediction
    prediction = prediction.strip().lower()
    
    # Display main prediction
    print(f"\n🎯 Most Likely Condition: {pretty_label(prediction)}")
    print(f"📊 Confidence Level: {confidence * 100:.1f}%")
    
    # Show confidence indicator
    if confidence >= 0.7:
        print("   ✅ High confidence")
    elif confidence >= 0.4:
        print("   ⚠️  Moderate confidence")
    else:
        print("   ⚠️  Low confidence - results may be unreliable")
    
    # Show top 3 possibilities
    print(f"\n📋 All Possibilities:")
    
    # Get class names and sort by probability
    classes = model.classes_
    class_probs = list(zip(classes, probabilities))
    class_probs.sort(key=lambda x: x[1], reverse=True)
    
    # Display top 3
    for i, (class_name, prob) in enumerate(class_probs[:3], 1):
        bar_length = int(prob * 30)  # Visual bar
        bar = "█" * bar_length + "░" * (30 - bar_length)
        print(f"   {i}. {pretty_label(class_name):20s} {bar} {prob*100:5.1f}%")
    
    # Warning if confidence is too low
    if confidence < MIN_CONFIDENCE:
        print(f"\n⚠️  WARNING: Confidence is below {MIN_CONFIDENCE*100}%")
        print("   The model is uncertain about this diagnosis.")
        print("   Please consult a healthcare professional.")
    
    # Show response for the predicted condition
    print(f"\n{'─' * 60}")
    print("💬 RECOMMENDATIONS:")
    print('─' * 60)
    print(chatbot_response(prediction, confidence))

# ============================================================================
# MAIN PROGRAM
# ============================================================================

def print_disclaimer():
    """Print medical disclaimer."""
    print("\n" + "=" * 60)
    print("⚠️  IMPORTANT MEDICAL DISCLAIMER")
    print("=" * 60)
    print("""
This chatbot is for EDUCATIONAL PURPOSES ONLY.

❌ NOT A SUBSTITUTE for professional medical advice, diagnosis, or treatment
❌ NOT validated by medical professionals
❌ NOT suitable for emergency situations

✅ ALWAYS seek the advice of qualified healthcare providers
✅ NEVER ignore professional medical advice
✅ NEVER delay seeking medical care based on this tool

For EMERGENCIES, call your local emergency number immediately.
""")
    print("=" * 60)

def ask_continue():
    """Ask if user wants to check another set of symptoms."""
    while True:
        response = input("\nWould you like to check another set of symptoms? (yes/no): ").strip().lower()
        if response in ("yes", "y"):
            return True
        elif response in ("no", "n"):
            return False
        else:
            print("⚠️  Please type 'yes' or 'no'")

def main():
    """Main program loop."""
    
    # Show header
    print("\n" + "=" * 60)
    print("🩺 ML-BASED MEDICAL SYMPTOM CHATBOT")
    print("=" * 60)
    print(f"Using model: {MODEL_FILE}")
    print(f"Features expected: {len(FEATURE_NAMES)}")
    
    # Show disclaimer
    print_disclaimer()
    
    # Main loop
    while True:
        try:
            # Collect symptoms
            symptoms = collect_symptoms()
            
            # Make prediction
            prediction, probabilities, confidence = make_prediction(symptoms)
            
            # Display results
            display_results(prediction, probabilities, confidence)
            
            # Ask if user wants to continue
            if not ask_continue():
                break
        
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye! Stay healthy!")
            sys.exit(0)
        except Exception as e:
            print(f"\n❌ An error occurred: {e}")
            print("Please try again or contact support.")
            
            if not ask_continue():
                break
    
    print("\n" + "=" * 60)
    print("👋 Thank you for using the Medical Symptom Chatbot!")
    print("   Remember: Always consult healthcare professionals!")
    print("=" * 60)
    print()

# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    main()