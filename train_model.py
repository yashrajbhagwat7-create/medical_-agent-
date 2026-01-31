# ============================================================================
# MEDICAL SYMPTOM CLASSIFIER - EDUCATIONAL PURPOSE ONLY
# ============================================================================

# Import necessary libraries
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd
import joblib

# ============================================================================
# 1. LOAD DATA
# ============================================================================

try:
    # Read CSV file into DataFrame
    data = pd.read_csv("symptoms_data.csv")
    print(f"✓ Data loaded successfully: {len(data)} rows")
except FileNotFoundError:
    print("✗ Error: symptoms_data.csv not found!")
    exit()
except Exception as e:
    print(f"✗ Error loading data: {e}")
    exit()

# ============================================================================
# 2. VALIDATE DATA QUALITY
# ============================================================================

# Check if we have enough data
if len(data) < 100:
    raise ValueError("Insufficient data for training - need at least 100 rows")

# Check if data is empty
if data.empty:
    raise ValueError("Data file is empty!")

print(f"✓ Data validation passed")

# ============================================================================
# 3. DEFINE LABEL MAPPING
# ============================================================================

# Dictionary to standardize condition names
allowed = {
    # Flu variations
    "flu": "flu",
    "severe flu": "flu",
    "low grade fever": "flu",
    
    # Cold variations
    "seasonal cold": "cold",
    "cold": "cold",
    
    # Digestive issues
    "food infection": "food_poisoning",
    "indigestion": "gastritis",
    
    # Headache variations
    "cluster headache": "migraine",
    "tension headache": "migraine",
    "stress headache": "migraine",
    "fever with headache": "migraine",
    
    # Serious conditions (⚠️ DANGEROUS - should not be self-diagnosed)
    "heart issue": "heart_issue",
    "cardiac concern": "heart_issue",
    "respiratory emergency": "heart_issue",
    "severe infection": "heart_issue"
}

# ============================================================================
# 4. CLEAN AND STANDARDIZE LABELS
# ============================================================================

# Ensure condition column exists
if "condition" not in data.columns:
    raise ValueError("Data must have a 'condition' column")

# Clean the condition column
data["condition"] = (data["condition"]
                     .astype(str)           # Convert to string
                     .str.strip()           # Remove whitespace
                     .str.lower())          # Convert to lowercase

# Replace variations with standard names
data["condition"] = data["condition"].replace(allowed)

# ============================================================================
# 5. FILTER OUT RARE CONDITIONS
# ============================================================================

# Count occurrences of each condition
counts = data["condition"].value_counts()
print("\nCondition counts before filtering:")
print(counts)

# Keep only conditions with 3+ samples
valid_conditions = counts[counts >= 3].index
data = data[data["condition"].isin(valid_conditions)]

print(f"\n✓ Kept {len(valid_conditions)} conditions with sufficient data")
print(f"✓ Dataset size after filtering: {len(data)} rows")

# ============================================================================
# 6. PREPARE FEATURES AND TARGET
# ============================================================================

# Separate features (X) and target (y)
X = data.drop("condition", axis=1)  # Features: all columns except condition
y = data["condition"]                 # Target: what we want to predict

# Validate that features are numeric
non_numeric = X.select_dtypes(exclude=['int64', 'float64']).columns
if len(non_numeric) > 0:
    print(f"✗ Error: These columns are not numeric: {list(non_numeric)}")
    print("All feature columns must be numeric (symptoms should be 0/1 or numbers)")
    exit()

print(f"✓ Features prepared: {X.shape[1]} columns, {X.shape[0]} rows")

# ============================================================================
# 7. SPLIT DATA INTO TRAINING AND TESTING SETS
# ============================================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,      # 20% for testing, 80% for training
    random_state=42,    # For reproducibility
    stratify=y          # Keep same proportion of each class
)

print(f"✓ Train set: {len(X_train)} samples")
print(f"✓ Test set: {len(X_test)} samples")

# ============================================================================
# 8. CREATE AND TRAIN MODEL
# ============================================================================

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=200,   # Use 200 decision trees
    max_depth=8,        # Limit tree depth to prevent overfitting
    random_state=42,    # For reproducibility
    n_jobs=-1           # Use all CPU cores
)

print("\n🤖 Training model...")

# Train the model
model.fit(X_train, y_train)

print("✓ Model training complete!")

# ============================================================================
# 9. EVALUATE MODEL PERFORMANCE
# ============================================================================

# Make predictions on test set
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred) * 100
print(f"\n📊 Test Accuracy: {accuracy:.2f}%")

# Cross-validation for more robust estimate
print("\n🔄 Running cross-validation...")
cv_scores = cross_val_score(model, X_train, y_train, cv=5)
print(f"Cross-validation scores: {cv_scores.mean():.2f} (+/- {cv_scores.std():.2f})")

# Detailed classification report
print("\n📋 Detailed Performance Report:")
print(classification_report(y_test, y_pred))

# Feature importance
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print("\n🎯 Top 5 Most Important Features:")
print(feature_importance.head())

# ============================================================================
# 10. SAVE THE MODEL
# ============================================================================

# Save model and feature names
model_data = {
    'model': model,
    'features': list(X.columns),
    'classes': list(model.classes_),
    'accuracy': accuracy
}

joblib.dump(model_data, "nurse_model2.pkl")
print(f"\n💾 Model saved to: nurse_model2.pkl")

# ============================================================================
# 11. IMPORTANT WARNINGS
# ============================================================================

print("\n" + "="*70)
print("⚠️  CRITICAL WARNING ⚠️")
print("="*70)
print("This model is for EDUCATIONAL PURPOSES ONLY!")
print("NEVER use this for actual medical diagnosis!")
print("\nReasons:")
print("  • Insufficient training data")
print("  • No medical validation")
print("  • Serious conditions require professional diagnosis")
print("  • Could delay critical medical care")
print("\nALWAYS consult qualified healthcare professionals for medical advice.")
print("="*70)