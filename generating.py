"""
Medical Symptom Dataset Generator
==================================

This script generates a synthetic dataset of medical symptoms and conditions
for training a machine learning classifier.

⚠️  IMPORTANT: This is for EDUCATIONAL PURPOSES ONLY
    - Not for actual medical diagnosis
    - Patterns are simplified representations
    - Always consult healthcare professionals for real medical advice

Features Generated:
-------------------
- fever: Elevated body temperature
- cough: Persistent coughing
- headache: Head pain of any intensity
- vomiting: Throwing up
- chest_pain: Pain or discomfort in chest area
- fatigue: Extreme tiredness or weakness
- diarrhea: Loose or watery bowel movements
- shortness_of_breath: Difficulty breathing
- runny_nose: Nasal discharge
- sore_throat: Throat pain or irritation
- body_aches: Muscle or joint pain
- chills: Feeling cold with shivering
- loss_of_appetite: Reduced desire to eat
- nausea: Feeling sick to stomach
- sweating: Excessive perspiration
- dizziness: Feeling lightheaded or unsteady
- abdominal_pain: Stomach or belly pain
- congestion: Stuffy nose or nasal blockage

Conditions:
-----------
1. flu: Influenza virus infection
2. cold: Common cold
3. food_poisoning: Foodborne illness
4. gastritis: Stomach inflammation/indigestion
5. migraine: Severe headache
6. heart_issue: Cardiac problems (EMERGENCY)
7. healthy: No significant symptoms

Author: ML Medical Education Project
Date: 2025
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime
from pathlib import Path

# ============================================================================
# CONFIGURATION
# ============================================================================

# Random seed for reproducibility
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# Output file configuration
OUTPUT_FILE = "symptoms_data.csv"
OUTPUT_DIR = Path(".")

# Dataset size configuration
SAMPLES_PER_CONDITION = {
    "flu": 250,
    "cold": 220,
    "food_poisoning": 200,
    "gastritis": 180,
    "migraine": 200,
    "heart_issue": 180,
    "healthy": 200
}

# All symptom features
ALL_SYMPTOMS = [
    "fever",
    "cough",
    "headache",
    "vomiting",
    "chest_pain",
    "fatigue",
    "diarrhea",
    "shortness_of_breath",
    "runny_nose",
    "sore_throat",
    "body_aches",
    "chills",
    "loss_of_appetite",
    "nausea",
    "sweating",
    "dizziness",
    "abdominal_pain",
    "congestion"
]

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def create_symptom_dict(symptom_values):
    """
    Create a symptom dictionary from a list of values.
    
    Args:
        symptom_values (list): List of 0s and 1s corresponding to ALL_SYMPTOMS
    
    Returns:
        dict: Symptom dictionary
    """
    if len(symptom_values) != len(ALL_SYMPTOMS):
        raise ValueError(f"Expected {len(ALL_SYMPTOMS)} values, got {len(symptom_values)}")
    
    return {symptom: value for symptom, value in zip(ALL_SYMPTOMS, symptom_values)}


def add_realistic_variation(symptoms, core_symptoms, variation_rate=0.10):
    """
    Add medically realistic variation to symptom patterns.
    
    Core symptoms (defining features) are kept stable with 95% consistency.
    Non-core symptoms can vary more to represent individual differences.
    
    Args:
        symptoms (dict): Base symptom pattern
        core_symptoms (list): List of core symptom names that should be stable
        variation_rate (float): Variation rate for non-core symptoms
    
    Returns:
        dict: Modified symptom dictionary
    """
    varied = symptoms.copy()
    
    for symptom, value in symptoms.items():
        is_core = symptom in core_symptoms
        
        if is_core:
            # Core symptoms: 95% chance to stay the same
            if random.random() < 0.05:
                varied[symptom] = 1 - value
        else:
            # Non-core symptoms: more variation allowed
            if value == 1:
                # Present symptom: might be absent in mild cases
                if random.random() < variation_rate:
                    varied[symptom] = 0
            else:
                # Absent symptom: might appear as comorbidity
                if random.random() < (variation_rate / 2):
                    varied[symptom] = 1
    
    return varied


def generate_samples_from_patterns(condition, patterns, num_samples):
    """
    Generate samples for a condition using weighted patterns.
    
    Args:
        condition (str): Condition name
        patterns (list): List of (symptom_dict, weight, core_symptoms) tuples
        num_samples (int): Total number of samples to generate
    
    Returns:
        list: List of sample dictionaries
    """
    samples = []
    
    # Extract weights
    weights = [w for _, w, _ in patterns]
    total_weight = sum(weights)
    
    # Generate samples for each pattern
    for symptom_dict, weight, core_symptoms in patterns:
        # Calculate number of samples for this pattern
        pattern_count = int((weight / total_weight) * num_samples)
        
        for _ in range(pattern_count):
            # Add realistic variation
            sample = add_realistic_variation(symptom_dict, core_symptoms)
            
            # Add condition label
            sample["condition"] = condition
            
            samples.append(sample)
    
    # If we're short due to rounding, add a few more from first pattern
    while len(samples) < num_samples:
        symptom_dict, _, core_symptoms = patterns[0]
        sample = add_realistic_variation(symptom_dict, core_symptoms)
        sample["condition"] = condition
        samples.append(sample)
    
    return samples


# ============================================================================
# CONDITION PATTERNS
# ============================================================================

def get_flu_patterns():
    """
    Generate flu symptom patterns.
    
    Influenza typically presents with sudden onset of fever, cough, body aches,
    and fatigue. Severity can range from mild to severe.
    """
    patterns = [
        # Mild flu (30%) - Low fever, mild symptoms
        (
            create_symptom_dict([
                1, 1, 1, 0,  # fever, cough, headache, no vomiting
                0, 1, 0, 0,  # no chest_pain, fatigue, no diarrhea, no shortness
                1, 1, 1, 1,  # runny_nose, sore_throat, body_aches, chills
                0, 0, 0, 0,  # no loss_appetite, no nausea, no sweating, no dizziness
                0, 1         # no abdominal_pain, congestion
            ]),
            30,
            ["fever", "cough", "fatigue"]  # Core symptoms
        ),
        
        # Moderate flu (50%) - Higher fever, more symptoms
        (
            create_symptom_dict([
                1, 1, 1, 0,  # fever, cough, headache, no vomiting
                0, 1, 0, 0,  # no chest_pain, fatigue, no diarrhea, no shortness
                1, 1, 1, 1,  # runny_nose, sore_throat, body_aches, chills
                1, 0, 1, 0,  # loss_appetite, no nausea, sweating, no dizziness
                0, 1         # no abdominal_pain, congestion
            ]),
            50,
            ["fever", "cough", "fatigue", "body_aches"]
        ),
        
        # Severe flu (20%) - High fever, multiple symptoms
        (
            create_symptom_dict([
                1, 1, 1, 1,  # fever, cough, headache, vomiting
                0, 1, 1, 0,  # no chest_pain, fatigue, diarrhea, no shortness
                1, 1, 1, 1,  # runny_nose, sore_throat, body_aches, chills
                1, 1, 1, 1,  # loss_appetite, nausea, sweating, dizziness
                1, 1         # abdominal_pain, congestion
            ]),
            20,
            ["fever", "cough", "fatigue", "body_aches", "chills"]
        )
    ]
    
    return patterns


def get_cold_patterns():
    """
    Generate common cold symptom patterns.
    
    Common cold typically presents with nasal symptoms, sore throat, and cough.
    Usually no fever or mild fever only.
    """
    patterns = [
        # Typical cold (60%) - Nasal symptoms dominant
        (
            create_symptom_dict([
                0, 1, 1, 0,  # no fever, cough, headache, no vomiting
                0, 0, 0, 0,  # no chest_pain, no fatigue, no diarrhea, no shortness
                1, 1, 0, 0,  # runny_nose, sore_throat, no body_aches, no chills
                0, 0, 0, 0,  # no loss_appetite, no nausea, no sweating, no dizziness
                0, 1         # no abdominal_pain, congestion
            ]),
            60,
            ["cough", "runny_nose", "sore_throat", "congestion"]
        ),
        
        # Cold with mild fatigue (30%)
        (
            create_symptom_dict([
                0, 1, 1, 0,  # no fever, cough, headache, no vomiting
                0, 1, 0, 0,  # no chest_pain, fatigue, no diarrhea, no shortness
                1, 1, 0, 0,  # runny_nose, sore_throat, no body_aches, no chills
                0, 0, 0, 0,  # no loss_appetite, no nausea, no sweating, no dizziness
                0, 1         # no abdominal_pain, congestion
            ]),
            30,
            ["cough", "runny_nose", "sore_throat"]
        ),
        
        # Cold with low-grade fever (10%)
        (
            create_symptom_dict([
                1, 1, 1, 0,  # fever, cough, headache, no vomiting
                0, 1, 0, 0,  # no chest_pain, fatigue, no diarrhea, no shortness
                1, 1, 1, 0,  # runny_nose, sore_throat, body_aches, no chills
                0, 0, 0, 0,  # no loss_appetite, no nausea, no sweating, no dizziness
                0, 1         # no abdominal_pain, congestion
            ]),
            10,
            ["cough", "runny_nose", "sore_throat", "congestion"]
        )
    ]
    
    return patterns


def get_food_poisoning_patterns():
    """
    Generate food poisoning symptom patterns.
    
    Food poisoning typically presents with sudden onset of nausea, vomiting,
    diarrhea, and abdominal pain. May include fever in bacterial infections.
    """
    patterns = [
        # Mild food poisoning (30%) - Mainly GI symptoms
        (
            create_symptom_dict([
                0, 0, 0, 1,  # no fever, no cough, no headache, vomiting
                0, 0, 1, 0,  # no chest_pain, no fatigue, diarrhea, no shortness
                0, 0, 0, 0,  # no runny_nose, no sore_throat, no body_aches, no chills
                1, 1, 0, 0,  # loss_appetite, nausea, no sweating, no dizziness
                1, 0         # abdominal_pain, no congestion
            ]),
            30,
            ["vomiting", "diarrhea", "nausea", "abdominal_pain"]
        ),
        
        # Moderate food poisoning (50%) - More symptoms
        (
            create_symptom_dict([
                0, 0, 1, 1,  # no fever, no cough, headache, vomiting
                0, 1, 1, 0,  # no chest_pain, fatigue, diarrhea, no shortness
                0, 0, 1, 0,  # no runny_nose, no sore_throat, body_aches, no chills
                1, 1, 0, 1,  # loss_appetite, nausea, no sweating, dizziness
                1, 0         # abdominal_pain, no congestion
            ]),
            50,
            ["vomiting", "diarrhea", "nausea", "abdominal_pain"]
        ),
        
        # Severe food poisoning (20%) - With fever, dehydration signs
        (
            create_symptom_dict([
                1, 0, 1, 1,  # fever, no cough, headache, vomiting
                0, 1, 1, 0,  # no chest_pain, fatigue, diarrhea, no shortness
                0, 0, 1, 1,  # no runny_nose, no sore_throat, body_aches, chills
                1, 1, 1, 1,  # loss_appetite, nausea, sweating, dizziness
                1, 0         # abdominal_pain, no congestion
            ]),
            20,
            ["vomiting", "diarrhea", "nausea", "abdominal_pain", "fever"]
        )
    ]
    
    return patterns


def get_gastritis_patterns():
    """
    Generate gastritis/indigestion symptom patterns.
    
    Gastritis typically presents with upper abdominal discomfort, nausea,
    and sometimes vomiting. Usually no diarrhea (unlike food poisoning).
    """
    patterns = [
        # Mild gastritis (50%) - Nausea and discomfort
        (
            create_symptom_dict([
                0, 0, 0, 0,  # no fever, no cough, no headache, no vomiting
                0, 0, 0, 0,  # no chest_pain, no fatigue, no diarrhea, no shortness
                0, 0, 0, 0,  # no runny_nose, no sore_throat, no body_aches, no chills
                1, 1, 0, 0,  # loss_appetite, nausea, no sweating, no dizziness
                1, 0         # abdominal_pain, no congestion
            ]),
            50,
            ["nausea", "abdominal_pain"]
        ),
        
        # Moderate gastritis (35%) - With vomiting
        (
            create_symptom_dict([
                0, 0, 1, 1,  # no fever, no cough, headache, vomiting
                0, 1, 0, 0,  # no chest_pain, fatigue, no diarrhea, no shortness
                0, 0, 0, 0,  # no runny_nose, no sore_throat, no body_aches, no chills
                1, 1, 0, 0,  # loss_appetite, nausea, no sweating, no dizziness
                1, 0         # abdominal_pain, no congestion
            ]),
            35,
            ["vomiting", "nausea", "abdominal_pain"]
        ),
        
        # Severe gastritis (15%) - Intense symptoms
        (
            create_symptom_dict([
                0, 0, 1, 1,  # no fever, no cough, headache, vomiting
                0, 1, 0, 0,  # no chest_pain, fatigue, no diarrhea, no shortness
                0, 0, 0, 0,  # no runny_nose, no sore_throat, no body_aches, no chills
                1, 1, 1, 1,  # loss_appetite, nausea, sweating, dizziness
                1, 0         # abdominal_pain, no congestion
            ]),
            15,
            ["vomiting", "nausea", "abdominal_pain"]
        )
    ]
    
    return patterns


def get_migraine_patterns():
    """
    Generate migraine symptom patterns.
    
    Migraine typically presents with severe headache, often with nausea,
    sensitivity to light/sound (represented by dizziness), and fatigue.
    """
    patterns = [
        # Classic migraine (50%) - Headache with some accompanying symptoms
        (
            create_symptom_dict([
                0, 0, 1, 0,  # no fever, no cough, headache, no vomiting
                0, 1, 0, 0,  # no chest_pain, fatigue, no diarrhea, no shortness
                0, 0, 0, 0,  # no runny_nose, no sore_throat, no body_aches, no chills
                0, 1, 0, 1,  # no loss_appetite, nausea, no sweating, dizziness
                0, 0         # no abdominal_pain, no congestion
            ]),
            50,
            ["headache"]
        ),
        
        # Migraine with nausea (35%) - More intense
        (
            create_symptom_dict([
                0, 0, 1, 1,  # no fever, no cough, headache, vomiting
                0, 1, 0, 0,  # no chest_pain, fatigue, no diarrhea, no shortness
                0, 0, 0, 0,  # no runny_nose, no sore_throat, no body_aches, no chills
                1, 1, 0, 1,  # loss_appetite, nausea, no sweating, dizziness
                0, 0         # no abdominal_pain, no congestion
            ]),
            35,
            ["headache", "nausea"]
        ),
        
        # Severe migraine (15%) - Multiple symptoms
        (
            create_symptom_dict([
                0, 0, 1, 1,  # no fever, no cough, headache, vomiting
                0, 1, 1, 0,  # no chest_pain, fatigue, diarrhea, no shortness
                0, 0, 1, 0,  # no runny_nose, no sore_throat, body_aches, no chills
                1, 1, 1, 1,  # loss_appetite, nausea, sweating, dizziness
                1, 0         # abdominal_pain, no congestion
            ]),
            15,
            ["headache", "nausea", "vomiting"]
        )
    ]
    
    return patterns


def get_heart_issue_patterns():
    """
    Generate heart issue symptom patterns.
    
    ⚠️  CRITICAL: These are EMERGENCY symptoms requiring immediate medical attention.
    Cardiac issues can present in various ways, including chest pain, shortness
    of breath, fatigue, nausea, and sweating.
    """
    patterns = [
        # Classic presentation (40%) - Chest pain + shortness of breath
        (
            create_symptom_dict([
                0, 0, 0, 0,  # no fever, no cough, no headache, no vomiting
                1, 1, 0, 1,  # chest_pain, fatigue, no diarrhea, shortness_of_breath
                0, 0, 0, 0,  # no runny_nose, no sore_throat, no body_aches, no chills
                0, 0, 1, 1,  # no loss_appetite, no nausea, sweating, dizziness
                0, 0         # no abdominal_pain, no congestion
            ]),
            40,
            ["chest_pain", "shortness_of_breath"]
        ),
        
        # With nausea (30%) - GI symptoms can occur with cardiac events
        (
            create_symptom_dict([
                0, 0, 0, 1,  # no fever, no cough, no headache, vomiting
                1, 1, 0, 1,  # chest_pain, fatigue, no diarrhea, shortness_of_breath
                0, 0, 0, 0,  # no runny_nose, no sore_throat, no body_aches, no chills
                0, 1, 1, 1,  # no loss_appetite, nausea, sweating, dizziness
                0, 0         # no abdominal_pain, no congestion
            ]),
            30,
            ["chest_pain", "shortness_of_breath", "nausea"]
        ),
        
        # Atypical presentation (20%) - Less obvious symptoms
        (
            create_symptom_dict([
                0, 0, 1, 1,  # no fever, no cough, headache, vomiting
                1, 1, 0, 1,  # chest_pain, fatigue, no diarrhea, shortness_of_breath
                0, 0, 1, 0,  # no runny_nose, no sore_throat, body_aches, no chills
                1, 1, 1, 1,  # loss_appetite, nausea, sweating, dizziness
                1, 0         # abdominal_pain, no congestion
            ]),
            20,
            ["chest_pain", "shortness_of_breath", "fatigue"]
        ),
        
        # Silent/unusual (10%) - Mainly fatigue and shortness of breath
        (
            create_symptom_dict([
                0, 0, 0, 0,  # no fever, no cough, no headache, no vomiting
                0, 1, 0, 1,  # no chest_pain, fatigue, no diarrhea, shortness_of_breath
                0, 0, 0, 0,  # no runny_nose, no sore_throat, no body_aches, no chills
                0, 0, 1, 1,  # no loss_appetite, no nausea, sweating, dizziness
                0, 0         # no abdominal_pain, no congestion
            ]),
            10,
            ["shortness_of_breath", "fatigue"]
        )
    ]
    
    return patterns


def get_healthy_patterns():
    """
    Generate healthy/no condition symptom patterns.
    
    Represents people with no significant illness - either completely symptom-free
    or with very minor, isolated symptoms that don't indicate disease.
    """
    patterns = [
        # Completely healthy (70%) - No symptoms
        (
            create_symptom_dict([
                0, 0, 0, 0,  # no fever, no cough, no headache, no vomiting
                0, 0, 0, 0,  # no chest_pain, no fatigue, no diarrhea, no shortness
                0, 0, 0, 0,  # no runny_nose, no sore_throat, no body_aches, no chills
                0, 0, 0, 0,  # no loss_appetite, no nausea, no sweating, no dizziness
                0, 0         # no abdominal_pain, no congestion
            ]),
            70,
            []  # No core symptoms
        ),
        
        # Minor fatigue only (15%) - Possibly from lack of sleep, not illness
        (
            create_symptom_dict([
                0, 0, 0, 0,  # no fever, no cough, no headache, no vomiting
                0, 1, 0, 0,  # no chest_pain, fatigue, no diarrhea, no shortness
                0, 0, 0, 0,  # no runny_nose, no sore_throat, no body_aches, no chills
                0, 0, 0, 0,  # no loss_appetite, no nausea, no sweating, no dizziness
                0, 0         # no abdominal_pain, no congestion
            ]),
            15,
            []
        ),
        
        # Minor headache only (10%) - Possibly from stress, not disease
        (
            create_symptom_dict([
                0, 0, 1, 0,  # no fever, no cough, headache, no vomiting
                0, 0, 0, 0,  # no chest_pain, no fatigue, no diarrhea, no shortness
                0, 0, 0, 0,  # no runny_nose, no sore_throat, no body_aches, no chills
                0, 0, 0, 0,  # no loss_appetite, no nausea, no sweating, no dizziness
                0, 0         # no abdominal_pain, no congestion
            ]),
            10,
            []
        ),
        
        # Very minor symptoms (5%) - Minimal, non-concerning
        (
            create_symptom_dict([
                0, 0, 0, 0,  # no fever, no cough, no headache, no vomiting
                0, 1, 0, 0,  # no chest_pain, fatigue, no diarrhea, no shortness
                0, 0, 0, 0,  # no runny_nose, no sore_throat, no body_aches, no chills
                0, 0, 0, 0,  # no loss_appetite, no nausea, no sweating, no dizziness
                0, 1         # no abdominal_pain, congestion
            ]),
            5,
            []
        )
    ]
    
    return patterns


# ============================================================================
# MAIN DATA GENERATION
# ============================================================================

def generate_dataset():
    """
    Generate the complete medical symptom dataset.
    
    Returns:
        pd.DataFrame: Complete dataset with all conditions
    """
    
    print("=" * 80)
    print("🏥 MEDICAL SYMPTOM DATASET GENERATOR")
    print("=" * 80)
    print(f"Random Seed: {RANDOM_SEED}")
    print(f"Number of Features: {len(ALL_SYMPTOMS)}")
    print(f"Number of Conditions: {len(SAMPLES_PER_CONDITION)}")
    print()
    
    all_samples = []
    
    # Define condition pattern generators
    pattern_generators = {
        "flu": get_flu_patterns,
        "cold": get_cold_patterns,
        "food_poisoning": get_food_poisoning_patterns,
        "gastritis": get_gastritis_patterns,
        "migraine": get_migraine_patterns,
        "heart_issue": get_heart_issue_patterns,
        "healthy": get_healthy_patterns
    }
    
    # Generate data for each condition
    print("📊 Generating samples for each condition:")
    print("-" * 80)
    
    for condition, num_samples in SAMPLES_PER_CONDITION.items():
        print(f"  {condition:20s} ", end="", flush=True)
        
        # Get pattern generator function
        pattern_func = pattern_generators[condition]
        patterns = pattern_func()
        
        # Generate samples
        samples = generate_samples_from_patterns(condition, patterns, num_samples)
        all_samples.extend(samples)
        
        print(f"✓ {len(samples):4d} samples")
    
    # Convert to DataFrame
    df = pd.DataFrame(all_samples)
    
    print(f"\n✓ Total samples generated: {len(df)}")
    
    return df


def validate_dataset(df):
    """
    Validate the generated dataset for quality and consistency.
    
    Args:
        df (pd.DataFrame): Dataset to validate
    
    Returns:
        bool: True if validation passes
    """
    print("\n" + "=" * 80)
    print("🔍 DATASET VALIDATION")
    print("=" * 80)
    
    issues_found = False
    
    # Check 1: Missing values
    print("\n1. Checking for missing values...")
    missing = df.isnull().sum()
    if missing.any():
        print("   ❌ Missing values found:")
        print(missing[missing > 0])
        issues_found = True
    else:
        print("   ✓ No missing values")
    
    # Check 2: Data types
    print("\n2. Checking data types...")
    symptom_cols = [col for col in df.columns if col != "condition"]
    
    for col in symptom_cols:
        if not df[col].dtype in [np.int64, np.float64]:
            print(f"   ❌ Column '{col}' has wrong type: {df[col].dtype}")
            issues_found = True
    
    if not issues_found:
        print("   ✓ All symptom columns are numeric")
    
    # Check 3: Binary values
    print("\n3. Checking for binary values (0 or 1)...")
    for col in symptom_cols:
        unique_vals = df[col].unique()
        if not set(unique_vals).issubset({0, 1}):
            print(f"   ❌ Column '{col}' has non-binary values: {unique_vals}")
            issues_found = True
    
    if not issues_found:
        print("   ✓ All symptom columns are binary (0 or 1)")
    
    # Check 4: Duplicates
    print("\n4. Checking for duplicate rows...")
    duplicates = df.duplicated().sum()
    if duplicates > 0:
        print(f"   ⚠️  Found {duplicates} duplicate rows (will be removed)")
    else:
        print("   ✓ No duplicate rows")
    
    # Check 5: Class distribution
    print("\n5. Checking class distribution...")
    class_counts = df["condition"].value_counts()
    max_count = class_counts.max()
    min_count = class_counts.min()
    imbalance_ratio = max_count / min_count
    
    if imbalance_ratio > 2.0:
        print(f"   ⚠️  Classes are imbalanced (ratio: {imbalance_ratio:.2f}:1)")
        print(f"      Largest class: {max_count} samples")
        print(f"      Smallest class: {min_count} samples")
    else:
        print(f"   ✓ Classes are reasonably balanced (ratio: {imbalance_ratio:.2f}:1)")
    
    # Check 6: Feature variance
    print("\n6. Checking feature variance...")
    low_variance_features = []
    for col in symptom_cols:
        variance = df[col].var()
        if variance < 0.01:
            low_variance_features.append(col)
    
    if low_variance_features:
        print(f"   ⚠️  Low variance features (may not be useful):")
        for feat in low_variance_features:
            print(f"      - {feat}")
    else:
        print("   ✓ All features have sufficient variance")
    
    return not issues_found


def clean_dataset(df):
    """
    Clean the dataset by removing duplicates and shuffling.
    
    Args:
        df (pd.DataFrame): Dataset to clean
    
    Returns:
        pd.DataFrame: Cleaned dataset
    """
    print("\n" + "=" * 80)
    print("🧹 DATASET CLEANING")
    print("=" * 80)
    
    original_size = len(df)
    
    # Remove duplicates
    print("\n1. Removing duplicates...")
    df = df.drop_duplicates()
    removed = original_size - len(df)
    if removed > 0:
        print(f"   ✓ Removed {removed} duplicate rows")
    else:
        print("   ✓ No duplicates to remove")
    
    # Shuffle dataset
    print("\n2. Shuffling dataset...")
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    print(f"   ✓ Dataset shuffled with seed {RANDOM_SEED}")
    
    print(f"\n✓ Final dataset size: {len(df)} rows")
    
    return df


def display_statistics(df):
    """
    Display comprehensive statistics about the dataset.
    
    Args:
        df (pd.DataFrame): Dataset to analyze
    """
    print("\n" + "=" * 80)
    print("📈 DATASET STATISTICS")
    print("=" * 80)
    
    symptom_cols = [col for col in df.columns if col != "condition"]
    
    # Class distribution
    print("\n1. CLASS DISTRIBUTION:")
    print("-" * 80)
    
    class_counts = df["condition"].value_counts().sort_index()
    
    for condition, count in class_counts.items():
        percentage = (count / len(df)) * 100
        bar_length = int(percentage / 2)
        bar = "█" * bar_length + "░" * (40 - bar_length)
        print(f"   {condition:20s} {count:4d} ({percentage:5.1f}%) {bar}")
    
    print(f"\n   Total: {len(df)} samples")
    
    # Symptom prevalence by condition
    print("\n2. TOP SYMPTOMS BY CONDITION:")
    print("-" * 80)
    
    for condition in sorted(df["condition"].unique()):
        condition_df = df[df["condition"] == condition]
        print(f"\n   {condition.upper()}:")
        
        # Calculate prevalence for each symptom
        symptom_prevalence = {}
        for col in symptom_cols:
            prevalence = (condition_df[col].sum() / len(condition_df)) * 100
            if prevalence > 5:  # Only show symptoms present in >5% of cases
                symptom_prevalence[col] = prevalence
        
        # Sort by prevalence
        sorted_symptoms = sorted(
            symptom_prevalence.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # Display top 8 symptoms
        for symptom, prevalence in sorted_symptoms[:8]:
            bar_length = int(prevalence / 5)
            bar = "▓" * bar_length
            print(f"      {symptom:20s} {prevalence:5.1f}% {bar}")
    
    # Overall symptom frequency
    print("\n3. OVERALL SYMPTOM FREQUENCY:")
    print("-" * 80)
    
    overall_freq = {}
    for col in symptom_cols:
        freq = (df[col].sum() / len(df)) * 100
        overall_freq[col] = freq
    
    sorted_freq = sorted(overall_freq.items(), key=lambda x: x[1], reverse=True)
    
    print("\n   Most Common Symptoms:")
    for symptom, freq in sorted_freq[:10]:
        bar_length = int(freq / 2)
        bar = "█" * bar_length
        print(f"      {symptom:20s} {freq:5.1f}% {bar}")
    
    # Average symptoms per condition
    print("\n4. AVERAGE SYMPTOMS PER CONDITION:")
    print("-" * 80)
    
    for condition in sorted(df["condition"].unique()):
        condition_df = df[df["condition"] == condition]
        avg_symptoms = condition_df[symptom_cols].sum(axis=1).mean()
        std_symptoms = condition_df[symptom_cols].sum(axis=1).std()
        print(f"   {condition:20s} {avg_symptoms:5.2f} ± {std_symptoms:4.2f} symptoms")
    
    # Dataset summary
    print("\n5. DATASET SUMMARY:")
    print("-" * 80)
    print(f"   Total samples:        {len(df)}")
    print(f"   Total features:       {len(symptom_cols)}")
    print(f"   Total conditions:     {df['condition'].nunique()}")
    print(f"   Average symptoms:     {df[symptom_cols].sum(axis=1).mean():.2f}")
    print(f"   Min symptoms:         {df[symptom_cols].sum(axis=1).min()}")
    print(f"   Max symptoms:         {df[symptom_cols].sum(axis=1).max()}")


def save_dataset(df, output_path):
    """
    Save the dataset to CSV file with metadata.
    
    Args:
        df (pd.DataFrame): Dataset to save
        output_path (Path): Output file path
    """
    print("\n" + "=" * 80)
    print("💾 SAVING DATASET")
    print("=" * 80)
    
    # Save CSV
    df.to_csv(output_path, index=False)
    
    # Calculate file size
    file_size_kb = output_path.stat().st_size / 1024
    
    print(f"\n✓ Dataset saved successfully!")
    print(f"   File: {output_path}")
    print(f"   Size: {file_size_kb:.2f} KB")
    print(f"   Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    
    # Save metadata
    metadata_path = output_path.parent / "dataset_metadata.txt"
    
    with open(metadata_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("MEDICAL SYMPTOM DATASET METADATA\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Random Seed: {RANDOM_SEED}\n")
        f.write(f"Total Samples: {len(df)}\n")
        f.write(f"Total Features: {len(ALL_SYMPTOMS)}\n")
        f.write(f"Total Conditions: {df['condition'].nunique()}\n\n")
        f.write("Features:\n")
        for i, symptom in enumerate(ALL_SYMPTOMS, 1):
            f.write(f"  {i:2d}. {symptom}\n")
        f.write("\nConditions:\n")
        for condition, count in df["condition"].value_counts().sort_index().items():
            f.write(f"  - {condition}: {count} samples\n")
        f.write("\n" + "=" * 80 + "\n")
        f.write("⚠️  FOR EDUCATIONAL PURPOSES ONLY\n")
        f.write("    Not for actual medical diagnosis\n")
        f.write("=" * 80 + "\n")
    
    print(f"\n✓ Metadata saved: {metadata_path}")


def display_sample_data(df, n=10):
    """
    Display sample rows from the dataset.
    
    Args:
        df (pd.DataFrame): Dataset
        n (int): Number of samples to display
    """
    print("\n" + "=" * 80)
    print(f"👁️  SAMPLE DATA (First {n} rows)")
    print("=" * 80)
    print()
    
    # Display with better formatting
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)
    pd.set_option('display.max_colwidth', None)
    
    print(df.head(n).to_string(index=True))


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function."""
    
    try:
        # Generate dataset
        df = generate_dataset()
        
        # Validate dataset
        validate_dataset(df)
        
        # Clean dataset
        df = clean_dataset(df)
        
        # Display statistics
        display_statistics(df)
        
        # Save dataset
        output_path = OUTPUT_DIR / OUTPUT_FILE
        save_dataset(df, output_path)
        
        # Display sample data
        display_sample_data(df, n=15)
        
        # Final message
        print("\n" + "=" * 80)
        print("✅ DATASET GENERATION COMPLETE!")
        print("=" * 80)
        print("\nNext steps:")
        print("  1. Review the generated data and statistics")
        print("  2. Train your machine learning model using this dataset")
        print("  3. Evaluate model performance with cross-validation")
        print("\n⚠️  Remember: This is for educational purposes only!")
        print("    Always consult healthcare professionals for medical advice.")
        print("=" * 80)
        print()
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())