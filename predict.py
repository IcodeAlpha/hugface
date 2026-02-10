#!/usr/bin/env python3
"""
Use Your Trained Threat Detector Model
Make predictions on new data
"""

from transformers import pipeline
import torch
import pandas as pd
import sys

device = 0 if torch.cuda.is_available() else -1
print(f"\nUsing device: {'GPU (CUDA)' if device == 0 else 'CPU'}\n")

# ============================================================================
# OPTION 1: Local Model (after training)
# ============================================================================
def load_local_model():
    """Load model trained locally"""
    print("[Loading local model...]")
    classifier = pipeline(
        "text-classification",
        model="/mnt/user-data/outputs/threat_detector_model/",
        device=device
    )
    return classifier

# ============================================================================
# OPTION 2: Model from Hugging Face Hub
# ============================================================================
def load_hub_model(model_name):
    """Load model from Hugging Face Hub"""
    print(f"[Loading model from Hub: {model_name}]")
    classifier = pipeline(
        "text-classification",
        model=model_name,
        device=device
    )
    return classifier

# ============================================================================
# PREDICTION FUNCTIONS
# ============================================================================

def predict_single(classifier, text):
    """Predict on single text"""
    result = classifier(text)
    label = "🔴 PHISHING" if result[0]['label'] == 'LABEL_1' else "🟢 LEGITIMATE"
    confidence = result[0]['score']
    
    return {
        'text': text,
        'prediction': label,
        'confidence': f"{confidence:.2%}"
    }

def predict_batch(classifier, texts):
    """Predict on multiple texts"""
    results = []
    for i, text in enumerate(texts, 1):
        result = predict_single(classifier, text)
        results.append(result)
        print(f"[{i}/{len(texts)}] {result['prediction']} ({result['confidence']})")
    return results

def predict_from_csv(classifier, csv_path):
    """Predict on CSV file"""
    df = pd.read_csv(csv_path)
    
    # Convert features to text (same as training)
    def features_to_text(row):
        features = []
        for col in df.columns[:-1]:  # Exclude last column
            value = row[col]
            if value > 0:
                features.append(f"{col.replace('_', ' ')} {value}")
        return ' '.join(features[:20])
    
    print(f"\n[Processing {len(df)} samples from CSV...]")
    
    texts = df.apply(features_to_text, axis=1).values
    predictions = classifier(list(texts))
    
    # Create results dataframe
    results_df = pd.DataFrame({
        'prediction': [p['label'] for p in predictions],
        'confidence': [f"{p['score']:.2%}" for p in predictions],
        'text': [t[:50] + '...' if len(t) > 50 else t for t in texts]
    })
    
    print(results_df.to_string(index=False))
    
    return results_df

# ============================================================================
# INTERACTIVE MODE
# ============================================================================

def interactive_mode(classifier):
    """Interactive prediction mode"""
    print("\n" + "="*70)
    print("THREAT DETECTOR - INTERACTIVE MODE")
    print("="*70)
    print("\nEnter URL features to check (or 'quit' to exit)")
    print("Example: qty dot url 3 qty hyphen domain 5 qty redirects 2\n")
    
    while True:
        user_input = input("Enter text: ").strip()
        
        if user_input.lower() == 'quit':
            print("Goodbye!")
            break
        
        if not user_input:
            print("Please enter something!")
            continue
        
        result = predict_single(classifier, user_input)
        print(f"\n{result['prediction']} (Confidence: {result['confidence']})\n")

# ============================================================================
# MAIN
# ============================================================================

def main():
    print("\n" + "="*70)
    print("THREAT DETECTOR - PREDICTION SCRIPT")
    print("="*70)
    
    # Ask user which model to load
    print("\nChoose model source:")
    print("1. Local trained model (trained with train_threat_detector.py)")
    print("2. Model from Hugging Face Hub (requires username/model_name)")
    
    choice = input("\nEnter choice (1 or 2): ").strip()
    
    if choice == "1":
        try:
            classifier = load_local_model()
            print("✓ Local model loaded!\n")
        except Exception as e:
            print(f"❌ Error loading local model: {e}")
            print("Make sure you've run train_threat_detector.py first!")
            sys.exit(1)
    
    elif choice == "2":
        model_name = input("\nEnter model name (username/model-name): ").strip()
        try:
            classifier = load_hub_model(model_name)
            print(f"✓ Model loaded from Hub!\n")
        except Exception as e:
            print(f"❌ Error loading model from Hub: {e}")
            sys.exit(1)
    
    else:
        print("Invalid choice!")
        sys.exit(1)
    
    # Ask what to predict on
    print("\nWhat do you want to predict on?")
    print("1. Single text input (interactive)")
    print("2. Multiple texts (paste several)")
    print("3. CSV file")
    
    pred_choice = input("\nEnter choice (1, 2, or 3): ").strip()
    
    if pred_choice == "1":
        interactive_mode(classifier)
    
    elif pred_choice == "2":
        print("\nEnter texts (one per line, empty line to finish):")
        texts = []
        while True:
            text = input().strip()
            if not text:
                break
            texts.append(text)
        
        if texts:
            print("\nMaking predictions...\n")
            predict_batch(classifier, texts)
    
    elif pred_choice == "3":
        csv_path = input("\nEnter CSV file path: ").strip()
        try:
            predict_from_csv(classifier, csv_path)
        except Exception as e:
            print(f"❌ Error reading CSV: {e}")
            sys.exit(1)
    
    else:
        print("Invalid choice!")
        sys.exit(1)

if __name__ == "__main__":
    main()
