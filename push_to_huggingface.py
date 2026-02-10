#!/usr/bin/env python3
"""
Push Your Trained Model to Hugging Face Hub
Run this AFTER training is complete
"""

import os
from transformers import DistilBertForSequenceClassification, DistilBertTokenizer
from huggingface_hub import login, HfApi
import sys

print("\n" + "="*70)
print("HUGGING FACE MODEL UPLOAD")
print("="*70)

# Check if model exists
model_path = '/mnt/user-data/outputs/threat_detector_model/'
if not os.path.exists(model_path):
    print("\n❌ ERROR: Model not found at", model_path)
    print("Make sure you've run train_threat_detector.py first!")
    sys.exit(1)

print("\n✓ Model found at:", model_path)

# Step 1: Get model name from user
print("\n" + "="*70)
print("STEP 1: Choose a name for your model")
print("="*70)
print("\nExamples:")
print("  - my-phishing-detector")
print("  - phishing-url-classifier")
print("  - threat-detection-distilbert")
print("\nNote: Model will be at https://huggingface.co/YOUR-USERNAME/YOUR-MODEL-NAME")

model_name = input("\nEnter model name: ").strip()

if not model_name:
    print("❌ Model name cannot be empty!")
    sys.exit(1)

print(f"\n✓ Model will be uploaded as: {model_name}")

# Step 2: Login to Hugging Face
print("\n" + "="*70)
print("STEP 2: Login to Hugging Face")
print("="*70)
print("\nIf you don't have a token:")
print("  1. Go to https://huggingface.co/settings/tokens")
print("  2. Click 'New token'")
print("  3. Copy and paste it below")
print("  4. Keep it secret (like a password)")

try:
    login()
    print("✓ Successfully logged in to Hugging Face!")
except Exception as e:
    print(f"❌ Login failed: {e}")
    sys.exit(1)

# Step 3: Load model
print("\n" + "="*70)
print("STEP 3: Loading trained model")
print("="*70)

try:
    print("Loading model...")
    model = DistilBertForSequenceClassification.from_pretrained(model_path)
    print("✓ Model loaded")
    
    print("Loading tokenizer...")
    tokenizer = DistilBertTokenizer.from_pretrained(model_path)
    print("✓ Tokenizer loaded")
except Exception as e:
    print(f"❌ Failed to load model: {e}")
    sys.exit(1)

# Step 4: Push to Hub
print("\n" + "="*70)
print("STEP 4: Uploading to Hugging Face Hub")
print("="*70)

try:
    print(f"\nUploading model: {model_name}")
    print("(This may take a minute...)\n")
    
    model.push_to_hub(model_name)
    print(f"✓ Model uploaded!")
    
    print(f"\nUploading tokenizer...")
    tokenizer.push_to_hub(model_name)
    print(f"✓ Tokenizer uploaded!")
    
except Exception as e:
    print(f"❌ Upload failed: {e}")
    sys.exit(1)

# Step 5: Success!
print("\n" + "="*70)
print("✓ SUCCESS!")
print("="*70)

api = HfApi()
user_info = api.whoami()
username = user_info['name']

print(f"\n🎉 Your model is now live on Hugging Face!")
print(f"\n📍 Model URL:")
print(f"   https://huggingface.co/{username}/{model_name}")

print(f"\n🚀 Anyone can now use it with:")
print(f"""
from transformers import pipeline

classifier = pipeline(
    "text-classification",
    model="{username}/{model_name}"
)

result = classifier("qty hyphen domain 5 qty redirects 3")
print(result)
""")

print("\n📝 Next steps:")
print("  1. Visit your model page (link above)")
print("  2. Click 'Edit model card'")
print("  3. Add description, usage, performance metrics")
print("  4. Share with others!")

print("\n" + "="*70)
