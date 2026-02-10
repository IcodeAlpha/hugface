#!/usr/bin/env python3
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, get_linear_schedule_with_warmup
import warnings
warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

print("\n[STEP 1] Loading data...")
df = pd.read_csv('phishing_urls.csv')
print(f"Loaded {len(df)} samples")
print(f"Phishing distribution:\n{df['phishing'].value_counts()}\n")

# Convert to text
def features_to_text(row):
    features = []
    for col in df.columns[:-1]:
        value = row[col]
        if value > 0:
            features.append(f"{col.replace('_', ' ')} {value}")
    return ' '.join(features[:20])

df['text'] = df.apply(features_to_text, axis=1)

# Manual split - NO SKLEARN
np.random.seed(42)
idx = np.random.permutation(len(df))
split = int(len(df) * 0.8)

train_idx = idx[:split]
test_idx = idx[split:]

X_train = df.iloc[train_idx]['text'].values
y_train = df.iloc[train_idx]['phishing'].values.astype(int)
X_test = df.iloc[test_idx]['text'].values
y_test = df.iloc[test_idx]['phishing'].values.astype(int)

print(f"Train: {len(X_train)} | Test: {len(X_test)}")
print(f"Train dist: {np.bincount(y_train)}")
print(f"Test dist: {np.bincount(y_test)}\n")

# Tokenize
print("[STEP 2] Tokenizing...")
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')

class Dataset_Custom(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(list(texts), truncation=True, padding=True, max_length=128, return_tensors='pt')
        self.labels = torch.tensor(list(labels), dtype=torch.long)
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return {
            'input_ids': self.encodings['input_ids'][idx],
            'attention_mask': self.encodings['attention_mask'][idx],
            'labels': self.labels[idx]
        }

train_dataset = Dataset_Custom(X_train, y_train, tokenizer)
test_dataset = Dataset_Custom(X_test, y_test, tokenizer)
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16)
print("Data ready\n")

# Load model
print("[STEP 3] Loading model...")
model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2)
model.to(device)
print("Model ready\n")

# Train
print("[STEP 4] Training...")
epochs = 3
optimizer = AdamW(model.parameters(), lr=2e-5)
scheduler = get_linear_schedule_with_warmup(optimizer, 0, len(train_loader) * epochs)

print("=" * 60)
for epoch in range(epochs):
    model.train()
    total_loss = 0
    
    for batch_idx, batch in enumerate(train_loader):
        optimizer.zero_grad()
        
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        total_loss += loss.item()
        
        loss.backward()
        optimizer.step()
        scheduler.step()
        
        if (batch_idx + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Batch {batch_idx+1}/{len(train_loader)} | Loss: {loss.item():.4f}")
    
    print(f"\nEpoch {epoch+1} Loss: {total_loss / len(train_loader):.4f}")
    
    # Validate
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            predictions = torch.argmax(outputs.logits, dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    
    accuracy = correct / total
    print(f"Validation Accuracy: {accuracy:.4f}")
    print("-" * 60)

print("\n✓ Training completed!")

# Save
print("\n[STEP 5] Saving model...")
output_dir = 'threat_detector_model'
model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)
print(f"✓ Model saved!\n")

# Test
print("[STEP 6] Testing examples...")
print("=" * 60)

test_examples = [
    "qty dot url 3 qty hyphen url 1",
    "qty redirects 10 qty questionmark 5",
]

model.eval()
with torch.no_grad():
    for example in test_examples:
        encoding = tokenizer(example, truncation=True, padding=True, max_length=128, return_tensors='pt')
        input_ids = encoding['input_ids'].to(device)
        attention_mask = encoding['attention_mask'].to(device)
        
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        prediction = torch.argmax(outputs.logits, dim=1).item()
        confidence = torch.softmax(outputs.logits, dim=1).max().item()
        
        threat = "PHISHING" if prediction == 1 else "LEGITIMATE"
        print(f"\nInput: {example[:40]}...")
        print(f"Prediction: {threat} ({confidence:.2%})")

print("\n" + "=" * 60)
print("✓ Done!")
print(f"Model saved at: {output_dir}")