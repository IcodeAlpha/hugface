#!/usr/bin/env python3
"""
Deploy Threat Detector as REST API
Run this to create a web service for predictions
"""

from flask import Flask, request, jsonify
from transformers import pipeline
import torch
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Determine device
device = 0 if torch.cuda.is_available() else -1
logger.info(f"Using device: {'GPU (CUDA)' if device == 0 else 'CPU'}")

# Load model
logger.info("Loading threat detector model...")
try:
    classifier = pipeline(
        "text-classification",
        model="/mnt/user-data/outputs/threat_detector_model/",
        device=device
    )
    logger.info("✓ Model loaded successfully!")
except Exception as e:
    logger.error(f"❌ Failed to load model: {e}")
    raise

# ============================================================================
# API ROUTES
# ============================================================================

@app.route('/', methods=['GET'])
def home():
    """Health check endpoint"""
    return jsonify({
        'status': 'online',
        'model': 'Threat Detector (DistilBERT)',
        'endpoints': {
            'predict': '/predict (POST)',
            'batch_predict': '/batch_predict (POST)',
            'health': '/ (GET)'
        }
    })

@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict on single text
    
    Request body:
    {
        "text": "qty dot url 3 qty hyphen domain 5"
    }
    
    Response:
    {
        "text": "qty dot url 3 qty hyphen domain 5",
        "prediction": "PHISHING",
        "confidence": 0.95,
        "is_threat": true
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({'error': 'Missing "text" field'}), 400
        
        text = data['text']
        
        if not isinstance(text, str) or len(text) == 0:
            return jsonify({'error': 'Text must be non-empty string'}), 400
        
        # Make prediction
        result = classifier(text)
        
        # Format response
        prediction = "PHISHING" if result[0]['label'] == 'LABEL_1' else "LEGITIMATE"
        confidence = float(result[0]['score'])
        is_threat = prediction == "PHISHING"
        
        return jsonify({
            'text': text[:100],  # Return first 100 chars
            'prediction': prediction,
            'confidence': confidence,
            'is_threat': is_threat
        })
    
    except Exception as e:
        logger.error(f"Error in /predict: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """
    Predict on multiple texts
    
    Request body:
    {
        "texts": [
            "qty dot url 3 qty hyphen domain 5",
            "qty redirects 10 qty questionmark 5"
        ]
    }
    
    Response:
    {
        "predictions": [
            {
                "text": "qty dot url 3...",
                "prediction": "PHISHING",
                "confidence": 0.95,
                "is_threat": true
            },
            ...
        ]
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'texts' not in data:
            return jsonify({'error': 'Missing "texts" field'}), 400
        
        texts = data['texts']
        
        if not isinstance(texts, list):
            return jsonify({'error': '"texts" must be a list'}), 400
        
        if len(texts) == 0:
            return jsonify({'error': 'texts list cannot be empty'}), 400
        
        if len(texts) > 100:
            return jsonify({'error': 'Maximum 100 texts per request'}), 400
        
        # Make predictions
        results = classifier(texts)
        
        # Format response
        predictions = []
        for text, result in zip(texts, results):
            prediction = "PHISHING" if result['label'] == 'LABEL_1' else "LEGITIMATE"
            confidence = float(result['score'])
            is_threat = prediction == "PHISHING"
            
            predictions.append({
                'text': text[:100],
                'prediction': prediction,
                'confidence': confidence,
                'is_threat': is_threat
            })
        
        return jsonify({
            'predictions': predictions,
            'total': len(predictions)
        })
    
    except Exception as e:
        logger.error(f"Error in /batch_predict: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/model_info', methods=['GET'])
def model_info():
    """Get model information"""
    return jsonify({
        'model_type': 'DistilBERT (Sequence Classification)',
        'task': 'Phishing URL Detection',
        'num_labels': 2,
        'labels': ['LEGITIMATE', 'PHISHING'],
        'device': 'GPU (CUDA)' if device == 0 else 'CPU',
        'expected_input': 'URL feature text (dots, hyphens, redirects count, etc.)'
    })

# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def server_error(error):
    return jsonify({'error': 'Internal server error'}), 500

# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    print("\n" + "="*70)
    print("THREAT DETECTOR API SERVER")
    print("="*70)
    print("\n✓ Model loaded and ready!")
    print("\nAPI Endpoints:")
    print("  GET  /                 - Health check")
    print("  GET  /model_info       - Model information")
    print("  POST /predict          - Single prediction")
    print("  POST /batch_predict    - Batch predictions")
    print("\nStarting server on http://localhost:5000")
    print("\nExample usage:")
    print("""
curl -X POST http://localhost:5000/predict \\
  -H "Content-Type: application/json" \\
  -d '{"text": "qty dot url 3 qty hyphen domain 5"}'
    """)
    print("="*70 + "\n")
    
    # Run Flask app
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=False,
        threaded=True
    )
