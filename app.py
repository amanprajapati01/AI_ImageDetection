"""
app.py — AI vs Real Image Detector Flask API
Run: python app.py
Then open: http://localhost:5000
"""

import os
import pickle
import json
import numpy as np
import cv2
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
from feature_extractor import FeatureExtractor, FEATURE_NAMES

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs('uploads', exist_ok=True)

# ── Load Models ────────────────────────────────────────────────────────
print("Loading models...")
try:
    xgb_model = pickle.load(open('models/xgb_model.pkl', 'rb'))
    rf_model  = pickle.load(open('models/rf_model.pkl',  'rb'))
    svm_model = pickle.load(open('models/svm_model.pkl', 'rb'))
    scaler    = pickle.load(open('models/scaler.pkl',    'rb'))
    metadata  = json.load(open('models/metadata.json'))
    THRESHOLD = metadata.get('threshold', 0.4)
    WEIGHTS   = metadata.get('weights', [3, 2, 1])
    print(f"Models loaded! Test accuracy: {metadata.get('test_accuracy', 'N/A')}")
    MODELS_LOADED = True
except Exception as e:
    print(f"WARNING: Could not load models: {e}")
    print("Place xgb_model.pkl, rf_model.pkl, svm_model.pkl, scaler.pkl, metadata.json in models/")
    MODELS_LOADED = False

extractor = FeatureExtractor()
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp', 'bmp'}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# ── Rule-Based Analysis Engine ─────────────────────────────────────────

def rule_based_analysis(features, feature_names):
    """
    Runs rule-based checks on extracted features.
    Returns (score, flags, details) where score > 0 means AI-like.
    """
    feat_dict = dict(zip(feature_names, features))
    flags   = []
    details = {}
    score   = 0

    def f(name, default=0.0):
        return feat_dict.get(name, default)

    # Rule 1: FFT high frequency ratio — AI images suppress high frequencies
    hf_ratio = f('fft_high_ratio')
    if hf_ratio < 0.28:
        flags.append("Suppressed high-frequency content (AI smoothing)")
        score += 2
    details['fft_high_ratio'] = {
        'value': round(hf_ratio, 4),
        'threshold': 0.28,
        'flag': hf_ratio < 0.28,
        'label': 'FFT High-Freq Ratio',
        'interpretation': 'Low → AI smoothed out fine details'
    }

    # Rule 2: Benford deviation — loosen threshold for real photos
    benford_dev = f('benford_deviation')
    if benford_dev > 0.35:  # was 0.15 — too strict for real camera images
        flags.append("Pixel distribution violates Benford's Law (unnatural statistics)")
        score += 2
    details['benford_deviation'] = {
        'value': round(benford_dev, 4),
        'threshold': 0.35,
        'flag': benford_dev > 0.35,
        'label': "Benford's Law Deviation",
        'interpretation': 'High → Pixel values follow unnatural distribution'
    }

    # Rule 3: Noise uniformity — AI images have suspiciously uniform noise
    noise_uni = f('noise_uniformity')
    if noise_uni > 0.80:
        flags.append("Suspiciously uniform noise pattern (AI-generated)")
        score += 2
    details['noise_uniformity'] = {
        'value': round(noise_uni, 4),
        'threshold': 0.80,
        'flag': noise_uni > 0.80,
        'label': 'Noise Uniformity',
        'interpretation': 'High → Camera sensor noise missing; AI pattern detected'
    }

    # Rule 4: ELA mean — re-compression artifacts
    ela = f('ela_mean')
    if ela < 2.0:
        flags.append("Unusually clean re-compression response (no natural JPEG history)")
        score += 1
    details['ela_mean'] = {
        'value': round(ela, 4),
        'threshold': 2.0,
        'flag': ela < 2.0,
        'label': 'ELA Score',
        'interpretation': 'Very low → Image lacks natural JPEG compression history'
    }

    # Rule 5: Checkerboard artifacts — GAN upsampling artifact
    checker = abs(f('checker_h')) + abs(f('checker_v'))
    if checker > 1.5:
        flags.append("Checkerboard artifacts detected (GAN upsampling)")
        score += 2
    details['checker_artifacts'] = {
        'value': round(checker, 4),
        'threshold': 1.5,
        'flag': checker > 1.5,
        'label': 'GAN Checkerboard Artifacts',
        'interpretation': 'High → Typical GAN pixel-level upsampling pattern'
    }

    # Rule 6: Pixel entropy — AI images sometimes have unusual entropy
    p_entropy = f('pixel_entropy')
    if p_entropy < 3.5:
        flags.append("Low pixel entropy (over-compressed or AI-flattened tones)")
        score += 1
    elif p_entropy > 5.8:
        flags.append("Unusually high pixel entropy (possible GAN noise injection)")
        score += 1
    details['pixel_entropy'] = {
        'value': round(p_entropy, 4),
        'threshold_low': 3.5,
        'threshold_high': 5.8,
        'flag': p_entropy < 3.5 or p_entropy > 5.8,
        'label': 'Pixel Entropy',
        'interpretation': 'Outside natural range → Atypical tonal distribution'
    }

    # Rule 7: Symmetry — AI faces are often too symmetrical
    symmetry = f('symmetry')
    if symmetry < 8.0:
        flags.append("Extremely high bilateral symmetry (AI face typically too perfect)")
        score += 1
    details['symmetry'] = {
        'value': round(symmetry, 4),
        'threshold': 8.0,
        'flag': symmetry < 8.0,
        'label': 'Bilateral Symmetry Score',
        'interpretation': 'Very low difference → Unnaturally perfect symmetry'
    }

    # Rule 8: Color coherence — AI often oversaturates
    oversaturated = f('oversaturated')
    if oversaturated > 0.05:
        flags.append("Over-saturated color regions detected")
        score += 1
    details['oversaturated'] = {
        'value': round(oversaturated, 4),
        'threshold': 0.05,
        'flag': oversaturated > 0.05,
        'label': 'Over-Saturation Ratio',
        'interpretation': 'High → Unrealistically vivid colors (common in AI art)'
    }

    # Rule 9: Edge quality — AI has unnaturally sharp or smooth edges
    edge_ratio = f('edge_ratio')
    if edge_ratio > 4.0:
        flags.append("Edge sharpness inconsistency detected")
        score += 1
    details['edge_ratio'] = {
        'value': round(edge_ratio, 4),
        'threshold': 4.0,
        'flag': edge_ratio > 4.0,
        'label': 'Multi-scale Edge Ratio',
        'interpretation': 'High → Suspicious edge pattern inconsistency'
    }

    # Rule 10: HF power — normalize by image size first
    hf_power = f('hf_power')
    h_img = feat_dict.get('height', 224)
    # Large images naturally have lower HF power — skip this rule for high-res
    hf_flag = hf_power < 0.10 and hf_power > 0.0  # 0.0 means feature failed
    if hf_flag:
        flags.append("Low high-frequency power (AI over-smoothing)")
        score += 1
    details['hf_power'] = {
        'value': round(hf_power, 4),
        'threshold': 0.10,
        'flag': bool(hf_flag),
        'label': 'High-Frequency Power',
        'interpretation': 'Low → Missing camera lens / sensor high-freq response'
    }

    return score, flags, details


# ── Ensemble Prediction ────────────────────────────────────────────────

def ensemble_predict(features_scaled):
    p_xgb = xgb_model.predict_proba(features_scaled)[0, 1]
    p_rf  = rf_model.predict_proba(features_scaled)[0, 1]
    p_svm = svm_model.predict_proba(features_scaled)[0, 1]
    # RF gets highest weight — most stable across image sizes
    prob = (1*p_xgb + 3*p_rf + 2*p_svm) / 6.0
    return prob, {'xgb': round(p_xgb, 4), 'rf': round(p_rf, 4), 'svm': round(p_svm, 4)}


def final_decision(ml_prob, rule_score, flags):
    # Simple threshold-based — trust ML probability directly
    if ml_prob >= 0.55:
        label = 'AI Generated'
        conf  = ml_prob
        if rule_score >= 3:
            explanation = "Forensic analysis and ML model agree: AI-generated."
        else:
            explanation = "ML model indicates AI-generated image."
    elif ml_prob < 0.45:
        label = 'Real'
        conf  = 1 - ml_prob
        explanation = "No significant AI artifacts detected."
    else:
        # 0.45 - 0.55 range — use rule score to break tie
        if rule_score >= 3:
            label = 'AI Generated'
            conf  = 0.60
            explanation = "Forensic rules indicate AI generation despite borderline ML score."
        else:
            label = 'Real'
            conf  = 0.60
            explanation = "Borderline case — leaning real based on limited forensic flags."

    return label, round(conf * 100, 1), explanation


# ── Routes ─────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Use JPG, PNG, WEBP, BMP'}), 400
    if not MODELS_LOADED:
        return jsonify({'error': 'Models not loaded. Please place model files in models/ folder'}), 500

    try:
        # Read image
        file_bytes = np.frombuffer(file.read(), np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if img is None:
            return jsonify({'error': 'Could not read image'}), 400

        # Image metadata
        h, w = img.shape[:2]
        img_info = {
            'width': w, 'height': h,
            'aspect_ratio': round(w/h, 2),
            'megapixels': round((w*h)/1e6, 2)
        }

        # Extract features
        features = extractor.extract_from_array(img)
        features_2d = features.reshape(1, -1)
        features_scaled = scaler.transform(features_2d)

        # ML prediction
        ml_prob, model_probs = ensemble_predict(features_scaled)

        # Rule-based analysis
        rule_score, flags, rule_details = rule_based_analysis(features, FEATURE_NAMES)

        # Final decision
        label, confidence, explanation = final_decision(ml_prob, rule_score, flags)

        # Top suspicious features (ranked by deviation from expected)
        top_features = []
        feat_dict = dict(zip(FEATURE_NAMES, features))
        for rule_key, rule_val in rule_details.items():
            if rule_val.get('flag'):
                top_features.append({
                    'name': rule_val['label'],
                    'value': rule_val['value'],
                    'interpretation': rule_val['interpretation']
                })

        # Build response
        response = {
            'label': label,
            'confidence': confidence,
            'explanation': explanation,
            'ml_probability': round(ml_prob * 100, 1),
            'rule_score': rule_score,
            'flags': flags,
            'flags_count': len(flags),
            'model_probabilities': {
                'XGBoost': round(model_probs['xgb'] * 100, 1),
                'Random Forest': round(model_probs['rf'] * 100, 1),
                'SVM': round(model_probs['svm'] * 100, 1)
            },
            'rule_details': rule_details,
            'top_indicators': top_features[:5],
            'image_info': img_info,
            'analysis_summary': {
                'total_features_analyzed': 90,
                'rules_checked': len(rule_details),
                'rules_triggered': len(flags),
                'decision_threshold': THRESHOLD
            }
        }

        # Convert numpy types to JSON-serializable Python types
        def deep_convert(obj):
            if isinstance(obj, dict):   return {k: deep_convert(v) for k, v in obj.items()}
            if isinstance(obj, list):   return [deep_convert(i) for i in obj]
            if isinstance(obj, bool):   return bool(obj)
            if isinstance(obj, (np.floating, np.float32, np.float64)): return float(obj)
            if isinstance(obj, (np.integer,)):  return int(obj)
            if isinstance(obj, np.bool_):       return bool(obj)
            if isinstance(obj, np.ndarray):     return obj.tolist()
            return obj

        return jsonify(deep_convert(response))

    except Exception as e:
        return jsonify({'error': f'Analysis failed: {str(e)}'}), 500


@app.route('/health')
def health():
    return jsonify({
        'status': 'ok',
        'models_loaded': MODELS_LOADED,
        'features': 90
    })


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
