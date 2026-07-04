import os
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
from deep_translator import GoogleTranslator
import re
import string
import torch
import torch.nn as nn
import json
import sys

# Load models and add paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.abspath(os.path.join(BASE_DIR, "..", "NLP")))
sys.path.append(os.path.abspath(os.path.join(BASE_DIR, "..", "SLM")))
sys.path.append(os.path.abspath(os.path.join(BASE_DIR, "..", "Gen_AI")))
from pipeline import LegalNLPProcessor
from query_slm import LegalSLMCopilot
from generate_legal_data import LegalGenAIEngine

app = Flask(__name__)
CORS(app)
nlp_processor = LegalNLPProcessor()
slm_copilot = LegalSLMCopilot()
gen_ai_engine = LegalGenAIEngine()

def translate_text(text, target_lang):
    try:
        return GoogleTranslator(source='auto', target=target_lang).translate(text)
    except Exception as e:
        return f"Translation error: {str(e)}"

# Define BiLSTM class for loading weights
class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes, dropout=0.5):
        super(BiLSTMClassifier, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        embeds = self.embedding(x)
        lstm_out, (hidden, cell) = self.lstm(embeds)
        out_fwd = hidden[-2, :, :]
        out_bwd = hidden[-1, :, :]
        feats = torch.cat((out_fwd, out_bwd), dim=1)
        logits = self.fc(self.dropout(feats))
        return logits

# Load models
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DL_MODEL_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "DL", "models"))

# 1. Load ML Baseline Models
try:
    best_model = joblib.load(os.path.join(MODEL_DIR, "best_model.joblib"))
    vectorizer = joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib"))
    label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.joblib"))
except Exception as e:
    print(f"Error loading ML models: {e}")
    best_model, vectorizer, label_encoder = None, None, None

# 2. Load DL BiLSTM Models
try:
    with open(os.path.join(DL_MODEL_DIR, "vocab.json"), "r", encoding="utf-8") as f:
        dl_vocab = json.load(f)
    with open(os.path.join(DL_MODEL_DIR, "label_encoder.json"), "r", encoding="utf-8") as f:
        dl_labels = json.load(f)
    
    dl_model = BiLSTMClassifier(
        vocab_size=len(dl_vocab),
        embed_dim=128,
        hidden_dim=64,
        num_classes=len(dl_labels)
    )
    dl_model.load_state_dict(torch.load(os.path.join(DL_MODEL_DIR, "bilstm_model.pt"), map_location=torch.device('cpu')))
    dl_model.eval()
except Exception as e:
    print(f"Error loading DL models: {e}")
    dl_vocab, dl_labels, dl_model = None, None, None

def preprocess_text(text):
    text = text.lower()
    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

@app.route("/api/process", methods=["POST"])
def process_document():
    if not request.is_json:
        return jsonify({"error": "Request must be JSON"}), 400
        
    data = request.get_json()
    text = data.get("text", "")
    target_languages = data.get("target_languages", ["hi", "ta", "ml"])
    model_type = data.get("model_type", "ml")
    
    if not text:
        return jsonify({"error": "No text provided"}), 400
        
    # 1. Classification
    if model_type == "dl" and dl_model and dl_vocab and dl_labels:
        clean_text = preprocess_text(text)
        tokens = [dl_vocab.get(word, 1) for word in clean_text.split()]
        max_len = 120
        if len(tokens) > max_len:
            tokens = tokens[:max_len]
        else:
            tokens = tokens + [0] * (max_len - len(tokens))
        tensor_in = torch.tensor([tokens], dtype=torch.long)
        with torch.no_grad():
            logits = dl_model(tensor_in)
            pred_idx = torch.argmax(logits, dim=1).item()
        document_type = dl_labels[pred_idx]
    elif best_model and vectorizer and label_encoder:
        clean_text = preprocess_text(text)
        features = vectorizer.transform([clean_text])
        prediction_encoded = best_model.predict(features)
        document_type = label_encoder.inverse_transform(prediction_encoded)[0]
    else:
        document_type = "Unknown (Model not loaded)"

    # 2. Translation
    translations = {}
    for lang in target_languages:
        translations[lang] = translate_text(text, lang)
            
    # 3. "Secure" Document Storage Mock
    # In a real system, we would hash the file and store it in an S3 bucket or secure DB
    document_id = hash(text)
    
    return jsonify({
        "document_id": str(document_id),
        "document_type": document_type,
        "original_text": text,
        "translations": translations,
        "status": "success"
    })
@app.route("/api/process_file", methods=["POST"])
def process_file():
    # Expect a multipart/form-data request with a .txt file under the key "file"
    if "file" not in request.files:
        return jsonify({"error": "No file part in the request"}), 400
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400
    if not file.filename.lower().endswith(".txt"):
        return jsonify({"error": "Only .txt files are supported"}), 400
    # Read file content as UTF‑8 text
    text = file.read().decode("utf-8")
    # Optional: allow caller to specify target languages via form field "target_languages"
    target_languages = request.form.getlist("target_languages") or ["hi", "ta", "ml"]
    model_type = request.form.get("model_type", "ml")

    # 1. Classification (same as process_document)
    if model_type == "dl" and dl_model and dl_vocab and dl_labels:
        clean_text = preprocess_text(text)
        tokens = [dl_vocab.get(word, 1) for word in clean_text.split()]
        max_len = 120
        if len(tokens) > max_len:
            tokens = tokens[:max_len]
        else:
            tokens = tokens + [0] * (max_len - len(tokens))
        tensor_in = torch.tensor([tokens], dtype=torch.long)
        with torch.no_grad():
            logits = dl_model(tensor_in)
            pred_idx = torch.argmax(logits, dim=1).item()
        document_type = dl_labels[pred_idx]
    elif best_model and vectorizer and label_encoder:
        clean_text = preprocess_text(text)
        features = vectorizer.transform([clean_text])
        document_type = label_encoder.inverse_transform(best_model.predict(features))[0]
    else:
        document_type = "Unknown (Model not loaded)"

    # 2. Translation
    translations = {}
    for lang in target_languages:
        translations[lang] = translate_text(text, lang)

    # 3. Mock secure storage ID
    document_id = hash(text)
    return jsonify({
        "document_id": str(document_id),
        "document_type": document_type,
        "original_text": text,
        "translations": translations,
        "status": "success"
    })

@app.route("/api/nlp_insights", methods=["POST"])
def get_nlp_insights():
    text = ""
    # Support both JSON payload and file upload form data
    if request.is_json:
        data = request.get_json()
        text = data.get("text", "")
    elif "file" in request.files:
        file = request.files["file"]
        if file and file.filename.lower().endswith(".txt"):
            text = file.read().decode("utf-8")
    elif "text" in request.form:
        text = request.form.get("text", "")
        
    if not text.strip():
        return jsonify({"error": "No text provided"}), 400
        
    try:
        insights = nlp_processor.process_text(text)
        return jsonify({
            "status": "success",
            "insights": insights
        })
    except Exception as e:
        return jsonify({"error": f"NLP processing error: {str(e)}"}), 500

@app.route("/api/slm_copilot", methods=["POST"])
def get_slm_copilot():
    text = ""
    task = "summary"
    question = ""
    
    if request.is_json:
        data = request.get_json() or {}
        text = data.get("text", "").strip()
        task = data.get("task", "summary").strip()
        question = data.get("question", "").strip()
    else:
        task = request.form.get("task", "summary").strip()
        question = request.form.get("question", "").strip()
        if "file" in request.files:
            file = request.files["file"]
            if file and file.filename.lower().endswith(".txt"):
                text = file.read().decode("utf-8")
        elif "text" in request.form:
            text = request.form.get("text", "").strip()
            
    if not text:
        return jsonify({"error": "No document text provided"}), 400
        
    try:
        if task == "summary":
            summary = slm_copilot.get_summary(text)
            return jsonify({"status": "success", "summary": summary})
        elif task == "recommendations":
            recommendations = slm_copilot.get_recommendations(text)
            return jsonify({"status": "success", "recommendations": recommendations})
        elif task == "query":
            if not question:
                return jsonify({"error": "No question provided for query task"}), 400
            response = slm_copilot.answer_query(text, question)
            return jsonify({"status": "success", "response": response})
        else:
            return jsonify({"error": f"Invalid task: {task}"}), 400
    except Exception as e:
        return jsonify({"error": f"SLM generation error: {str(e)}"}), 500

@app.route("/api/generate_scenario", methods=["POST"])
def generate_scenario():
    data = request.get_json() or {}
    doc_type = data.get("document_type", "Lease Agreement").strip()
    
    try:
        scenario = gen_ai_engine.simulate_dispute(doc_type)
        return jsonify({
            "status": "success",
            "document_type": doc_type,
            "scenario": scenario
        })
    except Exception as e:
        return jsonify({"error": f"Gen AI generation error: {str(e)}"}), 500

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
