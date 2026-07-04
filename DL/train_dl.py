import os
import re
import json
import string
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, f1_score, accuracy_score
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

# Absolute path resolution
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.abspath(os.path.join(BASE_DIR, '..', 'Data set', 'legal_documents.csv'))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
PLOTS_DIR = os.path.join(BASE_DIR, 'plots')

# Define target directories
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

# -------------------------------------------------------------
# 1. Text Preprocessing and Tokenization
# -------------------------------------------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

class WordTokenizer:
    def __init__(self, max_words=5000):
        self.max_words = max_words
        self.word2idx = {"<PAD>": 0, "<UNK>": 1}
        self.idx2word = {0: "<PAD>", 1: "<UNK>"}
        self.vocab_size = 2

    def fit(self, texts):
        word_counts = {}
        for text in texts:
            for word in text.split():
                word_counts[word] = word_counts.get(word, 0) + 1
        
        # Sort by frequency
        sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
        for word, _ in sorted_words[:self.max_words - 2]:
            if word not in self.word2idx:
                self.word2idx[word] = self.vocab_size
                self.idx2word[self.vocab_size] = word
                self.vocab_size += 1

    def transform(self, texts, max_len=100):
        sequences = []
        for text in texts:
            seq = []
            for word in text.split():
                seq.append(self.word2idx.get(word, 1)) # Default to <UNK>
            
            # Truncate or Pad
            if len(seq) > max_len:
                seq = seq[:max_len]
            else:
                seq = seq + [0] * (max_len - len(seq)) # Pad with <PAD> ID (0)
            sequences.append(seq)
        return np.array(sequences)

    def save(self, filepath):
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.word2idx, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, filepath):
        tokenizer = cls()
        with open(filepath, 'r', encoding='utf-8') as f:
            tokenizer.word2idx = json.load(f)
        tokenizer.idx2word = {idx: word for word, idx in tokenizer.word2idx.items()}
        tokenizer.vocab_size = len(tokenizer.word2idx)
        return tokenizer

# -------------------------------------------------------------
# 2. PyTorch Dataset Definitions
# -------------------------------------------------------------
class LegalDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.long)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class MLPDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# -------------------------------------------------------------
# 3. Model Architectures
# -------------------------------------------------------------
class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes, dropout=0.5):
        super(BiLSTMClassifier, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x, return_embeds=False):
        # x shape: [batch_size, seq_len]
        embeds = self.embedding(x) # [batch_size, seq_len, embed_dim]
        lstm_out, (hidden, cell) = self.lstm(embeds) 
        
        # Concat final forward and backward hidden states
        # hidden size: [num_layers * num_directions, batch, hidden_dim]
        out_fwd = hidden[-2, :, :]
        out_bwd = hidden[-1, :, :]
        feats = torch.cat((out_fwd, out_bwd), dim=1) # [batch_size, hidden_dim * 2]
        
        logits = self.fc(self.dropout(feats))
        if return_embeds:
            return logits, feats
        return logits

class MLPClassifier(nn.Module):
    def __init__(self, input_dim, num_classes, dropout=0.3):
        super(MLPClassifier, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        return out

# -------------------------------------------------------------
# 4. Training Engine
# -------------------------------------------------------------
def train_model(model, train_loader, val_loader, epochs=15, lr=0.001, device='cpu'):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }
    
    for epoch in range(epochs):
        # Training loop
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * X_batch.size(0)
            preds = torch.argmax(logits, dim=1)
            train_correct += (preds == y_batch).sum().item()
            train_total += X_batch.size(0)
            
        epoch_train_loss = train_loss / train_total
        epoch_train_acc = train_correct / train_total
        
        # Validation loop
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                logits = model(X_batch)
                loss = criterion(logits, y_batch)
                
                val_loss += loss.item() * X_batch.size(0)
                preds = torch.argmax(logits, dim=1)
                val_correct += (preds == y_batch).sum().item()
                val_total += X_batch.size(0)
                
        epoch_val_loss = val_loss / val_total
        epoch_val_acc = val_correct / val_total
        
        history['train_loss'].append(epoch_train_loss)
        history['train_acc'].append(epoch_train_acc)
        history['val_loss'].append(epoch_val_loss)
        history['val_acc'].append(epoch_val_acc)
        
        print(f"Epoch {epoch+1:02d}/{epochs:02d} | "
              f"Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:.4f} | "
              f"Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc:.4f}")
              
    return history

def evaluate_model(model, loader, label_encoder, device='cpu', is_mlp=False):
    model.eval()
    all_preds = []
    all_targets = []
    all_embeddings = []
    
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            if is_mlp:
                logits = model(X_batch)
            else:
                logits, embeds = model(X_batch, return_embeds=True)
                all_embeddings.append(embeds.cpu().numpy())
            
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(y_batch.numpy())
            
    y_pred_labels = label_encoder.inverse_transform(all_preds)
    y_true_labels = label_encoder.inverse_transform(all_targets)
    
    f1 = f1_score(all_targets, all_preds, average='weighted')
    acc = accuracy_score(all_targets, all_preds)
    
    report = classification_report(y_true_labels, y_pred_labels, output_dict=True)
    
    if not is_mlp:
        embeddings = np.concatenate(all_embeddings, axis=0)
        return acc, f1, report, embeddings, all_targets
        
    return acc, f1, report

# -------------------------------------------------------------
# 5. Core Execution (Dataset Loading, Training, & Plotting)
# -------------------------------------------------------------
def main():
    print(f"Loading dataset from: {DATASET_PATH}")
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Legal document dataset not found at {DATASET_PATH}")
        
    df = pd.read_csv(DATASET_PATH)
    print(f"Dataset Loaded. Size: {len(df)} rows.")

    # Clean text
    df['clean_text'] = df['text'].apply(clean_text)
    
    # Train-test split (80-20, fixed random state 42 to match baseline ML)
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        df['clean_text'].values, df['label'].values, test_size=0.2, random_state=42, stratify=df['label'].values
    )
    
    # Label encoding
    label_encoder = LabelEncoder()
    train_y = label_encoder.fit_transform(train_labels)
    test_y = label_encoder.transform(test_labels)
    num_classes = len(label_encoder.classes_)
    
    # Save label encoder categories
    with open(os.path.join(MODELS_DIR, 'label_encoder.json'), 'w', encoding='utf-8') as f:
        json.dump(label_encoder.classes_.tolist(), f, ensure_ascii=False, indent=2)

    # -------------------------------------------------------------
    # 5.1 BiLSTM Pipeline Setup
    # -------------------------------------------------------------
    print("\n--- Fitting BiLSTM WordTokenizer ---")
    tokenizer = WordTokenizer(max_words=3000)
    tokenizer.fit(train_texts)
    tokenizer.save(os.path.join(MODELS_DIR, 'vocab.json'))
    
    train_seqs = tokenizer.transform(train_texts, max_len=120)
    test_seqs = tokenizer.transform(test_texts, max_len=120)
    
    train_dataset = LegalDataset(train_seqs, train_y)
    test_dataset = LegalDataset(test_seqs, test_y)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    print("\n--- Training Bidirectional LSTM ---")
    bilstm = BiLSTMClassifier(
        vocab_size=tokenizer.vocab_size, 
        embed_dim=128, 
        hidden_dim=64, 
        num_classes=num_classes,
        dropout=0.5
    )
    
    bilstm_history = train_model(bilstm, train_loader, test_loader, epochs=12, lr=0.001)
    bilstm_acc, bilstm_f1, bilstm_report, bilstm_embeds, test_targets = evaluate_model(
        bilstm, test_loader, label_encoder, is_mlp=False
    )
    print(f"BiLSTM Test Accuracy: {bilstm_acc:.4f} | Weighted F1: {bilstm_f1:.4f}")
    
    # Save BiLSTM model
    torch.save(bilstm.state_dict(), os.path.join(MODELS_DIR, 'bilstm_model.pt'))

    # -------------------------------------------------------------
    # 5.2 TF-IDF MLP Pipeline Setup
    # -------------------------------------------------------------
    print("\n--- Generating TF-IDF Features for MLP ---")
    tfidf = TfidfVectorizer(max_features=1500, stop_words='english')
    train_tfidf = tfidf.fit_transform(train_texts).toarray()
    test_tfidf = tfidf.transform(test_texts).toarray()
    
    # Save MLP vectorizer to load in tests or inference
    joblib_path = os.path.join(MODELS_DIR, 'mlp_tfidf_vectorizer.joblib')
    import joblib
    joblib.dump(tfidf, joblib_path)
    
    mlp_train_dataset = MLPDataset(train_tfidf, train_y)
    mlp_test_dataset = MLPDataset(test_tfidf, test_y)
    
    mlp_train_loader = DataLoader(mlp_train_dataset, batch_size=32, shuffle=True)
    mlp_test_loader = DataLoader(mlp_test_dataset, batch_size=32, shuffle=False)
    
    print("\n--- Training DL MLP ---")
    mlp = MLPClassifier(input_dim=train_tfidf.shape[1], num_classes=num_classes, dropout=0.3)
    mlp_history = train_model(mlp, mlp_train_loader, mlp_test_loader, epochs=12, lr=0.001)
    mlp_acc, mlp_f1, mlp_report = evaluate_model(
        mlp, mlp_test_loader, label_encoder, is_mlp=True
    )
    print(f"MLP Test Accuracy: {mlp_acc:.4f} | Weighted F1: {mlp_f1:.4f}")
    
    # Save MLP model
    torch.save(mlp.state_dict(), os.path.join(MODELS_DIR, 'mlp_model.pt'))

    # -------------------------------------------------------------
    # 6. Visualization & Plot Generation
    # -------------------------------------------------------------
    print("\n--- Generating Visualizations ---")
    
    # 6.1 Training Curves Plot (Loss and Accuracy side-by-side)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss curves
    axes[0].plot(bilstm_history['train_loss'], label='BiLSTM Train Loss', color='#6366F1', linestyle='-', linewidth=2)
    axes[0].plot(bilstm_history['val_loss'], label='BiLSTM Val Loss', color='#8B5CF6', linestyle='--', linewidth=2)
    axes[0].plot(mlp_history['train_loss'], label='MLP Train Loss', color='#14B8A6', linestyle='-', linewidth=2)
    axes[0].plot(mlp_history['val_loss'], label='MLP Val Loss', color='#10B981', linestyle='--', linewidth=2)
    axes[0].set_title('Model Loss Over Epochs', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Epochs')
    axes[0].set_ylabel('Cross-Entropy Loss')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    
    # Accuracy curves
    axes[1].plot(bilstm_history['train_acc'], label='BiLSTM Train Acc', color='#6366F1', linestyle='-', linewidth=2)
    axes[1].plot(bilstm_history['val_acc'], label='BiLSTM Val Acc', color='#8B5CF6', linestyle='--', linewidth=2)
    axes[1].plot(mlp_history['train_acc'], label='MLP Train Acc', color='#14B8A6', linestyle='-', linewidth=2)
    axes[1].plot(mlp_history['val_acc'], label='MLP Val Acc', color='#10B981', linestyle='--', linewidth=2)
    axes[1].set_title('Model Accuracy Over Epochs', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Epochs')
    axes[1].set_ylabel('Accuracy')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'training_curves.png'), dpi=300)
    plt.close()
    
    # 6.2 Feature Embedding Space Visualization (PCA and t-SNE)
    print("Computing t-SNE/PCA dimensionality reduction...")
    
    # PCA
    pca = PCA(n_components=2, random_state=42)
    embeds_pca = pca.fit_transform(bilstm_embeds)
    
    # t-SNE
    # Set perplexity smaller if length of targets is very small, but 200 elements perplexity=15 is safe
    tsne = TSNE(n_components=2, perplexity=min(30, len(test_targets)-1), random_state=42)
    embeds_tsne = tsne.fit_transform(bilstm_embeds)
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    class_names = label_encoder.classes_
    target_labels = label_encoder.inverse_transform(test_targets)
    
    # PCA Plot
    sns.scatterplot(
        x=embeds_pca[:, 0], y=embeds_pca[:, 1], hue=target_labels, 
        palette='viridis', style=target_labels, s=80, alpha=0.8, ax=axes[0]
    )
    axes[0].set_title('PCA Projection of BiLSTM Hidden Embeddings', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('PCA Component 1')
    axes[0].set_ylabel('PCA Component 2')
    axes[0].grid(True, alpha=0.3)
    
    # t-SNE Plot
    sns.scatterplot(
        x=embeds_tsne[:, 0], y=embeds_tsne[:, 1], hue=target_labels, 
        palette='viridis', style=target_labels, s=80, alpha=0.8, ax=axes[1]
    )
    axes[1].set_title('t-SNE Projection of BiLSTM Hidden Embeddings', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('t-SNE Dimension 1')
    axes[1].set_ylabel('t-SNE Dimension 2')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'learned_features.png'), dpi=300)
    plt.close()

    # 6.3 Baseline ML vs Deep Learning Comparison Chart
    # Baseline F1 scores (all 1.0 from ML baseline documentation)
    baseline_f1 = 1.0000
    comparison_df = pd.DataFrame({
        'Model': ['ML Baseline (Logistic Regression)', 'Deep Learning (MLP)', 'Deep Learning (BiLSTM)'],
        'F1-Score': [baseline_f1, mlp_f1, bilstm_f1],
        'Accuracy': [baseline_f1, mlp_acc, bilstm_acc]
    })
    
    fig, ax = plt.subplots(figsize=(8, 5))
    melted_df = pd.melt(comparison_df, id_vars=['Model'], value_vars=['F1-Score', 'Accuracy'], 
                        var_name='Metric', value_name='Value')
    
    sns.barplot(x='Model', y='Value', hue='Metric', data=melted_df, palette='Set2', ax=ax)
    ax.set_title('Model Performance Comparison (ML Baseline vs DL Models)', fontsize=12, fontweight='bold')
    ax.set_ylim(0.8, 1.05)
    ax.set_ylabel('Score')
    ax.grid(True, axis='y', alpha=0.3)
    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(f'{height:.4f}', (p.get_x() + p.get_width() / 2., height),
                        ha='center', va='center', xytext=(0, 5), textcoords='offset points', fontsize=9)
            
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'model_comparison.png'), dpi=300)
    plt.close()

    print("\n--- Training Complete! ---")
    print(f"Check training curves in: {os.path.join(PLOTS_DIR, 'training_curves.png')}")
    print(f"Check feature mapping in: {os.path.join(PLOTS_DIR, 'learned_features.png')}")
    print(f"Check comparison chart in: {os.path.join(PLOTS_DIR, 'model_comparison.png')}")

if __name__ == '__main__':
    main()
