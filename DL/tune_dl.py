import os
import json
import itertools
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from train_dl import (
    clean_text, WordTokenizer, LegalDataset, BiLSTMClassifier, 
    train_model, evaluate_model, DATASET_PATH, BASE_DIR
)

def run_grid_search():
    print(f"Starting Hyperparameter Tuning...")
    print(f"Loading data from: {DATASET_PATH}")
    
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATASET_PATH}")
        
    df = pd.read_csv(DATASET_PATH)
    df['clean_text'] = df['clean_text'] = df['text'].apply(clean_text)
    
    # Train-test split
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        df['clean_text'].values, df['label'].values, test_size=0.2, random_state=42, stratify=df['label'].values
    )
    
    # Label encoding
    label_encoder = LabelEncoder()
    train_y = label_encoder.fit_transform(train_labels)
    test_y = label_encoder.transform(test_labels)
    num_classes = len(label_encoder.classes_)
    
    # Tokenization
    tokenizer = WordTokenizer(max_words=3000)
    tokenizer.fit(train_texts)
    
    train_seqs = tokenizer.transform(train_texts, max_len=100)
    test_seqs = tokenizer.transform(test_texts, max_len=100)
    
    train_dataset = LegalDataset(train_seqs, train_y)
    test_dataset = LegalDataset(test_seqs, test_y)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # Define Hyperparameter Grid
    param_grid = {
        'learning_rate': [0.01, 0.001],
        'embed_dim': [64, 128],
        'hidden_dim': [32, 64],
        'dropout': [0.3, 0.5]
    }
    
    # Generate all combinations
    keys, values = zip(*param_grid.items())
    combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]
    
    results = []
    print(f"Total combinations to evaluate: {len(combinations)}")
    
    for idx, config in enumerate(combinations):
        print(f"\n--- Running Configuration {idx+1}/{len(combinations)} ---")
        print(f"Parameters: {config}")
        
        # Instantiate model with specific parameters
        model = BiLSTMClassifier(
            vocab_size=tokenizer.vocab_size,
            embed_dim=config['embed_dim'],
            hidden_dim=config['hidden_dim'],
            num_classes=num_classes,
            dropout=config['dropout']
        )
        
        # Train for a shorter period to optimize tuning speed (6 epochs)
        history = train_model(
            model, train_loader, test_loader, 
            epochs=6, lr=config['learning_rate']
        )
        
        # Evaluate model on test split
        acc, f1, report, _, _ = evaluate_model(
            model, test_loader, label_encoder, is_mlp=False
        )
        
        # Record results
        record = {
            'run_id': idx + 1,
            'learning_rate': config['learning_rate'],
            'embed_dim': config['embed_dim'],
            'hidden_dim': config['hidden_dim'],
            'dropout': config['dropout'],
            'final_train_loss': history['train_loss'][-1],
            'final_val_loss': history['val_loss'][-1],
            'val_accuracy': acc,
            'val_f1_score': f1
        }
        results.append(record)
        print(f"Result -> Val Accuracy: {acc:.4f} | Val F1: {f1:.4f}")
        
    # Compile to DataFrame and save to CSV
    results_df = pd.DataFrame(results)
    report_path = os.path.join(BASE_DIR, 'hyperparameter_report.csv')
    results_df.to_csv(report_path, index=False)
    print(f"\nHyperparameter tuning complete! Saved results to: {report_path}")
    
    # Identify Best Configuration
    best_config = results_df.sort_values(by='val_f1_score', ascending=False).iloc[0]
    print("\n==========================================")
    print("BEST CONFIGURATION FOUND:")
    print(f"Run ID: {best_config['run_id']}")
    print(f"Learning Rate: {best_config['learning_rate']}")
    print(f"Embedding Dim: {best_config['embed_dim']}")
    print(f"Hidden Dim: {best_config['hidden_dim']}")
    print(f"Dropout: {best_config['dropout']}")
    print(f"Validation F1-Score: {best_config['val_f1_score']:.4f}")
    print("==========================================")

if __name__ == '__main__':
    run_grid_search()
