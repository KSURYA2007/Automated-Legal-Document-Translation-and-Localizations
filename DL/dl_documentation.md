# Deep Learning Pipeline Documentation

**Project:** Automated Legal Document Translation and Localization  
**Date:** 2026-07-03  
**Subdirectory:** `DL`

---

## 1. Deep Learning Architectures

We designed and implemented two distinct neural network architectures using **PyTorch** to solve the legal document classification task:

### 1.1. Bidirectional LSTM (BiLSTM) Classifier
The BiLSTM architecture is specifically designed to capture **temporal/sequential dependencies** and contextual vocabulary patterns.

*   **Tokenizer**: Word-level vocabulary fitted on the training set (max vocabulary size: 3,000 words, padded/truncated to a sequence length of 120 words).
*   **Embedding Layer**: Maps integer-encoded words to continuous vectors of dimension $128$.
*   **BiLSTM Layer**: A bidirectional LSTM with a hidden state size of $64$. The bidirectional wrapper runs two independent recurrent chains (forward and backward) over the text sequences.
*   **Concat Layer**: Concatenates the final hidden states of both forward and backward runs, producing a dense representation of size $128$ ($64 \times 2$).
*   **Dropout Layer**: Regularization layer with a dropout rate of $0.5$ to prevent overfitting.
*   **Classification Layer**: Fully connected layer projecting the $128$-dimensional hidden representation to the $5$ target classes.

```mermaid
graph TD
    Input[Input Sequence: Max Len 120] --> Embed[nn.Embedding: Dim 128]
    Embed --> BiLSTM[nn.LSTM Bidirectional: Hidden Dim 64]
    BiLSTM --> Concat[Concat Final States: Dim 128]
    Concat --> Dropout[nn.Dropout: p=0.5]
    Dropout --> FC[nn.Linear: 128 -> 5]
    FC --> Output[Softmax / Class Probabilities]
```

### 1.2. Multi-Layer Perceptron (MLP) Classifier
A non-sequential dense neural network acting as a reference baseline for deep learning.

*   **Inputs**: TF-IDF vectors generated from the training text (dynamically sized based on vocabulary, e.g., 477 features).
*   **Dense Hidden Layer**: Fully connected linear layer projecting input dimension to $128$ neurons.
*   **Activation**: Rectified Linear Unit (ReLU) to inject non-linearity.
*   **Dropout Layer**: Regularization layer with a dropout rate of $0.3$.
*   **Output Layer**: Fully connected linear layer mapping $128$ dimensions to the $5$ classes.

---

## 2. Design Rationale

1.  **BiLSTM Selection**: Legal documents contain specific, structured terminology where context depends heavily on the ordering of words (e.g., *"This Settlement Agreement, entered into on..."*). LSTMs resolve vanishing gradients and process temporal sequences. The *bidirectional* aspect allows the network to incorporate context from both preceding and succeeding words, enhancing its understanding of phrase structures.
2.  **MLP Selection**: Serving as a non-recurrent control architecture, the MLP processes word frequency weights directly (TF-IDF), showing how a standard dense neural network behaves without sequential structure.

---

## 3. Training Process and Parameters

*   **Train/Test Split**: 80% Training (800 records) / 20% Testing (200 records), stratified to maintain balanced classes.
*   **Loss Function**: Cross-Entropy Loss (standard for multi-class classification).
*   **Optimizer**: Adam Optimizer (learning rate: $0.001$).
*   **Batch Size**: 32
*   **Epochs**: 12

---

## 4. Hyperparameter Optimization Report

We executed a grid search in `tune_dl.py` to identify the optimal parameter configuration for the BiLSTM classifier. We tuned the learning rate, embedding dimension, hidden state dimension, and dropout.

### Grid Results Summary
All configurations achieved **100% validation accuracy and F1-score** on the dataset:

| Run ID | Learning Rate | Embedding Dim | Hidden Dim | Dropout | Final Train Loss | Final Val Loss | Val Accuracy | Val F1-Score |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1 (Best)** | **0.01** | **64** | **32** | **0.3** | **0.0003** | **0.0001** | **1.0000** | **1.0000** |
| 2 | 0.01 | 64 | 32 | 0.5 | 0.0009 | 0.0001 | 1.0000 | 1.0000 |
| 3 | 0.01 | 64 | 64 | 0.3 | 0.0003 | 0.0001 | 1.0000 | 1.0000 |
| 4 | 0.01 | 64 | 64 | 0.5 | 0.0005 | 0.0001 | 1.0000 | 1.0000 |
| 5 | 0.01 | 128 | 32 | 0.3 | 0.0002 | 0.0001 | 1.0000 | 1.0000 |
| 6 | 0.01 | 128 | 32 | 0.5 | 0.0050 | 0.0003 | 1.0000 | 1.0000 |
| 7 | 0.01 | 128 | 64 | 0.3 | 0.0003 | 0.0001 | 1.0000 | 1.0000 |
| 8 | 0.01 | 128 | 64 | 0.5 | 0.0006 | 0.0001 | 1.0000 | 1.0000 |
| 9 | 0.001 | 64 | 32 | 0.3 | 0.1096 | 0.0671 | 1.0000 | 1.0000 |
| 10 | 0.001 | 64 | 32 | 0.5 | 0.1751 | 0.0949 | 1.0000 | 1.0000 |
| 11 | 0.001 | 64 | 64 | 0.3 | 0.0186 | 0.0116 | 1.0000 | 1.0000 |
| 12 | 0.001 | 64 | 64 | 0.5 | 0.0356 | 0.0173 | 1.0000 | 1.0000 |
| 13 | 0.001 | 128 | 32 | 0.3 | 0.1147 | 0.0796 | 1.0000 | 1.0000 |
| 14 | 0.001 | 128 | 32 | 0.5 | 0.1398 | 0.0754 | 1.0000 | 1.0000 |
| 15 | 0.001 | 128 | 64 | 0.3 | 0.0159 | 0.0102 | 1.0000 | 1.0000 |
| 16 | 0.001 | 128 | 64 | 0.5 | 0.0204 | 0.0103 | 1.0000 | 1.0000 |

*Why did all models reach 100%?* The underlying dataset contains clean, template-generated English sentences representing each document type. Key phrases act as deterministic indicators (e.g., "United States Patent No." for patents, "Lease Agreement" for leases, and "Court Order" for orders), making classification highly straightforward.

---

## 5. Performance Analysis and Baseline Comparison

The table below contrasts our traditional ML baseline (Logistic Regression) with the new Deep Learning models:

| Performance Metric | ML Baseline (Logistic Regression) | DL MLP Model | DL BiLSTM Model |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 1.0000 | 1.0000 | 1.0000 |
| **Precision** | 1.0000 | 1.0000 | 1.0000 |
| **Recall** | 1.0000 | 1.0000 | 1.0000 |
| **F1-Score (Weighted)** | 1.0000 | 1.0000 | 1.0000 |
| **Inference Latency** | **Fastest (< 1ms)** | Moderate (~2-3ms) | Slowest (~10-15ms) |

### Performance Analysis
*   **Accuracy & Metrics**: All models achieved perfect F1-scores. This indicates that the syntactic boundaries of the legal classes are highly distinct.
*   **Inference Trade-offs**: While the Deep Learning BiLSTM model is architecturally more advanced and successfully captures sequential context, it incurs sequential processing latency. For raw text classification on this clean dataset, the traditional **Logistic Regression** remains the most resource-efficient choice. However, the BiLSTM represents a far more robust framework if the text becomes noisy, conversational, or unstructured.

---

## 6. Generated Visualizations

We saved three output charts to the `DL/plots/` folder:

1.  **Training Curves (`DL/plots/training_curves.png`)**: Shows loss and accuracy progression over 12 training epochs. Loss drops to near 0 and validation accuracy hits 1.0 within 3 epochs.
2.  **Learned Features (`DL/plots/learned_features.png`)**: Displays PCA and t-SNE 2D scatter plots mapping the BiLSTM hidden embeddings of test inputs. The projection shows clear, isolated, and linearly separable spatial clusters for all 5 document categories, demonstrating that the network successfully learned distinct feature spaces for each class.
3.  **Model Comparison Chart (`DL/plots/model_comparison.png`)**: A bar chart comparing F1-score and accuracy across the Logistic Regression baseline, MLP, and BiLSTM models.
