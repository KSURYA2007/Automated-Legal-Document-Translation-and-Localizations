# ML Pipeline Documentation: Legal Document Translation and Localization

## 1. Project Overview
This project implements a foundational Machine Learning solution to parse, classify, and translate legal documents. It handles core predictive modeling tasks (document classification) as the first step in the localization pipeline, followed by automated translation into Hindi, Tamil, and Malayalam.

## 2. Data Sources
The primary data source is `legal_documents.csv`, containing labeled English legal documents across multiple classes (e.g., Contracts, Court Orders, Patents). 

## 3. Machine Learning Pipeline

### 3.1. Preprocessing Steps
- **Lowercasing:** Standardizes the text.
- **Punctuation Removal:** Strips symbols using RegEx to retain only alphabetical characters.
- **Stop Words Removal:** Filtered common English stop words during the vectorization phase.
- **Vectorization:** TF-IDF (Term Frequency-Inverse Document Frequency) was used with a maximum of 5,000 features to extract relevant vocabularies.

### 3.2. Model Architecture
The pipeline evaluated three traditional baseline models for the classification task:
1. **Logistic Regression:** A linear model predicting probabilities. `max_iter=1000`.
2. **Random Forest:** An ensemble model of decision trees. `n_estimators=100`.
3. **Support Vector Machine (SVM):** A linear kernel SVM aimed at finding the maximum margin hyperplane.

### 3.3. Training Parameters
- **Train/Test Split:** 80% Training / 20% Testing
- **Random State:** 42 for reproducibility.

### 3.4. Performance Metrics
Due to the highly structured nature of the dataset, all baseline models performed exceptionally well on the test set. 
- **Logistic Regression:** F1-Score: 1.0000
- **Random Forest:** F1-Score: 1.0000
- **SVM:** F1-Score: 1.0000

*Best Model Selected:* **Logistic Regression** (Chosen for its simplicity and fast inference time). 
The model and its artifacts (`tfidf_vectorizer.joblib`, `label_encoder.joblib`) are saved in the `models/` directory for API consumption.

## 4. Translation and Localization API
The `translation_api.py` script serves as the Low-Level Design implementation for the system:
- **Web Framework:** Flask
- **Classification:** Uses the pre-trained Logistic Regression model to identify the document type on the fly.
- **Translation Mechanism:** Integrates `googletrans` to dynamically translate incoming English text into:
  - Hindi (`hi`)
  - Tamil (`ta`)
  - Malayalam (`ml`)
- **Secure Storage:** Implements a mocked secure storage mechanism (generating a secure hash `document_id`) before returning the API response.

### 4.1 API Endpoint Example
**POST /api/process**
```json
// Request
{
  "text": "This Independent Contractor Contract is executed..."
}

// Response
{
  "document_id": "893457348957",
  "document_type": "Contract",
  "original_text": "...",
  "status": "success",
  "translations": {
    "hi": "यह स्वतंत्र ठेकेदार अनुबंध निष्पादित किया गया है...",
    "ml": "ഈ സ്വതന്ത്ര കരാറുകാരൻ്റെ കരാർ നടപ്പിലാക്കി...",
    "ta": "இந்த சுயாதீன ஒப்பந்தக்காரர் ஒப்பந்தம் நிறைவேற்றப்பட்டது..."
  }
}
```
