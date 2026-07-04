# Feature Engineering Report
**Project:** Legal Document Translation and Localization Pipeline
**Date:** 2026-07-03

## 1. Data Overview
The dataset contains approximately 1000 records of legal documents with two main features:
- `text`: The textual content of the legal document.
- `label`: The classification label of the document (e.g., Court Order, Contract, Lease Agreement, Patent).

## 2. Text Preprocessing Pipeline
To prepare the raw textual data for the Machine Learning models, we applied the following preprocessing steps to standardise the data and reduce noise:
1. **Lowercasing**: Converted all text to lowercase to ensure uniformity (e.g., "Contract" and "contract" are treated equally).
2. **Punctuation Removal**: Removed all special characters and punctuation marks using regular expressions, as they generally do not carry predictive weight for document classification.
3. **Whitespace Normalisation**: Condensed multiple spaces into a single space and stripped leading/trailing spaces.

## 3. Feature Extraction
We utilised **Term Frequency-Inverse Document Frequency (TF-IDF)** to convert the preprocessed text into numerical feature vectors.

- **Vectorisation Algorithm**: `TfidfVectorizer` (from `scikit-learn`)
- **Max Features**: 5000 (To limit the dimensionality of the feature space and avoid overfitting).
- **Stop Words**: 'english' (Common English stop words were removed to focus on domain-specific vocabulary).

### Rationale
TF-IDF is highly effective for text classification as it penalises words that are too frequent across all documents (like "the", "and") while highlighting words that are frequent in a specific document (e.g., "lessee", "plaintiff", "patent"). This makes it easier for baseline models like Logistic Regression and SVM to find hyperplanes separating the document classes.

## 4. Target Encoding
The categorical `label` column was encoded into numerical values using `LabelEncoder`. This ensures compatibility with traditional ML algorithms which require numerical targets.

## 5. Conclusion
The feature engineering process successfully transformed raw, unstructured legal texts into structured, numerical TF-IDF matrices suitable for training the baseline classifiers.
