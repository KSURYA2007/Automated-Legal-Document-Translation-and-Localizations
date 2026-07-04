# Low-Level Design (LLD) Document
### Automated Legal Document Translation and Localization Solution

**Author:** Google DeepMind Advanced Agentic Coding Pair  
**Version:** 1.0.0  
**Date:** 2026-07-03  

---

## 1. System Architecture (C4 Model - Level 2 Component)

This diagram outlines how components are structured, showing the clean boundary separation between the user interface, the Web Controller, and backend model services.

```mermaid
graph TB
    subgraph Client [Client Presentation Layer]
        UI[Glassmorphic HTML5 UI]
        Router[JS API Controller app.js]
        UI <--> Router
    end

    subgraph API [Application Gateway Layer]
        Flask[Flask WSGI Server translation_api.py]
        Cors[Flask CORS wrapper]
        Router <--> Cors
        Cors <--> Flask
    end

    subgraph Classifier [Classification Core Component]
        ML[ML Logistic Regression + TF-IDF Vectorizer]
        DL[PyTorch BiLSTM Sequence Classifier]
        Flask <--> ML
        Flask <--> DL
    end

    subgraph NLP [NLP Analytics Component]
        Parser[spaCy Parser en_core_web_sm]
        NER[Named Entity Extractor]
        SIA[NLTK VADER Sentiment Analyzer]
        Summarizer[TextRank Extractive Summarizer]
        
        Flask <--> Parser
        Parser --> NER
        Parser --> Summarizer
        Flask <--> SIA
    end

    subgraph SLM [SLM Copilot Component]
        T5[T5-Small Transformer model_checkpoint]
        QA[Copilot QA Engine query_slm.py]
        
        Flask <--> QA
        QA --> T5
    end
```

---

## 2. Component Design & System Interactions

### 2.1. Sequence Diagram: Parallel Processing Lifecycle
When the user submits a document, the JS API Controller schedules parallel backend requests. This bypasses sequential thread blocks and reduces overall dashboard latency.

```mermaid
sequenceDiagram
    autonumber
    actor User as User
    participant JS as Client Controller (app.js)
    participant Flask as Flask Gateway (translation_api.py)
    participant Class as Classification Module
    participant NLP as NLP Pipeline (pipeline.py)
    participant SLM as SLM Copilot (query_slm.py)

    User->>JS: Enters legal text & clicks "Analyze"
    JS->>JS: Triggers Loading State Spinner
    Note over JS: Launches parallel HTTP fetch calls
    
    par Translation Request
        JS->>Flask: POST /api/process (text, target_langs, model_type)
        Flask->>Class: Run prediction (ML or DL)
        Class-->>Flask: Document Category (e.g. Lease Agreement)
        Note over Flask: Runs deep-translator (hi, ta, ml)
        Flask-->>JS: JSON translation & category response
    and NLP Insights Request
        JS->>Flask: POST /api/nlp_insights (text)
        Flask->>NLP: Run spaCy NER & VADER Sentiment
        NLP-->>Flask: Dict(entities, sentiment, keywords, summary)
        Flask-->>JS: JSON NLP Insights
    and SLM Copilot Summarization
        JS->>Flask: POST /api/slm_copilot (text, task='summary')
        Flask->>SLM: Generate T5 Summary
        SLM-->>Flask: Summary text string
        Flask-->>JS: JSON Summary
    and SLM Copilot Recommendations
        JS->>Flask: POST /api/slm_copilot (text, task='recommendations')
        Flask->>SLM: Extract T5 Action Items
        SLM-->>Flask: Bullet points array
        Flask-->>JS: JSON Recommendations list
    end

    JS->>JS: Merges payloads & hides Loading Spinner
    JS->>User: Displays Translations, NER Tags, and Copilot QA panel
```

---

## 3. Database Schema & Data Models

A relational ER configuration mapping incoming legal documents, target translations, analytical metrics, and chat histories.

```mermaid
erDiagram
    DOCUMENTS {
        varchar id PK "Hash UUID"
        text original_text "Original document payload"
        varchar classification_label "Contract, Court Order, NDA, etc."
        varchar classification_model "ml / dl"
        timestamp processed_at "Timestamp of analysis"
    }

    TRANSLATIONS {
        integer id PK "Auto-increment ID"
        varchar document_id FK "References DOCUMENTS(id)"
        varchar language_code "hi, ta, or ml"
        text translated_text "Translated text output"
    }

    NLP_METRICS {
        varchar document_id PK, FK "References DOCUMENTS(id)"
        varchar sentiment_label "Positive, Negative, Neutral"
        float sentiment_compound "Compound Score (-1.0 to 1.0)"
        text extracted_keywords "Comma-separated list"
        json extracted_entities "Dict of Persons, Orgs, and Locations"
    }

    COPILOT_QA {
        integer id PK "Auto-increment ID"
        varchar document_id FK "References DOCUMENTS(id)"
        text user_question "Question asked"
        text copilot_response "SLM generated answer"
        timestamp created_at "Timestamp of message exchange"
    }

    DOCUMENTS ||--o{ TRANSLATIONS : "has"
    DOCUMENTS ||--|| NLP_METRICS : "contains"
    DOCUMENTS ||--o{ COPILOT_QA : "stores"
```

---

## 4. API Contract & Interface Specifications

Exposed REST API contracts mapped to OpenAPI 3.0 specs.

### 4.1. `POST /api/process`
Classifies a text block and returns target translations (Hindi, Tamil, Malayalam).

*   **Request Body (`application/json`)**:
    ```json
    {
      "text": "string (Required)",
      "target_languages": ["hi", "ta", "ml"],
      "model_type": "ml | dl"
    }
    ```
*   **Response Body (`200 OK`)**:
    ```json
    {
      "status": "success",
      "document_id": "string",
      "document_type": "string",
      "original_text": "string",
      "translations": {
        "hi": "हिन्दी अनुवाद...",
        "ta": "தமிழ் மொழிபெயர்ப்பு...",
        "ml": "മലയാളം തർജ്ஜம..."
      }
    }
    ```

### 4.2. `POST /api/nlp_insights`
Processes a text block to extract sentiment, entities, and keywords.

*   **Request Body (`application/json` or `multipart/form-data`)**:
    ```json
    {
      "text": "string"
    }
    ```
*   **Response Body (`200 OK`)**:
    ```json
    {
      "status": "success",
      "insights": {
        "sentiment": {
          "label": "Positive | Negative | Neutral",
          "compound": 0.0,
          "pos": 0.0,
          "neg": 0.0,
          "neu": 1.0
        },
        "keywords": ["string"],
        "entities": {
          "persons": ["string"],
          "organizations": ["string"],
          "locations": ["string"]
        },
        "summary": "string"
      }
    }
    ```

### 4.3. `POST /api/slm_copilot`
Triggers the T5-Small model to generate summaries, action items, or document answers.

*   **Request Body (`application/json`)**:
    ```json
    {
      "text": "string (Required)",
      "task": "summary | recommendations | query",
      "question": "string (Required only when task is 'query')"
    }
    ```
*   **Response Body (`200 OK` for task: `query`)**:
    ```json
    {
      "status": "success",
      "response": "string"
    }
    ```

---

## 5. Non-Functional Configurations

### 5.1. Security Specifications
1.  **CORS Guard**: Backend Flask server is wrapped in `flask-cors` to prevent cross-origin scripting blockages from static frontend pages.
2.  **File Format Whitelist**: `/api/process_file` checks file extension suffixes, rejecting any files that do not end in `.txt` to prevent remote execution exploits.
3.  **UTF-8 Parsing**: Stream inputs are decoded explicitly under `"utf-8"` with parameter error safeguards.

### 5.2. Scalability & Execution Latencies
*   **Parallel Fetch Execution**: Placing NLP, SLM, and Translation tasks on discrete threads or async client fetches reduces cumulative dashboard loading times.
*   **Memory Efficiency**:
    *   `Logistic Regression` model size is under **10 KB**.
    *   `BiLSTM` model size is **1.2 MB**.
    *   `T5-Small` parameters occupy **242 MB** RAM, running efficiently on a single CPU core.

---

## 6. Deployment & Infrastructure Strategy

```mermaid
graph LR
    User[Web Browser] --> Nginx[Nginx Reverse Proxy / Static Router]
    Nginx --> Gunicorn[Gunicorn WSGI Server]
    Gunicorn --> FlaskApp[Flask App translation_api.py]
    FlaskApp --> Models[Models RAM: ML, DL, spaCy, T5]
```

*   **WSGI Gateway**: In production, Nginx forwards static requests, while a Gunicorn (WSGI) process manager runs the Flask API with multiple threads.
*   **Hardware Requirements**:
    *   **RAM**: $\ge 2\text{GB}$ memory limit to allocate models concurrently.
    *   **CPU**: 2 Cores ($\ge 2.2\text{GHz}$).
