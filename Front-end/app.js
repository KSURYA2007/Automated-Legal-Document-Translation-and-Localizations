const API_BASE_URL = 'http://127.0.0.1:5000';
let activeTab = 'text';
let selectedFile = null;
let selectedModel = 'ml';
let latestTextContext = '';

// Switch model function
function switchModel(model) {
    selectedModel = model;
    document.getElementById('btn-ml').classList.toggle('active', model === 'ml');
    document.getElementById('btn-dl').classList.toggle('active', model === 'dl');
    showToast(`Switched classifier to ${model === 'ml' ? 'ML Baseline' : 'DL BiLSTM Model'}`, 'info');
}

// Initialize Lucide Icons on Load
document.addEventListener('DOMContentLoaded', () => {
    lucide.createIcons();
    checkApiStatus();
    setupDropzone();
});

// Check API status
async function checkApiStatus() {
    const statusBadge = document.getElementById('api-status');
    const indicator = statusBadge.querySelector('.status-indicator');
    const statusText = statusBadge.querySelector('.status-text');

    try {
        const res = await fetch(`${API_BASE_URL}/api/process`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text: "test" })
        });
        if (res.status === 200 || res.status === 400) { 
            indicator.className = 'status-indicator online';
            statusText.textContent = 'API Connected';
            statusBadge.style.borderColor = 'rgba(16, 185, 129, 0.3)';
        }
    } catch (e) {
        indicator.className = 'status-indicator offline';
        statusText.textContent = 'API Offline';
        statusBadge.style.borderColor = 'rgba(239, 68, 68, 0.3)';
    }
}

// Tab Switching Logic
function switchTab(tab) {
    activeTab = tab;
    document.getElementById('tab-text').classList.toggle('active', tab === 'text');
    document.getElementById('tab-file').classList.toggle('active', tab === 'file');
    document.getElementById('content-text').classList.toggle('active', tab === 'text');
    document.getElementById('content-file').classList.toggle('active', tab === 'file');
}

// Setup Dropzone Drag & Drop
function setupDropzone() {
    const dropzone = document.getElementById('dropzone');
    const fileInput = document.getElementById('file-input');

    dropzone.addEventListener('click', () => fileInput.click());

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFile(e.target.files[0]);
        }
    });

    dropzone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropzone.classList.add('dragover');
    });

    dropzone.addEventListener('dragleave', () => {
        dropzone.classList.remove('dragover');
    });

    dropzone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropzone.classList.remove('dragover');
        if (e.dataTransfer.files.length > 0) {
            handleFile(e.dataTransfer.files[0]);
        }
    });
}

function handleFile(file) {
    if (!file.name.endsWith('.txt')) {
        showToast('Only .txt files are supported!', 'error');
        return;
    }
    selectedFile = file;
    
    const fileInfo = document.getElementById('selected-file-info');
    const fileNameSpan = document.getElementById('file-name');
    fileNameSpan.textContent = file.name;
    fileInfo.style.display = 'flex';
}

function clearSelectedFile(event) {
    event.stopPropagation(); 
    selectedFile = null;
    document.getElementById('file-input').value = '';
    document.getElementById('selected-file-info').style.display = 'none';
}

// Results Tab Switching Logic
function switchResultsTab(tab) {
    document.getElementById('tab-results-trans').classList.toggle('active', tab === 'trans');
    document.getElementById('tab-results-nlp').classList.toggle('active', tab === 'nlp');
    document.getElementById('tab-results-slm').classList.toggle('active', tab === 'slm');
    document.getElementById('tab-results-gen').classList.toggle('active', tab === 'gen');

    document.getElementById('results-content-trans').classList.toggle('active', tab === 'trans');
    document.getElementById('results-content-nlp').classList.toggle('active', tab === 'nlp');
    document.getElementById('results-content-slm').classList.toggle('active', tab === 'slm');
    document.getElementById('results-content-gen').classList.toggle('active', tab === 'gen');
}

// Main Processing Execution
async function processDocument() {
    // Get target languages
    const langCheckboxes = document.querySelectorAll('input[name="languages"]:checked');
    const targetLanguages = Array.from(langCheckboxes).map(cb => cb.value);

    if (targetLanguages.length === 0) {
        showToast('Please select at least one target language.', 'error');
        return;
    }

    setUIState('loading');

    try {
        let transPromise;
        let nlpPromise;
        let slmSummaryPromise;
        let slmRecsPromise;
        const textValue = document.getElementById('text-input').value.trim();

        if (activeTab === 'text') {
            if (!textValue) {
                showToast('Please enter some text to analyze.', 'error');
                setUIState('placeholder');
                return;
            }

            transPromise = fetch(`${API_BASE_URL}/api/process`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    text: textValue,
                    target_languages: targetLanguages,
                    model_type: selectedModel
                })
            });

            nlpPromise = fetch(`${API_BASE_URL}/api/nlp_insights`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text: textValue })
            });

            slmSummaryPromise = fetch(`${API_BASE_URL}/api/slm_copilot`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text: textValue, task: 'summary' })
            });

            slmRecsPromise = fetch(`${API_BASE_URL}/api/slm_copilot`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text: textValue, task: 'recommendations' })
            });
        } else {
            // File upload tab
            if (!selectedFile) {
                showToast('Please select or upload a .txt file first.', 'error');
                setUIState('placeholder');
                return;
            }

            const formData = new FormData();
            formData.append('file', selectedFile);
            formData.append('model_type', selectedModel);
            targetLanguages.forEach(lang => formData.append('target_languages', lang));

            transPromise = fetch(`${API_BASE_URL}/api/process_file`, {
                method: 'POST',
                body: formData
            });

            const nlpFormData = new FormData();
            nlpFormData.append('file', selectedFile);
            nlpPromise = fetch(`${API_BASE_URL}/api/nlp_insights`, {
                method: 'POST',
                body: nlpFormData
            });

            const summaryFormData = new FormData();
            summaryFormData.append('file', selectedFile);
            summaryFormData.append('task', 'summary');
            slmSummaryPromise = fetch(`${API_BASE_URL}/api/slm_copilot`, {
                method: 'POST',
                body: summaryFormData
            });

            const recsFormData = new FormData();
            recsFormData.append('file', selectedFile);
            recsFormData.append('task', 'recommendations');
            slmRecsPromise = fetch(`${API_BASE_URL}/api/slm_copilot`, {
                method: 'POST',
                body: recsFormData
            });
        }

        const [transResponse, nlpResponse, summaryResponse, recsResponse] = await Promise.all([
            transPromise, nlpPromise, slmSummaryPromise, slmRecsPromise
        ]);
        
        const transData = await transResponse.json();
        const nlpData = await nlpResponse.json();
        const summaryData = await summaryResponse.json();
        const recsData = await recsResponse.json();
        
        if (transResponse.ok && transData.status === 'success') {
            latestTextContext = transData.original_text || textValue;
            displayResults(transData, nlpData, summaryData, recsData);
            showToast('Document processed successfully!', 'success');
        } else {
            throw new Error(transData.error || 'Server error occurred during processing.');
        }

    } catch (error) {
        console.error(error);
        showToast(error.message || 'Could not connect to API server.', 'error');
        setUIState('placeholder');
    }
}

// UI State Switcher
function setUIState(state) {
    const placeholder = document.getElementById('results-placeholder');
    const loading = document.getElementById('results-loading');
    const results = document.getElementById('results-view');

    placeholder.style.display = state === 'placeholder' ? 'flex' : 'none';
    loading.style.display = state === 'loading' ? 'flex' : 'none';
    results.style.display = state === 'results' ? 'block' : 'none';
}

// Display results in right pane
function displayResults(data, nlpData, summaryData, recsData) {
    setUIState('results');
    switchResultsTab('trans'); 

    // Fill metadata
    document.getElementById('result-doc-type').textContent = data.document_type || 'Unknown';

    // Fill translations card visibility and values
    const langs = ['hi', 'ta', 'ml'];
    langs.forEach(lang => {
        const card = document.getElementById(`card-${lang}`);
        const body = document.getElementById(`trans-${lang}`);
        
        if (data.translations && data.translations[lang]) {
            card.style.display = 'block';
            body.textContent = data.translations[lang];
        } else {
            card.style.display = 'none';
        }
    });

    // Populate NLP Insights
    if (nlpData && nlpData.status === 'success' && nlpData.insights) {
        const insights = nlpData.insights;
        
        // 1. Sentiment
        const sentiment = insights.sentiment;
        const badge = document.getElementById('nlp-sentiment-badge');
        badge.textContent = sentiment.label;
        badge.className = `sentiment-badge ${sentiment.label.toLowerCase()}`;
        
        // Progress Bars
        document.getElementById('score-pos').style.width = `${sentiment.pos * 100}%`;
        document.getElementById('val-pos').textContent = `${Math.round(sentiment.pos * 100)}%`;
        
        document.getElementById('score-neg').style.width = `${sentiment.neg * 100}%`;
        document.getElementById('val-neg').textContent = `${Math.round(sentiment.neg * 100)}%`;
        
        document.getElementById('score-neu').style.width = `${sentiment.neu * 100}%`;
        document.getElementById('val-neu').textContent = `${Math.round(sentiment.neu * 100)}%`;

        // 2. Keywords
        const kwContainer = document.getElementById('nlp-keywords');
        kwContainer.innerHTML = '';
        if (insights.keywords && insights.keywords.length > 0) {
            insights.keywords.forEach(kw => {
                const span = document.createElement('span');
                span.className = 'keyword-pill';
                span.textContent = kw;
                kwContainer.appendChild(span);
            });
        } else {
            kwContainer.innerHTML = '<span class="no-data">No keywords extracted</span>';
        }

        // 3. Named Entities
        const entities = insights.entities;
        
        const renderEntities = (list, elementId) => {
            const container = document.getElementById(elementId);
            container.innerHTML = '';
            if (list && list.length > 0) {
                list.forEach(item => {
                    const span = document.createElement('span');
                    span.className = 'entity-pill';
                    span.textContent = item;
                    container.appendChild(span);
                });
            } else {
                container.innerHTML = '<span class="no-data">None detected</span>';
            }
        };

        renderEntities(entities.persons, 'nlp-entities-persons');
        renderEntities(entities.organizations, 'nlp-entities-orgs');
        renderEntities(entities.locations, 'nlp-entities-locations');

        // 4. Summarization
        document.getElementById('nlp-summary').textContent = insights.summary || 'No summary generated.';
    }

    // Populate SLM Summary
    if (summaryData && summaryData.status === 'success') {
        document.getElementById('slm-summary').textContent = summaryData.summary || 'Summary generation failed.';
    } else {
        document.getElementById('slm-summary').textContent = 'Summary generation error.';
    }

    // Populate SLM Recommendations
    const recsList = document.getElementById('slm-recommendations');
    recsList.innerHTML = '';
    if (recsData && recsData.status === 'success' && recsData.recommendations) {
        recsData.recommendations.forEach(rec => {
            const li = document.createElement('li');
            li.textContent = rec;
            recsList.appendChild(li);
        });
    } else {
        recsList.innerHTML = '<li>Recommendations generation error.</li>';
    }

    // Reset Chat messages
    const chatMessages = document.getElementById('chat-messages');
    chatMessages.innerHTML = `
        <div class="chat-message bot">
            Hello! I am your Legal Copilot (T5 Small). Ask me any question about the uploaded document!
        </div>
    `;

    lucide.createIcons();
}

// Copy Translation text to clipboard
async function copyTranslation(lang) {
    const text = document.getElementById(`trans-${lang}`).textContent;
    try {
        await navigator.clipboard.writeText(text);
        showToast(`Copied translation to clipboard!`, 'success');
    } catch (err) {
        showToast('Failed to copy text.', 'error');
    }
}

// Q&A Chat Functions
function handleChatKey(event) {
    if (event.key === 'Enter') {
        sendChatMessage();
    }
}

async function generateLegalScenario() {
    const docTypeSelect = document.getElementById('gen-doc-type');
    const docType = docTypeSelect.value;
    try {
        const response = await fetch(`${API_BASE_URL}/api/generate_scenario`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ document_type: docType })
        });
        const data = await response.json();
        if (response.ok && data.status === 'success') {
            document.getElementById('gen-scenario-output').textContent = data.scenario;
        } else {
            document.getElementById('gen-scenario-output').textContent = data.error || 'Generation failed.';
        }
    } catch (e) {
        console.error(e);
        document.getElementById('gen-scenario-output').textContent = 'Error contacting server.';
    }
}

function copyGeneratedScenario() {
    const text = document.getElementById('gen-scenario-output').textContent;
    if (!text) {
        showToast('Nothing to copy.', 'error');
        return;
    }
    navigator.clipboard.writeText(text).then(() => {
        showToast('Scenario copied to clipboard!', 'success');
    }).catch(() => {
        showToast('Failed to copy.', 'error');
    });
}

// Toast alerts
function showToast(message, type = 'info') {
    const toast = document.getElementById('toast');
    const icon = document.getElementById('toast-icon');
    const msgSpan = document.getElementById('toast-message');

    toast.className = `toast show ${type}`;
    msgSpan.textContent = message;

    // Set icons
    if (type === 'success') {
        icon.setAttribute('data-lucide', 'check-circle');
        icon.style.color = '#34D399';
    } else if (type === 'error') {
        icon.setAttribute('data-lucide', 'alert-circle');
        icon.style.color = '#F87171';
    } else {
        icon.setAttribute('data-lucide', 'info');
        icon.style.color = '#60A5FA';
    }
    
    lucide.createIcons();

    setTimeout(() => {
        toast.classList.remove('show');
    }, 3500);
}
