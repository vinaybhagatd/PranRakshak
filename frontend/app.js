/*
   Arogya-Indic PWA - Main application logic
   Handles form submission, API calls, IndexedDB caching, and triage result rendering.
*/

// API endpoint (configurable)
const API_BASE = 'http://localhost:8000/triage';

// IndexedDB database name and version
const DB_NAME = 'arogya-indic-db';
const DB_VERSION = 1;

// Object Store names
const STORE_INTAKES = 'intakes';
const STORE_RESULTS = 'results';

// DOM Elements
const form = document.getElementById('triage-form');
const intakeSection = document.getElementById('intake-form');
const resultSection = document.getElementById('result');
const triageCard = document.getElementById('triage-card');
const resultDetails = document.getElementById('result-details');
const newAssessmentBtn = document.getElementById('new-assessment');

// Language selector
const languageSelect = document.getElementById('language');

// Initialize IndexedDB
function initDB() {
    return new Promise((resolve, reject) => {
        const request = indexedDB.open(DB_NAME, DB_VERSION);

        request.onupgradeneeded = (event) => {
            const db = event.target.result;

            // Create object stores if they don't exist
            if (!db.objectStoreNames.contains(STORE_INTAKES)) {
                db.createObjectStore(STORE_INTAKES, { keyPath: 'id', autoIncrement: true });
            }
            if (!db.objectStoreNames.contains(STORE_RESULTS)) {
                db.createObjectStore(STORE_RESULTS, { keyPath: 'id', autoIncrement: true });
            }
        };

        request.onsuccess = (event) => {
            resolve(event.target.result);
        };

        request.onerror = (event) => {
            console.error('IndexedDB error:', event.target.error);
            reject(event.target.error);
        };
    });
}

// Save intake to IndexedDB
async function saveIntakeToDB(intakeData) {
    return new Promise((resolve, reject) => {
        const db = await initDB();
        const transaction = db.transaction([STORE_INTAKES], 'readwrite');
        const store = transaction.objectStore(STORE_INTAKES);
        store.add(intakeData);
        transaction.oncomplete = () => resolve();
        transaction.onerror = () => reject(transaction.error);
    });
}

// Save result to IndexedDB
async function saveResultToDB(resultData) {
    return new Promise((resolve, reject) => {
        const db = await initDB();
        const transaction = db.transaction([STORE_RESULTS], 'readwrite');
        const store = transaction.objectStore(STORE_RESULTS);
        store.add(resultData);
        transaction.oncomplete = () => resolve();
        transaction.onerror = () => reject(transaction.error);
    });
}

// Get last result from IndexedDB (for offline view)
async function getLastResultFromDB() {
    return new Promise((resolve) => {
        const db = await initDB();
        const transaction = db.transaction([STORE_RESULTS], 'readonly');
        const store = transaction.objectStore(STORE_RESULTS);
        const getRequest = store.get(1); // Get the most recent (highest id)
        getRequest.onsuccess = () => {
            resolve(getRequest.result);
        };
        transaction.onerror = () => reject(transaction.error);
    });
}

// Show intake form, hide result
function showIntake() {
    intakeSection.classList.add('active');
    intakeSection.classList.remove('hidden');
    resultSection.classList.add('hidden');
    resultSection.classList.remove('active');
    form.reset();
}

// Show triage result
function showResult(triageOutput) {
    // Set triage card color and text
    const cardClass = `card ${triageOutput.triage_level.toLowerCase()}`;
    triageCard.className = cardClass;
    triageCard.innerHTML = `
        <strong>${triageOutput.triage_level}</strong><br>
        ${getTriageLabel(triageOutput.triage_level)}
    `;

    // Build result details HTML
    let detailsHTML = `
        <div class="protocol-code">
            <strong>Protocol Code:</strong> ${triageOutput.protocol_code}
        </div>
    `;

    if (triageOutput.red_flag) {
        detailsHTML += `
        <div class="contraindication">
            <strong>Red Flag:</strong> ${triageOutput.red_flag}
        </div>
        `;
    }

    // Add English actions
    detailsHTML += `
        <div class="contraindication">
            <strong>Clinical Actions:</strong> ${triageOutput.english_actions}
        </div>
    `;

    // Add vernacular instructions
    if (triageOutput.instructions_marathi) {
        detailsHTML += `
        <div class="contraindication">
            <strong>मराठी हिदायत:</strong> ${triageOutput.instructions_marathi}
        </div>
        `;
    }
    if (triageOutput.instructions_hindi) {
        detailsHTML += `
        <div class="contraindication">
            <strong>हिदी सलाह:</strong> ${triageOutput.instructions_hindi}
        </div>
        `;
    }

    // Add disclaimer
    detailsHTML += `
        <div style="margin-top: 1rem; padding-top: 1rem; border-top: 1px solid var(--border-color);">
            <strong>${triageOutput.disclaimer}</strong>
        </div>
    `;

    resultDetails.innerHTML = detailsHTML;

    // Show result section, hide intake
    intakeSection.classList.add('hidden');
    intakeSection.classList.remove('active');
    resultSection.classList.add('active');
    resultSection.classList.remove('hidden');
}

// Get language-appropriate label for triage level
function getTriageLabel(level) {
    const labels = {
        'red': 'IMMEDIATE DISTRICT HOSPITAL REFERRAL',
        'yellow': 'URGENT PHC DOCTOR REVIEW',
        'green': 'LOCAL SUB-CENTRE CARE'
    };
    return labels[level] || level.toUpperCase();
}

// Handle form submission
async function handleSubmit(event) {
    event.preventDefault();

    // Collect form data
    const formData = {
        age: parseInt(document.getElementById('age').value) || 0,
        language: document.getElementById('language').value,
        freeText: document.getElementById('free-text').value.trim(),
        spo2: parseFloat(document.getElementById('spo2').value) || null,
        feverDuration: parseInt(document.getElementById('fever-duration').value) || null,
        respiratoryRate: parseInt(document.getElementById('respiratory-rate').value) || null,
        consciousness: document.getElementById('consciousness').value || 'alert',
        convulsions: document.getElementById('convulsions').checked,
        chestPain: document.getElementById('chest-pain').checked,
        obstetricBleeding: document.getElementById('obstetric-bleeding').checked
    };

    // Save to IndexedDB
    saveIntakeToDB(formData).catch(console.error);

    // Show loading state
    submitBtn.disabled = true;
    submitBtn.textContent = 'Processing...';

    try {
        // Call the triage API
        const response = await fetch(`${API_BASE}`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(formData)
        });

        if (!response.ok) {
            throw new Error(`API error: ${response.status}`);
        }

        const triageOutput = await response.json();

        // Save result to IndexedDB
        saveResultToDB({
            ...formData,
            triageOutput,
            timestamp: new Date().toISOString()
        }).catch(console.error);

        // Display result
        showResult(triageOutput);

    } catch (error) {
        console.error('Triage error:', error);

        // Show error result with basic guidance
        showResult({
            triage_level: 'YELLOW',
            protocol_code: 'UNKNOWN-001',
            red_flag: formData.convulsions ? 'Convulsions' : 
                       formData.chestPain ? 'Chest pain' : 
                       formData.obstetricBleeding ? 'Obstetric bleeding' : 
                       formData.spo2 && formData.spo2 < 92 ? 'SpO2 < 92%' : null,
            english_actions: 'Service unavailable - Please consult PHC Medical Officer directly.',
            instructions_marathi: 'सेवा उपलब्ध नाही - प्रत्यक्षी PHC मेडिकल ऑफिसर पास संपर्क करा.',
            instructions_hindi: 'सेवा उपलब्ध नाही - नजदीकी PHC मेडिकल ऑफिसर से संपर्क करें।',
            disclaimer: 'Clinical Decision Support Only — Verify with PHC Medical Officer'
        });
    } finally {
        submitBtn.disabled = false;
        submitBtn.textContent = 'Get Triage Result';
    }
}

// Handle new assessment button
function handleNewAssessment() {
    showIntake();
}

// Event listeners
form.addEventListener('submit', handleSubmit);
newAssessmentBtn.addEventListener('click', handleNewAssessment);

// Initialize on page load
document.addEventListener('DOMContentLoaded', async () => {
    // Check if there's a last result in IndexedDB (for offline re-view)
    const lastResult = await getLastResultFromDB();
    if (lastResult && lastResult.triageOutput) {
        // Auto-show last result if no new assessment in 3 seconds
        // In production, we'd add a prompt
    }

    // Show intake form by default
    showIntake();
});