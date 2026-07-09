// AI Systematic Review System - Main Application

const API_BASE = '/api';

// The bundled UI is intended for a trusted, local browser session. Keep the
// credential in session storage only; production deployments should use an
// identity-aware reverse proxy rather than distributing shared API keys.
const nativeFetch = window.fetch.bind(window);
let apiKeyRequest = null;
window.fetch = async function authenticatedFetch(resource, options = {}) {
    const url = typeof resource === 'string' ? resource : resource.url;
    const apiUrl = url.startsWith('/api') || url.includes('/api/');
    if (!apiUrl) return nativeFetch(resource, options);

    const key = await getSessionApiKey();
    const headers = new Headers(options.headers || {});
    headers.set('X-API-Key', key);
    const response = await nativeFetch(resource, { ...options, headers });
    if (response.status === 401) sessionStorage.removeItem('metanalysisApiKey');
    return response;
};

// Current state
let currentProject = null;
let projects = [];
let protocolVersions = [];

// Initialize application
document.addEventListener('DOMContentLoaded', () => {
    loadProjects();
    setupEventListeners();
});

// Setup event listeners
function setupEventListeners() {
    // New project form
    document.getElementById('new-project-form').addEventListener('submit', handleCreateProject);

    // Upload form
    document.getElementById('upload-form').addEventListener('submit', handleUploadPDF);
}

// Show section
function showSection(section) {
    // Hide all sections
    document.querySelectorAll('.section').forEach(s => s.classList.add('hidden'));

    // Show selected section
    document.getElementById(`${section}-section`).classList.remove('hidden');

    // Update nav links
    document.querySelectorAll('.nav-link').forEach(link => {
        link.classList.toggle('active', link.dataset.section === section);
    });

    // Refresh data based on section
    if (section === 'projects') {
        loadProjects();
    } else if (section === 'search' || section === 'screening' || section === 'analysis' || section === 'governance') {
        updateProjectDropdowns();
        if (section === 'governance') {
            const selected = document.getElementById('governance-project-id')?.value;
            if (selected) loadGovernanceProject();
        }
    }
}

// Load all projects
async function loadProjects() {
    try {
        showLoading('Loading projects...');
        const response = await fetch(`${API_BASE}/projects/`);
        if (!response.ok) throw new Error(await apiErrorMessage(response));
        projects = await response.json();
        renderProjects();
        updateProjectDropdowns();
    } catch (error) {
        showToast(error.message || 'Error loading projects', 'error');
        console.error(error);
    } finally {
        hideLoading();
    }
}

// Render projects list
function renderProjects() {
    const container = document.getElementById('projects-list');

    if (projects.length === 0) {
        container.innerHTML = `
            <div class="empty-state">
                <div class="empty-icon">⌁</div>
                <h3>No reviews yet</h3>
                <p>Create your first protocol-governed systematic review and move through the workflow step by step.</p>
                <button onclick="showNewProjectModal()" class="btn-primary compact mt-4">Create review</button>
            </div>
        `;
        return;
    }

    container.innerHTML = projects.map(project => `
        <div class="project-card" onclick="selectProject(${project.id})">
            <div class="flex justify-between items-start">
                <div>
                    <h3 class="text-lg font-semibold text-gray-800">${escapeHtml(project.name)}</h3>
                    <p class="text-gray-600 mt-1 text-sm">${escapeHtml(project.research_question)}</p>
                </div>
                <span class="px-3 py-1 rounded-full text-xs font-medium ${getStatusClass(project.status)}">
                    ${project.status}
                </span>
            </div>
            <div class="project-workflow mt-4">
                <span>Protocol</span>
                <span>Search</span>
                <span>Screening</span>
                <span>Extraction</span>
                <span>Analysis</span>
                <span>Report</span>
            </div>
            <div class="mt-4 flex gap-4 text-sm text-gray-500">
                <span>Created: ${formatDate(project.created_at)}</span>
            </div>
            <div class="mt-4 flex flex-wrap gap-2">
                <button onclick="event.stopPropagation(); openProjectInSection(${project.id}, 'governance')" class="btn-secondary compact">Governance</button>
                <button onclick="event.stopPropagation(); openProjectInSection(${project.id}, 'search')" class="btn-secondary compact">Search</button>
                <button onclick="event.stopPropagation(); openProjectInSection(${project.id}, 'analysis')" class="btn-primary compact">Analyze</button>
            </div>
        </div>
    `).join('');
}

// Get status badge class
function getStatusClass(status) {
    const classes = {
        'created': 'bg-gray-100 text-gray-800',
        'searching': 'bg-blue-100 text-blue-800',
        'screening': 'bg-yellow-100 text-yellow-800',
        'extracting': 'bg-purple-100 text-purple-800',
        'analyzing': 'bg-indigo-100 text-indigo-800',
        'completed': 'bg-green-100 text-green-800',
    };
    return classes[status] || 'bg-gray-100 text-gray-800';
}

// Select a project
function selectProject(projectId) {
    currentProject = projects.find(p => p.id === projectId);
    showSection('search');
    document.getElementById('search-project-id').value = projectId;
    loadSearchProject();
}

function openProjectInSection(projectId, section) {
    currentProject = projects.find(p => p.id === projectId) || currentProject;
    showSection(section);
    const select = document.getElementById(`${section}-project-id`);
    if (select) select.value = projectId;
    if (section === 'governance') loadGovernanceProject();
    if (section === 'search') loadSearchProject();
    if (section === 'screening') loadScreeningProject();
    if (section === 'analysis') loadAnalysisProject();
}

// Update project dropdowns across all sections
function updateProjectDropdowns() {
    const dropdowns = ['governance-project-id', 'search-project-id', 'screening-project-id', 'analysis-project-id'];

    dropdowns.forEach(id => {
        const dropdown = document.getElementById(id);
        if (dropdown) {
            const currentValue = dropdown.value;
            dropdown.innerHTML = '<option value="">-- Select Project --</option>' +
                projects.map(p => `<option value="${p.id}">${escapeHtml(p.name)}</option>`).join('');
            if (currentValue) dropdown.value = currentValue;
        }
    });
}

function clearApiKey() {
    sessionStorage.removeItem('metanalysisApiKey');
    apiKeyRequest = null;
    showToast('Reviewer session cleared. The next API action will ask for a key.', 'info');
}

async function getSessionApiKey() {
    const existing = sessionStorage.getItem('metanalysisApiKey');
    if (existing) return existing;
    if (!apiKeyRequest) {
        apiKeyRequest = requestTextInput({
            title: 'Reviewer API key',
            message: 'Enter your configured API key. It stays in this browser session only and identifies reviewer actions in the audit trail.',
            placeholder: 'X-API-Key',
            secret: true,
            required: true,
        }).finally(() => {
            apiKeyRequest = null;
        });
    }
    const key = await apiKeyRequest;
    if (!key) throw new Error('API key is required');
    sessionStorage.setItem('metanalysisApiKey', key);
    return key;
}

// Show new project modal
function showNewProjectModal() {
    document.getElementById('new-project-modal').classList.remove('hidden');
}

// Hide new project modal
function hideNewProjectModal() {
    document.getElementById('new-project-modal').classList.add('hidden');
    document.getElementById('new-project-form').reset();
}

// Handle create project
async function handleCreateProject(e) {
    e.preventDefault();

    const name = document.getElementById('project-name').value;
    const researchQuestion = document.getElementById('research-question').value;
    const inclusionCriteria = document.getElementById('inclusion-criteria').value
        .split('\n').filter(c => c.trim());
    const exclusionCriteria = document.getElementById('exclusion-criteria').value
        .split('\n').filter(c => c.trim());

    try {
        showLoading('Creating project...');

        const response = await fetch(`${API_BASE}/projects/`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                name,
                research_question: researchQuestion,
                inclusion_criteria: inclusionCriteria.length > 0 ? inclusionCriteria : null,
                exclusion_criteria: exclusionCriteria.length > 0 ? exclusionCriteria : null,
            }),
        });

        if (!response.ok) throw new Error(await apiErrorMessage(response));

        const project = await response.json();
        projects.push(project);

        hideNewProjectModal();
        showToast('Project created successfully!', 'success');
        selectProject(project.id);

    } catch (error) {
        showToast(error.message || 'Error creating project', 'error');
        console.error(error);
    } finally {
        hideLoading();
    }
}

// Show upload modal
function showUploadModal() {
    document.getElementById('upload-modal').classList.remove('hidden');
}

// Hide upload modal
function hideUploadModal() {
    document.getElementById('upload-modal').classList.add('hidden');
    document.getElementById('upload-form').reset();
}

// Handle PDF upload
async function handleUploadPDF(e) {
    e.preventDefault();

    const projectId = document.getElementById('analysis-project-id').value;
    if (!projectId) {
        showToast('Please select a project first', 'error');
        return;
    }

    const fileInput = document.getElementById('pdf-file');
    const file = fileInput.files[0];

    if (!file) {
        showToast('Please select a PDF file', 'error');
        return;
    }

    const formData = new FormData();
    formData.append('file', file);

    try {
        showLoading('Uploading and extracting data...');

        // Upload PDF
        const uploadResponse = await fetch(`${API_BASE}/studies/${projectId}/upload-pdf`, {
            method: 'POST',
            body: formData,
        });

        if (!uploadResponse.ok) throw new Error(await apiErrorMessage(uploadResponse));

        const uploadResult = await uploadResponse.json();

        // Extract data
        const extractResponse = await fetch(`${API_BASE}/studies/${uploadResult.study_id}/extract`, {
            method: 'POST',
        });

        if (!extractResponse.ok) throw new Error(await apiErrorMessage(extractResponse));

        hideUploadModal();
        showToast('PDF uploaded and data extracted!', 'success');
        loadAnalysisProject();

    } catch (error) {
        showToast(error.message || 'Error processing PDF', 'error');
        console.error(error);
    } finally {
        hideLoading();
    }
}

// Show loading overlay
function showLoading(message = 'Loading...') {
    document.getElementById('loading-message').textContent = message;
    document.getElementById('loading-overlay').classList.remove('hidden');
}

// Hide loading overlay
function hideLoading() {
    document.getElementById('loading-overlay').classList.add('hidden');
}

// Show toast notification
function showToast(message, type = 'info') {
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.textContent = message;
    document.body.appendChild(toast);

    setTimeout(() => {
        toast.remove();
    }, 3000);
}

function requestTextInput({
    title,
    message,
    placeholder = '',
    secret = false,
    required = false,
    multiline = false,
}) {
    return new Promise(resolve => {
        const modal = document.createElement('div');
        modal.className = 'input-modal fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center z-50';
        const field = multiline
            ? `<textarea id="runtime-input-field" class="form-control h-32" placeholder="${escapeHtml(placeholder)}"></textarea>`
            : `<input id="runtime-input-field" class="form-control" type="${secret ? 'password' : 'text'}" placeholder="${escapeHtml(placeholder)}">`;
        modal.innerHTML = `
            <div class="bg-white rounded-lg p-6 w-full max-w-lg mx-4">
                <h3 class="text-xl font-bold text-gray-800 mb-2">${escapeHtml(title)}</h3>
                <p class="text-sm text-gray-600 mb-4">${escapeHtml(message)}</p>
                ${field}
                <div class="flex justify-end gap-3 mt-5">
                    <button type="button" class="btn-secondary compact" data-action="cancel">Cancel</button>
                    <button type="button" class="btn-primary compact" data-action="submit">Continue</button>
                </div>
            </div>
        `;
        document.body.appendChild(modal);
        const input = modal.querySelector('#runtime-input-field');
        input.focus();
        const finish = value => {
            modal.remove();
            resolve(value);
        };
        modal.querySelector('[data-action="cancel"]').addEventListener('click', () => finish(null));
        modal.querySelector('[data-action="submit"]').addEventListener('click', () => {
            const value = input.value.trim();
            if (required && !value) {
                input.focus();
                input.classList.add('border-red-500');
                return;
            }
            finish(value || null);
        });
        input.addEventListener('keydown', event => {
            if (event.key === 'Escape') finish(null);
            if (!multiline && event.key === 'Enter') {
                event.preventDefault();
                modal.querySelector('[data-action="submit"]').click();
            }
        });
    });
}

async function apiErrorMessage(response) {
    try {
        const payload = await response.json();
        if (typeof payload.detail === 'string') return payload.detail;
        if (payload.detail?.message) return payload.detail.message;
        if (payload.message) return payload.message;
        if (payload.detail) return JSON.stringify(payload.detail);
        return `${response.status} ${response.statusText}`;
    } catch {
        return `${response.status} ${response.statusText}`;
    }
}

async function loadPublicationReadiness(projectId, targetId = 'readiness-panel') {
    const target = document.getElementById(targetId);
    if (!target || !projectId) return null;
    target.innerHTML = '<div class="skeleton-line"></div><div class="skeleton-line short"></div>';
    try {
        const response = await fetch(`${API_BASE}/reports/${projectId}/publication-readiness`);
        if (!response.ok) throw new Error(await apiErrorMessage(response));
        const readiness = await response.json();
        renderReadiness(readiness, target);
        return readiness;
    } catch (error) {
        target.innerHTML = `<div class="readiness-card blocked">Unable to load readiness: ${escapeHtml(error.message)}</div>`;
        return null;
    }
}

function renderReadiness(readiness, target) {
    const blockers = readiness.blockers || [];
    const prisma = readiness.prisma || {};
    const readyClass = readiness.ready ? 'ready' : 'blocked';
    target.innerHTML = `
        <div class="readiness-card ${readyClass}">
            <div class="flex justify-between items-center gap-4">
                <div>
                    <div class="readiness-status">${readiness.ready ? 'Publication ready' : 'Not publication ready'}</div>
                    <div class="text-sm text-gray-600">
                        Protocol v${readiness.protocol_version || '—'} · Audit ${readiness.audit_chain_valid ? 'valid' : 'invalid'}
                    </div>
                </div>
                <span class="status-pill ${readiness.ready ? 'success' : 'warning'}">${readiness.ready ? 'Ready' : `${blockers.length} blockers`}</span>
            </div>
            ${blockers.length ? `
                <ul class="blocker-list">
                    ${blockers.map(item => `<li>${escapeHtml(item)}</li>`).join('')}
                </ul>
            ` : '<p class="text-sm text-gray-600 mt-3">All enforced gates are satisfied. Reports can be generated deterministically.</p>'}
            <div class="readiness-metrics">
                <div><strong>${prisma.records_imported || 0}</strong><span>records imported</span></div>
                <div><strong>${prisma.screened || 0}</strong><span>dual screened</span></div>
                <div><strong>${prisma.included || 0}</strong><span>included</span></div>
                <div><strong>${prisma.included_in_meta_analysis || 0}</strong><span>verified for MA</span></div>
            </div>
        </div>
    `;
}

async function loadGovernanceProject() {
    const projectId = document.getElementById('governance-project-id').value;
    const content = document.getElementById('governance-content');
    if (!projectId) {
        content.classList.add('hidden');
        return;
    }
    currentProject = projects.find(p => p.id === parseInt(projectId)) || currentProject;
    content.classList.remove('hidden');
    await Promise.all([
        loadProtocolVersions(),
        loadPublicationReadiness(projectId, 'readiness-panel'),
        loadAuditStatus(),
    ]);
}

async function loadProtocolVersions() {
    const projectId = document.getElementById('governance-project-id').value;
    const list = document.getElementById('protocol-versions');
    try {
        const response = await fetch(`${API_BASE}/governance/${projectId}/protocols`);
        if (!response.ok) throw new Error(await apiErrorMessage(response));
        protocolVersions = await response.json();
        if (protocolVersions.length) {
            document.getElementById('protocol-editor').value = JSON.stringify(protocolVersions[0].content, null, 2);
        } else {
            seedProtocolTemplate();
        }
        list.innerHTML = protocolVersions.map(protocol => `
            <button class="protocol-version" onclick="selectProtocolVersion(${protocol.id})">
                <span>v${protocol.version}</span>
                <strong>${protocol.status}</strong>
                <small>${formatDate(protocol.created_at)} · ${protocol.content_sha256.slice(0, 10)}…</small>
            </button>
        `).join('') || '<p class="text-sm text-gray-500">No protocol versions yet.</p>';
    } catch (error) {
        list.innerHTML = `<p class="text-sm text-red-600">${escapeHtml(error.message)}</p>`;
    }
}

function selectProtocolVersion(protocolId) {
    const protocol = protocolVersions.find(item => item.id === protocolId);
    if (!protocol) return;
    document.getElementById('protocol-editor').value = JSON.stringify(protocol.content, null, 2);
}

function seedProtocolTemplate() {
    const projectId = document.getElementById('governance-project-id')?.value;
    const project = projects.find(p => p.id === parseInt(projectId)) || currentProject || {};
    const pubmedQuery = document.getElementById('pubmed-query')?.value?.trim();
    const protocol = {
        review_question: project.research_question || 'Replace with the final review question.',
        eligibility_criteria: {
            inclusion: project.inclusion_criteria?.length ? project.inclusion_criteria : [
                'Population, intervention, comparator, outcomes, and eligible study designs defined a priori.',
            ],
            exclusion: project.exclusion_criteria?.length ? project.exclusion_criteria : [
                'Non-human studies, duplicate reports, inaccessible full text, and non-eligible designs.',
            ],
        },
        information_sources: ['PubMed'],
        search_strategy: {
            pubmed: pubmedQuery || '(population[Title/Abstract]) AND (intervention[Title/Abstract]) AND (outcome[Title/Abstract])',
        },
        outcomes: [
            {
                name: 'Primary outcome',
                type: 'binary_or_continuous',
                timepoint: 'Longest reported follow-up',
                priority: 'primary',
            },
        ],
        analysis_plan: {
            analyses: [
                {
                    outcome: 'Primary outcome',
                    effect_measure: 'RR',
                    model: 'random',
                },
            ],
            heterogeneity: 'Report Q, I², tau², HKSJ intervals when random effects are used.',
            sensitivity_analyses: ['Leave-one-out sensitivity analysis when enough studies are available.'],
        },
        risk_of_bias_plan: {
            tool: 'RoB 2 for randomized trials; ROBINS-I for non-randomized studies when applicable.',
            domains: ['randomization', 'deviations', 'missing_data', 'measurement', 'selection'],
        },
        certainty_plan: {
            framework: 'GRADE',
            domains: ['risk_of_bias', 'inconsistency', 'indirectness', 'imprecision', 'publication_bias'],
        },
    };
    document.getElementById('protocol-editor').value = JSON.stringify(protocol, null, 2);
}

async function saveProtocolDraft() {
    const projectId = document.getElementById('governance-project-id').value;
    if (!projectId) return;
    let content;
    try {
        content = JSON.parse(document.getElementById('protocol-editor').value);
    } catch (error) {
        showToast('Protocol JSON is not valid.', 'error');
        return;
    }

    try {
        showLoading('Saving protocol draft...');
        const response = await fetch(`${API_BASE}/governance/${projectId}/protocols`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                content,
                amendment_reason: document.getElementById('protocol-amendment-reason').value || null,
            }),
        });
        if (!response.ok) throw new Error(await apiErrorMessage(response));
        showToast('Protocol draft saved.', 'success');
        await loadProtocolVersions();
        await loadPublicationReadiness(projectId, 'readiness-panel');
    } catch (error) {
        showToast(error.message || 'Unable to save protocol', 'error');
    } finally {
        hideLoading();
    }
}

async function signSelectedProtocol() {
    const projectId = document.getElementById('governance-project-id').value;
    const draft = protocolVersions.find(item => item.status === 'draft');
    if (!projectId || !draft) {
        showToast('Save a draft protocol before signing.', 'error');
        return;
    }

    try {
        showLoading('Signing protocol...');
        const response = await fetch(`${API_BASE}/governance/${projectId}/protocols/${draft.id}/sign`, {
            method: 'POST',
        });
        if (!response.ok) throw new Error(await apiErrorMessage(response));
        showToast('Protocol signed. Searches and analyses are now locked to it.', 'success');
        await loadProtocolVersions();
        await loadPublicationReadiness(projectId, 'readiness-panel');
    } catch (error) {
        showToast(error.message || 'Unable to sign protocol', 'error');
    } finally {
        hideLoading();
    }
}

async function loadAuditStatus() {
    const projectId = document.getElementById('governance-project-id')?.value;
    const panel = document.getElementById('audit-panel');
    if (!projectId || !panel) return;
    try {
        const response = await fetch(`${API_BASE}/governance/${projectId}/audit/verify`);
        if (!response.ok) throw new Error(await apiErrorMessage(response));
        const audit = await response.json();
        panel.innerHTML = `
            <div class="audit-status ${audit.valid ? 'valid' : 'invalid'}">
                <strong>${audit.valid ? 'Valid' : 'Broken'}</strong>
                <span>${audit.events} events${audit.broken_at_event_id ? ` · broken at ${audit.broken_at_event_id}` : ''}</span>
            </div>
        `;
    } catch (error) {
        panel.innerHTML = `<span class="text-red-600">${escapeHtml(error.message)}</span>`;
    }
}

// Utility: Escape HTML
function escapeHtml(text) {
    if (!text) return '';
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// Utility: Format date
function formatDate(dateString) {
    if (!dateString) return '';
    const date = new Date(dateString);
    return date.toLocaleDateString('en-US', {
        year: 'numeric',
        month: 'short',
        day: 'numeric',
    });
}

// Utility: Format number with confidence interval
function formatCI(value, lower, upper, decimals = 2) {
    if (value === null || value === undefined) return 'N/A';
    return `${value.toFixed(decimals)} [${lower.toFixed(decimals)}, ${upper.toFixed(decimals)}]`;
}

// Utility: Get confidence class
function getConfidenceClass(confidence) {
    if (confidence >= 80) return 'confidence-high';
    if (confidence >= 50) return 'confidence-medium';
    return 'confidence-low';
}
