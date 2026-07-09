// AI Systematic Review System - v2 Modern Interface

const API_BASE = '/api';

// Local-session credential handling. Production deployments should place an
// identity-aware proxy in front of the API rather than share browser API keys.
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

function requestTextInput({ title, message, placeholder = '', secret = false, required = false }) {
    return new Promise(resolve => {
        const modal = document.createElement('div');
        modal.className = 'fixed inset-0 bg-black/70 flex items-center justify-center z-50';
        modal.innerHTML = `
            <div class="glass-card rounded-2xl p-6 w-full max-w-lg mx-4">
                <h3 class="font-heading text-xl font-bold mb-2">${escapeHtml(title)}</h3>
                <p class="text-sm text-white/60 mb-4">${escapeHtml(message)}</p>
                <input id="runtime-input-field" class="input-dark w-full rounded-lg px-3 py-3" type="${secret ? 'password' : 'text'}" placeholder="${escapeHtml(placeholder)}">
                <div class="flex justify-end gap-3 mt-5">
                    <button type="button" class="btn-secondary text-white px-4 py-2 rounded-lg" data-action="cancel">Cancel</button>
                    <button type="button" class="btn-primary text-white px-4 py-2 rounded-lg" data-action="submit">Continue</button>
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
                return;
            }
            finish(value || null);
        });
        input.addEventListener('keydown', event => {
            if (event.key === 'Escape') finish(null);
            if (event.key === 'Enter') {
                event.preventDefault();
                modal.querySelector('[data-action="submit"]').click();
            }
        });
    });
}

// State
let currentProject = null;
let projects = [];
let screeningArticles = [];

// ==================== Initialization ====================

document.addEventListener('DOMContentLoaded', () => {
    loadProjects();
    setupEventListeners();
    setupDatabaseSelection();
});

function setupEventListeners() {
    // New project form
    document.getElementById('new-project-form').addEventListener('submit', handleCreateProject);

    // Global project selector
    document.getElementById('global-project-select').addEventListener('change', handleProjectChange);
}

function setupDatabaseSelection() {
    document.querySelectorAll('.db-card').forEach(card => {
        card.addEventListener('click', () => {
            card.classList.toggle('selected');
            const checkbox = card.querySelector('input[type="checkbox"]');
            checkbox.checked = card.classList.contains('selected');
        });
    });
}

// ==================== Navigation ====================

function showSection(section) {
    // Hide all sections
    document.querySelectorAll('.section').forEach(s => s.classList.add('hidden'));

    // Show target section
    const targetSection = document.getElementById(`${section}-section`);
    if (targetSection) {
        targetSection.classList.remove('hidden');
    }

    // Update nav
    document.querySelectorAll('.nav-item').forEach(item => {
        item.classList.remove('active');
        item.classList.add('text-white/70');
        if (item.dataset.section === section) {
            item.classList.add('active');
            item.classList.remove('text-white/70');
        }
    });

    // Load section-specific data
    if (section === 'search' && currentProject) {
        loadSearchSection();
    } else if (section === 'screening' && currentProject) {
        loadScreeningSection();
    } else if (section === 'analysis' && currentProject) {
        loadAnalysisSection();
    }
}

// ==================== Projects ====================

async function loadProjects() {
    try {
        showLoading('Loading projects...');
        const response = await fetch(`${API_BASE}/projects/`);
        projects = await response.json();
        renderProjects();
        updateProjectDropdown();
    } catch (error) {
        showToast('Error loading projects', 'error');
        console.error(error);
    } finally {
        hideLoading();
    }
}

function renderProjects() {
    const container = document.getElementById('projects-list');

    if (projects.length === 0) {
        container.innerHTML = `
            <div class="text-center py-12 text-white/50">
                <svg class="w-16 h-16 mx-auto mb-4 opacity-50" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path stroke-linecap="round" stroke-linejoin="round" stroke-width="1" d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z"></path>
                </svg>
                <p>No projects yet</p>
                <p class="text-sm mt-2">Create your first systematic review to get started</p>
            </div>
        `;
        return;
    }

    container.innerHTML = projects.map(project => `
        <div class="glass-card rounded-xl p-4 cursor-pointer" onclick="selectProject(${project.id})">
            <div class="flex justify-between items-start">
                <div class="flex-1">
                    <h4 class="font-semibold text-white">${escapeHtml(project.name)}</h4>
                    <p class="text-sm text-white/50 mt-1 line-clamp-2">${escapeHtml(project.research_question)}</p>
                </div>
                <span class="badge-${getStatusBadge(project.status)} px-3 py-1 rounded-full text-xs font-medium">
                    ${project.status}
                </span>
            </div>
            <div class="flex gap-4 mt-3 text-xs text-white/40">
                <span>Created: ${formatDate(project.created_at)}</span>
            </div>
        </div>
    `).join('');
}

function getStatusBadge(status) {
    const map = {
        'created': 'info',
        'searching': 'info',
        'screening': 'warning',
        'extracting': 'warning',
        'analyzing': 'info',
        'completed': 'success'
    };
    return map[status] || 'info';
}

function updateProjectDropdown() {
    const select = document.getElementById('global-project-select');
    select.innerHTML = '<option value="">Select project...</option>' +
        projects.map(p => `<option value="${p.id}">${escapeHtml(p.name)}</option>`).join('');

    if (currentProject) {
        select.value = currentProject.id;
    }
}

function selectProject(projectId) {
    currentProject = projects.find(p => p.id === projectId);
    document.getElementById('global-project-select').value = projectId;
    showToast(`Selected: ${currentProject.name}`, 'success');
}

function handleProjectChange(e) {
    const projectId = parseInt(e.target.value);
    if (projectId) {
        selectProject(projectId);
    } else {
        currentProject = null;
    }
}

// ==================== New Project ====================

function showNewProjectModal() {
    document.getElementById('new-project-modal').classList.remove('hidden');
}

function hideNewProjectModal() {
    document.getElementById('new-project-modal').classList.add('hidden');
    document.getElementById('new-project-form').reset();
}

async function validateQuestion() {
    const question = document.getElementById('research-question').value;
    if (!question || question.length < 10) {
        showToast('Please enter a research question first', 'warning');
        return;
    }

    try {
        showLoading('Validating with AI...');
        const response = await fetch(`${API_BASE}/projects/validate-question`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                research_question: question,
                check_similarity: true
            })
        });

        const result = await response.json();

        // Show validation feedback
        let message = `Score: ${result.overall_score}/10\n`;
        if (result.issues && result.issues.length > 0) {
            message += `\nIssues:\n${result.issues.map(i => '• ' + i).join('\n')}`;
        }
        if (result.suggestions && result.suggestions.length > 0) {
            message += `\n\nSuggestions:\n${result.suggestions.map(s => '• ' + s.suggestion).join('\n')}`;
        }

        alert(message);

    } catch (error) {
        showToast('Error validating question', 'error');
        console.error(error);
    } finally {
        hideLoading();
    }
}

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

        if (!response.ok) throw new Error('Failed to create project');

        const project = await response.json();
        projects.push(project);

        hideNewProjectModal();
        showToast('Project created!', 'success');
        selectProject(project.id);
        renderProjects();
        updateProjectDropdown();
        showSection('search');

    } catch (error) {
        showToast('Error creating project', 'error');
        console.error(error);
    } finally {
        hideLoading();
    }
}

// ==================== Search ====================

function loadSearchSection() {
    if (!currentProject) return;

    document.getElementById('search-question-display').textContent = currentProject.research_question;
}

async function generateSearchStrategy() {
    if (!currentProject) {
        showToast('Please select a project first', 'warning');
        return;
    }

    try {
        showLoading('Generating AI search strategy...');

        const response = await fetch(`${API_BASE}/search/strategy/${currentProject.id}`, {
            method: 'POST',
        });

        if (!response.ok) throw new Error('Failed to generate strategy');

        const strategy = await response.json();

        showToast('Search strategy generated!', 'success');

        // Could display the generated query here
        console.log('Strategy:', strategy);

    } catch (error) {
        showToast('Error generating strategy', 'error');
        console.error(error);
    } finally {
        hideLoading();
    }
}

async function executeEnhancedSearch() {
    if (!currentProject) {
        showToast('Please select a project first', 'warning');
        return;
    }

    // Get selected databases
    const selectedDbs = Array.from(document.querySelectorAll('.db-card.selected'))
        .map(card => card.dataset.db);

    if (selectedDbs.length === 0) {
        showToast('Please select at least one database', 'warning');
        return;
    }

    // Get filters
    const dateFrom = document.getElementById('date-from').value;
    const dateTo = document.getElementById('date-to').value;
    const studyType = document.getElementById('study-type').value;
    const maxResults = parseInt(document.getElementById('max-results').value) || 500;

    try {
        showLoading('Searching databases...');

        const response = await fetch(`${API_BASE}/search/enhanced-search`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                project_id: currentProject.id,
                databases: selectedDbs,
                max_results: maxResults,
                filters: {
                    date_from: dateFrom || null,
                    date_to: dateTo || null,
                    publication_types: studyType ? [studyType] : null,
                },
                deduplicate: true,
            }),
        });

        if (!response.ok) throw new Error('Search failed');

        const result = await response.json();

        displaySearchResults(result);
        showToast('Search completed!', 'success');

    } catch (error) {
        showToast('Error executing search', 'error');
        console.error(error);
    } finally {
        hideLoading();
    }
}

function displaySearchResults(result) {
    const section = document.getElementById('search-results-section');
    const content = document.getElementById('search-results-content');

    let html = '<div class="grid grid-cols-2 gap-4 mb-4">';

    for (const [db, count] of Object.entries(result.results_by_database || {})) {
        html += `
            <div class="glass-card rounded-lg p-4">
                <div class="text-2xl font-bold">${count}</div>
                <div class="text-sm text-white/50">${db}</div>
            </div>
        `;
    }

    html += '</div>';

    if (result.deduplication) {
        html += `
            <div class="p-4 bg-green-500/10 rounded-lg border border-green-500/20">
                <span class="text-green-400 font-medium">${result.deduplication.duplicates_found}</span>
                <span class="text-white/60"> duplicates removed</span>
            </div>
        `;
    }

    html += `
        <div class="mt-4 p-4 bg-primary-500/10 rounded-lg border border-primary-500/20">
            <p class="text-primary-400">
                Total <strong>${result.total_new_articles}</strong> new articles found.
                Go to <button onclick="showSection('screening')" class="underline">Screening</button> to review them.
            </p>
        </div>
    `;

    content.innerHTML = html;
    section.classList.remove('hidden');
}

// ==================== Screening ====================

async function loadScreeningSection() {
    if (!currentProject) return;

    try {
        // Load status
        const statusResponse = await fetch(`${API_BASE}/screening/${currentProject.id}/status`);
        const status = await statusResponse.json();

        document.getElementById('stat-total').textContent = status.total_articles || 0;
        document.getElementById('stat-screened').textContent = status.screened || 0;
        document.getElementById('stat-included').textContent = status.final_decisions?.include || 0;
        document.getElementById('stat-excluded').textContent = status.final_decisions?.exclude || 0;
        document.getElementById('stat-pending').textContent = status.remaining || 0;

        const progress = status.progress_percent || 0;
        document.getElementById('screening-progress').style.width = `${progress}%`;
        document.getElementById('progress-percent').textContent = `${progress.toFixed(0)}%`;

        // Load articles
        await loadScreeningArticles('needs_review');

    } catch (error) {
        console.error('Error loading screening:', error);
    }
}

async function loadScreeningArticles(filter) {
    if (!currentProject) return;

    try {
        const response = await fetch(`${API_BASE}/screening/${currentProject.id}/articles?filter_by=${filter}&limit=50`);
        screeningArticles = await response.json();
        renderScreeningArticles();
    } catch (error) {
        console.error('Error loading articles:', error);
    }
}

function renderScreeningArticles() {
    const container = document.getElementById('screening-articles');

    if (screeningArticles.length === 0) {
        container.innerHTML = `
            <div class="text-center py-12 text-white/50">
                <p>No articles in this category</p>
            </div>
        `;
        return;
    }

    container.innerHTML = screeningArticles.map(article => {
        const screening = article.screening;
        const decision = screening?.ai_decision || 'unscreened';
        const confidence = screening?.ai_confidence;

        return `
            <div class="glass-card rounded-xl p-4">
                <div class="flex justify-between items-start gap-4">
                    <div class="flex-1">
                        <h4 class="font-medium text-white">${escapeHtml(article.title)}</h4>
                        <p class="text-sm text-white/50 mt-1">
                            ${escapeHtml(article.authors?.slice(0, 3).join(', '))}${article.authors?.length > 3 ? ' et al.' : ''}
                            ${article.year ? `(${article.year})` : ''}
                        </p>
                    </div>
                    <div class="flex gap-2 items-center">
                        ${article.similarity_score ? `
                            <span class="text-xs text-blue-400">${(article.similarity_score * 100).toFixed(0)}% match</span>
                        ` : ''}
                        ${decision !== 'unscreened' ? `
                            <span class="px-2 py-1 rounded text-xs font-medium ${
                                decision === 'include' ? 'bg-green-500/20 text-green-400' :
                                decision === 'exclude' ? 'bg-red-500/20 text-red-400' :
                                'bg-yellow-500/20 text-yellow-400'
                            }">
                                ${decision}
                            </span>
                        ` : ''}
                        ${confidence ? `
                            <span class="text-xs text-white/50">${confidence}%</span>
                        ` : ''}
                    </div>
                </div>

                ${article.abstract ? `
                    <div class="mt-3">
                        <button onclick="toggleAbstract(${article.id})" class="text-sm text-primary-500 hover:underline">
                            Show abstract
                        </button>
                        <div id="abstract-${article.id}" class="hidden mt-2 p-3 bg-white/5 rounded text-sm text-white/70">
                            ${escapeHtml(article.abstract)}
                        </div>
                    </div>
                ` : ''}

                ${screening?.ai_reasoning ? `
                    <div class="mt-3 p-3 bg-white/5 rounded">
                        <p class="text-sm text-white/70">
                            <strong class="text-white/90">AI Reasoning:</strong> ${escapeHtml(screening.ai_reasoning)}
                        </p>
                    </div>
                ` : ''}

                ${!screening?.final_decision ? `
                    <div class="flex gap-2 mt-4">
                        <button onclick="confirmArticle(${article.id})" class="btn-secondary text-white px-3 py-1 rounded text-sm">
                            Confirm
                        </button>
                        <button onclick="setArticleDecision(${article.id}, 'include')" class="px-3 py-1 rounded text-sm bg-green-500/20 text-green-400 hover:bg-green-500/30">
                            Include
                        </button>
                        <button onclick="setArticleDecision(${article.id}, 'exclude')" class="px-3 py-1 rounded text-sm bg-red-500/20 text-red-400 hover:bg-red-500/30">
                            Exclude
                        </button>
                    </div>
                ` : ''}
            </div>
        `;
    }).join('');
}

function toggleAbstract(articleId) {
    const el = document.getElementById(`abstract-${articleId}`);
    el.classList.toggle('hidden');
}

function filterScreening(filter) {
    document.querySelectorAll('.filter-btn').forEach(btn => {
        btn.classList.remove('bg-white/10');
        btn.classList.add('text-white/60');
        if (btn.dataset.filter === filter) {
            btn.classList.add('bg-white/10');
            btn.classList.remove('text-white/60');
        }
    });

    loadScreeningArticles(filter);
}

async function startAIScreening() {
    if (!currentProject) return;

    try {
        showLoading('Starting AI screening...');

        const response = await fetch(`${API_BASE}/screening/${currentProject.id}/batch`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                project_id: currentProject.id,
                batch_size: 20,
            }),
        });

        if (!response.ok) throw new Error('Screening failed');

        showToast('AI screening started', 'success');

        // Reload after a delay
        setTimeout(() => loadScreeningSection(), 3000);

    } catch (error) {
        showToast('Error starting screening', 'error');
        console.error(error);
    } finally {
        hideLoading();
    }
}

async function confirmArticle(articleId) {
    try {
        await fetch(`${API_BASE}/screening/article/${articleId}/confirm`, { method: 'POST' });
        showToast('Decision confirmed', 'success');
        loadScreeningSection();
    } catch (error) {
        showToast('Error confirming', 'error');
    }
}

async function setArticleDecision(articleId, decision) {
    try {
        await fetch(`${API_BASE}/screening/article/${articleId}`, {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ user_decision: decision }),
        });
        showToast(`Marked as ${decision}`, 'success');
        loadScreeningSection();
    } catch (error) {
        showToast('Error updating', 'error');
    }
}

async function bulkConfirm() {
    showToast('Bulk AI confirmation is disabled. Use record-level dual independent review.', 'info');
}

// ==================== Analysis ====================

async function loadAnalysisSection() {
    if (!currentProject) return;

    try {
        // Load outcomes
        const response = await fetch(`${API_BASE}/analysis/${currentProject.id}/available-outcomes`);
        const outcomes = await response.json();

        const select = document.getElementById('outcome-select');
        select.innerHTML = '<option value="">Select outcome...</option>' +
            outcomes.map(o => `<option value="${escapeHtml(o.name)}">${escapeHtml(o.name)} (${o.count} studies)</option>`).join('');

    } catch (error) {
        console.error('Error loading outcomes:', error);
    }
}

async function runAnalysis() {
    if (!currentProject) {
        showToast('Please select a project first', 'warning');
        return;
    }

    const outcomeName = document.getElementById('outcome-select').value;
    const effectMeasure = document.getElementById('effect-measure').value;
    const model = document.getElementById('analysis-model').value;

    if (!outcomeName) {
        showToast('Please select an outcome', 'warning');
        return;
    }

    try {
        showLoading('Running meta-analysis...');

        // Get studies
        const studiesResponse = await fetch(`${API_BASE}/studies/${currentProject.id}`);
        const studies = await studiesResponse.json();
        const studyIds = studies.filter(s => s.extraction_verified).map(s => s.id);

        if (studyIds.length < 2) {
            showToast('Need at least 2 verified studies', 'warning');
            return;
        }

        const response = await fetch(`${API_BASE}/analysis/`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                project_id: currentProject.id,
                name: `${outcomeName} Analysis`,
                outcome_name: outcomeName,
                effect_measure: effectMeasure,
                model: model,
                study_ids: studyIds,
            }),
        });

        if (!response.ok) throw new Error('Analysis failed');

        const result = await response.json();
        displayAnalysisResults(result);
        showToast('Analysis complete!', 'success');

    } catch (error) {
        showToast('Error running analysis', 'error');
        console.error(error);
    } finally {
        hideLoading();
    }
}

function displayAnalysisResults(result) {
    const isRatio = ['OR', 'RR', 'HR'].includes(result.effect_measure);

    let effect = result.pooled_effect;
    let ciLower = result.pooled_effect_ci_lower;
    let ciUpper = result.pooled_effect_ci_upper;

    if (isRatio) {
        effect = Math.exp(effect);
        ciLower = Math.exp(ciLower);
        ciUpper = Math.exp(ciUpper);
    }

    document.getElementById('pooled-effect').textContent = effect.toFixed(3);
    document.getElementById('pooled-ci').textContent = `95% CI: [${ciLower.toFixed(3)}, ${ciUpper.toFixed(3)}]`;
    document.getElementById('pooled-pvalue').textContent = `p = ${result.pooled_effect_p_value?.toFixed(4) || 'N/A'}`;

    document.getElementById('i-squared').textContent = `${(result.i_squared || 0).toFixed(1)}%`;
    document.getElementById('tau-squared').textContent = result.tau_squared?.toFixed(4) || '--';

    // Create interactive forest plot
    createInteractiveForestPlot(result);

    // Show results section
    document.getElementById('analysis-results-section').classList.remove('hidden');
}

function createInteractiveForestPlot(result) {
    const studyResults = result.study_results || [];
    const isRatio = ['OR', 'RR', 'HR'].includes(result.effect_measure);

    const labels = studyResults.map(s => s.label);
    const effects = studyResults.map(s => isRatio ? Math.exp(s.effect) : s.effect);
    const ciLower = studyResults.map(s => isRatio ? Math.exp(s.ci_lower) : s.ci_lower);
    const ciUpper = studyResults.map(s => isRatio ? Math.exp(s.ci_upper) : s.ci_upper);

    const pooledEffect = isRatio ? Math.exp(result.pooled_effect) : result.pooled_effect;
    const pooledLower = isRatio ? Math.exp(result.pooled_effect_ci_lower) : result.pooled_effect_ci_lower;
    const pooledUpper = isRatio ? Math.exp(result.pooled_effect_ci_upper) : result.pooled_effect_ci_upper;

    // Reverse for proper display
    labels.reverse();
    effects.reverse();
    ciLower.reverse();
    ciUpper.reverse();

    // Add pooled
    labels.push('Pooled Effect');
    effects.push(pooledEffect);
    ciLower.push(pooledLower);
    ciUpper.push(pooledUpper);

    const trace = {
        y: labels,
        x: effects,
        error_x: {
            type: 'data',
            symmetric: false,
            array: ciUpper.map((u, i) => u - effects[i]),
            arrayminus: effects.map((e, i) => e - ciLower[i]),
            color: '#F45900',
            thickness: 2,
        },
        mode: 'markers',
        marker: {
            size: labels.map((_, i) => i === labels.length - 1 ? 16 : 10),
            symbol: labels.map((_, i) => i === labels.length - 1 ? 'diamond' : 'circle'),
            color: labels.map((_, i) => i === labels.length - 1 ? '#F45900' : '#818cf8'),
        },
        type: 'scatter',
        hovertemplate: '%{y}<br>Effect: %{x:.3f}<extra></extra>',
    };

    const layout = {
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        font: { color: '#fff' },
        xaxis: {
            title: result.effect_measure,
            gridcolor: 'rgba(255,255,255,0.1)',
            zerolinecolor: 'rgba(255,255,255,0.3)',
        },
        yaxis: {
            gridcolor: 'rgba(255,255,255,0.1)',
        },
        shapes: [{
            type: 'line',
            x0: isRatio ? 1 : 0,
            x1: isRatio ? 1 : 0,
            y0: -0.5,
            y1: labels.length - 0.5,
            line: { color: 'rgba(255,255,255,0.3)', dash: 'dot' }
        }],
        margin: { l: 150, r: 30, t: 30, b: 50 },
    };

    Plotly.newPlot('forest-plot-container', [trace], layout, { responsive: true });
}

// ==================== Reports ====================

async function generatePRISMA() {
    if (!currentProject) {
        showToast('Please select a project first', 'warning');
        return;
    }

    try {
        showLoading('Generating PRISMA diagram...');
        await fetch(`${API_BASE}/reports/${currentProject.id}/prisma-diagram`, { method: 'POST' });
        showToast('PRISMA diagram generated!', 'success');
    } catch (error) {
        showToast('Error generating PRISMA', 'error');
    } finally {
        hideLoading();
    }
}

async function runGRADE() {
    if (!currentProject) {
        showToast('Please select a project first', 'warning');
        return;
    }

    showToast('GRADE assessment started', 'info');
    // Implementation would call /reports/{id}/grade
}

async function generateFullReport() {
    if (!currentProject) {
        showToast('Please select a project first', 'warning');
        return;
    }

    try {
        showLoading('Generating report...');
        const response = await fetch(`${API_BASE}/reports/enhanced-report`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                project_id: currentProject.id,
                include_grade: true,
                include_prisma: true,
                format: 'docx'
            })
        });

        if (!response.ok) throw new Error('Report generation failed');

        const result = await response.json();
        showToast('Report generated!', 'success');

        // Open download
        window.open(`${API_BASE}/reports/download/${currentProject.id}/${result.report_path.split('/').pop()}`);

    } catch (error) {
        showToast('Error generating report', 'error');
    } finally {
        hideLoading();
    }
}

function exportData() {
    showToast('Export feature coming soon', 'info');
}

// ==================== Utilities ====================

function showLoading(message = 'Loading...') {
    document.getElementById('loading-message').textContent = message;
    document.getElementById('loading-overlay').classList.remove('hidden');
}

function hideLoading() {
    document.getElementById('loading-overlay').classList.add('hidden');
}

function showToast(message, type = 'info') {
    const container = document.getElementById('toast-container');

    const colors = {
        success: 'bg-green-500',
        error: 'bg-red-500',
        warning: 'bg-yellow-500',
        info: 'bg-blue-500'
    };

    const toast = document.createElement('div');
    toast.className = `toast ${colors[type]} text-white px-4 py-3 rounded-lg shadow-lg`;
    toast.textContent = message;

    container.appendChild(toast);

    setTimeout(() => {
        toast.remove();
    }, 3000);
}

function escapeHtml(text) {
    if (!text) return '';
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

function formatDate(dateString) {
    if (!dateString) return '';
    return new Date(dateString).toLocaleDateString('en-US', {
        year: 'numeric',
        month: 'short',
        day: 'numeric'
    });
}
