// AI Systematic Review System - Screening Module

let currentFilter = 'needs_review';
let screeningArticles = [];

// Load screening project data
async function loadScreeningProject() {
    const projectId = document.getElementById('screening-project-id').value;
    if (!projectId) {
        document.getElementById('screening-content').classList.add('hidden');
        return;
    }

    try {
        showLoading('Loading screening data...');

        // Get screening status
        await loadScreeningStatus(projectId);

        // Load articles
        await loadArticles(projectId, currentFilter);

        document.getElementById('screening-content').classList.remove('hidden');

    } catch (error) {
        showToast('Error loading screening data', 'error');
        console.error(error);
    } finally {
        hideLoading();
    }
}

// Load screening status
async function loadScreeningStatus(projectId) {
    const response = await fetch(`${API_BASE}/screening/${projectId}/status`);
    if (!response.ok) throw new Error(await apiErrorMessage(response));
    const status = await response.json();

    // Update stats
    const statsDiv = document.getElementById('screening-stats');
    statsDiv.innerHTML = `
        <div class="stat-card">
            <div class="stat-value">${status.total_articles}</div>
            <div class="stat-label">Total Articles</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">${status.screened}</div>
            <div class="stat-label">Screened</div>
        </div>
        <div class="stat-card">
            <div class="stat-value text-green-600">${status.final_decisions.include}</div>
            <div class="stat-label">Included</div>
        </div>
        <div class="stat-card">
            <div class="stat-value text-red-600">${status.final_decisions.exclude}</div>
            <div class="stat-label">Excluded</div>
        </div>
    `;

    // Update progress bar
    const progressBar = document.getElementById('screening-progress-bar');
    progressBar.style.width = `${status.progress_percent}%`;
}

// Load articles with filter
async function loadArticles(projectId, filter) {
    const response = await fetch(`${API_BASE}/screening/${projectId}/articles?filter_by=${filter}&limit=50`);
    if (!response.ok) throw new Error(await apiErrorMessage(response));
    screeningArticles = await response.json();

    renderArticles();
}

// Render articles list
function renderArticles() {
    const container = document.getElementById('articles-list');

    if (screeningArticles.length === 0) {
        container.innerHTML = `
            <div class="text-center py-8 text-gray-500">
                <p>No articles in this category.</p>
            </div>
        `;
        return;
    }

    container.innerHTML = screeningArticles.map(article => renderArticleCard(article)).join('');
}

// Render single article card
function renderArticleCard(article) {
    const screening = article.screening;
    const cardClass = screening ? screening.ai_decision : 'unscreened';

    let decisionBadge = '';
    let confidenceBadge = '';
    let actionButtons = '';

    if (screening) {
        decisionBadge = `
            <span class="decision-badge decision-${screening.ai_decision}">
                ${screening.ai_decision}
            </span>
        `;

        if (screening.ai_confidence !== null) {
            confidenceBadge = `
                <span class="confidence-badge ${getConfidenceClass(screening.ai_confidence)}">
                    ${screening.ai_confidence}% confidence
                </span>
            `;
        }

        if (!screening.final_decision) {
            actionButtons = `
                <div class="flex gap-2 mt-3">
                    <button onclick="confirmDecision(${article.id})"
                            class="btn-primary compact">
                        Agree with AI
                    </button>
                    <button onclick="overrideDecision(${article.id}, 'include')"
                            class="btn-secondary compact">
                        Human include
                    </button>
                    <button onclick="overrideDecision(${article.id}, 'exclude')"
                            class="btn-danger compact">
                        Human exclude
                    </button>
                </div>
                <p class="text-xs text-gray-500 mt-2">
                    This records one reviewer decision. A second independent API key is required for final consensus.
                </p>
            `;
        } else {
            actionButtons = `
                <div class="mt-3">
                    <span class="text-sm text-gray-600">
                        Final decision:
                        <span class="font-semibold ${screening.final_decision === 'include' ? 'text-green-600' : 'text-red-600'}">
                            ${screening.final_decision.toUpperCase()}
                        </span>
                    </span>
                </div>
            `;
        }
    }

    const similarityScore = article.similarity_score !== null
        ? `<span class="text-sm text-blue-600">Similarity: ${(article.similarity_score * 100).toFixed(1)}%</span>`
        : '';

    return `
        <div class="article-card ${cardClass}">
            <div class="flex justify-between items-start">
                <div class="flex-1">
                    <h4 class="font-semibold text-gray-800">${escapeHtml(article.title)}</h4>
                    <p class="text-sm text-gray-600 mt-1">
                        ${escapeHtml(article.authors?.slice(0, 3).join(', '))}${article.authors?.length > 3 ? ' et al.' : ''}
                        ${article.year ? `(${article.year})` : ''}
                        ${article.journal ? `- ${escapeHtml(article.journal)}` : ''}
                    </p>
                </div>
                <div class="flex gap-2 items-center">
                    ${similarityScore}
                    ${decisionBadge}
                    ${confidenceBadge}
                </div>
            </div>

            ${article.abstract ? `
                <div class="mt-3">
                    <button onclick="toggleAbstract(${article.id})" class="text-sm text-blue-600 hover:text-blue-800">
                        Show/Hide Abstract
                    </button>
                    <div id="abstract-${article.id}" class="hidden mt-2 p-3 bg-gray-50 rounded text-sm text-gray-700">
                        ${escapeHtml(article.abstract)}
                    </div>
                </div>
            ` : ''}

            ${screening?.ai_reasoning ? `
                <div class="mt-3 p-3 bg-yellow-50 rounded">
                    <p class="text-sm text-gray-700">
                        <strong>AI recommendation rationale:</strong> ${escapeHtml(screening.ai_reasoning)}
                    </p>
                    ${screening.ai_study_type ? `
                        <p class="text-sm text-gray-600 mt-1">
                            <strong>Study Type:</strong> ${screening.ai_study_type}
                        </p>
                    ` : ''}
                </div>
            ` : ''}

            ${actionButtons}
        </div>
    `;
}

// Toggle abstract visibility
function toggleAbstract(articleId) {
    const abstractDiv = document.getElementById(`abstract-${articleId}`);
    abstractDiv.classList.toggle('hidden');
}

// Filter articles
function filterArticles(filter) {
    currentFilter = filter;

    // Update tab styling
    document.querySelectorAll('.filter-tab').forEach(tab => {
        tab.classList.remove('active', 'border-blue-600', 'text-blue-600');
        tab.classList.add('text-gray-600');
    });

    event.target.classList.add('active', 'border-blue-600', 'text-blue-600');
    event.target.classList.remove('text-gray-600');

    // Reload articles
    const projectId = document.getElementById('screening-project-id').value;
    if (projectId) {
        loadArticles(projectId, filter);
    }
}

// Start batch screening
async function startBatchScreening() {
    const projectId = document.getElementById('screening-project-id').value;
    if (!projectId) return;

    try {
        showLoading('Starting AI screening...');

        const response = await fetch(`${API_BASE}/screening/${projectId}/batch`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                project_id: parseInt(projectId),
                batch_size: 10,
            }),
        });

        if (!response.ok) throw new Error(await apiErrorMessage(response));

        const result = await response.json();

        showToast(`Screening ${result.articles_queued} articles...`, 'info');

        // Poll for updates
        pollScreeningStatus(projectId);

    } catch (error) {
        showToast(error.message || 'Error starting screening', 'error');
        console.error(error);
    } finally {
        hideLoading();
    }
}

// Poll screening status
function pollScreeningStatus(projectId) {
    const pollInterval = setInterval(async () => {
        try {
            await loadScreeningStatus(projectId);

            const response = await fetch(`${API_BASE}/screening/${projectId}/status`);
            const status = await response.json();

            if (status.remaining === 0) {
                clearInterval(pollInterval);
                showToast('Screening complete!', 'success');
                loadArticles(projectId, currentFilter);
            }
        } catch (error) {
            clearInterval(pollInterval);
            console.error(error);
        }
    }, 5000);
}

// Confirm AI decision
async function confirmDecision(articleId) {
    try {
        const response = await fetch(`${API_BASE}/screening/article/${articleId}/confirm`, {
            method: 'POST',
        });

        if (!response.ok) throw new Error(await apiErrorMessage(response));

        showToast('Reviewer decision recorded. Await independent second review.', 'success');

        // Refresh article
        const projectId = document.getElementById('screening-project-id').value;
        loadScreeningProject();

    } catch (error) {
        showToast(error.message || 'Error confirming decision', 'error');
        console.error(error);
    }
}

// Override AI decision
async function overrideDecision(articleId, decision) {
    const notes = await requestTextInput({
        title: decision === 'exclude' ? 'Exclusion reason' : 'Reviewer note',
        message: decision === 'exclude'
            ? 'Record the exclusion reason required for audit and PRISMA accounting.'
            : 'Optionally record the reviewer rationale for this inclusion decision.',
        placeholder: decision === 'exclude' ? 'Wrong population, wrong design, inaccessible full text…' : 'Optional rationale',
        required: decision === 'exclude',
        multiline: true,
    });
    if (decision === 'exclude' && !notes) {
        showToast('Exclusion reason is required.', 'error');
        return;
    }

    try {
        const response = await fetch(`${API_BASE}/screening/article/${articleId}`, {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                user_decision: decision,
                user_notes: notes || null,
            }),
        });

        if (!response.ok) throw new Error(await apiErrorMessage(response));

        showToast(`Reviewer decision recorded as ${decision}`, 'success');

        // Refresh
        loadScreeningProject();

    } catch (error) {
        showToast(error.message || 'Error updating decision', 'error');
        console.error(error);
    }
}

// Bulk confirm includes
async function bulkConfirmIncludes() {
    const projectId = document.getElementById('screening-project-id').value;
    if (!projectId) return;

    if (!confirm('This will confirm all AI "include" decisions with confidence >= 70%. Continue?')) {
        return;
    }

    try {
        showLoading('Confirming decisions...');

        const response = await fetch(`${API_BASE}/screening/${projectId}/bulk-confirm`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                decision_type: 'include',
                min_confidence: 70,
            }),
        });

        if (!response.ok) throw new Error(await apiErrorMessage(response));

        const result = await response.json();

        showToast(`Confirmed ${result.confirmed} decisions`, 'success');
        loadScreeningProject();

    } catch (error) {
        showToast(error.message || 'Error confirming decisions', 'error');
        console.error(error);
    } finally {
        hideLoading();
    }
}
