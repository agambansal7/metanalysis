// AI Systematic Review System - Analysis Module

let analysisStudies = [];
let analysisResults = [];

// Load analysis project data
async function loadAnalysisProject() {
    const projectId = document.getElementById('analysis-project-id').value;
    if (!projectId) {
        document.getElementById('analysis-content').classList.add('hidden');
        return;
    }

    try {
        showLoading('Loading analysis data...');

        // Get project summary
        const summaryResponse = await fetch(`${API_BASE}/projects/${projectId}/summary`);
        if (!summaryResponse.ok) throw new Error(await apiErrorMessage(summaryResponse));
        const summary = await summaryResponse.json();

        displayProjectSummary(summary);
        await loadPublicationReadiness(projectId, 'analysis-readiness-panel');
        document.getElementById('analysis-readiness-panel').classList.remove('hidden');

        // Get studies
        const studiesResponse = await fetch(`${API_BASE}/studies/${projectId}`);
        if (!studiesResponse.ok) throw new Error(await apiErrorMessage(studiesResponse));
        analysisStudies = await studiesResponse.json();

        displayStudies();

        // Get available outcomes
        const outcomesResponse = await fetch(`${API_BASE}/analysis/${projectId}/available-outcomes`);
        if (!outcomesResponse.ok) throw new Error(await apiErrorMessage(outcomesResponse));
        const outcomes = await outcomesResponse.json();

        populateOutcomeSelect(outcomes);

        // Get existing analyses
        const analysesResponse = await fetch(`${API_BASE}/analysis/${projectId}`);
        if (!analysesResponse.ok) throw new Error(await apiErrorMessage(analysesResponse));
        analysisResults = await analysesResponse.json();

        if (analysisResults.length > 0) {
            displayAnalysisResults(analysisResults[0]);
        }

        document.getElementById('analysis-content').classList.remove('hidden');

    } catch (error) {
        showToast('Error loading analysis data', 'error');
        console.error(error);
    } finally {
        hideLoading();
    }
}

// Display project summary
function displayProjectSummary(summary) {
    const statsDiv = document.getElementById('summary-stats');

    statsDiv.innerHTML = `
        <div class="stat-card">
            <div class="stat-value">${summary.articles.total}</div>
            <div class="stat-label">Total Articles</div>
        </div>
        <div class="stat-card">
            <div class="stat-value text-green-600">${summary.articles.included}</div>
            <div class="stat-label">Included</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">${summary.studies.total}</div>
            <div class="stat-label">Studies</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">${summary.analyses.total}</div>
            <div class="stat-label">Analyses</div>
        </div>
    `;
}

// Display studies list
function displayStudies() {
    const container = document.getElementById('studies-list');

    if (analysisStudies.length === 0) {
        container.innerHTML = `
            <div class="text-center py-4 text-gray-500">
                <p>No studies yet. Upload PDFs to extract data.</p>
            </div>
        `;
        return;
    }

    container.innerHTML = analysisStudies.map(study => `
        <div class="study-card ${study.extraction_verified ? 'verified' : ''}">
            <div class="flex justify-between items-start">
                <div>
                    <h4 class="font-semibold text-gray-800">
                        ${escapeHtml(study.first_author || 'Unknown')} ${study.year || ''}
                    </h4>
                    <p class="text-sm text-gray-600">
                        ${escapeHtml(study.journal || '')}
                        ${study.study_design ? `| ${study.study_design}` : ''}
                        ${study.total_n ? `| N=${study.total_n}` : ''}
                    </p>
                </div>
                <div class="flex gap-2">
                    ${study.extraction_verified ?
                        '<span class="px-2 py-1 bg-green-100 text-green-800 text-xs rounded">Verified</span>' :
                        `<button onclick="verifyStudy(${study.id})" class="px-2 py-1 bg-blue-100 text-blue-800 text-xs rounded hover:bg-blue-200">
                            Verify
                        </button>`
                    }
                    <button onclick="viewStudyDetails(${study.id})" class="px-2 py-1 bg-gray-100 text-gray-800 text-xs rounded hover:bg-gray-200">
                        Details
                    </button>
                </div>
            </div>
            ${study.outcomes && study.outcomes.length > 0 ? `
                <div class="mt-2">
                    <span class="text-xs text-gray-500">Outcomes: </span>
                    <span class="text-xs text-gray-700">${study.outcomes.map(o => o.name).join(', ')}</span>
                </div>
            ` : ''}
        </div>
    `).join('');
}

// Populate outcome select
function populateOutcomeSelect(outcomes) {
    const select = document.getElementById('outcome-select');
    select.innerHTML = '<option value="">-- Select Outcome --</option>';

    outcomes.forEach(outcome => {
        select.innerHTML += `
            <option value="${escapeHtml(outcome.name)}">
                ${escapeHtml(outcome.name)} (${outcome.count} studies, ${outcome.result_type})
            </option>
        `;
    });
}

// Verify study
async function verifyStudy(studyId) {
    try {
        const response = await fetch(`${API_BASE}/studies/study/${studyId}/verify`, {
            method: 'POST',
        });

        if (!response.ok) throw new Error('Verification failed');

        showToast('Study verified', 'success');
        loadAnalysisProject();

    } catch (error) {
        showToast('Error verifying study', 'error');
        console.error(error);
    }
}

// View study details
function viewStudyDetails(studyId) {
    const study = analysisStudies.find(s => s.id === studyId);
    if (!study) return;

    // For now, just show in console - could implement a modal
    console.log('Study details:', study);
    alert(`Study: ${study.first_author} ${study.year}\n` +
          `Design: ${study.study_design || 'N/A'}\n` +
          `N: ${study.total_n || 'N/A'}\n` +
          `Intervention: ${study.intervention_name || 'N/A'}\n` +
          `Outcomes: ${study.outcomes?.length || 0}`);
}

// Run meta-analysis
async function runMetaAnalysis() {
    const projectId = document.getElementById('analysis-project-id').value;
    const analysisName = document.getElementById('analysis-name').value;
    const outcomeName = document.getElementById('outcome-select').value;
    const effectMeasure = document.getElementById('effect-measure').value;
    const model = document.getElementById('analysis-model').value;

    if (!analysisName || !outcomeName) {
        showToast('Please provide analysis name and select an outcome', 'error');
        return;
    }

    // Get verified study IDs
    const studyIds = analysisStudies
        .filter(s => s.extraction_verified)
        .map(s => s.id);

    if (studyIds.length < 2) {
        showToast('Need at least 2 verified studies', 'error');
        return;
    }

    try {
        showLoading('Running meta-analysis...');

        const response = await fetch(`${API_BASE}/analysis/`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                project_id: parseInt(projectId),
                name: analysisName,
                outcome_name: outcomeName,
                effect_measure: effectMeasure,
                model: model,
                study_ids: studyIds,
            }),
        });

        if (!response.ok) throw new Error(await apiErrorMessage(response));

        const result = await response.json();

        displayAnalysisResults(result);
        showToast('Analysis complete!', 'success');

    } catch (error) {
        showToast(`Error: ${error.message}`, 'error');
        console.error(error);
    } finally {
        hideLoading();
    }
}

// Display analysis results
function displayAnalysisResults(result) {
    const container = document.getElementById('analysis-results');
    const content = document.getElementById('results-content');

    const effectLabel = result.effect_measure;
    const isRatio = ['OR', 'RR', 'HR'].includes(result.effect_measure);

    // Convert log values back for display if ratio measure
    let displayEffect = result.pooled_effect;
    let displayLower = result.pooled_effect_ci_lower;
    let displayUpper = result.pooled_effect_ci_upper;

    if (isRatio) {
        displayEffect = Math.exp(result.pooled_effect);
        displayLower = Math.exp(result.pooled_effect_ci_lower);
        displayUpper = Math.exp(result.pooled_effect_ci_upper);
    }

    content.innerHTML = `
        <div class="space-y-6">
            <!-- Main Result -->
            <div class="p-4 bg-blue-50 rounded-lg">
                <h4 class="font-semibold text-blue-800 mb-3">${escapeHtml(result.outcome_name)}</h4>
                <div class="grid grid-cols-2 gap-4">
                    <div class="result-row">
                        <span class="result-label">Pooled ${effectLabel}</span>
                        <span class="result-value">${formatCI(displayEffect, displayLower, displayUpper)}</span>
                    </div>
                    <div class="result-row">
                        <span class="result-label">P-value</span>
                        <span class="result-value">${result.pooled_effect_p_value?.toFixed(4) || 'N/A'}</span>
                    </div>
                </div>
            </div>

            <!-- Heterogeneity -->
            <div class="p-4 bg-gray-50 rounded-lg">
                <h4 class="font-semibold text-gray-800 mb-3">Heterogeneity</h4>
                <div class="grid grid-cols-2 gap-4">
                    <div class="result-row">
                        <span class="result-label">I²</span>
                        <span class="result-value">${result.i_squared?.toFixed(1) || 0}%</span>
                    </div>
                    <div class="result-row">
                        <span class="result-label">τ²</span>
                        <span class="result-value">${result.tau_squared?.toFixed(4) || 'N/A'}</span>
                    </div>
                    <div class="result-row">
                        <span class="result-label">Q statistic</span>
                        <span class="result-value">${result.q_statistic?.toFixed(2) || 'N/A'}</span>
                    </div>
                    <div class="result-row">
                        <span class="result-label">Q p-value</span>
                        <span class="result-value">${result.q_p_value?.toFixed(4) || 'N/A'}</span>
                    </div>
                </div>
            </div>

            <!-- Study Results -->
            <div class="p-4 bg-gray-50 rounded-lg">
                <h4 class="font-semibold text-gray-800 mb-3">Individual Studies (${result.study_results?.length || 0})</h4>
                <div class="space-y-2">
                    ${(result.study_results || []).map(s => {
                        let sEffect = s.effect;
                        let sLower = s.ci_lower;
                        let sUpper = s.ci_upper;
                        if (isRatio) {
                            sEffect = Math.exp(s.effect);
                            sLower = Math.exp(s.ci_lower);
                            sUpper = Math.exp(s.ci_upper);
                        }
                        return `
                            <div class="flex justify-between items-center py-2 border-b border-gray-200">
                                <span class="text-sm">${escapeHtml(s.label)}</span>
                                <span class="text-sm font-mono">
                                    ${sEffect.toFixed(2)} [${sLower.toFixed(2)}, ${sUpper.toFixed(2)}]
                                    <span class="text-gray-500 ml-2">(${s.weight?.toFixed(1) || 0}%)</span>
                                </span>
                            </div>
                        `;
                    }).join('')}
                </div>
            </div>

            <!-- Forest Plot -->
            ${result.forest_plot_path ? `
                <div class="forest-plot-container">
                    <h4 class="font-semibold text-gray-800 mb-3">Forest Plot</h4>
                    <img src="${API_BASE.replace('/api', '')}/reports/download/${result.project_id}/${result.forest_plot_path.split('/').pop()}"
                         alt="Forest Plot" class="max-w-full">
                </div>
            ` : ''}

            <!-- Publication Bias -->
            ${result.egger_p_value !== null ? `
                <div class="p-4 bg-gray-50 rounded-lg">
                    <h4 class="font-semibold text-gray-800 mb-3">Publication Bias</h4>
                    <div class="result-row">
                        <span class="result-label">Egger's test p-value</span>
                        <span class="result-value">${result.egger_p_value?.toFixed(4) || 'N/A'}</span>
                    </div>
                </div>
            ` : ''}
        </div>
    `;

    container.classList.remove('hidden');
}

// Generate full report
async function generateReport() {
    const projectId = document.getElementById('analysis-project-id').value;
    if (!projectId) return;

    try {
        showLoading('Generating report...');

        const response = await fetch(`${API_BASE}/reports/generate`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                project_id: parseInt(projectId),
                include_methods: true,
                include_results: true,
                include_prisma: true,
                include_forest_plots: true,
                include_tables: true,
                format: 'docx',
            }),
        });

        if (!response.ok) throw new Error(await apiErrorMessage(response));

        const result = await response.json();

        showToast('Report generated!', 'success');

        // Offer download
        const downloadUrl = `${API_BASE}/reports/download/${projectId}/${result.report_path.split('/').pop()}`;
        window.open(downloadUrl, '_blank');

    } catch (error) {
        showToast(error.message || 'Error generating report', 'error');
        console.error(error);
    } finally {
        hideLoading();
    }
}

// Generate PRISMA diagram
async function generatePRISMA() {
    const projectId = document.getElementById('analysis-project-id').value;
    if (!projectId) return;

    try {
        showLoading('Generating PRISMA diagram...');

        const response = await fetch(`${API_BASE}/reports/${projectId}/prisma-diagram`, {
            method: 'POST',
        });

        if (!response.ok) throw new Error(await apiErrorMessage(response));

        const result = await response.json();

        showToast('PRISMA diagram generated!', 'success');

        // Show download link
        const downloadUrl = `${API_BASE}/reports/download/${projectId}/prisma_diagram.png`;
        window.open(downloadUrl, '_blank');

    } catch (error) {
        showToast(error.message || 'Error generating PRISMA', 'error');
        console.error(error);
    } finally {
        hideLoading();
    }
}
