// AI Systematic Review System - Search Module

// Load search project data
async function loadSearchProject() {
    const projectId = document.getElementById('search-project-id').value;
    if (!projectId) {
        document.getElementById('search-content').classList.add('hidden');
        return;
    }

    try {
        showLoading('Loading project...');

        // Get project details
        const response = await fetch(`${API_BASE}/projects/${projectId}`);
        if (!response.ok) throw new Error(await apiErrorMessage(response));
        currentProject = await response.json();

        // Display research question
        document.getElementById('search-question').textContent = currentProject.research_question;

        // Display PICO if available
        if (currentProject.pico) {
            displayPICO(currentProject.pico);
        }

        // Load existing searches
        await loadSearches(projectId);

        document.getElementById('search-content').classList.remove('hidden');

    } catch (error) {
        showToast(error.message || 'Error loading project', 'error');
        console.error(error);
    } finally {
        hideLoading();
    }
}

// Display PICO framework
function displayPICO(pico) {
    const grid = document.getElementById('pico-grid');

    const items = [
        { label: 'Population', value: pico.population },
        { label: 'Intervention', value: pico.intervention },
        { label: 'Comparison', value: pico.comparison },
        { label: 'Outcomes', value: Array.isArray(pico.outcomes) ? pico.outcomes.join(', ') : pico.outcomes },
    ];

    grid.innerHTML = items.map(item => `
        <div class="pico-item">
            <div class="pico-label">${item.label}</div>
            <div class="text-gray-800">${escapeHtml(item.value) || 'Not specified'}</div>
        </div>
    `).join('');

    document.getElementById('pico-display').classList.remove('hidden');
}

// Generate search strategy
async function generateSearchStrategy() {
    const projectId = document.getElementById('search-project-id').value;
    if (!projectId) return;

    try {
        showLoading('Generating search strategy with AI...');

        const response = await fetch(`${API_BASE}/search/strategy/${projectId}`, {
            method: 'POST',
        });

        if (!response.ok) throw new Error(await apiErrorMessage(response));

        const strategy = await response.json();

        // Display PICO
        displayPICO(strategy.pico);

        // Display queries
        document.getElementById('pubmed-query').value = strategy.pubmed_query;
        document.getElementById('cochrane-query').value = strategy.cochrane_query;

        document.getElementById('search-strategy').classList.remove('hidden');

        showToast('Search strategy generated!', 'success');
        showToast('Tip: open Governance, add this query to the protocol, and sign before executing.', 'info');

    } catch (error) {
        showToast(error.message || 'Error generating strategy', 'error');
        console.error(error);
    } finally {
        hideLoading();
    }
}

// Load existing searches
async function loadSearches(projectId) {
    try {
        const response = await fetch(`${API_BASE}/search/${projectId}/searches`);
        if (!response.ok) throw new Error(await apiErrorMessage(response));
        const searches = await response.json();

        if (searches.length > 0) {
            // Display search info
            const resultsDiv = document.getElementById('search-results');
            const contentDiv = document.getElementById('search-results-content');

            contentDiv.innerHTML = searches.map(search => `
                <div class="p-4 bg-gray-50 rounded-lg mb-3">
                    <div class="flex justify-between items-center">
                        <span class="font-semibold">${search.database.toUpperCase()}</span>
                        <span class="text-sm text-gray-500">${formatDate(search.search_date)}</span>
                    </div>
                    <p class="text-sm text-gray-600 mt-2">${search.total_results} results found</p>
                </div>
            `).join('');

            resultsDiv.classList.remove('hidden');

            // Show strategy
            document.getElementById('search-strategy').classList.remove('hidden');
        }
    } catch (error) {
        console.error('Error loading searches:', error);
    }
}

// Execute search
async function executeSearch() {
    const projectId = document.getElementById('search-project-id').value;
    if (!projectId) {
        showToast('Please select a project', 'error');
        return;
    }

    const database = document.querySelector('input[name="search-database"]:checked').value;
    const maxResults = parseInt(document.getElementById('max-results').value) || 500;

    // Get query based on database
    let query = null;
    if (database === 'pubmed' || database === 'both') {
        query = document.getElementById('pubmed-query').value;
    }

    try {
        showLoading('Executing literature search...');

        const response = await fetch(`${API_BASE}/search/execute`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                project_id: parseInt(projectId),
                database,
                query,
                max_results: maxResults,
            }),
        });

        if (!response.ok) throw new Error(await apiErrorMessage(response));

        const results = await response.json();

        // Display results
        displaySearchResults(results);

        showToast('Search completed!', 'success');

    } catch (error) {
        showToast(error.message || 'Error executing search', 'error');
        console.error(error);
    } finally {
        hideLoading();
    }
}

// Display search results
function displaySearchResults(results) {
    const resultsDiv = document.getElementById('search-results');
    const contentDiv = document.getElementById('search-results-content');

    let html = '<div class="space-y-3">';

    for (const search of results.searches) {
        html += `
            <div class="p-4 bg-green-50 rounded-lg border border-green-200">
                <div class="flex justify-between items-center">
                    <span class="font-semibold text-green-800">${search.database.toUpperCase()}</span>
                    <span class="text-sm text-green-600">${search.new_articles} new articles</span>
                </div>
                <p class="text-sm text-gray-600 mt-2">
                    Total found: ${search.total_found || 'N/A'}
                </p>
            </div>
        `;
    }

    html += `
        <div class="mt-4 p-4 bg-blue-50 rounded-lg">
            <p class="text-blue-800">
                Articles are being processed. Go to the <strong>Screening</strong> section to review them.
            </p>
        </div>
    </div>`;

    contentDiv.innerHTML = html;
    resultsDiv.classList.remove('hidden');
}

// Detect duplicates
async function detectDuplicates() {
    const projectId = document.getElementById('search-project-id').value;
    if (!projectId) return;

    try {
        showLoading('Detecting duplicate articles...');

        const response = await fetch(`${API_BASE}/search/${projectId}/detect-duplicates`, {
            method: 'POST',
        });

        if (!response.ok) throw new Error(await apiErrorMessage(response));

        const result = await response.json();

        showToast(`Found ${result.duplicates_found} duplicates`, 'success');

    } catch (error) {
        showToast(error.message || 'Error detecting duplicates', 'error');
        console.error(error);
    } finally {
        hideLoading();
    }
}
