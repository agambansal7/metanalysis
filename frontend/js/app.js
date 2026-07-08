// AI Systematic Review System - Main Application

const API_BASE = '/api';

// Current state
let currentProject = null;
let projects = [];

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
    document.querySelectorAll('.nav-link').forEach(link => link.classList.remove('active'));

    // Refresh data based on section
    if (section === 'projects') {
        loadProjects();
    } else if (section === 'search' || section === 'screening' || section === 'analysis') {
        updateProjectDropdowns();
    }
}

// Load all projects
async function loadProjects() {
    try {
        showLoading('Loading projects...');
        const response = await fetch(`${API_BASE}/projects/`);
        projects = await response.json();
        renderProjects();
    } catch (error) {
        showToast('Error loading projects', 'error');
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
            <div class="text-center py-8 text-gray-500">
                <p>No projects yet. Create your first systematic review!</p>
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
            <div class="mt-4 flex gap-4 text-sm text-gray-500">
                <span>Created: ${formatDate(project.created_at)}</span>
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

// Update project dropdowns across all sections
function updateProjectDropdowns() {
    const dropdowns = ['search-project-id', 'screening-project-id', 'analysis-project-id'];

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

        if (!response.ok) throw new Error('Failed to create project');

        const project = await response.json();
        projects.push(project);

        hideNewProjectModal();
        showToast('Project created successfully!', 'success');
        selectProject(project.id);

    } catch (error) {
        showToast('Error creating project', 'error');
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

        if (!uploadResponse.ok) throw new Error('Upload failed');

        const uploadResult = await uploadResponse.json();

        // Extract data
        const extractResponse = await fetch(`${API_BASE}/studies/${uploadResult.study_id}/extract`, {
            method: 'POST',
        });

        if (!extractResponse.ok) throw new Error('Extraction failed');

        hideUploadModal();
        showToast('PDF uploaded and data extracted!', 'success');
        loadAnalysisProject();

    } catch (error) {
        showToast('Error processing PDF', 'error');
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
