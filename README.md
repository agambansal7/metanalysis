# AI Systematic Review & Meta-Analysis System

A fully automated end-to-end systematic review platform powered by AI.

## Features

- **AI-Generated Search Strategies**: Uses Claude AI to parse research questions into PICO frameworks and generate optimized search queries
- **Automated Literature Search**: Searches PubMed and Cochrane Library databases
- **Smart Screening**: Combines OpenAI embeddings for relevance ranking with Claude AI for title/abstract screening
- **PDF Data Extraction**: Extracts study characteristics, outcomes, and risk of bias from uploaded PDFs
- **Statistical Meta-Analysis**: Runs fixed/random effects models with heterogeneity and publication bias assessment
- **PRISMA-Compliant Reports**: Generates publication-ready reports, forest plots, and PRISMA flow diagrams

## Quick Start

### 1. Installation

```bash
# Clone the repository
cd ai-systematic-review

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration

```bash
# Copy the example environment file
cp .env.example .env

# Edit .env with your API keys
# Required: ANTHROPIC_API_KEY, OPENAI_API_KEY
```

### 3. Run the Server

```bash
uvicorn app.main:app --reload
```

### 4. Access the Application

- **Web Interface**: http://localhost:8000/static/index.html
- **API Documentation**: http://localhost:8000/docs

## Workflow

1. **Create Project**: Enter your research question and define inclusion/exclusion criteria
2. **Generate Search Strategy**: AI extracts PICO and creates optimized search queries
3. **Execute Search**: Search PubMed and/or Cochrane for relevant articles
4. **Screen Articles**: AI screens titles/abstracts with confidence scores; review and confirm decisions
5. **Upload PDFs**: Upload full-text PDFs for included studies
6. **Extract Data**: AI extracts study characteristics, outcomes, and risk of bias
7. **Run Analysis**: Configure and run meta-analysis with forest plots
8. **Generate Report**: Create PRISMA-compliant report with all results

## API Endpoints

### Projects
- `POST /api/projects/` - Create new project
- `GET /api/projects/` - List all projects
- `GET /api/projects/{id}` - Get project details
- `GET /api/projects/{id}/summary` - Get project statistics

### Search
- `POST /api/search/strategy/{project_id}` - Generate search strategy
- `POST /api/search/execute` - Execute literature search
- `GET /api/search/{project_id}/articles` - Get search results

### Screening
- `POST /api/screening/{project_id}/batch` - Start AI screening
- `GET /api/screening/{project_id}/status` - Get screening progress
- `PUT /api/screening/article/{id}` - Update screening decision

### Studies
- `POST /api/studies/{project_id}/upload-pdf` - Upload study PDF
- `POST /api/studies/{study_id}/extract` - Extract data from PDF
- `GET /api/studies/{project_id}` - List project studies

### Analysis
- `POST /api/analysis/` - Run meta-analysis
- `GET /api/analysis/{project_id}` - List project analyses
- `GET /api/analysis/{project_id}/available-outcomes` - Get outcomes for analysis

### Reports
- `POST /api/reports/generate` - Generate full report
- `POST /api/reports/{project_id}/prisma-diagram` - Generate PRISMA diagram
- `GET /api/reports/{project_id}/study-table` - Get study characteristics table

## Technology Stack

- **Backend**: FastAPI (Python 3.11+)
- **AI**: Claude API (reasoning), OpenAI API (embeddings)
- **Database**: SQLite with SQLAlchemy
- **PDF Processing**: PyMuPDF
- **Statistics**: NumPy, SciPy
- **Visualization**: Matplotlib, Plotly
- **Frontend**: Vanilla JavaScript with Tailwind CSS

## Cost Estimates

| Operation | Approximate Cost |
|-----------|-----------------|
| Search strategy generation | ~$0.01 |
| Embeddings (1000 articles) | ~$0.02 |
| Screening (1000 articles) | ~$2-5 |
| Full extraction (20 PDFs) | ~$1-3 |
| **Total per review** | **~$5-10** |

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=app
```

## Project Structure

```
ai-systematic-review/
├── app/
│   ├── main.py              # FastAPI application
│   ├── config.py            # Configuration & prompts
│   ├── models/
│   │   ├── database.py      # SQLAlchemy models
│   │   └── schemas.py       # Pydantic schemas
│   ├── services/
│   │   ├── search_strategy.py    # PICO extraction & queries
│   │   ├── pubmed_client.py      # PubMed API
│   │   ├── cochrane_client.py    # Cochrane API
│   │   ├── embedding_service.py  # OpenAI embeddings
│   │   ├── screening_service.py  # AI screening
│   │   ├── pdf_processor.py      # PDF extraction
│   │   ├── data_extractor.py     # Claude extraction
│   │   ├── meta_analyzer.py      # Statistics
│   │   └── report_generator.py   # Reports
│   ├── routers/
│   │   └── *.py             # API endpoints
│   └── utils/
│       ├── statistics.py    # Effect size calculations
│       └── visualizations.py # Plots
├── frontend/
│   ├── index.html
│   ├── css/styles.css
│   └── js/*.js
├── tests/
├── requirements.txt
└── README.md
```

## Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `ANTHROPIC_API_KEY` | Claude API key | Yes |
| `OPENAI_API_KEY` | OpenAI API key | Yes |
| `DATABASE_URL` | SQLite database path | No (default provided) |
| `NCBI_API_KEY` | NCBI API key for higher PubMed rate limits | No |

## License

MIT License
