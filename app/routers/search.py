"""
Literature search API endpoints.
"""

from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from sqlalchemy.orm import Session

from app.models.database import Article, Project, Search, get_db
from app.models.schemas import (
    ArticleResponse,
    ExecuteSearchRequest,
    SearchResponse,
    SearchStrategyRequest,
    SearchStrategyResponse,
    EnhancedSearchRequest,
    DeduplicationResult,
)
from app.services.cochrane_client import CochraneClient
from app.services.embedding_service import EmbeddingService
from app.services.pubmed_client import PubMedClient
from app.services.search_strategy import SearchStrategyGenerator
from app.services.enhanced_search import (
    EnhancedSearchService,
    SearchFilters,
    ArticleDeduplicator,
)
from app.security import Principal, require_api_key
from app.services.governance import append_audit_event, require_signed_protocol

router = APIRouter()


@router.post("/strategy", response_model=SearchStrategyResponse)
async def generate_search_strategy(
    request: SearchStrategyRequest,
):
    """Generate a search strategy from a research question."""
    generator = SearchStrategyGenerator()
    strategy = await generator.generate_strategy(request.research_question)
    return strategy


@router.post("/strategy/{project_id}", response_model=SearchStrategyResponse)
async def generate_and_save_strategy(
    project_id: int,
    db: Session = Depends(get_db),
):
    """Generate and save search strategy for a project."""
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    generator = SearchStrategyGenerator()
    strategy = await generator.generate_strategy(project.research_question)

    # Update project PICO
    project.pico = strategy.get('pico')
    project.status = "searching"
    db.commit()

    return strategy


@router.post("/execute")
async def execute_search(
    request: ExecuteSearchRequest,
    background_tasks: BackgroundTasks,
    principal: Principal = Depends(require_api_key),
    db: Session = Depends(get_db),
):
    """
    Execute literature search in PubMed and/or Cochrane.

    This initiates the search and returns immediately.
    Use GET /search/{project_id}/articles to retrieve results.
    """
    project = db.query(Project).filter(Project.id == request.project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    protocol = require_signed_protocol(db, request.project_id)
    signed_strategy = protocol.content["search_strategy"]
    required_databases = [request.database] if request.database != "both" else ["pubmed", "cochrane"]
    missing_queries = [name for name in required_databases if not signed_strategy.get(name)]
    if missing_queries:
        raise HTTPException(
            status_code=422,
            detail=f"Signed protocol lacks search queries for: {', '.join(missing_queries)}",
        )

    pubmed_query = signed_strategy.get("pubmed")
    cochrane_query = signed_strategy.get("cochrane")
    if request.query:
        allowed = {signed_strategy[name] for name in required_databases}
        if request.query not in allowed or len(allowed) != 1:
            raise HTTPException(
                status_code=409,
                detail="Requested query differs from the signed protocol search strategy",
            )
        pubmed_query = request.query
        cochrane_query = request.query

    # Execute searches based on database selection
    results = {
        "project_id": request.project_id,
        "searches": [],
    }

    if request.database in ["pubmed", "both"]:
        pubmed_result = await _execute_pubmed_search(
            project, pubmed_query, request.max_results, db
        )
        results["searches"].append(pubmed_result)

    if request.database in ["cochrane", "both"]:
        cochrane_result = await _execute_cochrane_search(
            project, cochrane_query, request.max_results, db
        )
        results["searches"].append(cochrane_result)

    append_audit_event(
        db,
        project_id=request.project_id,
        actor_id=principal.subject,
        event_type="search.executed",
        entity_type="protocol",
        entity_id=protocol.id,
        payload={
            "protocol_version": protocol.version,
            "database": request.database,
            "queries": {
                "pubmed": pubmed_query if request.database in ["pubmed", "both"] else None,
                "cochrane": cochrane_query if request.database in ["cochrane", "both"] else None,
            },
            "max_results": request.max_results,
        },
    )

    # Update project status
    project.status = "searching"
    db.commit()

    # Generate embeddings in background
    background_tasks.add_task(
        _generate_embeddings_for_project,
        request.project_id,
        project.research_question,
    )

    return results


async def _execute_pubmed_search(
    project: Project,
    query: str,
    max_results: int,
    db: Session,
) -> dict:
    """Execute PubMed search and store results."""
    client = PubMedClient()

    # Search and fetch articles while retaining the true source result count.
    search_result = await client.search(query, max_results)
    articles = await client.fetch_details(search_result["pmids"])

    # Create search record
    search = Search(
        project_id=project.id,
        database="pubmed",
        query=query,
        total_results=search_result["count"],
        fetched_results=len(articles),
    )
    db.add(search)

    # Store articles
    new_articles = 0
    for article_data in articles:
        # Check for existing article (by PMID)
        existing = db.query(Article).filter(
            Article.project_id == project.id,
            Article.pmid == article_data.get('pmid'),
        ).first()

        if not existing:
            article = Article(
                project_id=project.id,
                pmid=article_data.get('pmid'),
                doi=article_data.get('doi'),
                title=article_data.get('title'),
                abstract=article_data.get('abstract'),
                authors=article_data.get('authors'),
                journal=article_data.get('journal'),
                year=article_data.get('year'),
                publication_date=article_data.get('publication_date'),
                source_database="pubmed",
            )
            db.add(article)
            new_articles += 1

    db.flush()

    return {
        "database": "pubmed",
        "query": query,
        "total_found": search_result["count"],
        "new_articles": new_articles,
    }


async def _execute_cochrane_search(
    project: Project,
    query: str,
    max_results: int,
    db: Session,
) -> dict:
    """Execute Cochrane search and store results."""
    client = CochraneClient()

    # Search Cochrane
    result = await client.search(query, max_results)
    articles = result.get('articles', [])

    # Create search record
    search = Search(
        project_id=project.id,
        database="cochrane",
        query=query,
        total_results=result.get('count', 0),
        fetched_results=len(articles),
    )
    db.add(search)

    # Store articles
    new_articles = 0
    for article_data in articles:
        # Check for existing article (by Cochrane ID or title similarity)
        cochrane_id = article_data.get('cochrane_id')
        existing = None

        if cochrane_id:
            existing = db.query(Article).filter(
                Article.project_id == project.id,
                Article.cochrane_id == cochrane_id,
            ).first()

        if not existing:
            article = Article(
                project_id=project.id,
                cochrane_id=cochrane_id,
                doi=article_data.get('doi'),
                pmid=article_data.get('pmid'),
                title=article_data.get('title'),
                abstract=article_data.get('abstract'),
                authors=article_data.get('authors'),
                journal=article_data.get('journal'),
                year=article_data.get('year'),
                publication_date=article_data.get('publication_date'),
                source_database="cochrane",
            )
            db.add(article)
            new_articles += 1

    db.flush()

    return {
        "database": "cochrane",
        "query": query,
        "total_found": result.get('count', 0),
        "fetched": len(articles),
        "new_articles": new_articles,
    }


async def _generate_embeddings_for_project(
    project_id: int,
    research_question: str,
):
    """Generate embeddings for all articles in a project."""
    from app.models.database import get_session_local

    SessionLocal = get_session_local()
    db = SessionLocal()

    try:
        embedding_service = EmbeddingService()

        # Get articles without embeddings
        articles = db.query(Article).filter(
            Article.project_id == project_id,
            Article.embedding.is_(None),
        ).all()

        if not articles:
            return

        # Get research question embedding
        question_embedding = embedding_service.get_embedding(research_question)

        # Generate embeddings in batches
        texts = [f"{a.title or ''} {a.abstract or ''}" for a in articles]
        embeddings = await embedding_service.get_embeddings_batch(texts)

        # Update articles with embeddings and similarity scores
        for article, embedding in zip(articles, embeddings):
            article.embedding = embedding
            article.similarity_score = embedding_service.cosine_similarity(
                question_embedding, embedding
            )

        db.commit()

    finally:
        db.close()


@router.get("/{project_id}/searches", response_model=List[SearchResponse])
async def get_project_searches(
    project_id: int,
    db: Session = Depends(get_db),
):
    """Get all searches for a project."""
    searches = db.query(Search).filter(Search.project_id == project_id).all()
    return searches


@router.get("/{project_id}/articles", response_model=List[ArticleResponse])
async def get_project_articles(
    project_id: int,
    skip: int = 0,
    limit: int = 100,
    sort_by: str = "similarity",
    include_duplicates: bool = False,
    db: Session = Depends(get_db),
):
    """
    Get articles for a project.

    Args:
        project_id: Project ID
        skip: Pagination offset
        limit: Maximum articles to return
        sort_by: Sort order (similarity, year, title)
        include_duplicates: Whether to include duplicate articles
    """
    query = db.query(Article).filter(Article.project_id == project_id)

    if not include_duplicates:
        query = query.filter(Article.is_duplicate == False)

    if sort_by == "similarity":
        query = query.order_by(Article.similarity_score.desc().nullslast())
    elif sort_by == "year":
        query = query.order_by(Article.year.desc().nullslast())
    elif sort_by == "title":
        query = query.order_by(Article.title)

    articles = query.offset(skip).limit(limit).all()
    return articles


@router.post("/{project_id}/detect-duplicates")
async def detect_duplicates(
    project_id: int,
    threshold: float = 0.95,
    db: Session = Depends(get_db),
):
    """Detect and mark duplicate articles using embedding similarity."""
    articles = db.query(Article).filter(
        Article.project_id == project_id,
        Article.is_duplicate == False,
    ).all()

    if len(articles) < 2:
        return {"duplicates_found": 0}

    embedding_service = EmbeddingService()

    # Prepare title/abstract pairs
    pairs = [(a.title or "", a.abstract or "") for a in articles]

    # Find duplicates
    duplicates = await embedding_service.find_duplicates(pairs, threshold)

    # Mark duplicates
    duplicates_marked = 0
    for idx1, idx2, similarity in duplicates:
        # Mark the second article as duplicate of the first
        articles[idx2].is_duplicate = True
        articles[idx2].duplicate_of_id = articles[idx1].id
        duplicates_marked += 1

    db.commit()

    return {
        "duplicates_found": duplicates_marked,
        "threshold": threshold,
    }


@router.post("/refine-query")
async def refine_search_query(
    original_query: str,
    feedback: str,
    database: str = "pubmed",
):
    """Refine a search query based on user feedback."""
    generator = SearchStrategyGenerator()
    refined = await generator.refine_query(original_query, feedback, database)
    return {"refined_query": refined}


@router.post("/enhanced-search")
async def execute_enhanced_search(
    request: EnhancedSearchRequest,
    background_tasks: BackgroundTasks,
    principal: Principal = Depends(require_api_key),
    db: Session = Depends(get_db),
):
    """
    Execute enhanced multi-database search with filters.

    Supports:
    - Multiple databases: PubMed, Cochrane, ClinicalTrials.gov
    - Date range filters
    - Publication type filters (RCT, Meta-Analysis, etc.)
    - Language filters
    - Automatic deduplication
    """
    project = db.query(Project).filter(Project.id == request.project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    protocol = require_signed_protocol(db, request.project_id)
    signed_strategy = protocol.content["search_strategy"]
    missing_queries = [name for name in request.databases if not signed_strategy.get(name)]
    if missing_queries:
        raise HTTPException(
            status_code=422,
            detail=f"Signed protocol lacks search queries for: {', '.join(missing_queries)}",
        )
    protocol_queries = {signed_strategy[name] for name in request.databases}
    if len(protocol_queries) != 1:
        raise HTTPException(
            status_code=422,
            detail=(
                "Enhanced search accepts one shared query, but the signed protocol contains "
                "database-specific queries; execute each database separately."
            ),
        )
    protocol_query = next(iter(protocol_queries))

    if request.query and request.query != protocol_query:
        raise HTTPException(
            status_code=409,
            detail="Requested query differs from the signed protocol search strategy",
        )
    query = protocol_query

    # Prepare filters
    filters = None
    if request.filters:
        filters = SearchFilters(
            date_from=request.filters.date_from,
            date_to=request.filters.date_to,
            publication_types=request.filters.publication_types,
            languages=request.filters.languages,
            humans_only=request.filters.humans_only,
        )

    # Execute enhanced search
    search_service = EnhancedSearchService()
    results = await search_service.search_all_databases(
        query=query,
        databases=request.databases,
        filters=filters,
        max_results=request.max_results,
    )

    # Store articles
    all_articles = []
    for db_name, articles in results.items():
        for article_data in articles:
            # Check for existing article
            existing = None
            if article_data.get('pmid'):
                existing = db.query(Article).filter(
                    Article.project_id == request.project_id,
                    Article.pmid == article_data.get('pmid'),
                ).first()
            elif article_data.get('doi'):
                existing = db.query(Article).filter(
                    Article.project_id == request.project_id,
                    Article.doi == article_data.get('doi'),
                ).first()

            if not existing:
                article = Article(
                    project_id=request.project_id,
                    pmid=article_data.get('pmid'),
                    doi=article_data.get('doi'),
                    cochrane_id=article_data.get('cochrane_id'),
                    nct_id=article_data.get('nct_id'),
                    title=article_data.get('title'),
                    abstract=article_data.get('abstract'),
                    authors=article_data.get('authors'),
                    journal=article_data.get('journal'),
                    year=article_data.get('year'),
                    publication_date=article_data.get('publication_date'),
                    source_database=db_name,
                )
                db.add(article)
                all_articles.append(article)

    # Create search record for each database
    for db_name in request.databases:
        db_articles = results.get(db_name, [])
        search = Search(
            project_id=request.project_id,
            database=db_name,
            query=query,
            total_results=len(db_articles),
            fetched_results=len(db_articles),
        )
        db.add(search)

    append_audit_event(
        db,
        project_id=request.project_id,
        actor_id=principal.subject,
        event_type="search.executed",
        entity_type="protocol",
        entity_id=protocol.id,
        payload={
            "protocol_version": protocol.version,
            "databases": request.databases,
            "query": query,
            "max_results": request.max_results,
            "filters": request.filters.model_dump() if request.filters else None,
        },
    )

    db.commit()

    # Run deduplication if requested
    dedup_result = None
    if request.deduplicate:
        dedup_result = await _run_enhanced_deduplication(request.project_id, db)

    # Update project status
    project.status = "searching"
    db.commit()

    # Generate embeddings in background
    background_tasks.add_task(
        _generate_embeddings_for_project,
        request.project_id,
        project.research_question,
    )

    return {
        "project_id": request.project_id,
        "databases_searched": request.databases,
        "results_by_database": {
            db_name: len(articles)
            for db_name, articles in results.items()
        },
        "total_new_articles": len(all_articles),
        "deduplication": dedup_result,
        "filters_applied": request.filters.model_dump() if request.filters else None,
    }


async def _run_enhanced_deduplication(
    project_id: int,
    db: Session,
) -> dict:
    """Run enhanced deduplication on project articles."""
    articles = db.query(Article).filter(
        Article.project_id == project_id,
        Article.is_duplicate == False,
    ).all()

    if len(articles) < 2:
        return {"duplicates_found": 0, "methods": {}}

    deduplicator = ArticleDeduplicator()

    # Prepare article data
    article_data = [
        {
            "id": a.id,
            "pmid": a.pmid,
            "doi": a.doi,
            "title": a.title or "",
            "abstract": a.abstract or "",
            "authors": a.authors or [],
            "year": a.year,
        }
        for a in articles
    ]

    # Find duplicates
    duplicates = await deduplicator.find_duplicates(article_data)

    # Mark duplicates
    duplicates_by_method = {"doi": 0, "pmid": 0, "title_fuzzy": 0}
    for dup in duplicates:
        article_id = dup["duplicate_id"]
        original_id = dup["original_id"]
        method = dup.get("method", "unknown")

        article = db.query(Article).filter(Article.id == article_id).first()
        if article:
            article.is_duplicate = True
            article.duplicate_of_id = original_id

            if method in duplicates_by_method:
                duplicates_by_method[method] += 1

    db.commit()

    return {
        "duplicates_found": len(duplicates),
        "methods": duplicates_by_method,
    }


@router.post("/{project_id}/advanced-deduplication", response_model=DeduplicationResult)
async def run_advanced_deduplication(
    project_id: int,
    title_threshold: float = 0.90,
    use_embeddings: bool = True,
    db: Session = Depends(get_db),
):
    """
    Run advanced deduplication using multiple methods.

    Methods:
    - Exact DOI matching
    - Exact PMID matching
    - Fuzzy title matching (configurable threshold)
    - Embedding similarity (optional)
    """
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    articles = db.query(Article).filter(
        Article.project_id == project_id,
        Article.is_duplicate == False,
    ).all()

    if len(articles) < 2:
        return DeduplicationResult(
            total_articles=len(articles),
            duplicates_found=0,
            duplicates_by_method={},
            retained_articles=len(articles),
        )

    deduplicator = ArticleDeduplicator(
        title_similarity_threshold=title_threshold
    )

    article_data = [
        {
            "id": a.id,
            "pmid": a.pmid,
            "doi": a.doi,
            "title": a.title or "",
            "abstract": a.abstract or "",
            "authors": a.authors or [],
            "year": a.year,
        }
        for a in articles
    ]

    duplicates = await deduplicator.find_duplicates(article_data)

    # Track duplicates by method
    duplicates_by_method = {"doi": 0, "pmid": 0, "title_fuzzy": 0, "embedding": 0}

    for dup in duplicates:
        article = db.query(Article).filter(Article.id == dup["duplicate_id"]).first()
        if article:
            article.is_duplicate = True
            article.duplicate_of_id = dup["original_id"]

            method = dup.get("method", "unknown")
            if method in duplicates_by_method:
                duplicates_by_method[method] += 1

    db.commit()

    return DeduplicationResult(
        total_articles=len(articles),
        duplicates_found=len(duplicates),
        duplicates_by_method=duplicates_by_method,
        retained_articles=len(articles) - len(duplicates),
    )
