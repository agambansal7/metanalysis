"""
Celery worker for durable, out-of-process background jobs (production path).

In production (docker-compose), the `worker` service runs:
    celery -A app.celery_app.celery worker

Long jobs — screening, full-text screening, complete analysis — are dispatched here
instead of FastAPI's in-process BackgroundTasks, so the web server stays responsive and
jobs survive a web restart. Enable by setting REDIS_URL and USE_CELERY=true.
"""
import asyncio

from app.config import get_settings

_settings = get_settings()
_broker = _settings.redis_url or "redis://localhost:6379/0"

try:
    from celery import Celery
    celery = Celery("metaanalysislabs", broker=_broker, backend=_broker)
    celery.conf.update(task_track_started=True, worker_max_tasks_per_child=50)
except Exception:  # celery not installed in this environment
    celery = None


if celery is not None:

    @celery.task(name="screening.run_batch")
    def run_batch_screening_task(project_id, article_ids, batch_size, job_id=None):
        from app.routers.screening import _run_batch_screening
        asyncio.run(_run_batch_screening(project_id, article_ids, batch_size, job_id))

    @celery.task(name="analysis.run_complete")
    def run_complete_analysis_task(project_id):
        # Placeholder hook: the complete analysis is fast enough to run inline today,
        # but this task lets it move off the web process for very large study sets.
        from app.models.database import get_session_local, Project, Study
        from app.services.analysis_orchestrator import AnalysisOrchestrator
        db = get_session_local()()
        try:
            project = db.query(Project).filter(Project.id == project_id).first()
            studies = [s for s in db.query(Study).filter(Study.project_id == project_id).all() if s.outcomes]
            if project and studies:
                AnalysisOrchestrator().run_complete(
                    project, studies, _settings.output_dir / str(project_id) / "complete_analysis")
        finally:
            db.close()
