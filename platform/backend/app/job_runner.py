"""One task per job. All state changes are fenced by the execution attempt."""
import logging
import traceback
from threading import Event, Thread
from . import database, extensions
from .job_queue import DATA_DIR, LEASE_SECONDS, LostLease, claim_job, update_attempt, fail_attempt
from .models.entities import JobRecord
from .models.scenario import ScenarioConfiguration
from .net_guard import HostUnresolvable, vet_url
from .provider_settings import has_credential, provider_headers, provider_key
from .services.generation import run_generation
from .template_import import load_form

logger = logging.getLogger(__name__)


def execute_job(job_id, claimed=None):
    if claimed is None:
        claimed = claim_job(job_id)
    if claimed is None:
        return

    if len(claimed) == 5:
        _, token, scenario, snapshot, user_id = claimed
    else:
        token, scenario, snapshot, user_id = claimed

    stop = Event()

    def heartbeat():
        while not stop.wait(LEASE_SECONDS / 3):
            try:
                update_attempt(job_id, token, {})
            except LostLease:
                return
            except Exception:
                logger.warning("Could not refresh generation lease for %s", job_id)

    thread = Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        if not snapshot:
            raise ValueError("Job has no provider snapshot")
        provider = dict(snapshot)
        reference_data = provider.pop("reference_data", {})
        if provider["id"] != "offline":
            with database.SessionLocal() as db:
                if not has_credential(provider["id"], user_id, db):
                    raise ValueError("Saved provider credential is unavailable")
                provider["key"] = provider_key(provider["id"], user_id, db)
                provider["headers"] = provider_headers(provider["id"], user_id, db)
        if provider.get("base_url"):
            # Checked when saved and when queued; check again now, as DNS may have changed.
            try:
                vet_url(provider["base_url"])
            except HostUnresolvable:
                pass  # The model client reports this as a retryable connection error.
        run_generation(
            job_id, ScenarioConfiguration.model_validate(scenario), provider,
            output_dir=DATA_DIR / job_id / "attempts" / token,
            update_job=lambda _, values: update_attempt(job_id, token, values),
            reference_data=reference_data,
            form_loader=lambda digest: load_form(user_id, digest),
        )
    except LostLease:
        logger.info("Generation attempt no longer owns job %s", job_id)
    except Exception as error:
        fail_attempt(job_id, token, error)
        logger.warning("Generation attempt failed for %s (%s) at %s", job_id, type(error).__name__, _where(error))
    finally:
        stop.set()
        thread.join(timeout=5)
    _announce_if_finished(job_id, token, user_id)


def _where(error: BaseException) -> str:
    """Where an error was raised (file:line function, innermost last), without its message,
    which may quote a provider response."""
    frames = traceback.extract_tb(error.__traceback__)[-8:]
    return " <- ".join(
        f"{frame.filename.rsplit('/site-packages/', 1)[-1].rsplit('/app/', 1)[-1]}:{frame.lineno} {frame.name}"
        for frame in reversed(frames)
    ) or "unknown"


def _announce_if_finished(job_id, token, user_id):
    """Tell extensions about a run this attempt finished (not one queued for retry)."""
    try:
        with database.SessionLocal() as db:
            job = db.get(JobRecord, job_id)
            status = job.status if job else None
            finished_here = job is not None and (job.output_attempt == token or job.attempt_token is None)
        if status in ("complete", "failed") and finished_here:
            extensions.emit("job.finished", job_id=job_id, user_id=user_id, status=status)
    except Exception:
        logger.exception("Could not announce the end of job %s", job_id)
