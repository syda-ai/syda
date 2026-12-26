"""Test suite for the database-native GenerationWorker."""
import time
import uuid
import pytest
from types import SimpleNamespace
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from app import database, job_queue, job_runner
from app.models.entities import JobRecord
from app.worker import GenerationWorker


@pytest.fixture
def worker_db(monkeypatch, tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'worker_jobs.db'}", connect_args={"check_same_thread": False})
    database.Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)
    monkeypatch.setattr(database, "SessionLocal", factory)
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(job_runner, "DATA_DIR", tmp_path / 'outputs')
    yield factory
    engine.dispose()


def add_job(factory, **values):
    with factory() as db:
        job = JobRecord(
            id=str(uuid.uuid4()),
            status="queued",
            scenario={},
            provider_snapshot={"id": "offline"},
            **values,
        )
        db.add(job)
        db.commit()
        return job.id


def test_worker_run_single_pass_processes_job(worker_db, monkeypatch):
    job_id = add_job(worker_db)
    executed = []

    def mock_run_generation(jid, *args, **kwargs):
        executed.append(jid)
        kwargs['update_job'](jid, {'status': 'complete', 'progress': 100})

    monkeypatch.setattr(job_runner, 'run_generation', mock_run_generation)
    monkeypatch.setattr(job_runner.ScenarioConfiguration, 'model_validate', lambda v: v)

    worker = GenerationWorker(concurrency=1)
    had_work = worker.run_single_pass()

    assert had_work is True
    assert executed == [job_id]

    with worker_db() as db:
        job = db.get(JobRecord, job_id)
        assert job.status == 'complete'
        assert job.progress == 100


def test_worker_run_single_pass_returns_false_when_idle(worker_db):
    worker = GenerationWorker(concurrency=1)
    assert worker.run_single_pass() is False


def test_worker_stop_signal_shuts_down_cleanly():
    worker = GenerationWorker(concurrency=1, poll_interval=0.1)
    assert not worker.stop_event.is_set()
    worker.stop()
    assert worker.stop_event.is_set()


def test_worker_shutdown_with_a_long_job_does_not_crash(monkeypatch):
    """A job still running after the grace period is logged, not raised."""
    import threading
    import time as _time

    from app import worker as worker_module

    started = threading.Event()
    jobs = iter([("job-1", None)])

    def slow_job(job_id, claimed):
        started.set()
        _time.sleep(1.5)

    monkeypatch.setattr(worker_module, "claim_next_job", lambda: next(jobs, None))
    monkeypatch.setattr(worker_module, "execute_job", slow_job)
    monkeypatch.setattr(worker_module, "reconcile_jobs", lambda: None)
    monkeypatch.setattr(worker_module, "SHUTDOWN_GRACE_SECONDS", 0.2)

    worker = GenerationWorker(concurrency=2, poll_interval=0.05)
    errors = []

    def run():
        try:
            worker.run()
        except Exception as error:  # pragma: no cover - the failure being tested
            errors.append(error)

    thread = threading.Thread(target=run)
    thread.start()
    assert started.wait(5)
    worker.stop()
    thread.join(10)
    assert not thread.is_alive()
    assert errors == []


def test_a_database_error_while_checking_the_queue_does_not_end_the_worker(monkeypatch):
    from sqlalchemy.exc import OperationalError
    import app.worker as worker_module

    calls = {"n": 0}

    def flaky_claim():
        calls["n"] += 1
        if calls["n"] <= 2:
            raise OperationalError("SELECT ...", {}, Exception("database is locked"))
        worker.stop_event.set()
        return None

    monkeypatch.setattr(worker_module, "claim_next_job", flaky_claim)
    monkeypatch.setattr(worker_module, "reconcile_jobs", lambda: None)
    worker = GenerationWorker(concurrency=1, poll_interval=0.001)
    worker.run()  # returns once the third check succeeds and stops; before, it raised
    assert calls["n"] == 3 and worker.claim_failures == 0
