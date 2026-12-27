import csv
import io
import json
import uuid
import zipfile
import pytest

import pandas as pd
from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app import database, job_queue, job_runner
from app.api import agent, generation
from app.main import app
from app.models.entities import JobRecord
from app.models.user import User
from app.api.auth import require_authenticated


_TEST_USER = User(
    id=uuid.uuid4(),
    email="syda-test@example.com",
    hashed_password="test-only",
    is_active=True,
    is_superuser=False,
    is_verified=True,
    display_name="Syda Test",
)


@pytest.mark.parametrize("amount,must_pass", [(0, True), (0, None), (25, None)])
def test_worker_reports_failed_checks_and_always_keeps_files(monkeypatch, tmp_path, amount, must_pass):
    scenario = _scenario(record_count=3, paths=[{
        "name": "paid", "steps": ["Parent", "Child"], "weight": 1,
        "overrides": {"Parent": {"status": "paid", "amount": amount}},
    }])
    scenario["schemas"]["Parent"].update({"status": "text", "amount": "float"})
    scenario["checks"] = [{
        "name": "positive_payment<script>", "kind": "semantic_invariant", "table": "Parent",
        "condition": "status == 'paid'", "assertion": "amount > 0",
    }]
    if must_pass:
        scenario["evaluations"] = {"check:positive_payment<script>": {"mustPass": True}}
    with _client(monkeypatch, tmp_path) as client:
        response = client.post("/api/generate", json={"scenario": scenario})
        assert response.status_code == 200
        job_id = response.json()["jobId"]
        job = client.get(f"/api/status/{job_id}").json()
        # Files are always kept; a failed must-pass check only marks the run Failed.
        assert job["status"] == "complete"
        assert job["stats"]["filesKept"] is True
        assert client.get(f"/api/download/{job_id}").status_code == 200
        rules = next(m for m in job["stats"]["evaluationMetrics"] if m["key"] == "declared_rules")
        assert rules["mustPass"] is bool(must_pass)
        report = client.get(f"/api/evaluation/{job_id}/report")
        assert report.status_code == 200
        html_report = client.get(f"/api/evaluation/{job_id}/report?format=html")
        assert html_report.status_code == 200
        if must_pass:
            assert job["stats"]["evaluationResult"] == "fail"
            assert report.json()["violations"][0]["rule"] == "positive_payment<script>"
            assert "positive_payment&lt;script&gt;" in html_report.text
            assert "positive_payment<script>" not in html_report.text
            assert client.get(f"/api/preview/{job_id}").status_code == 200
            assert "Failed: check positive_payment<script> must pass; files kept" in job["currentStage"]
        elif amount == 0:
            # Nothing blocks by default: the failure is reported and the files are kept.
            assert job["stats"]["evaluationResult"] == "fail"
            assert report.json()["violations"][0]["rule"] == "positive_payment<script>"
            assert "some evaluations failed" in job["currentStage"]
        else:
            assert report.json()["violations"] == []
            assert job["stats"]["evaluationResult"] == "partial"


def _scenario(record_count: int = 11, paths: list[dict] | None = None) -> dict:
    scenario = {
        "title": "MVP generation test",
        "description": "A parent-child dataset",
        "recordCount": record_count,
        "secondaryMetric": {"label": "Tables", "value": "2"},
        "workflow": ["Parent", "Child"],
        "rules": ["Every child references a parent"],
        "schemas": {
            "Parent": {
                "parent_id": {"type": "integer", "constraints": {"primary_key": True}},
                "name": "text",
            },
            "Child": {
                "child_id": {"type": "integer", "constraints": {"primary_key": True}},
                "parent_id": "foreign_key",
                "__foreign_keys__": {"parent_id": "Parent.parent_id"},
            },
        },
    }
    if paths is not None:
        scenario["paths"] = paths
    return scenario


def _client(monkeypatch, tmp_path) -> TestClient:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    testing_session = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "SessionLocal", testing_session)
    monkeypatch.setattr(generation, "DATA_DIR", tmp_path / "jobs")
    monkeypatch.setattr(job_runner, "DATA_DIR", tmp_path / "jobs")
    monkeypatch.setattr(job_queue, "DATA_DIR", tmp_path / "jobs")
    # Exercise real worker execution synchronously; broker transport has a separate test.
    monkeypatch.setattr(generation, "publish_job", lambda job_id, **kw: job_runner.execute_job(job_id))
    for key in ("OPENAI_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    app.dependency_overrides.clear()
    app.dependency_overrides[require_authenticated] = lambda: _TEST_USER
    return TestClient(app)


def test_generation_reports_and_downloads_the_rows_it_created(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path) as client:
        created = client.post("/api/generate", json={"scenario": _scenario()})
        assert created.status_code == 200

        job_id = created.json()["jobId"]
        status = client.get(f"/api/status/{job_id}")
        assert status.status_code == 200
        result = status.json()
        assert result["status"] == "complete"
        stats = result["stats"]
        assert stats["causalIntegrity"] == "Not evaluated"
        assert stats["referentialIntegrity"] == "100.0%"
        assert stats["compliance"] == "100.0%"
        assert stats["recordsGenerated"] == 22
        assert stats["flaggedRecords"] == 0
        assert stats["tableRowCounts"] == {"Parent": 11, "Child": 11}
        assert stats["pathCounts"] == {"default": 11}
        assert stats["evaluationResult"] == "partial"
        assert {metric["key"] for metric in stats["evaluationMetrics"]} == {
            "statistical_similarity",
            "semantic_correctness",
            "causal_consistency",
            "scenario_coverage",
            "privacy_leakage",
            "referential_integrity",
            "declared_rules",
        }
        statistical = next(
            metric for metric in stats["evaluationMetrics"]
            if metric["key"] == "statistical_similarity"
        )
        assert statistical == {
            "key": "statistical_similarity",
            "label": "Statistical similarity",
            "status": "not_evaluated",
            "value": "No reference",
            "detail": "Provide a reference sample to compare numeric and categorical distributions.",
            "violations": 0,
            "omittedViolations": 0,
            "fieldResults": [],
            "mustPass": False,
        }
        declared_rules = next(
            metric for metric in stats["evaluationMetrics"]
            if metric["key"] == "declared_rules"
        )
        assert declared_rules["status"] == "not_evaluated"
        privacy = next(
            metric for metric in stats["evaluationMetrics"]
            if metric["key"] == "privacy_leakage"
        )
        assert privacy["status"] == "not_evaluated"
        assert privacy["value"] == "No real data used"
        assert privacy["label"] == "Privacy: copies of real rows"
        must_pass = {m["key"] for m in stats["evaluationMetrics"] if m["mustPass"]}
        assert must_pass == {"referential_integrity", "scenario_coverage"}

        download = client.get(result["downloadUrl"])
        assert download.status_code == 200
        assert download.headers["content-type"] == "application/zip"
        with zipfile.ZipFile(io.BytesIO(download.content)) as archive:
            row_counts = []
            for filename in archive.namelist():
                rows = list(csv.reader(io.StringIO(archive.read(filename).decode())))
                row_counts.append(len(rows) - 1)
        assert sorted(row_counts) == [11, 11]
        assert sum(row_counts) == result["stats"]["recordsGenerated"]

        preview = client.get(f"/api/preview/{job_id}?limit=2")
        assert preview.status_code == 200
        assert sorted(
            table["rowCount"] for table in preview.json()["tables"].values()
        ) == [11, 11]
        assert all(
            len(table["rows"]) == 2 for table in preview.json()["tables"].values()
        )

        json_download = client.get(f"/api/download/{job_id}?format=json")
        assert json_download.status_code == 200
        assert json_download.headers["content-type"] == "application/zip"

        report = client.get(f"/api/evaluation/{job_id}/report?format=json")
        assert report.status_code == 200
        assert report.headers["content-disposition"].startswith("attachment;")
        assert report.json()["schemaVersion"] == "1.0"
        assert report.json()["result"] == "partial"
        assert len(report.json()["metrics"]) == 7

        html_report = client.get(f"/api/evaluation/{job_id}/report?format=html")
        assert html_report.status_code == 200
        assert html_report.headers["content-disposition"].startswith("attachment;")
        assert "Syda evaluation report" in html_report.text
        assert 'class="report-brand"' in html_report.text
        assert 'class="brand-mark" aria-hidden="true"' in html_report.text
        assert '<svg aria-hidden="true" focusable="false"' in html_report.text
        assert 'stroke="currentColor"' in html_report.text
        assert "<script" not in html_report.text
        assert "<link" not in html_report.text

        json_report = client.get(f"/api/jobs/{job_id}/evaluation")
        assert json_report.status_code == 200
        assert json_report.json() == report.json()

        inline_report = client.get(f"/api/jobs/{job_id}/evaluation-report")
        assert inline_report.status_code == 200
        assert inline_report.headers["content-disposition"].startswith("inline;")
        assert '<meta name="viewport"' in inline_report.text
        assert "Metric scorecards" in inline_report.text
        assert "Quality status chart" in inline_report.text
        assert "Privacy: copies of real rows" in inline_report.text
        assert "Must pass: the run is marked Failed if it fails" in inline_report.text
        assert "Statistical similarity" in inline_report.text
        assert '<html lang="en" data-theme="light">' in inline_report.text
        assert 'class="report-brand"' in inline_report.text
        assert 'class="brand-mark" aria-hidden="true"' in inline_report.text
        assert 'class="report-title">Syda evaluation report</h1>' in inline_report.text
        assert 'class="report-meta">Job ' in inline_report.text
        assert '<svg aria-hidden="true" focusable="false" viewBox="0 0 24 24" fill="none">' in inline_report.text
        assert inline_report.text.count('stroke="currentColor"') == 2
        assert "M15 2L15.5387 4.39157" in inline_report.text
        assert "M7 12L7.38481 13.7083" in inline_report.text
        assert ".badge.pass{border-color:var(--pass-border);background:var(--pass-bg)" in inline_report.text
        assert ".badge.fail{border-color:var(--fail-border);background:var(--fail-bg)" in inline_report.text
        assert ".badge.warning{border-color:var(--warning-border);background:var(--warning-bg)" in inline_report.text
        assert ".badge.not_evaluated{border-color:var(--neutral-border);background:var(--neutral-bg)" in inline_report.text
        assert '<progress class="pass"' in inline_report.text
        assert '<progress class="fail"' in inline_report.text
        assert '<progress class="not_evaluated"' in inline_report.text
        assert "progress.pass{accent-color:var(--pass)}" in inline_report.text
        assert "progress.fail{accent-color:var(--fail)}" in inline_report.text
        assert "progress.not_evaluated{accent-color:var(--neutral)}" in inline_report.text
        assert "<script" not in inline_report.text
        assert "<link" not in inline_report.text

        dark_report = client.get(f"/api/jobs/{job_id}/evaluation-report?theme=dark")
        assert dark_report.status_code == 200
        assert '<html lang="en" data-theme="dark">' in dark_report.text
        assert ':root[data-theme="dark"]' in dark_report.text
        assert 'class="report-brand"' in dark_report.text
        assert dark_report.text.count('stroke="currentColor"') == 2
        assert '<progress class="pass"' in dark_report.text
        assert '<progress class="fail"' in dark_report.text
        assert '<progress class="not_evaluated"' in dark_report.text
        assert "<script" not in dark_report.text
        assert "<link" not in dark_report.text

        invalid_theme = client.get(f"/api/jobs/{job_id}/evaluation-report?theme=sepia")
        assert invalid_theme.status_code == 422


def test_privacy_is_not_checked_without_real_data():
    patients = pd.DataFrame({"dob": ["1980-01-02", "1975-03-04"], "gender": ["F", "M"]})
    metric = generation._privacy_leakage_metric({"Patient": patients})
    assert (metric.status, metric.value, metric.violations) == ("not_evaluated", "No real data used", 0)
    assert "no real person can appear" in metric.detail


def test_privacy_counts_generated_rows_that_copy_a_real_row():
    schemas = {"Member": {
        "member_id": {"type": "integer", "constraints": {"primary_key": True}},
        "plan_id": "integer", "dob": "date", "gender": "text", "zip": "text", "premium": "float",
        "__foreign_keys__": {"plan_id": "Plan.plan_id"},
    }}
    real = [
        {"member_id": 900, "plan_id": 7, "dob": "1980-01-02", "gender": "F", "zip": "10001", "premium": "50"},
        {"member_id": 901, "plan_id": 7, "dob": "1975-03-04", "gender": "M", "zip": "60601", "premium": "75.5"},
    ]
    generated = pd.DataFrame({
        # IDs and keys differ, but row 1 repeats a real member's details (50.0 equals "50").
        "member_id": [1, 2, 3], "plan_id": [1, 2, 3],
        "dob": ["1980-01-02", "1975-03-04", "1990-05-06"],
        "gender": ["F", "F", "M"], "zip": ["10001", "60601", "94105"], "premium": [50.0, 75.5, 20.0],
    })
    metric = generation._privacy_leakage_metric({"Member": generated}, schemas, {"member": real})
    assert metric.status == "fail"
    assert metric.violations == 1
    assert metric.value == "1 of 3 rows copy a real row"
    assert "Member (dob, gender, zip, premium)" in metric.detail

    generated.loc[0, "zip"] = "10002"
    assert generation._privacy_leakage_metric({"Member": generated}, schemas, {"Member": real}).status == "pass"


def test_privacy_skips_samples_that_cannot_single_anyone_out():
    generated = pd.DataFrame({"gender": ["F", "M"], "state": ["NY", "IL"], "plan": ["gold", "silver"], "member_id": [1, 2]})
    too_few = [{"gender": "F", "state": "NY", "member_id": 5}]
    metric = generation._privacy_leakage_metric({"Member": generated}, {}, {"Member": too_few})
    assert metric.status == "not_evaluated" and "only 2 shared non-key columns" in metric.detail

    alike = [{"gender": "F", "state": "NY", "plan": "gold"}] * 4
    metric = generation._privacy_leakage_metric({"Member": generated}, {}, {"Member": alike})
    assert metric.status == "not_evaluated" and "not distinct" in metric.detail


def test_one_must_pass_check_withholds_files_only_when_it_fails():
    def scenario_with(settings):
        return generation.ScenarioConfiguration.model_validate({
            "title": "Checks", "description": "Per-check must pass", "recordCount": 2,
            "secondaryMetric": {"label": "Tables", "value": "1"}, "workflow": ["Patient"], "rules": [],
            "schemas": {"Patient": {"id": {"type": "integer", "constraints": {"primary_key": True}},
                                    "age": "integer", "status": "text"}},
            "checks": [
                {"name": "adult", "kind": "semantic_invariant", "table": "Patient", "expression": "age >= 18"},
                {"name": "known_status", "kind": "allowed_values", "table": "Patient", "field": "status",
                 "values": ["active", "closed"]},
            ],
            "evaluations": settings,
        })
    frames = {"Patient": pd.DataFrame({"id": [1, 2], "age": [12, 40], "status": ["active", "closed"]})}

    def declared(settings):
        scenario = scenario_with(settings)
        metrics, *_ = generation._evaluation_metrics(frames, scenario.schemas, scenario)
        return next(metric for metric in metrics if metric.key == "declared_rules")

    assert declared({}).status == "fail" and not declared({}).must_pass
    assert not declared({"check:known_status": {"mustPass": True}}).must_pass  # it passed
    failed = declared({"check:adult": {"mustPass": True}})
    assert failed.must_pass and "Must pass and failed: adult." in failed.detail


def test_similarity_threshold_comes_from_the_scenario():
    scenario = generation.ScenarioConfiguration.model_validate({
        "title": "Similarity", "description": "Threshold", "recordCount": 4,
        "secondaryMetric": {"label": "Tables", "value": "1"}, "workflow": ["Patient"], "rules": [],
        "schemas": {"Patient": {"id": {"type": "integer", "constraints": {"primary_key": True}}, "age": "integer"}},
        "evaluations": {"statistical_similarity": {"threshold": 0.95}},
    })
    frames = {"Patient": pd.DataFrame({"id": [1, 2, 3, 4], "age": [30, 31, 32, 60]})}
    reference = {"Patient": [{"age": 30}, {"age": 31}, {"age": 32}, {"age": 33}]}
    metrics, *_ = generation._evaluation_metrics(frames, scenario.schemas, scenario, reference_data=reference)
    similarity = next(metric for metric in metrics if metric.key == "statistical_similarity")
    assert "Pass threshold: 95%" in similarity.detail
    with pytest.raises(ValueError):
        generation.ScenarioConfiguration.model_validate({**scenario.model_dump(by_alias=True),
                                                          "evaluations": {"statistical_similarity": {"threshold": 0.2}}})


def test_switched_off_evaluations_do_not_count_and_must_pass_follows_the_scenario():
    scenario = generation.ScenarioConfiguration.model_validate({
        "title": "Settings", "description": "Evaluation settings", "recordCount": 2,
        "secondaryMetric": {"label": "Tables", "value": "1"}, "workflow": ["Patient"], "rules": [],
        "schemas": {"Patient": {"id": {"type": "integer", "constraints": {"primary_key": True}},
                                "name": {"type": "text", "constraints": {"unique": True}}}},
        "evaluations": {"semantic_correctness": {"enabled": False},
                        "referential_integrity": {"mustPass": False},
                        "declared_rules": {"mustPass": True}},
    })
    frames = {"Patient": pd.DataFrame({"id": [1, 2], "name": ["same", "same"]})}
    metrics, result, violations, records = generation._evaluation_metrics(
        frames, scenario.schemas, scenario, return_details=True,
    )
    by_key = {metric.key: metric for metric in metrics}
    assert by_key["semantic_correctness"].value == "Switched off"
    assert by_key["semantic_correctness"].status == "not_evaluated"
    assert not any(record.rule.startswith("schema.") for record in records)
    assert violations == 0 and result != "fail"
    assert {key for key, metric in by_key.items() if metric.must_pass} == {"scenario_coverage", "declared_rules"}


def test_generation_evaluates_reference_data_and_surfaces_reports(monkeypatch, tmp_path):
    reference_data = {
        "Parent": [
            {"name": "reference-a", "age": 20},
            {"name": "reference-b", "age": 30},
            {"name": "reference-a", "age": 40},
        ]
    }
    scenario = _scenario(record_count=3)
    scenario["schemas"]["Parent"]["age"] = "integer"
    with _client(monkeypatch, tmp_path) as client:
        created = client.post(
            "/api/generate",
            json={"scenario": scenario, "referenceData": reference_data},
        )
        assert created.status_code == 200

        job_id = created.json()["jobId"]
        result = client.get(f"/api/status/{job_id}").json()
        statistical = next(
            metric for metric in result["stats"]["evaluationMetrics"]
            if metric["key"] == "statistical_similarity"
        )
        assert statistical["status"] in {"pass", "fail"}
        assert 0.0 <= float(statistical["value"]) <= 1.0
        assert "chi-squared goodness-of-fit" in statistical["detail"]
        numeric = next(
            field for field in statistical["fieldResults"]
            if field["column"] == "age"
        )
        assert numeric["kind"] == "numeric"
        assert 0.0 <= numeric["ksStatistic"] <= 1.0
        assert numeric["wassersteinDistance"] >= 0.0
        assert "chiSquareStatistic" not in numeric

        json_report = client.get(f"/api/evaluation/{job_id}/report?format=json")
        report_metric = next(
            metric for metric in json_report.json()["metrics"]
            if metric["key"] == "statistical_similarity"
        )
        assert report_metric == statistical

        html_report = client.get(f"/api/evaluation/{job_id}/report?format=html")
        assert "Statistical similarity" in html_report.text
        assert statistical["value"] in html_report.text
        assert "KS statistic" in html_report.text
        assert "Wasserstein distance" in html_report.text
        assert f'{numeric["ksStatistic"]:.6g}' in html_report.text
        assert f'{numeric["wassersteinDistance"]:.6g}' in html_report.text

        alias_json = client.get(f"/api/jobs/{job_id}/evaluation")
        assert alias_json.status_code == 200
        alias_statistical = next(
            metric for metric in alias_json.json()["metrics"]
            if metric["key"] == "statistical_similarity"
        )
        assert alias_statistical["fieldResults"] == statistical["fieldResults"]

        alias_html = client.get(f"/api/jobs/{job_id}/evaluation-report")
        assert alias_html.status_code == 200
        assert "KS statistic" in alias_html.text
        assert "Wasserstein distance" in alias_html.text


def test_report_aliases_handle_historical_and_incomplete_jobs(monkeypatch, tmp_path):
    historical_stats = {
        "causalIntegrity": "Not evaluated",
        "referentialIntegrity": "100.0%",
        "compliance": "Not evaluated",
        "recordsGenerated": 3,
        "flaggedRecords": 0,
        "durationSeconds": 0.1,
        "tableRowCounts": {"Parent": 3},
        "pathCounts": {"default": 3},
        "evaluationResult": "partial",
        "evaluationMetrics": [
            {
                "key": "statistical_similarity",
                "label": "Statistical similarity",
                "status": "not_evaluated",
                "value": "No reference",
                "detail": "Historical aggregate result",
                "violations": 0,
            },
            {
                "key": "privacy_leakage",
                "label": "Privacy leakage risk",
                "status": "pass",
                "value": "k=3; risk=0.0%",
                "detail": "Historical privacy result",
                "violations": 0,
            },
        ],
    }
    with _client(monkeypatch, tmp_path) as client:
        with database.SessionLocal() as session:
            session.add_all(
                [
                    JobRecord(
                        id="historical-report",
                        status="complete",
                        progress=100,
                        current_stage="Complete",
                        scenario=_scenario(record_count=3),
                        stats=historical_stats,
                        user_id=_TEST_USER.id,
                    ),
                    JobRecord(
                        id="report-pending",
                        status="evaluating",
                        progress=90,
                        current_stage="Evaluating",
                        scenario=_scenario(record_count=3),
                        user_id=_TEST_USER.id,
                    ),
                ]
            )
            session.commit()

        historical_json = client.get("/api/jobs/historical-report/evaluation")
        assert historical_json.status_code == 200
        statistical = next(
            metric for metric in historical_json.json()["metrics"]
            if metric["key"] == "statistical_similarity"
        )
        assert "fieldResults" not in statistical

        historical_html = client.get("/api/jobs/historical-report/evaluation-report")
        assert historical_html.status_code == 200
        assert "Per-field statistical details were not recorded for this run." in historical_html.text
        assert "Privacy leakage risk" in historical_html.text

        assert client.get("/api/jobs/report-pending/evaluation").status_code == 409
        assert client.get("/api/jobs/report-pending/evaluation-report").status_code == 409
        assert client.get("/api/jobs/missing-report/evaluation").status_code == 404
        assert client.get("/api/jobs/missing-report/evaluation-report").status_code == 404


@pytest.mark.parametrize("diagnostic_limit", [1000, 2])
def test_schema_semantic_failure_is_reported_and_marks_the_run_failed(monkeypatch, tmp_path, diagnostic_limit):
    from app.services import schema_evaluation
    monkeypatch.setattr(schema_evaluation, "MAX_SCHEMA_VIOLATIONS", diagnostic_limit)
    scenario = _scenario(record_count=3, paths=[{
        "name": "default", "steps": ["Parent", "Child"], "weight": 1,
        "overrides": {"Parent": {"name": "repeated"}},
    }])
    scenario["schemas"]["Parent"]["name"] = {
        "type": "text", "constraints": {"unique": True},
    }
    scenario["evaluations"] = {"semantic_correctness": {"mustPass": True}}
    with _client(monkeypatch, tmp_path) as client:
        response = client.post("/api/generate", json={"scenario": scenario})
        assert response.status_code == 200
        job_id = response.json()["jobId"]
        job = client.get(f"/api/status/{job_id}").json()
        assert job["status"] == "complete"
        assert job["currentStage"].startswith("Failed: Semantic correctness must pass")
        assert job["stats"]["evaluationResult"] == "fail"
        report = client.get(f"/api/evaluation/{job_id}/report")
        assert report.status_code == 200
        violations = report.json()["violations"]
        assert len(violations) == min(3, diagnostic_limit)
        semantic = next(m for m in report.json()["metrics"] if m["key"] == "semantic_correctness")
        assert semantic["violations"] == 3
        assert semantic["omittedViolations"] == max(0, 3 - diagnostic_limit)
        assert all(v["rule"] == "schema.name.unique" for v in violations)
        assert all(v["table"] == "Parent" for v in violations)
        html = client.get(f"/api/evaluation/{job_id}/report?format=html")
        assert html.status_code == 200
        assert "schema.name.unique" in html.text
        if diagnostic_limit < 3:
            assert "1 additional schema violation details omitted" in html.text
        assert client.get(f"/api/download/{job_id}").status_code == 200
        assert client.get(f"/api/preview/{job_id}").status_code == 200


@pytest.mark.parametrize("constraints", [{"enum": "APPROVED"}, {"enum": 7}, {"unique": "sometimes"}, {"decimals": 1.5}])
def test_malformed_constraints_are_rejected_before_job_creation(monkeypatch, tmp_path, constraints):
    scenario = _scenario()
    scenario["schemas"]["Parent"]["name"] = {"type": "text", "constraints": constraints}
    with _client(monkeypatch, tmp_path) as client:
        preflight = client.post("/api/validate", json={"scenario": scenario})
        assert preflight.status_code == 200
        assert preflight.json()["valid"] is False
        response = client.post("/api/generate", json={"scenario": scenario})
        assert response.status_code == 422
        assert "Parent.name" in response.json()["detail"]
        with database.SessionLocal() as db:
            assert db.query(JobRecord).count() == 0


def test_canonical_numeric_constraints_survive_generation_download_and_sqlite_export(monkeypatch, tmp_path):
    import sqlite3
    scenario = _scenario(record_count=3)
    scenario["schemas"]["Parent"]["code"] = {
        "type": "integer", "unique": True, "enum": ["01", "2.0", 3],
        "min": "1.0", "max": "3.0",
    }
    with _client(monkeypatch, tmp_path) as client:
        response = client.post("/api/generate", json={"scenario": scenario})
        assert response.status_code == 200
        job_id = response.json()["jobId"]
        job = client.get(f"/api/status/{job_id}").json()
        assert job["status"] == "complete"
        semantic = next(m for m in job["stats"]["evaluationMetrics"] if m["key"] == "semantic_correctness")
        assert semantic["status"] == "pass"
        download = client.get(f"/api/download/{job_id}")
        assert download.status_code == 200
        with zipfile.ZipFile(io.BytesIO(download.content)) as archive:
            name = next(name for name in archive.namelist() if name.lower().endswith("parent.csv"))
            rows = list(csv.DictReader(io.StringIO(archive.read(name).decode())))
        codes = [int(row["code"]) for row in rows]
        assert sorted(codes) == [1, 2, 3]
        with sqlite3.connect(":memory:") as connection:
            connection.execute("CREATE TABLE exported (code INTEGER UNIQUE)")
            connection.executemany("INSERT INTO exported (code) VALUES (?)", [(code,) for code in codes])
            assert connection.execute("SELECT COUNT(*) FROM exported").fetchone()[0] == 3


def test_unique_float_precision_survives_preview_and_json_download(monkeypatch, tmp_path):
    scenario = _scenario(record_count=10)
    scenario["schemas"]["Parent"]["code"] = {
        "type": "float", "constraints": {"unique": True, "min": 0.001, "max": 0.009},
    }
    with _client(monkeypatch, tmp_path) as client:
        response = client.post("/api/generate", json={"scenario": scenario})
        assert response.status_code == 200
        job_id = response.json()["jobId"]
        assert client.get(f"/api/status/{job_id}").json()["status"] == "complete"
        preview = client.get(f"/api/preview/{job_id}?table=Parent").json()
        codes = [row["code"] for row in preview["tables"]["parent"]["rows"]]
        assert len(set(codes)) == 10
        single = client.get(f"/api/download/{job_id}?table=Parent&format=json")
        assert [row["code"] for row in single.json()] == codes
        download = client.get(f"/api/download/{job_id}?format=json")
        with zipfile.ZipFile(io.BytesIO(download.content)) as archive:
            name = next(name for name in archive.namelist() if name.lower() == "parent.json")
            import json
            rows = json.loads(archive.read(name))
        assert [row["code"] for row in rows] == codes


def test_generation_honors_weighted_scenario_paths(monkeypatch, tmp_path):
    paths = [
        {
            "name": "complete",
            "steps": ["Parent", "Child"],
            "weight": 0.5,
            "overrides": {},
        },
        {
            "name": "edge",
            "steps": ["Parent", "Child"],
            "weight": 0.25,
            "overrides": {},
        },
        {
            "name": "failure",
            "steps": ["Parent"],
            "weight": 0.25,
            "overrides": {},
        },
    ]
    with _client(monkeypatch, tmp_path) as client:
        created = client.post(
            "/api/generate",
            json={"scenario": _scenario(record_count=8, paths=paths)},
        )
        result = client.get(f"/api/status/{created.json()['jobId']}").json()

        assert result["status"] == "complete"
        assert result["stats"]["tableRowCounts"] == {"Parent": 8, "Child": 6}
        assert result["stats"]["pathCounts"] == {
            "complete": 4,
            "edge": 2,
            "failure": 2,
        }
        assert {
            item["path"]: (item["expectedInstances"], item["actualInstances"], item["status"])
            for item in result["stats"]["pathCoverage"]
        } == {
            "complete": (4, 4, "pass"),
            "edge": (2, 2, "pass"),
            "failure": (2, 2, "pass"),
        }
        report = client.get(f"/api/evaluation/{created.json()['jobId']}/report").json()
        assert report["pathCoverage"] == result["stats"]["pathCoverage"]

        download = client.get(result["downloadUrl"])
        with zipfile.ZipFile(io.BytesIO(download.content)) as archive:
            tables = {
                filename.rsplit("/", 1)[-1]
                .removesuffix(".csv")
                .lower(): list(
                    csv.DictReader(io.StringIO(archive.read(filename).decode()))
                )
                for filename in archive.namelist()
            }

        parent_rows = tables["parent"]
        child_rows = tables["child"]
        assert {row["scenario_path"] for row in parent_rows} == {
            "complete",
            "edge",
            "failure",
        }
        assert {row["scenario_path"] for row in child_rows} == {"complete", "edge"}
        assert len({row["scenario_instance_id"] for row in parent_rows}) == 8

        parent_instance_by_id = {
            row["parent_id"]: row["scenario_instance_id"] for row in parent_rows
        }
        assert all(
            parent_instance_by_id[row["parent_id"]] == row["scenario_instance_id"]
            for row in child_rows
        )


def test_intentionally_absent_table_does_not_reject_valid_path(monkeypatch, tmp_path):
    scenario = _scenario(record_count=3, paths=[{
        "name": "cancelled", "steps": ["Parent"], "weight": 1,
        "overrides": {"Parent": {"name": "cancelled"}},
    }])
    scenario["checks"] = [{
        "name": "cancelled_has_no_child", "kind": "absence_by_value",
        "source": "Parent.name", "value": "cancelled", "absent_table": "Child",
    }]
    with _client(monkeypatch, tmp_path) as client:
        response = client.post("/api/generate", json={"scenario": scenario})
        assert response.status_code == 200
        job_id = response.json()["jobId"]
        job = client.get(f"/api/status/{job_id}").json()
        assert job["status"] == "complete"
        assert job["stats"]["tableRowCounts"] == {"Parent": 3, "Child": 0}
        assert job["stats"]["violations"] == []
        assert client.get(f"/api/download/{job_id}").status_code == 200


def test_generation_estimate_discloses_offline_fallback(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path) as client:
        response = client.post("/api/estimate", json={"scenario": _scenario()})
        assert response.status_code == 200
        assert response.json() == {
            "provider": "Offline",
            "model": "Local schema synthesizer",
            "estimatedInputTokens": 0,
            "estimatedOutputTokens": 0,
            "estimatedCostUsd": 0.0,
            "note": "Local generation selected; no model API calls are estimated.",
            "tableRowCounts": {"Parent": 11, "Child": 11},
        }


def test_estimate_counts_rows_per_table_by_path(monkeypatch, tmp_path):
    paths = [
        {"name": "complete", "steps": ["Parent", "Child"], "weight": 0.75, "overrides": {}},
        {"name": "failure", "steps": ["Parent"], "weight": 0.25, "overrides": {}},
    ]
    with _client(monkeypatch, tmp_path) as client:
        response = client.post("/api/estimate", json={"scenario": _scenario(record_count=8, paths=paths)})
        assert response.status_code == 200
        assert response.json()["tableRowCounts"] == {"Parent": 8, "Child": 6}


def _catalog_scenario(record_count: int = 12) -> dict:
    scenario = _scenario(record_count=record_count)
    scenario["schemas"]["Product"] = {
        "product_id": {"type": "integer", "constraints": {"primary_key": True}},
        "name": "text",
        "price": "float",
    }
    scenario["schemas"]["Child"]["product_id"] = "foreign_key"
    scenario["schemas"]["Child"]["__foreign_keys__"]["product_id"] = "Product.product_id"
    scenario["sharedTables"] = {"Product": 4}
    scenario["rowsPerInstance"] = {"Child": {"min": 2, "max": 2}}
    return scenario


def test_a_shared_table_is_made_once_and_every_instance_picks_from_it(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path) as client:
        estimate = client.post("/api/estimate", json={"scenario": _catalog_scenario()}).json()
        assert estimate["tableRowCounts"] == {"Parent": 12, "Child": 24, "Product": 4}
        assert client.post("/api/validate", json={"scenario": _catalog_scenario()}).json()["problems"] == []

        job_id = client.post("/api/generate", json={"scenario": _catalog_scenario()}).json()["jobId"]
        job = client.get(f"/api/jobs/{job_id}").json()
        assert job["status"] == "complete", job.get("error")
        assert job["stats"]["tableRowCounts"] == {"Parent": 12, "Child": 24, "Product": 4}
        coverage = [m for m in job["stats"]["evaluationMetrics"] if m["key"] in ("scenario_coverage", "referential_integrity")]
        assert [m["status"] for m in coverage] == ["pass", "pass"], coverage

        preview = client.get(f"/api/preview/{job_id}").json()
        tables = preview["tables"]
        product_ids = {row["product_id"] for row in tables["product"]["rows"]}
        assert len(product_ids) == 4
        assert "scenario_instance_id" not in tables["product"]["columns"]
        assert {row["product_id"] for row in tables["child"]["rows"]} <= product_ids


def test_a_preview_makes_a_small_part_of_a_big_catalog(monkeypatch, tmp_path):
    scenario = _catalog_scenario(record_count=40)
    scenario["sharedTables"] = {"Product": 5000}
    with _client(monkeypatch, tmp_path) as client:
        job_id = client.post("/api/generate", json={"scenario": scenario, "preview": True}).json()["jobId"]
        job = client.get(f"/api/jobs/{job_id}").json()
        assert job["status"] == "complete", job.get("error")
        assert job["stats"]["tableRowCounts"] == {"Parent": 5, "Child": 10, "Product": 20}


def test_a_shared_table_left_in_the_workflow_is_still_made_once(monkeypatch, tmp_path):
    scenario = _catalog_scenario()
    scenario["workflow"] = ["Parent", "Product", "Child"]
    scenario["paths"] = [{"name": "all", "steps": ["Parent", "Product", "Child"], "weight": 1, "overrides": {}}]
    with _client(monkeypatch, tmp_path) as client:
        estimate = client.post("/api/estimate", json={"scenario": scenario}).json()
        assert estimate["tableRowCounts"]["Product"] == 4


def test_shared_table_problems_show_on_the_workflow_tab(monkeypatch, tmp_path):
    scenario = _catalog_scenario()
    scenario["sharedTables"] = {"Product": 4, "Gone": 3}
    with _client(monkeypatch, tmp_path) as client:
        body = client.post("/api/validate", json={"scenario": scenario}).json()
        assert body["valid"] is False
        assert [(p["tab"], p["message"]) for p in body["problems"]] == [
            ("workflow", "Shared table 'Gone' isn't in the schemas.")
        ]

        linked = _catalog_scenario()
        linked["schemas"]["Product"]["parent_id"] = "foreign_key"
        linked["schemas"]["Product"]["__foreign_keys__"] = {"parent_id": "Parent.parent_id"}
        body = client.post("/api/validate", json={"scenario": linked}).json()
        assert [p["tab"] for p in body["problems"]] == ["workflow"]
        assert "can only link to shared tables" in body["problems"][0]["message"]


def test_preview_run_makes_a_few_instances_and_stays_out_of_history(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path) as client:
        full = client.post("/api/generate", json={"scenario": _scenario()}).json()["jobId"]
        created = client.post("/api/generate", json={"scenario": _scenario(record_count=500), "preview": True})
        assert created.status_code == 200
        preview_id = created.json()["jobId"]

        job = client.get(f"/api/jobs/{preview_id}").json()
        assert job["preview"] is True
        assert job["scenario"]["recordCount"] == 5
        assert job["status"] == "complete"
        assert job["stats"]["tableRowCounts"] == {"Parent": 5, "Child": 5}
        assert client.get(f"/api/preview/{preview_id}").status_code == 200

        history = [item["jobId"] for item in client.get("/api/jobs").json()]
        assert history == [full]


def test_preview_keeps_a_smaller_scenario_size(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path) as client:
        created = client.post("/api/generate", json={"scenario": _scenario(record_count=2), "preview": True})
        job = client.get(f"/api/jobs/{created.json()['jobId']}").json()
        assert job["scenario"]["recordCount"] == 2


def test_validation_distinguishes_executable_checks_from_text_guidance(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path) as client:
        response = client.post("/api/validate", json={"scenario": _scenario()})
        assert response.status_code == 200
        assert response.json()["executable_checks_count"] == 0
        assert response.json()["guidance_rules_count"] == 1


def test_validation_ties_each_problem_to_an_editor_tab(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path) as client:
        clean = client.post("/api/validate", json={"scenario": _scenario()}).json()
        assert clean["problems"] == []

        few = _scenario(record_count=3)
        few["workflow"] = ["Parent"]
        tabs = {(p["tab"], p["severity"]) for p in client.post("/api/validate", json={"scenario": few}).json()["problems"]}
        assert tabs == {("overview", "warning"), ("workflow", "warning")}

        bad_path = _scenario(paths=[{"name": "odd", "steps": ["Child", "Parent"], "weight": 1, "overrides": {}}])
        body = client.post("/api/validate", json={"scenario": bad_path}).json()
        assert body["valid"] is False
        assert [(p["tab"], p["severity"]) for p in body["problems"]] == [("workflow", "error")]
        assert "workflow order" in body["problems"][0]["message"]

        bad_check = _scenario()
        bad_check["checks"] = [{"name": "names", "kind": "allowed_values", "table": "Parent", "field": "nickname", "values": ["a"]}]
        body = client.post("/api/validate", json={"scenario": bad_check}).json()
        assert [p["tab"] for p in body["problems"]] == ["evaluations"]

        bad_schema = _scenario()
        bad_schema["schemas"]["Child"]["__foreign_keys__"] = {"parent_id": "Parent.missing_id"}
        body = client.post("/api/validate", json={"scenario": bad_schema}).json()
        assert body["problems"] and {p["tab"] for p in body["problems"]} == {"schema"}

        renamed = _scenario()
        renamed["workflow"] = ["Parent", "Kid"]
        renamed["rowsPerInstance"] = {"Kid": {"min": 1, "max": 3}}
        body = client.post("/api/validate", json={"scenario": renamed}).json()
        assert body["valid"] is False
        assert [p["message"] for p in body["problems"]] == [
            "Step 'Kid' isn't one of your tables. Rename it to a table from Schema, or remove it."
        ]

        clash = _scenario()
        clash["checks"] = [
            {"name": "a", "kind": "allowed_values", "table": "Parent", "field": "name", "values": ["x"]},
            {"name": "b", "kind": "allowed_values", "table": "Parent", "field": "name", "values": ["y"]},
        ]
        body = client.post("/api/validate", json={"scenario": clash}).json()
        assert body["valid"] is True
        assert [(p["tab"], p["severity"]) for p in body["problems"]] == [("evaluations", "warning")]


def test_generation_estimate_counts_only_unconstrained_fields(monkeypatch, tmp_path):
    paths = [
        {
            "name": "complete",
            "steps": ["Parent", "Child"],
            "weight": 0.5,
            "overrides": {},
        },
        {
            "name": "failure",
            "steps": ["Parent"],
            "weight": 0.5,
            "overrides": {},
        },
    ]
    with _client(monkeypatch, tmp_path) as client:
        monkeypatch.setattr(
            generation,
            "resolve_provider",
            lambda _db, _user_id: {
                "id": "openai",
                "name": "OpenAI",
                "model": "gpt-4o-mini",
                "agent_model": "openai:gpt-4o-mini",
                "key": "test-only",
                "base_url": None,
            },
        )
        response = client.post(
            "/api/estimate",
            json={"scenario": _scenario(record_count=8, paths=paths)},
        )

        assert response.status_code == 200
        estimate = response.json()
        assert estimate["provider"] == "OpenAI"
        # Two tables of 8 rows, one request each, plus the parent row in each child row's context.
        assert estimate["estimatedInputTokens"] == 642
        assert estimate["estimatedOutputTokens"] == 192


def test_generation_returns_actionable_error_when_database_is_unavailable(
    monkeypatch, tmp_path
):
    class FailingSession:
        def get(self, *args):
            raise SQLAlchemyError("database unavailable")

        def add(self, _record):
            return None

        def commit(self):
            raise SQLAlchemyError("database unavailable")

        def rollback(self):
            return None

    def failing_db():
        yield FailingSession()

    with _client(monkeypatch, tmp_path) as client:
        app.dependency_overrides[generation.get_db] = failing_db
        response = client.post("/api/generate", json={"scenario": _scenario()})
        assert response.status_code == 503
        assert response.json()["detail"] == (
            "The generation database is unavailable. Restart the backend or check DATABASE_URL."
        )
        app.dependency_overrides.clear()


def test_completed_job_without_files_returns_404(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path) as client:
        with database.SessionLocal() as session:
            session.add(
                JobRecord(
                    id="missing-files",
                    status="complete",
                    progress=100,
                    current_stage="Complete",
                    scenario=_scenario(),
                    user_id=_TEST_USER.id,
                )
            )
            session.commit()

        response = client.get("/api/download/missing-files")
        assert response.status_code == 404
        assert response.json()["detail"] == "Generated dataset files are unavailable"


def test_incomplete_job_can_be_polled_but_not_downloaded(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path) as client:
        with database.SessionLocal() as session:
            session.add(
                JobRecord(
                    id="still-running",
                    status="generating",
                    progress=55,
                    current_stage="Generating records",
                    scenario=_scenario(),
                    user_id=_TEST_USER.id,
                )
            )
            session.commit()

        status = client.get("/api/status/still-running")
        assert status.status_code == 200
        assert status.json()["status"] == "generating"

        download = client.get("/api/download/still-running")
        assert download.status_code == 409


def test_invalid_path_returns_actionable_estimate_and_validation_errors(monkeypatch, tmp_path):
    scenario = _scenario(paths=[{"name": "holiday", "steps": ["Child"], "weight": 1}])
    expected = "Scenario path 'holiday' includes 'Child' without required parent step 'Parent'."
    with _client(monkeypatch, tmp_path) as client:
        estimate = client.post("/api/estimate", json={"scenario": scenario})
        assert estimate.status_code == 422
        assert estimate.json()["detail"] == expected

        validation = client.post("/api/validate", json={"scenario": scenario})
        assert validation.status_code == 200
        assert validation.json()["valid"] is False
        assert validation.json()["schema_errors"] == [f"Scenario workflow: {expected}"]


def test_deleting_saved_scenario_preserves_generated_dataset(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path) as client:
        saved = client.post("/api/scenarios", json=_scenario())
        assert saved.status_code == 201
        scenario_id = saved.json()["id"]
        job = client.post("/api/generate", json={"scenario": _scenario(), "scenarioId": scenario_id})
        assert job.status_code == 200
        job_id = job.json()["jobId"]

        deleted = client.delete(f"/api/scenarios/{scenario_id}")
        assert deleted.status_code == 204
        assert client.get(f"/api/scenarios/{scenario_id}").status_code == 404
        assert all(item["id"] != scenario_id for item in client.get("/api/scenarios").json())
        assert client.get(f"/api/status/{job_id}").json()["status"] == "complete"
        assert client.get(f"/api/download/{job_id}").status_code == 200


def test_deleting_chat_removes_its_draft_and_preserves_saved_scenario(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path) as client:
        saved = client.post("/api/scenarios", json=_scenario())
        scenario_id = saved.json()["id"]
        conversation = client.post("/api/conversations", json={"title": "Insurance claims chat"})
        assert conversation.status_code == 201
        conversation_id = conversation.json()["id"]
        updated = client.put(f"/api/conversations/{conversation_id}", json={
            "messages": [{"id": "reply", "role": "assistant", "parts": [{"type": "text", "text": "A draft"}]}],
            "scenarioDraft": _scenario(),
        })
        assert updated.status_code == 200

        deleted = client.delete(f"/api/conversations/{conversation_id}")
        assert deleted.status_code == 204
        assert client.get(f"/api/conversations/{conversation_id}").status_code == 404
        assert all(item["id"] != conversation_id for item in client.get("/api/conversations").json())
        assert client.get(f"/api/scenarios/{scenario_id}").status_code == 200


def test_chat_keeps_its_attached_database_tables(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path) as client:
        chat = client.post("/api/conversations", json={"title": "Orders"}).json()
        source = {"name": "syda_test", "schemas": {"orders": {"id": {"type": "integer", "primary_key": True}}}}
        assert client.put(f"/api/conversations/{chat['id']}", json={"schemaSource": source}).status_code == 200
        assert client.get(f"/api/conversations/{chat['id']}").json()["schemaSource"] == source
        # Saving other changes keeps the tables; null detaches them.
        client.put(f"/api/conversations/{chat['id']}", json={"title": "Orders 2"})
        assert client.get(f"/api/conversations/{chat['id']}").json()["schemaSource"] == source
        client.put(f"/api/conversations/{chat['id']}", json={"schemaSource": None})
        assert client.get(f"/api/conversations/{chat['id']}").json()["schemaSource"] is None
        too_many = {"name": "big", "schemas": {f"t{i}": {} for i in range(201)}}
        assert client.put(f"/api/conversations/{chat['id']}", json={"schemaSource": too_many}).status_code == 422


def test_cancel_generation_job(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path) as client:
        # Do not run synchronously, leave in queued state
        monkeypatch.setattr(generation, "publish_job", lambda job_id, **kw: True)
        job = client.post("/api/generate", json={"scenario": _scenario()})
        assert job.status_code == 200
        job_id = job.json()["jobId"]

        cancel_resp = client.post(f"/api/jobs/{job_id}/cancel")
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["status"] == "cancelled"

        status = client.get(f"/api/jobs/{job_id}").json()
        assert status["status"] == "cancelled"
        assert "cancelled" in status["currentStage"].lower()

        # Cannot cancel an already cancelled job
        repeat = client.post(f"/api/jobs/{job_id}/cancel")
        assert repeat.status_code == 400


def _document_scenario(output: str = "html", name: str = "Note", source: str = "<p>{{ name }}</p>") -> dict:
    scenario = _scenario(record_count=3)
    scenario["workflow"].append(name)
    scenario["schemas"][name] = {
        "__template__": True,
        "__template_source__": source,
        "__output_file_type__": output,
        "__foreign_keys__": {"parent_id": "Parent.parent_id", "name": "Parent.name"},
        "note_id": {"type": "integer", "constraints": {"primary_key": True}},
        "parent_id": "foreign_key",
        "name": "text",
    }
    return scenario


def test_linked_documents_are_generated_previewed_and_downloaded(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path) as client:
        job_id = client.post("/api/generate", json={"scenario": _document_scenario()}).json()["jobId"]
        assert client.get(f"/api/status/{job_id}").json()["status"] == "complete"

        documents = client.get(f"/api/preview/{job_id}").json()["documents"]
        assert [doc["name"] for doc in documents] == ["document_1.html", "document_2.html", "document_3.html"]
        parent_names = {row["name"] for row in client.get(f"/api/preview/{job_id}").json()["tables"]["parent"]["rows"]}

        inline = client.get(documents[0]["url"])
        assert inline.status_code == 200
        assert inline.headers["content-security-policy"] == "sandbox; frame-ancestors 'self'"
        assert inline.headers["content-disposition"].startswith("inline")
        assert any(name in inline.text for name in parent_names)  # linked to its parent row
        assert client.get(documents[0]["url"] + "?download=true").headers["content-disposition"].startswith("attachment")
        assert client.get(f"/api/documents/{job_id}/..").status_code == 404
        assert client.get(f"/api/documents/{job_id}/Note/..%2F..%2Fjob.db").status_code == 404

        for format in ("csv", "json"):
            with zipfile.ZipFile(io.BytesIO(client.get(f"/api/download/{job_id}?format={format}").content)) as archive:
                assert "Note/document_3.html" in archive.namelist()

        other = User(id=uuid.uuid4(), email="other@example.com", hashed_password="x",
                     is_active=True, is_superuser=False, is_verified=True)
        app.dependency_overrides[require_authenticated] = lambda: other
        assert client.get(documents[0]["url"]).status_code == 404
        assert client.get(f"/api/preview/{job_id}").status_code == 404


def test_templates_stay_sandboxed_and_failures_are_explained(monkeypatch, tmp_path):
    escape = "<p>{{ name }}</p><p>{{ name.__class__.__mro__ }}</p>"
    with _client(monkeypatch, tmp_path) as client:
        job_id = client.post("/api/generate", json={"scenario": _document_scenario(source=escape)}).json()["jobId"]
        status = client.get(f"/api/status/{job_id}").json()
        assert status["status"] == "failed"
        assert status["currentStage"] == (
            "The Note template could not fill document 1: access to attribute '__class__' of 'str' object is unsafe."
        )
        assert client.get(f"/api/preview/{job_id}").status_code == 409

        # A placeholder with no field is refused before the run starts, in plain words.
        missing = client.post("/api/generate", json={"scenario": _document_scenario(source="<p>{{ total }}</p>")})
        assert missing.status_code == 422
        assert missing.json()["detail"] == "The Note template uses {{ total }} but the table has no 'total' field."
        broken = client.post("/api/generate", json={"scenario": _document_scenario(source="<p>{{ name </p>")})
        assert broken.status_code == 422
        assert broken.json()["detail"].startswith("The Note template has a template syntax error on line 1")


def test_documents_can_copy_dates_and_grandparent_fields(monkeypatch, tmp_path):
    """An invoice per order that copies the order's date and the customer's name.

    The copied order_date used to be taken as the invoice step's own timestamp,
    which equals the order's, so integrity validation failed every run.
    """
    scenario = {
        "title": "Store invoices", "description": "Customers, orders and an invoice per order",
        "recordCount": 4, "secondaryMetric": {"label": "Tables", "value": "3"},
        "workflow": ["Customer", "Order", "Invoice"], "rules": [],
        "schemas": {
            "Customer": {"customer_id": {"type": "integer", "constraints": {"primary_key": True}}, "name": "text", "created_at": "date"},
            "Order": {"order_id": {"type": "integer", "constraints": {"primary_key": True}}, "customer_id": "foreign_key",
                      "order_date": "date", "total_amount": {"type": "float", "constraints": {"min": 0}},
                      "__foreign_keys__": {"customer_id": "Customer.customer_id"}},
            "Invoice": {"__template__": True, "__output_file_type__": "html",
                        "__template_source__": "<p>{{ customer_name }}|{{ order_date }}|{{ total_amount }}</p>",
                        "order_id": "foreign_key", "customer_name": "text", "order_date": "date",
                        "total_amount": {"type": "float", "constraints": {"min": 0}},
                        "__foreign_keys__": {"order_id": "Order.order_id", "customer_name": "Customer.name",
                                             "order_date": "Order.order_date", "total_amount": "Order.total_amount"}},
        },
    }
    with _client(monkeypatch, tmp_path) as client:
        job_id = client.post("/api/generate", json={"scenario": scenario}).json()["jobId"]
        assert client.get(f"/api/status/{job_id}").json()["status"] == "complete"
        preview = client.get(f"/api/preview/{job_id}").json()
        assert len(preview["documents"]) == 4
        orders = {str(row["order_date"])[:10] for row in preview["tables"]["order"]["rows"]}
        customers = {row["name"] for row in preview["tables"]["customer"]["rows"]}
        name, date, _ = client.get(preview["documents"][0]["url"]).text.removeprefix("<p>").split("</p>")[0].split("|")
        assert name in customers and date[:10] in orders
        metrics = {m["key"]: m for m in client.get(f"/api/status/{job_id}").json()["stats"]["evaluationMetrics"]}
        assert metrics["document_completeness"]["value"] == "4/4 complete"
        assert metrics["document_data"]["value"] == "4/4 show their data"
        assert metrics["document_data"]["status"] == "pass"


def test_linked_pdf_documents_render_with_weasyprint(monkeypatch, tmp_path):
    try:
        import weasyprint  # noqa: F401
    except OSError:
        pytest.skip("WeasyPrint system libraries (pango) are not installed")
    with _client(monkeypatch, tmp_path) as client:
        job_id = client.post("/api/generate", json={"scenario": _document_scenario("pdf")}).json()["jobId"]
        documents = client.get(f"/api/preview/{job_id}").json()["documents"]
        assert [doc["name"] for doc in documents] == ["document_1.pdf", "document_2.pdf", "document_3.pdf"]
        pdf = client.get(documents[0]["url"])
        assert pdf.headers["content-type"] == "application/pdf"
        assert pdf.content.startswith(b"%PDF")


def test_document_table_names_and_outputs_are_validated(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path) as client:
        for scenario in (_document_scenario(name="../Note"), _document_scenario(output="docx")):
            assert client.post("/api/generate", json={"scenario": scenario}).status_code == 422


@pytest.mark.parametrize('format', ['csv', 'json'])
def test_zip_download_encodes_commas_quotes_and_unicode_in_title(monkeypatch, tmp_path, format):
    from urllib.parse import unquote
    title = 'Patient, Claim "résumé"'
    with _client(monkeypatch, tmp_path) as client:
        scenario = _scenario(record_count=2)
        scenario['title'] = title
        created = client.post('/api/generate', json={'scenario': scenario})
        job_id = created.json()['jobId']
        response = client.get(f'/api/download/{job_id}?format={format}')
        assert response.status_code == 200
        headers = response.headers.get_list('content-disposition')
        assert len(headers) == 1
        disposition = headers[0]
        assert disposition.startswith("attachment; filename*=utf-8''")
        assert ',' not in disposition and '"' not in disposition
        assert title.lower().replace(' ', '_') in unquote(disposition)
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            assert len(archive.namelist()) == 2
            assert all(name.endswith('.' + format) for name in archive.namelist())


def test_preview_pages_one_table_filtered_by_column_value(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path) as client:
        job_id = client.post("/api/generate", json={"scenario": _scenario()}).json()["jobId"]
        children = client.get(f"/api/preview/{job_id}?table=child&limit=100").json()["tables"]
        assert list(children) == ["child"]
        parent_id = str(children["child"]["rows"][0]["parent_id"])
        expected = [row for row in children["child"]["rows"] if str(row["parent_id"]) == parent_id]

        filtered = client.get(f"/api/preview/{job_id}", params={"table": "Child", "column": "parent_id", "value": parent_id, "limit": 1})
        assert filtered.status_code == 200
        table = filtered.json()["tables"]["child"]
        assert table["rowCount"] == len(expected)
        assert [str(row["parent_id"]) for row in table["rows"]] == [parent_id]

        assert client.get(f"/api/preview/{job_id}?table=Missing").status_code == 404
        assert client.get(f"/api/preview/{job_id}", params={"table": "Child", "column": "nope", "value": "1"}).status_code == 400

        other = User(id=uuid.uuid4(), email="other@example.com", hashed_password="x", is_active=True, is_superuser=False, is_verified=True)
        app.dependency_overrides[require_authenticated] = lambda: other
        assert client.get(f"/api/preview/{job_id}?table=Child").status_code == 404


def _claims_demo(count: int, amount: int) -> dict:
    return {
        "title": "Synthetic claims outcomes",
        "description": "Track paid, denied, and in-review claims.",
        "recordCount": count,
        "secondaryMetric": {"label": "Paths", "value": "3"},
        "workflow": ["Patient", "Claim", "Payment"],
        "rules": ["Paid claims have a positive payment."],
        "schemas": {
            "Patient": {
                "patient_id": {"type": "integer", "primary_key": True},
                "age": {"type": "integer", "min": 40, "max": 40},
            },
            "Claim": {
                "claim_id": {"type": "integer", "primary_key": True},
                "patient_id": "foreign_key",
                "__foreign_keys__": {"patient_id": "Patient.patient_id"},
                "submitted_on": "date",
                "status": {"type": "text", "enum": ["paid", "denied", "review"]},
            },
            "Payment": {
                "payment_id": {"type": "integer", "primary_key": True},
                "claim_id": "foreign_key",
                "__foreign_keys__": {"claim_id": "Claim.claim_id"},
                "paid_on": "date",
                "amount": {"type": "integer", "min": 1},
            },
        },
        "paths": [
            {"name": "paid", "steps": ["Patient", "Claim", "Payment"],
             "weight": 2, "overrides": {"Claim": {"status": "paid"}, "Payment": {"amount": amount}}},
            {"name": "denied", "steps": ["Patient", "Claim"],
             "weight": 1, "overrides": {"Claim": {"status": "denied"}}},
            {"name": "review", "steps": ["Patient", "Claim"],
             "weight": 1, "overrides": {"Claim": {"status": "review"}}},
        ],
        "checks": [
            {"name": "pay_after_submission", "kind": "temporal_order",
             "before": "Claim.submitted_on", "after": "Payment.paid_on"},
            {"name": "payment_is_positive", "kind": "semantic_invariant",
             "table": "Payment", "expression": "amount > 0"},
        ],
    }


@pytest.mark.parametrize(
    "count, amount, expected, missing_paths",
    # The reference sample has only "age", too little to tell a copied patient, so privacy stays
    # unchecked and a clean run is "partial". Missing paths (coverage must pass) mark the run Failed.
    [(12, 100, "partial", set()), (12, 0, "refused", set()), (1, 100, "fail", {"denied", "review"})],
)
def test_claims_evaluation_reports_integrate_all_metrics(
    monkeypatch, tmp_path, count, amount, expected, missing_paths,
):
    from test_scenario_agent_mocked import _fake_llm, _ScenarioToolTestModel

    # Keep provider output deterministic while exercising the actual draft tool.
    draft = _claims_demo(count, 100)
    patch = {**draft, "schemas": json.dumps(draft["schemas"])}
    _fake_llm(monkeypatch, _ScenarioToolTestModel(
        tool_name="create_scenario_draft", tool_args=patch, final_message="Drafted the three claims outcomes.",
    ))
    monkeypatch.setattr(agent, "resolve_provider", lambda *_: {
        "id": "gemini", "model": "test", "agent_model": "google:test", "key": "test",
    })
    reference = {"Patient": [{"age": 40}, {"age": 40}, {"age": 40}]}

    with _client(monkeypatch, tmp_path) as client:
        compiled = client.post("/api/agent/chat/complete", json={
            "prompt": f"Generate {count} synthetic healthcare claims with paid, denied and review paths.",
        })
        assert compiled.status_code == 200 and compiled.json()["scenario"], compiled.text
        scenario = compiled.json()["scenario"]
        saved = client.post("/api/scenarios", json=scenario)
        assert saved.status_code == 201
        scenario_id = saved.json()["id"]

        # Use the saved draft, with the same edit a demo operator can make in Studio.
        scenario["paths"][0]["overrides"]["Payment"]["amount"] = amount
        edited = client.put(f"/api/scenarios/{scenario_id}", json=scenario)
        assert edited.status_code == 200
        scenario = edited.json()["configuration"]
        validation = client.post("/api/validate", json={"scenario": scenario})
        if expected == "refused":
            # A value the plan sets itself must fit its column, like generated values: refused up front.
            assert validation.status_code == 200 and not validation.json()["valid"]
            assert validation.json()["schema_errors"] == [
                "Scenario workflow: Scenario path 'paid' sets 'Payment.amount' to a value that doesn't fit "
                "the column: 0 is below the minimum 1."
            ]
            return
        assert validation.status_code == 200 and validation.json()["valid"], validation.text
        estimate = client.post("/api/estimate", json={"scenario": scenario})
        assert estimate.status_code == 200
        assert estimate.json()["estimatedCostUsd"] == 0
        created = client.post("/api/generate", json={
            "scenario": scenario, "scenarioId": scenario_id, "referenceData": reference,
        })
        assert created.status_code == 200
        job_id = created.json()["jobId"]
        status = client.get(f"/api/status/{job_id}").json()
        report = client.get(f"/api/evaluation/{job_id}/report").json()
        html_report = client.get(f"/api/evaluation/{job_id}/report?format=html").text
        metrics = {metric["key"]: metric for metric in report["metrics"]}

        assert report["result"] == expected
        assert metrics["statistical_similarity"]["status"] == ("pass" if count > 1 else "not_evaluated")
        assert metrics["causal_consistency"]["status"] == "pass"
        assert {path["path"] for path in report["pathCoverage"] if path["status"] == "fail"} == missing_paths
        assert "Scenario path coverage" in html_report and "Statistical similarity details" in html_report
        assert metrics["privacy_leakage"]["value"] == "Nothing to compare"
        if expected == "partial":
            assert all(metric["status"] == "pass" for key, metric in metrics.items() if key != "privacy_leakage")
        # Files are always kept; missing paths (coverage must pass) mark the run Failed.
        assert status["status"] == "complete"
        assert status["currentStage"].startswith("Failed: Scenario coverage") == bool(missing_paths)
        assert client.get(f"/api/download/{job_id}?table=Claim&format=json").status_code == 200


def test_validation_accepts_sql_style_rules_and_rejects_unknown_fields(monkeypatch, tmp_path):
    scenario = _scenario()
    scenario["schemas"]["Parent"]["amount"] = "float"
    scenario["checks"] = [{
        "name": "amount_in_range", "kind": "semantic_invariant", "table": "Parent",
        "condition": "amount is not null", "assertion": "amount >= 5 and amount <= 80",
    }]
    with _client(monkeypatch, tmp_path) as client:
        assert client.post("/api/validate", json={"scenario": scenario}).json()["valid"] is True
        scenario["checks"][0]["assertion"] = "price >= 5"
        result = client.post("/api/validate", json={"scenario": scenario}).json()
        assert result["valid"] is False
        assert "names 'price', which isn't a field or table" in " ".join(result["schema_errors"])
        # Generation refuses it too, before any model call.
        refused = client.post("/api/generate", json={"scenario": scenario})
        assert refused.status_code == 422


def test_a_path_can_give_its_instances_a_different_row_count(monkeypatch, tmp_path):
    scenario = _scenario(record_count=11, paths=[
        {"name": "standard", "steps": ["Parent", "Child"], "weight": 10},
        {"name": "bulk", "steps": ["Parent", "Child"], "weight": 1, "rowsPerInstance": {"Child": {"min": 3}}},
    ])
    with _client(monkeypatch, tmp_path) as client:
        job_id = client.post("/api/generate", json={"scenario": scenario}).json()["jobId"]
        stats = client.get(f"/api/status/{job_id}").json()["stats"]
        assert stats["pathCounts"] == {"standard": 10, "bulk": 1}
        assert stats["tableRowCounts"] == {"Parent": 11, "Child": 13}


def test_chat_follows_editor_changes_to_the_scenario_it_saved(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path) as client:
        chat = client.post("/api/conversations", json={"title": "Orders"}).json()
        client.put(f"/api/conversations/{chat['id']}", json={"messages": [
            {"id": "u1", "role": "user", "parts": [{"type": "text", "text": "orders"}]},
            {"id": "a1", "role": "assistant", "parts": [{"type": "text", "text": "Done."}]},
        ]})
        # The chat saves its draft: the conversation now points at that scenario.
        saved = client.post(f"/api/scenarios?conversationId={chat['id']}", json=_scenario()).json()
        linked = client.get(f"/api/conversations/{chat['id']}").json()
        assert linked["scenarioId"] == saved["id"]
        version = linked["draftVersion"]

        # An edit in the scenario editor (no conversationId) flows back into the chat's draft.
        edited = {**_scenario(), "title": "Orders (edited in editor)"}
        client.put(f"/api/scenarios/{saved['id']}", json=edited)
        after = client.get(f"/api/conversations/{chat['id']}").json()
        assert after["scenarioDraft"]["title"] == "Orders (edited in editor)"
        assert after["draftVersion"] == version + 1

        # A run started from the editor shows up in the chat, under its latest reply.
        job_id = client.post("/api/generate", json={"scenario": edited, "scenarioId": saved["id"]}).json()["jobId"]
        runs = client.get(f"/api/conversations/{chat['id']}").json()["runs"]
        assert [(run["jobId"], run["messageId"]) for run in runs] == [(job_id, "a1")]

        # Linking someone else's (or a missing) chat is refused.
        assert client.post("/api/scenarios?conversationId=missing", json=_scenario()).status_code == 404


def test_retest_runs_new_checks_on_the_saved_files(monkeypatch, tmp_path):
    scenario = _scenario(record_count=3, paths=[{
        "name": "paid", "steps": ["Parent", "Child"], "weight": 1,
        "overrides": {"Parent": {"status": "paid", "amount": 25}},
    }])
    scenario["schemas"]["Parent"].update({"status": "text", "amount": "float"})
    with _client(monkeypatch, tmp_path) as client:
        job_id = client.post("/api/generate", json={"scenario": scenario}).json()["jobId"]
        original = client.get(f"/api/jobs/{job_id}").json()
        assert original["status"] == "complete"

        # The same tests again give the same results.
        same = client.post(f"/api/jobs/{job_id}/retest", json={"checks": [], "evaluations": {}})
        assert same.status_code == 200, same.text
        assert [(m["key"], m["status"], m["value"]) for m in same.json()["stats"]["evaluationMetrics"]] == \
            [(m["key"], m["status"], m["value"]) for m in original["stats"]["evaluationMetrics"]]
        assert same.json()["stats"]["retestedAt"]

        # A new must-pass check that the data breaks marks the run Failed; the files stay.
        strict = {"name": "big_payment", "kind": "custom_rule", "table": "Parent", "expression": "amount > 100"}
        failed = client.post(f"/api/jobs/{job_id}/retest", json={
            "checks": [strict], "evaluations": {"check:big_payment": {"mustPass": True, "description": "Payments are over 100"}},
        }).json()
        assert failed["currentStage"] == "Failed: check big_payment must pass; files kept, review the evaluation report"
        assert failed["filesAvailable"] is True
        assert failed["scenario"]["checks"][0]["expression"] == "amount > 100"
        rules = next(m for m in failed["stats"]["evaluationMetrics"] if m["key"] == "declared_rules")
        assert rules["status"] == "fail" and rules["mustPass"] is True
        assert client.get(f"/api/download/{job_id}").status_code == 200

        bad = client.post(f"/api/jobs/{job_id}/retest", json={"checks": [{**strict, "expression": "shoe_size > 1"}]})
        assert bad.status_code == 422
        assert client.post("/api/jobs/missing/retest", json={}).status_code == 404


def test_document_checks_spot_blanks_and_missing_values(tmp_path):
    from app.evaluation.documents import evaluate_documents

    schemas = {"Letter": {"__template__": True, "__template_source__": "<p>{{ name }} owes {{ amount }} on {{ due }}</p>",
                          "name": "text", "amount": "float", "due": "date"}}
    rows = pd.DataFrame([
        {"name": "Asha Rao", "amount": 1234.5, "due": "2026-03-05"},
        {"name": "Ben Ola", "amount": 20.0, "due": "2026-04-01"},
        {"name": "Cy Lee", "amount": 7.0, "due": "2026-05-01"},
    ])
    folder = tmp_path / "Letter"
    folder.mkdir()
    (folder / "document_1.html").write_text("<p>Asha Rao owes 1,234.50 on March 5, 2026</p>")
    (folder / "document_2.html").write_text("<p>Ben Ola owes None on 2026-04-01</p>")
    (folder / "document_3.html").write_text("<p>Someone else owes {{ amount }}</p>")
    result = evaluate_documents(tmp_path, {"Letter": rows}, schemas)
    assert (result["checked"], result["incomplete"], result["data_checked"], result["missing_data"]) == (3, 2, 3, 2)
    errors = [p["error"] for p in result["problems"]]
    assert 'Letter document 2: it prints a missing value as "None".' in errors
    assert "Letter document 3: it has unfilled template placeholders." in errors
    assert any(e.startswith("Letter document 3 doesn't show name (Cy Lee)") for e in errors)
    assert evaluate_documents(tmp_path, {}, {"Plain": {"id": "integer"}}) is None


def test_a_value_wrapped_at_its_hyphen_still_counts_as_shown(tmp_path):
    """PDF text keeps line breaks: "paid by ALPHA-\nORD-1" still shows ALPHA-ORD-1."""
    from app.evaluation.documents import evaluate_documents

    schemas = {"Receipt": {"__template__": True, "__template_source__": "<p>Paid by {{ method }}</p>", "method": "text"}}
    rows = pd.DataFrame([{"method": "ALPHA-ORD-1"}, {"method": "BETA-ORD-2"}])
    folder = tmp_path / "Receipt"
    folder.mkdir()
    (folder / "document_1.html").write_text("<p>Total paid: 293.68 by ALPHA-\nORD-1</p>")
    (folder / "document_2.html").write_text("<p>Total paid: 10.00 by BETA- ORD-3</p><p>ORD-2</p>")
    result = evaluate_documents(tmp_path, {"Receipt": rows}, schemas)
    assert result["missing_data"] == 1
    assert [p["row"] for p in result["problems"]] == ["document_2"]


def test_try_checks_reports_how_a_run_does_without_saving(monkeypatch, tmp_path):
    scenario = _scenario(record_count=3, paths=[{
        "name": "paid", "steps": ["Parent", "Child"], "weight": 1, "overrides": {"Parent": {"amount": 25}},
    }])
    scenario["schemas"]["Parent"]["amount"] = "float"
    with _client(monkeypatch, tmp_path) as client:
        job_id = client.post("/api/generate", json={"scenario": scenario}).json()["jobId"]
        before = client.get(f"/api/jobs/{job_id}").json()
        tried = client.post(f"/api/jobs/{job_id}/try-checks", json={"checks": [
            {"name": "big", "kind": "custom_rule", "table": "Parent", "expression": "amount > 100"},
            {"name": "small", "kind": "custom_rule", "table": "Parent", "expression": "amount < 100"},
        ]})
        assert tried.status_code == 200, tried.text
        assert [(c["name"], c["tested"], c["failing"]) for c in tried.json()["checks"]] == [("big", 3, 3), ("small", 3, 0)]
        assert len(tried.json()["checks"][0]["examples"]) == 3
        assert client.get(f"/api/jobs/{job_id}").json() == before
        assert client.post(f"/api/jobs/{job_id}/try-checks", json={"checks": [
            {"name": "bad", "kind": "custom_rule", "table": "Parent", "expression": "shoe > 1"}]}).status_code == 422


def test_run_list_leaves_out_flagged_rows_and_schemas(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path) as client:
        scenario = _scenario()
        scenario["checks"] = [{"name": "never", "kind": "semantic_invariant", "table": "Child", "expression": "False"}]
        job_id = client.post("/api/generate", json={"scenario": scenario}).json()["jobId"]
        job = client.get(f"/api/jobs/{job_id}").json()
        assert job["stats"]["violations"] and job["scenario"]["schemas"]

        listed = client.get("/api/jobs").json()[0]
        assert listed["jobId"] == job_id and listed["stats"]["violations"] == []
        assert "schemas" not in listed["scenario"] and listed["scenario"]["title"] == job["scenario"]["title"]
        assert listed["stats"]["flaggedRecords"] == job["stats"]["flaggedRecords"] > 0


def test_estimate_grows_with_instances_and_wide_contexts(monkeypatch, tmp_path):
    padding = {f"attribute_{index:02d}": "text" for index in range(60)}
    scenario = _scenario(record_count=20)
    scenario["schemas"] = {table: {**fields, **padding} for table, fields in scenario["schemas"].items()}
    with _client(monkeypatch, tmp_path) as client:
        monkeypatch.setattr(generation, "resolve_provider", lambda _db, _user_id: {
            "id": "openai", "name": "OpenAI", "model": "gpt-4o-mini", "agent_model": "openai:gpt-4o-mini",
            "key": "test-only", "base_url": None,
        })
        small = client.post("/api/estimate", json={"scenario": scenario}).json()
        scenario["recordCount"] = 200
        large = client.post("/api/estimate", json={"scenario": scenario}).json()
    # Ten times the rows: about ten times the requests and row contexts, not the same input.
    assert 8 * small["estimatedInputTokens"] < large["estimatedInputTokens"] < 12 * small["estimatedInputTokens"]
    assert large["estimatedOutputTokens"] == 10 * small["estimatedOutputTokens"]


def test_ready_made_catalog_and_big_run_warnings(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    catalog = client.get("/api/ready-made").json()["generators"]
    assert any(f["name"] == "us_address.city" for item in catalog for f in item["fields"])

    def validate(city):
        scenario = _scenario(record_count=5000)
        scenario["schemas"]["Parent"]["city"] = city
        return client.post("/api/validate", json={"scenario": scenario}).json()

    plain = validate("text")
    assert any("Parent.city" in p["message"] and "US address · City" in p["message"] for p in plain["problems"])
    chosen = validate({"type": "text", "generator": "us_address.city"})
    assert chosen["valid"] and not any("Parent.city" in p["message"] for p in chosen["problems"])
    wrong = validate({"type": "text", "generator": "us_address.town"})
    assert not wrong["valid"] and any("us_address.town" in p["message"] for p in wrong["problems"])
