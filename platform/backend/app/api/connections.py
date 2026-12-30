"""Authenticated saved profiles, schema inspection and direct dataset export.

A saved profile may keep its password, encrypted; it is never returned to the browser."""
import socket
import uuid
from typing import Literal, Optional, List
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, SecretStr
from sqlalchemy import create_engine, inspect
from sqlalchemy.engine import URL
from sqlalchemy.exc import DataError, IntegrityError, ProgrammingError, SQLAlchemyError
from sqlalchemy.orm import Session
from sqlalchemy.pool import NullPool
from sqlglot.errors import SqlglotError
from syda.db_schema_loader import DatabaseSchemaLoader, ValueTooLongError
from .auth import require_authenticated
from ..database import get_db
from ..models.entities import ConnectionProfile, JobRecord
from ..models.user import User
from ..job_queue import DATA_DIR, output_directory
from ..net_guard import AddressNotAllowed, HostUnresolvable, loopback_hint, vet_host
from ..provider_settings import decrypt_secret, encrypt_secret
from ..services.ddl_schema import schemas_from_ddl
from ..services.saved_tables import read_saved_table

router = APIRouter(prefix="/connections", tags=["Connections"], dependencies=[Depends(require_authenticated)])

Dialect = Literal["PostgreSQL", "MySQL", "Oracle", "SQL Server"]
MAX_TABLES = 200
TOO_MANY_TABLES = f"This schema has more than {MAX_TABLES} tables. Narrow it to the tables needed for this scenario."

class ConnectionFields(BaseModel):
    dialect: Dialect
    host: str = Field(min_length=1, max_length=255, pattern=r"^[a-zA-Z0-9._:\-]+$")
    port: int = Field(ge=1, le=65535)
    database: str = Field(min_length=1, max_length=128)
    username: str = Field(min_length=1, max_length=128)

class ConnectionRequest(ConnectionFields):
    password: SecretStr

class ConnectionProfileRequest(ConnectionFields):
    name: str = Field(min_length=1, max_length=120)
    # Given: test the connection with it, then save it encrypted. Omitted: keep the saved one.
    password: Optional[SecretStr] = None
    # Opt-in: also read the values of short-list columns (such as status or plan codes) when its tables are read.
    example_values: bool = Field(default=False, alias="exampleValues")

class ConnectionExportRequest(ConnectionRequest):
    # With a saved profile the password may be left empty: the saved one is used.
    password: SecretStr = SecretStr("")
    profile_id: Optional[uuid.UUID] = Field(default=None, alias="profileId")
    job_id: str = Field(alias="jobId")
    if_exists: Literal["append", "replace", "fail"] = Field(default="append", alias="ifExists")
    table_filter: Optional[List[str]] = Field(default=None, alias="tableFilter")
    # Write inside a transaction and roll it back: tests the database's rules, changes nothing.
    dry_run: bool = Field(default=False, alias="dryRun")

@router.get("/profiles")
def list_profiles(db: Session = Depends(get_db), user: User = Depends(require_authenticated)):
    rows = db.query(ConnectionProfile).filter(ConnectionProfile.user_id == user.id).order_by(ConnectionProfile.created_at).all()
    return [row.to_dict() for row in rows]

def _owned_profile(db: Session, user: User, profile_id: uuid.UUID) -> ConnectionProfile:
    row = db.get(ConnectionProfile, str(profile_id))
    if not row or row.user_id != user.id:
        raise HTTPException(404, "Connection not found")
    return row

def _saved_password(row: ConnectionProfile) -> SecretStr:
    if not row.encrypted_password:
        raise HTTPException(409, "This connection has no saved password. Open it on the Connections page, enter the password, and choose Test & save.")
    try:
        return SecretStr(decrypt_secret(row.encrypted_password))
    except RuntimeError:
        raise HTTPException(409, "The saved password can no longer be read. Open the connection on the Connections page and enter the password again.") from None

def _profile_request(row: ConnectionProfile, password: SecretStr) -> ConnectionRequest:
    return ConnectionRequest(dialect=row.dialect, host=row.host, port=row.port, database=row.database, username=row.username, password=password)

def _driver_missing(dialect: str) -> HTTPException:
    return HTTPException(503, f"The {dialect} driver is not installed on the server. Ask the administrator to install the matching database driver, then retry.")

def _count_tables(request: ConnectionRequest) -> int:
    """Connect read-only and count the tables, without reading their structure."""
    engine = None
    try:
        engine = connection_engine(request, read_only=True)
        return len(inspect(engine).get_table_names())
    except (ImportError, ModuleNotFoundError):
        raise _driver_missing(request.dialect) from None
    except SQLAlchemyError:
        # Driver exceptions can contain connection strings and credentials.
        raise HTTPException(400, "Could not connect. Check the host, port, database, username, password and network access, then retry." + loopback_hint(request.host)) from None
    finally:
        if engine is not None:
            engine.dispose()

@router.put("/profiles/{profile_id}")
def save_profile(profile_id: uuid.UUID, request: ConnectionProfileRequest, db: Session = Depends(get_db), user: User = Depends(require_authenticated)):
    """Test the connection (when there is a password to test with), then save it. Its tables are not read."""
    # ponytail: PUT upserts with a client-generated id, so one endpoint covers create and edit.
    row = db.get(ConnectionProfile, str(profile_id))
    if row and row.user_id != user.id:
        raise HTTPException(404, "Connection not found")
    password = request.password if request.password and request.password.get_secret_value() else None
    if password is None and row is not None and row.encrypted_password:
        password = _saved_password(row)
    fields = request.model_dump(exclude={"password", "example_values"})
    table_count = None
    if password is not None:
        table_count = _count_tables(ConnectionRequest(**fields, password=password))
    else:
        try:
            vet_host(request.host, request.port)
        except AddressNotAllowed as error:
            raise HTTPException(400, str(error)) from None
        except HostUnresolvable:
            pass  # A profile may name a host this server can't resolve yet; it is vetted again on use.
    if not row:
        row = ConnectionProfile(id=str(profile_id), user_id=user.id)
        db.add(row)
    for key, value in fields.items():
        setattr(row, key, value)
    row.example_values = request.example_values
    if password is not None:
        row.encrypted_password = encrypt_secret(password.get_secret_value())
    db.commit()
    return {**row.to_dict(), "tableCount": table_count}

@router.post("/profiles/{profile_id}/schema")
def profile_schema(profile_id: uuid.UUID, db: Session = Depends(get_db), user: User = Depends(require_authenticated)):
    """Read a saved connection's table structure with its saved password."""
    row = _owned_profile(db, user, profile_id)
    return {"name": row.name, **_read_schema(_profile_request(row, _saved_password(row)), example_values=row.example_values)}

@router.delete("/profiles/{profile_id}", status_code=204)
def delete_profile(profile_id: uuid.UUID, db: Session = Depends(get_db), user: User = Depends(require_authenticated)):
    deleted = db.query(ConnectionProfile).filter(ConnectionProfile.id == str(profile_id), ConnectionProfile.user_id == user.id).delete()
    db.commit()
    if not deleted:
        raise HTTPException(404, "Connection not found")

def _pinned_address(request: ConnectionRequest) -> str:
    """Vet the host and return the address to connect to, so DNS can't change it afterwards.

    A name can have several addresses (failover pairs, IPv4 and IPv6); use the
    first one that accepts a connection, as the database drivers would.
    """
    try:
        addresses = vet_host(request.host, request.port)
    except (AddressNotAllowed, HostUnresolvable) as error:
        raise HTTPException(400, str(error)) from None
    if len(addresses) == 1:
        return addresses[0]
    for address in addresses:
        try:
            socket.create_connection((address, request.port), timeout=3).close()
            return address
        except OSError:
            continue
    return addresses[0]  # none answered: let the driver report the error

def connection_engine(request: ConnectionRequest, read_only: bool = True):
    address = _pinned_address(request)
    driver = {"PostgreSQL": "postgresql+psycopg2", "MySQL": "mysql+pymysql", "Oracle": "oracle+oracledb", "SQL Server": "mssql+pymssql"}[request.dialect]
    options = {"Oracle": {"tcp_connect_timeout": 10}, "SQL Server": {"login_timeout": 10, "timeout": 15 if read_only else 60}}.get(request.dialect, {"connect_timeout": 10})
    if request.dialect == "PostgreSQL":
        timeout = 15000 if read_only else 60000
        options["options"] = f"-c statement_timeout={timeout}" + (" -c default_transaction_read_only=on" if read_only else "")
    if request.dialect == "MySQL":
        timeout = 15 if read_only else 60
        options.update(read_timeout=timeout, write_timeout=timeout)
    host = address
    if request.dialect == "PostgreSQL":
        # libpq connects to hostaddr and keeps host for TLS verification and auth.
        options["hostaddr"], host = address, request.host
    url = URL.create(driver, username=request.username, password=request.password.get_secret_value(), host=host, port=request.port, database=request.database if request.dialect != "Oracle" else None, query={"service_name": request.database} if request.dialect == "Oracle" else {})
    return create_engine(url, connect_args=options, poolclass=NullPool)

@router.post("/inspect")
def inspect_connection(request: ConnectionRequest):
    return _read_schema(request)

def _read_schema(request: ConnectionRequest, example_values: bool = False):
    """Structure, comments and approximate row counts; example values only when the connection opts in."""
    engine = None
    try:
        engine = connection_engine(request, read_only=True)
        names = inspect(engine).get_table_names()
        if len(names) > MAX_TABLES:
            raise HTTPException(422, TOO_MANY_TABLES + " Use a database account scoped to those tables.")
        schemas = DatabaseSchemaLoader(engine).load_schemas(names, row_counts=True, example_values=example_values)
        return {"schemas": schemas, "tableCount": len(schemas)}
    except (ImportError, ModuleNotFoundError):
        raise _driver_missing(request.dialect) from None
    except (SQLAlchemyError, pd.errors.DatabaseError):
        # Driver exceptions can contain connection strings and credentials.
        raise HTTPException(400, "Could not read the database schema. Check the host, port, database, credentials, network access, and schema permissions, then retry." + loopback_hint(request.host)) from None
    finally:
        if engine is not None:
            engine.dispose()

class DdlRequest(BaseModel):
    dialect: Dialect
    ddl: str = Field(min_length=1, max_length=2_000_000)

@router.post("/ddl")
def parse_ddl(request: DdlRequest):
    """Read table structure from a pasted DDL script: no network path to the database needed."""
    try:
        schemas = schemas_from_ddl(request.ddl, request.dialect)
    except SqlglotError:
        raise HTTPException(422, f"Could not read this script as {request.dialect} SQL. Check the database type and that the script is complete (no cut-off quotes).") from None
    if not schemas:
        raise HTTPException(422, f"No CREATE TABLE statements found. Paste table DDL and check that the database type ({request.dialect}) matches the script.")
    if len(schemas) > MAX_TABLES:
        raise HTTPException(422, TOO_MANY_TABLES)
    return {"schemas": schemas, "tableCount": len(schemas)}


EXPORT_FAILED = "Could not export dataset. Check target columns, constraints, and database permissions."
# What to do next, by PostgreSQL error code (SQLSTATE).
_PG_EXPORT_HINTS = {
    "42501": "The connection's database user needs INSERT on these tables, and DELETE to replace their rows.",
    "22001": "A generated value is longer than its column allows. Check that field's values in the scenario, or raise the column length.",
    "23502": "A required column got no value. Mark the field required in the scenario, or give the column a default.",
    "23505": "A row repeats a unique value. Choose Replace rows, or export into empty tables.",
    "23514": "A value breaks a CHECK rule on the table. Add the same rule to the scenario.",
    "428C9": "The database fills this column itself (GENERATED ALWAYS). Change it to GENERATED BY DEFAULT, or drop the field from the scenario.",
}


def export_failure_message(error: BaseException) -> str:
    """A safe, specific reason for a failed export.

    PostgreSQL's primary message names the table, column or constraint and
    carries no credentials or SQL; quoted values at its end are cut, and the
    detail line (which holds row values) is never shown. Other databases get a
    reason by error type only, since their messages can echo values and SQL.
    """
    import re
    # pandas wraps the SQLAlchemy error it hit: use the innermost database error.
    seen = 0
    while not isinstance(error, SQLAlchemyError) and (error.__cause__ or error.__context__) and seen < 5:
        error, seen = error.__cause__ or error.__context__, seen + 1
    orig = getattr(error, "orig", None)
    diag = getattr(orig, "diag", None)
    primary = (getattr(diag, "message_primary", None) or "").strip()
    code = getattr(orig, "pgcode", None) or getattr(diag, "sqlstate", None)
    if primary:
        reason = re.sub(r':\s*".*$', "", primary)[:240].rstrip(". ")
        if code == "23503":
            hint = ("Another table in the database still points at these rows. Add that table to the scenario, or use Append."
                    if "update or delete" in reason else "A row points at a parent row that isn't in the database.")
        else:
            hint = _PG_EXPORT_HINTS.get(code or "", "")
        return f"Could not export dataset. The database said: {reason}. {hint}".strip()
    if isinstance(error, IntegrityError):
        return "Could not export dataset. The database rejected a row: a unique key, foreign key, required column or CHECK rule failed."
    if isinstance(error, DataError):
        return "Could not export dataset. A value doesn't fit its column: too long, the wrong type, or out of range."
    if isinstance(error, ProgrammingError):
        return "Could not export dataset. The database refused a statement, often a missing permission or a missing column."
    return EXPORT_FAILED


def run_tables(job: JobRecord, table_filter: Optional[List[str]] = None) -> dict[str, pd.DataFrame]:
    """The run's tables as written to a database: run-only provenance columns dropped."""
    job_dir = output_directory(job, DATA_DIR)
    csv_files = sorted(job_dir.glob("*.csv")) if job_dir.exists() else []
    if not csv_files:
        raise HTTPException(404, "Generated dataset files are unavailable")
    data = {}
    schemas = (job.scenario or {}).get("schemas") or {}
    schema_names = {name.lower(): name for name in schemas}
    for csv_file in csv_files:
        table_name = schema_names.get(csv_file.stem.lower(), csv_file.stem)
        if table_filter and table_name.lower() not in [t.lower() for t in table_filter]:
            continue
        try:
            frame = read_saved_table(csv_file, schemas)
            declared_fields = schemas.get(table_name, {})
            # Provenance belongs to the run, not the destination schema.
            internal_columns = [name for name in ("scenario_instance_id", "scenario_path")
                                if name not in declared_fields]
            data[table_name] = frame.drop(columns=internal_columns, errors="ignore")
        except Exception as e:
            from ..user_errors import unexpected
            raise HTTPException(500, unexpected(f"reading the {table_name} table of this run", e)) from None
    if not data:
        raise HTTPException(422, "No matching tables found to export")
    return data


def write_run(target: ConnectionRequest, data: dict[str, pd.DataFrame], if_exists: str, dry_run: bool) -> dict:
    """Write (or, with dry_run, test-write and roll back) a run's tables. Errors become safe HTTP errors."""
    engine = None
    try:
        engine = connection_engine(target, read_only=False)
        written = DatabaseSchemaLoader(engine).write_to_database(data, if_exists=if_exists, dry_run=dry_run) or {}
        tables = written.get("tables") or list(data.keys())
        return {
            "ok": True,
            "dryRun": dry_run,
            "tablesExported": tables,
            "totalRows": written.get("rows", sum(len(df) for df in data.values())),
            "notTested": written.get("not_tested", []),
        }
    except (ImportError, ModuleNotFoundError):
        raise _driver_missing(target.dialect) from None
    except (SQLAlchemyError, pd.errors.DatabaseError) as error:
        # Driver errors can echo credentials, SQL statements, and row values:
        # only the safe parts reach the user.
        raise HTTPException(400, export_failure_message(error)) from None
    except ValueTooLongError as error:
        # Found before writing: name the column and show the value, so the fix is clear.
        raise HTTPException(400, f"Could not export dataset. {error}. Fix that field's values in the scenario, or raise the column length.") from None
    except ValueError as error:
        # Preserve the connection export API's conflict response for target mismatches.
        raise HTTPException(409, str(error)) from None
    finally:
        if engine is not None:
            engine.dispose()


def saved_target(db: Session, user: User, profile_id: uuid.UUID) -> ConnectionRequest:
    """A saved connection with its saved password, ready to connect."""
    row = _owned_profile(db, user, profile_id)
    return _profile_request(row, _saved_password(row))


@router.post("/export")
def export_connection(
    request: ConnectionExportRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_authenticated),
):
    job = db.query(JobRecord).filter(JobRecord.id == request.job_id, JobRecord.user_id == user.id).first()
    if not job:
        raise HTTPException(404, "Job not found")
    if job.status != "complete":
        raise HTTPException(409, "Dataset generation is not complete yet")
    data = run_tables(job, request.table_filter)

    target: ConnectionRequest = request
    if not request.password.get_secret_value():
        if request.profile_id is None:
            raise HTTPException(422, "Enter the database password.")
        row = _owned_profile(db, user, request.profile_id)
        if (row.dialect, row.host, row.port, row.database, row.username) != (request.dialect, request.host, request.port, request.database, request.username):
            raise HTTPException(409, "This connection changed. Reload the page and try again.")
        target = _profile_request(row, _saved_password(row))

    return {"jobId": request.job_id, **write_run(target, data, request.if_exists, request.dry_run)}
