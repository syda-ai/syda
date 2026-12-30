import unittest
import pytest
from unittest.mock import patch
from sqlalchemy import create_engine, event
from sqlalchemy.exc import OperationalError
from fastapi import HTTPException
from app.api import connections as c

class ConnectionTests(unittest.TestCase):
 def request(self):
  return c.ConnectionRequest(dialect='PostgreSQL',host='localhost',port=5432,database='sample',username='user',password='secret-value')
 def test_schema_only_preserves_keys(self):
  engine=create_engine('sqlite://')
  with engine.begin() as db:
   db.exec_driver_sql('CREATE TABLE patients (id INTEGER PRIMARY KEY, name TEXT NOT NULL)')
   db.exec_driver_sql('CREATE TABLE diagnoses (id INTEGER PRIMARY KEY, patient_id INTEGER REFERENCES patients(id))')
   db.exec_driver_sql("INSERT INTO patients VALUES (1, 'private-patient-name')")
  statements=[]
  event.listen(engine,'before_cursor_execute',lambda conn,cursor,statement,params,ctx,many:statements.append(statement))
  with patch.object(c,'connection_engine',return_value=engine): result=c.inspect_connection(self.request())
  self.assertEqual(result['tableCount'],2)
  self.assertTrue(result['schemas']['patients']['id']['primary_key'])
  self.assertEqual(result['schemas']['diagnoses']['patient_id']['references']['schema'],'patients')
  self.assertNotIn('private-patient-name',str(result))
  self.assertFalse(any('SELECT * FROM patients' in s for s in statements))
 def test_example_values_only_when_allowed_and_never_personal(self):
  import tempfile, os
  folder=tempfile.mkdtemp()
  # A file database: reading the schema disposes the engine, which would empty an in-memory one.
  engine=create_engine('sqlite:///'+os.path.join(folder,'claims.db'))
  with engine.begin() as db:
   db.exec_driver_sql("CREATE TABLE claims (id INTEGER PRIMARY KEY, status_code VARCHAR(4), patient_name TEXT)")
   for i in range(12):
    db.exec_driver_sql(f"INSERT INTO claims VALUES ({i}, '{['APPR','DENY','PEND'][i%3]}', 'private-patient-{i}')")
  with patch.object(c,'connection_engine',return_value=engine):
   plain=c.inspect_connection(self.request())
   allowed=c._read_schema(self.request(),example_values=True)
  self.assertNotIn('APPR',str(plain))
  self.assertIn('APPR',allowed['schemas']['claims']['status_code']['description'])
  self.assertEqual(allowed['schemas']['claims']['status_code']['max_length'],4)
  self.assertNotIn('private-patient',str(allowed))

 def test_driver_error_is_actionable(self):
  with patch.object(c,'connection_engine',side_effect=ModuleNotFoundError('driver')):
   with self.assertRaises(HTTPException) as caught:c.inspect_connection(self.request())
  self.assertEqual(caught.exception.status_code,503)
 def test_credentials_redacted_on_failure_and_engine_disposed(self):
  engine=create_engine('sqlite://')
  with patch.object(c,'connection_engine',return_value=engine),patch.object(c,'inspect',side_effect=OperationalError('secret-value',{},Exception('private'))),patch.object(engine,'dispose') as dispose:
   with self.assertRaises(HTTPException) as caught:c.inspect_connection(self.request())
   dispose.assert_called_once()
  self.assertNotIn('secret-value',str(caught.exception.detail))
 def test_url_escapes_password_and_has_timeout(self):
  with patch.object(c,'create_engine') as create:
   c.connection_engine(self.request())
  self.assertEqual(create.call_args.args[0].password,'secret-value')
  self.assertEqual(create.call_args.kwargs['connect_args']['connect_timeout'],10)

 def test_export_connection_writes_to_database(self):
  import tempfile
  from pathlib import Path
  import pandas as pd
  from unittest.mock import MagicMock
  from app.models.entities import JobRecord

  db = MagicMock()
  user = MagicMock()
  user.id = "user-123"

  job = JobRecord(
   id="job-123",
   user_id=user.id,
   status="complete",
   scenario={"title": "Test"},
  )
  db.query.return_value.filter.return_value.first.return_value = job

  with tempfile.TemporaryDirectory() as tmpdir:
   job_dir = Path(tmpdir) / "job-123"
   job_dir.mkdir(parents=True)
   pd.DataFrame({"id": [1, 2], "name": ["A", "B"]}).to_csv(job_dir / "users.csv", index=False)

   db_file = Path(tmpdir) / "target.db"
   target_engine = create_engine(f"sqlite:///{db_file}")
   with patch.object(c, "DATA_DIR", Path(tmpdir)), patch.object(c, "connection_engine", return_value=target_engine):
    req = c.ConnectionExportRequest(
     dialect="PostgreSQL",
     host="localhost",
     port=5432,
     database="test",
     username="user",
     password="secret-value",
     jobId="job-123",
    )
    res = c.export_connection(req, db=db, user=user)
    self.assertTrue(res["ok"])
    self.assertEqual(res["totalRows"], 2)
    self.assertIn("users", res["tablesExported"])

    # Verify table exists in target database
    written = pd.read_sql("SELECT * FROM users", target_engine)
    self.assertEqual(len(written), 2)

    with self.assertRaises(HTTPException) as caught:
     c.export_connection(req.model_copy(update={"if_exists": "fail"}), db=db, user=user)
    self.assertEqual(caught.exception.status_code, 409)

class ConnectionProfileTests(unittest.TestCase):
 def test_profiles_are_saved_per_user_without_password(self):
  import uuid
  from types import SimpleNamespace
  from sqlalchemy.orm import Session
  from sqlalchemy.pool import StaticPool
  from app.database import Base
  import app.models.user  # noqa: F401 registers the user table for the FK
  engine=create_engine('sqlite://',poolclass=StaticPool,connect_args={'check_same_thread':False})
  Base.metadata.create_all(engine)
  alice,bob=SimpleNamespace(id=uuid.uuid4()),SimpleNamespace(id=uuid.uuid4())
  pid=uuid.uuid4()
  body=c.ConnectionProfileRequest(name='Prod',dialect='MySQL',host='db.internal',port=3306,database='shop',username='reader')
  with Session(engine) as db:
   c.save_profile(pid,body,db=db,user=alice)
   c.save_profile(pid,body.model_copy(update={'name':'Renamed'}),db=db,user=alice)
   self.assertEqual([p['name'] for p in c.list_profiles(db=db,user=alice)],['Renamed'])
   self.assertEqual(c.list_profiles(db=db,user=bob),[])
   for call in (lambda:c.save_profile(pid,body,db=db,user=bob),lambda:c.delete_profile(pid,db=db,user=bob)):
    with self.assertRaises(HTTPException) as caught:call()
    self.assertEqual(caught.exception.status_code,404)
   self.assertNotIn('password',c.list_profiles(db=db,user=alice)[0])
   c.delete_profile(pid,db=db,user=alice)
   self.assertEqual(c.list_profiles(db=db,user=alice),[])

 def _db(self):
  from sqlalchemy.orm import Session
  from sqlalchemy.pool import StaticPool
  from app.database import Base
  import app.models.user  # noqa: F401 registers the user table for the FK
  engine=create_engine('sqlite://',poolclass=StaticPool,connect_args={'check_same_thread':False})
  Base.metadata.create_all(engine)
  return Session(engine)

 def test_test_and_save_keeps_password_encrypted_and_reads_no_tables(self):
  import uuid
  from types import SimpleNamespace
  from app.models.entities import ConnectionProfile
  alice,bob=SimpleNamespace(id=uuid.uuid4()),SimpleNamespace(id=uuid.uuid4())
  pid=uuid.uuid4()
  body=c.ConnectionProfileRequest(name='Shop',dialect='PostgreSQL',host='db.example.com',port=5432,database='shop',username='reader',password='s3cret-pw')
  tested=[]
  with self._db() as db, patch.object(c,'_count_tables',side_effect=lambda r:tested.append(r.password.get_secret_value()) or 5), patch.object(c,'_read_schema') as read_schema:
   saved=c.save_profile(pid,body,db=db,user=alice)
   self.assertEqual((saved['hasPassword'],saved['tableCount']),(True,5))
   read_schema.assert_not_called()
   stored=db.get(ConnectionProfile,str(pid)).encrypted_password
   self.assertNotIn('s3cret-pw',stored)
   self.assertNotIn('s3cret-pw',str(c.list_profiles(db=db,user=alice)))
   # Renaming without a password re-tests with the saved one and keeps it.
   c.save_profile(pid,body.model_copy(update={'name':'Shop 2','password':None}),db=db,user=alice)
   self.assertEqual(tested,['s3cret-pw','s3cret-pw'])
   self.assertTrue(c.list_profiles(db=db,user=alice)[0]['hasPassword'])
   # The chat reads the structure with the saved password; nobody else can.
   read_schema.return_value={'schemas':{'orders':{}},'tableCount':1}
   result=c.profile_schema(pid,db=db,user=alice)
   self.assertEqual((result['name'],result['tableCount']),('Shop 2',1))
   self.assertEqual(read_schema.call_args.args[0].password.get_secret_value(),'s3cret-pw')
   self.assertEqual(read_schema.call_args.kwargs,{'example_values':False})
   # Example values are read only after the connection opts in.
   c.save_profile(pid,body.model_copy(update={'password':None,'example_values':True}),db=db,user=alice)
   self.assertTrue(c.list_profiles(db=db,user=alice)[0]['exampleValues'])
   c.profile_schema(pid,db=db,user=alice)
   self.assertEqual(read_schema.call_args.kwargs,{'example_values':True})
   with self.assertRaises(HTTPException) as caught:c.profile_schema(pid,db=db,user=bob)
   self.assertEqual(caught.exception.status_code,404)

 def test_failed_test_saves_nothing_and_missing_password_is_explained(self):
  import uuid
  from types import SimpleNamespace
  alice=SimpleNamespace(id=uuid.uuid4())
  pid=uuid.uuid4()
  body=c.ConnectionProfileRequest(name='Shop',dialect='PostgreSQL',host='db.example.com',port=5432,database='shop',username='reader',password='wrong')
  with self._db() as db:
   with patch.object(c,'_count_tables',side_effect=HTTPException(400,'Could not connect.')):
    with self.assertRaises(HTTPException):c.save_profile(pid,body,db=db,user=alice)
   self.assertEqual(c.list_profiles(db=db,user=alice),[])
   with patch.object(c,'vet_host',return_value=['203.0.113.9']):
    c.save_profile(pid,body.model_copy(update={'password':None}),db=db,user=alice)
   with self.assertRaises(HTTPException) as caught:c.profile_schema(pid,db=db,user=alice)
   self.assertEqual(caught.exception.status_code,409)
   self.assertIn('Test & save',caught.exception.detail)

 def test_count_tables_hides_driver_errors(self):
  with patch.object(c,'connection_engine',side_effect=OperationalError('postgresql://reader:s3cret-pw@db/shop',None,Exception('boom'))):
   with self.assertRaises(HTTPException) as caught:
    c._count_tables(c.ConnectionRequest(dialect='PostgreSQL',host='db',port=5432,database='shop',username='reader',password='s3cret-pw'))
  self.assertEqual(caught.exception.status_code,400)
  self.assertNotIn('s3cret-pw',caught.exception.detail)

if __name__ == "__main__":
 unittest.main()


# Exercise the production CSV shape against an existing constrained destination.
def test_export_strips_run_metadata_and_preserves_declared_table_name(tmp_path, monkeypatch):
 from unittest.mock import MagicMock
 from app.models.entities import JobRecord
 import pandas as pd
 db, user = MagicMock(), MagicMock()
 job = JobRecord(id='metadata-job', status='complete', scenario={'schemas': {
  'Patient': {'patient_id': 'integer', 'name': 'text'},
 }})
 db.query.return_value.filter.return_value.first.return_value = job
 directory = tmp_path / job.id
 directory.mkdir()
 pd.DataFrame({'patient_id': [1], 'name': ['Synthetic'],
               'scenario_instance_id': ['instance-1'], 'scenario_path': ['paid']}).to_csv(directory / 'patient.csv', index=False)
 engine = create_engine(f'sqlite:///{tmp_path / "destination.db"}')
 with engine.begin() as conn:
  conn.exec_driver_sql('CREATE TABLE "Patient" (patient_id INTEGER PRIMARY KEY, name TEXT NOT NULL)')
 monkeypatch.setattr(c, 'DATA_DIR', tmp_path)
 monkeypatch.setattr(c, 'connection_engine', lambda *args, **kwargs: engine)
 req = c.ConnectionExportRequest(dialect='PostgreSQL', host='localhost', port=5432,
  database='test', username='user', password='test-only', jobId=job.id)
 result = c.export_connection(req, db=db, user=user)
 assert result['tablesExported'] == ['Patient']
 with engine.connect() as conn:
  rows = conn.exec_driver_sql('SELECT patient_id, name FROM "Patient"').all()
 assert rows == [(1, 'Synthetic')]


def test_export_preserves_explicitly_declared_provenance_field(tmp_path, monkeypatch):
 from unittest.mock import MagicMock
 from app.models.entities import JobRecord
 import pandas as pd
 db, user = MagicMock(), MagicMock()
 job = JobRecord(id='declared-field-job', status='complete', scenario={'schemas': {
  'Event': {'id': 'integer', 'scenario_path': 'text'},
 }})
 db.query.return_value.filter.return_value.first.return_value = job
 directory = tmp_path / job.id
 directory.mkdir()
 pd.DataFrame({'id': [1], 'scenario_path': ['business-field'],
               'scenario_instance_id': ['instance-1']}).to_csv(directory / 'event.csv', index=False)
 engine = create_engine(f'sqlite:///{tmp_path / "declared.db"}')
 monkeypatch.setattr(c, 'DATA_DIR', tmp_path)
 monkeypatch.setattr(c, 'connection_engine', lambda *args, **kwargs: engine)
 req = c.ConnectionExportRequest(dialect='PostgreSQL', host='localhost', port=5432,
  database='test', username='user', password='test-only', jobId=job.id)
 c.export_connection(req, db=db, user=user)
 with engine.connect() as conn:
  assert conn.exec_driver_sql('SELECT scenario_path FROM "Event"').scalar() == 'business-field'


@pytest.mark.parametrize('error_type', ['sqlalchemy', 'pandas'])
def test_export_database_failures_do_not_expose_sql_or_row_values(tmp_path, monkeypatch, error_type):
 from unittest.mock import MagicMock
 from app.models.entities import JobRecord
 import pandas as pd
 db, user = MagicMock(), MagicMock()
 db.query.return_value.filter.return_value.first.return_value = JobRecord(id='error-job', status='complete', scenario={})
 directory = tmp_path / 'error-job'
 directory.mkdir()
 pd.DataFrame({'id': [1]}).to_csv(directory / 'items.csv', index=False)
 monkeypatch.setattr(c, 'DATA_DIR', tmp_path)
 monkeypatch.setattr(c, 'connection_engine', lambda *a, **kw: MagicMock())
 error = pd.errors.DatabaseError('private-row-value') if error_type == 'pandas' else OperationalError('private-sql', {}, Exception('private-row-value'))
 with patch.object(c.DatabaseSchemaLoader, 'write_to_database', side_effect=error):
  with pytest.raises(HTTPException) as caught:
   c.export_connection(c.ConnectionExportRequest(dialect='PostgreSQL', host='localhost', port=5432,
    database='test', username='user', password='test-only', jobId='error-job'), db=db, user=user)
 assert caught.value.status_code == 400
 assert 'private' not in caught.value.detail


# Pasted DDL: the exports people actually have (SSMS, Oracle DBMS_METADATA, pg_dump, mysqldump).
SSMS = """USE [shop]
GO
SET ANSI_NULLS ON
GO
CREATE TABLE [dbo].[Customers](
	[CustomerID] [int] IDENTITY(1,1) NOT NULL,
	[Email] [nvarchar](255) NOT NULL UNIQUE,
	[Active] [bit] NULL,
	[Balance] [money] NULL,
	[Status] [varchar](10) NULL CHECK ([Status] IN ('active','closed')),
	[Bio] [nvarchar](max) NULL,
 CONSTRAINT [UQ_Bio] UNIQUE NONCLUSTERED ([Balance] ASC),
 CONSTRAINT [PK_Customers] PRIMARY KEY CLUSTERED ([CustomerID] ASC)
 WITH (PAD_INDEX = OFF, STATISTICS_NORECOMPUTE = OFF) ON [PRIMARY]
) ON [PRIMARY] TEXTIMAGE_ON [PRIMARY]
GO
CREATE PROCEDURE dbo.p AS BEGIN SELECT 1; SELECT 2 END
GO
CREATE TABLE [dbo].[Orders]([OrderID] [int] NOT NULL PRIMARY KEY, [CustomerID] [int] NOT NULL, [PlacedAt] [datetime2](7) NULL)
GO
ALTER TABLE [dbo].[Orders]  WITH CHECK ADD  CONSTRAINT [FK_Orders_Customers] FOREIGN KEY([CustomerID]) REFERENCES [dbo].[Customers] ([CustomerID])
GO
"""
ORACLE = '''CREATE TABLE "HR"."DEPARTMENTS" ("DEPT_ID" NUMBER(10,0) NOT NULL ENABLE, "NAME" VARCHAR2(100 BYTE) NOT NULL ENABLE,
  CONSTRAINT "DEPT_PK" PRIMARY KEY ("DEPT_ID") USING INDEX PCTFREE 10 INITRANS 2 STORAGE(INITIAL 65536 NEXT 1048576) TABLESPACE "USERS" ENABLE
) SEGMENT CREATION IMMEDIATE PCTFREE 10 NOCOMPRESS LOGGING STORAGE(INITIAL 65536) TABLESPACE "USERS"
/
CREATE TABLE "HR"."EMPLOYEES" ("EMP_ID" NUMBER PRIMARY KEY, "DEPT_ID" NUMBER REFERENCES "HR"."DEPARTMENTS",
  "SALARY" NUMBER(8,2), "HIRED" DATE, "BIO" CLOB)
/
'''
PG_DUMP = """SET statement_timeout = 0;
CREATE TABLE public.customers (id integer NOT NULL, email text NOT NULL);
CREATE TABLE public.orders (id bigint NOT NULL, customer_id integer, status text,
  amount numeric(10,2), CONSTRAINT orders_status_check CHECK ((status = ANY (ARRAY['new'::text, 'paid'::text]))));
ALTER TABLE ONLY public.customers ADD CONSTRAINT customers_pkey PRIMARY KEY (id);
ALTER TABLE ONLY public.orders ADD CONSTRAINT orders_pkey PRIMARY KEY (id);
ALTER TABLE ONLY public.orders ADD CONSTRAINT orders_customer_fk FOREIGN KEY (customer_id) REFERENCES public.customers(id);
"""
MYSQLDUMP = """CREATE TABLE `users` (`id` int NOT NULL AUTO_INCREMENT, `role` enum('admin','member') NOT NULL, `email` varchar(255) DEFAULT NULL,
  PRIMARY KEY (`id`), UNIQUE KEY `email_u` (`email`)) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
CREATE TABLE `posts` (`id` int NOT NULL, `user_id` int, `team_id` int, PRIMARY KEY (`id`),
  CONSTRAINT `fk_u` FOREIGN KEY (`user_id`) REFERENCES `users` (`id`), CONSTRAINT `fk_t` FOREIGN KEY (`team_id`) REFERENCES `teams` (`id`)) ENGINE=InnoDB;
"""

def test_ddl_sql_server_ssms_export():
 s = c.parse_ddl(c.DdlRequest(dialect='SQL Server', ddl=SSMS))['schemas']
 assert set(s) == {'Customers', 'Orders'}
 cu = s['Customers']
 assert cu['CustomerID'] == {'type': 'integer', 'primary_key': True, 'not_null': True}
 assert cu['Email'] == {'type': 'string', 'unique': True, 'not_null': True}
 assert cu['Active'] == {'type': 'boolean'} and cu['Balance'] == {'type': 'float', 'unique': True}
 assert cu['Status'] == {'type': 'string', 'enum': ['active', 'closed']}
 assert s['Orders']['CustomerID'] == {'type': 'foreign_key', 'references': {'schema': 'Customers', 'field': 'CustomerID'}, 'not_null': True}
 assert s['Orders']['PlacedAt'] == {'type': 'date'}

def test_ddl_oracle_dbms_metadata_export():
 s = c.parse_ddl(c.DdlRequest(dialect='Oracle', ddl=ORACLE))['schemas']
 assert s['DEPARTMENTS']['DEPT_ID'] == {'type': 'integer', 'primary_key': True, 'not_null': True}
 assert s['DEPARTMENTS']['NAME'] == {'type': 'string', 'not_null': True}
 emp = s['EMPLOYEES']
 assert emp['EMP_ID']['primary_key'] and emp['EMP_ID']['type'] == 'integer'
 # REFERENCES without a column list points at the parent's primary key.
 assert emp['DEPT_ID'] == {'type': 'foreign_key', 'references': {'schema': 'DEPARTMENTS', 'field': 'DEPT_ID'}}
 assert emp['SALARY'] == {'type': 'float'} and emp['HIRED'] == {'type': 'date'} and emp['BIO'] == {'type': 'string'}

def test_ddl_pg_dump_alter_table_keys():
 s = c.parse_ddl(c.DdlRequest(dialect='PostgreSQL', ddl=PG_DUMP))['schemas']
 assert s['customers']['id']['primary_key']
 assert s['orders']['customer_id'] == {'type': 'foreign_key', 'references': {'schema': 'customers', 'field': 'id'}}
 assert s['orders']['status'] == {'type': 'string', 'enum': ['new', 'paid']}
 assert s['orders']['amount'] == {'type': 'float'}

def test_ddl_mysqldump_enum_unique_and_external_fk():
 s = c.parse_ddl(c.DdlRequest(dialect='MySQL', ddl=MYSQLDUMP))['schemas']
 assert s['users']['role'] == {'type': 'string', 'not_null': True, 'enum': ['admin', 'member']}
 assert s['users']['email'] == {'type': 'string', 'unique': True}
 assert s['posts']['user_id']['type'] == 'foreign_key'
 assert s['posts']['team_id'] == {'type': 'integer'}  # `teams` isn't in the paste

def test_ddl_without_tables_is_actionable():
 for ddl in ('SELECT 1;', "CREATE TABLE t (a varchar(5) DEFAULT 'oops"):
  with pytest.raises(HTTPException) as caught:
   c.parse_ddl(c.DdlRequest(dialect='PostgreSQL', ddl=ddl))
  assert caught.value.status_code == 422

def test_sql_server_engine_uses_pymssql_with_timeouts():
 req = c.ConnectionRequest(dialect='SQL Server', host='db', port=1433, database='shop', username='u', password='p')
 with patch.object(c, 'create_engine') as create, patch.object(c, 'vet_host', return_value=['10.0.0.9']):
  c.connection_engine(req)
 url = create.call_args.args[0]
 assert url.drivername == 'mssql+pymssql' and url.database == 'shop'
 assert url.host == '10.0.0.9'  # connects to the vetted address, not a fresh DNS answer
 assert create.call_args.kwargs['connect_args'] == {'login_timeout': 10, 'timeout': 15}

def test_ddl_check_constraints_become_numeric_bounds():
 s = c.parse_ddl(c.DdlRequest(dialect='PostgreSQL', ddl="""CREATE TABLE books (id INT PRIMARY KEY,
  price NUMERIC(6,2) CHECK (price > 0), rating INT CHECK (rating BETWEEN 1 AND 5), qty INT, discount NUMERIC(4,3),
  CONSTRAINT q CHECK (qty >= 1 AND qty < 10), CONSTRAINT d CHECK (0 <= discount), CONSTRAINT o CHECK (qty > 2 OR qty IS NULL));"""))['schemas']['books']
 assert s['price'] == {'type': 'float', 'min': 0.01}
 assert s['rating'] == {'type': 'integer', 'min': 1, 'max': 5}
 assert s['qty'] == {'type': 'integer', 'min': 1, 'max': 9}  # the OR check isn't a range
 assert s['discount'] == {'type': 'float', 'min': 0}


def test_export_can_use_a_saved_connection_password(tmp_path, monkeypatch):
 from types import SimpleNamespace
 from unittest.mock import MagicMock
 from app.models.entities import ConnectionProfile, JobRecord
 from app.provider_settings import encrypt_secret
 import pandas as pd
 user = SimpleNamespace(id='alice')
 job = JobRecord(id='saved-pw-job', status='complete', scenario={'schemas': {'Patient': {'patient_id': 'integer'}}})
 profile = ConnectionProfile(id='p1', user_id='alice', name='Shop', dialect='PostgreSQL', host='localhost', port=5432,
                             database='test', username='user', encrypted_password=encrypt_secret('saved-pw'))
 db = MagicMock()
 db.query.return_value.filter.return_value.first.return_value = job
 db.get.return_value = profile
 (tmp_path / job.id).mkdir()
 pd.DataFrame({'patient_id': [1]}).to_csv(tmp_path / job.id / 'patient.csv', index=False)
 engine = create_engine(f'sqlite:///{tmp_path / "destination.db"}')
 used = []
 monkeypatch.setattr(c, 'DATA_DIR', tmp_path)
 monkeypatch.setattr(c, 'connection_engine', lambda request, **kwargs: used.append(request.password.get_secret_value()) or engine)
 req = c.ConnectionExportRequest(dialect='PostgreSQL', host='localhost', port=5432, database='test', username='user',
                                 jobId=job.id, profileId='00000000-0000-0000-0000-000000000001')
 assert c.export_connection(req, db=db, user=user)['totalRows'] == 1
 assert used == ['saved-pw']
 # A request that no longer matches the saved connection doesn't get its password.
 with pytest.raises(HTTPException) as caught:
  c.export_connection(req.model_copy(update={'host': 'attacker.example'}), db=db, user=user)
 assert caught.value.status_code == 409
 # Without a saved connection a password is required.
 with pytest.raises(HTTPException) as caught:
  c.export_connection(req.model_copy(update={'profile_id': None}), db=db, user=user)
 assert caught.value.status_code == 422


class _Diag:
 def __init__(self, primary, code):
  self.message_primary, self.sqlstate = primary, code


class _PgError(Exception):
 def __init__(self, primary, code):
  super().__init__(f'{primary}\nDETAIL: Key (email)=(private-row-value) already exists.\n[SQL: INSERT private-sql]')
  self.diag, self.pgcode = _Diag(primary, code), code


@pytest.mark.parametrize('primary, code, says, hint', [
 ('permission denied for table customers', '42501', 'permission denied for table customers', 'needs INSERT'),
 ('update or delete on table "orders" violates foreign key constraint "order_items_order_id_fkey" on table "order_items"', '23503', 'on table "order_items"', 'Another table'),
 ('value too long for type character varying(2)', '22001', 'character varying(2)', 'longer than its column'),
 ('cannot insert a non-DEFAULT value into column "customer_id"', '428C9', 'cannot insert a non-DEFAULT value into column', 'GENERATED ALWAYS'),
 ('invalid input syntax for type integer: "private-row-value"', '22P02', 'invalid input syntax for type integer', ''),
])
def test_export_failure_shows_the_postgres_reason_without_values(primary, code, says, hint):
 from sqlalchemy.exc import IntegrityError
 message = c.export_failure_message(IntegrityError('INSERT private-sql', {}, _PgError(primary, code)))
 assert message.startswith('Could not export dataset. The database said: ')
 assert says in message and hint in message
 assert 'private' not in message and 'DETAIL' not in message


def test_export_failure_without_postgres_details_names_only_the_kind():
 from sqlalchemy.exc import IntegrityError, OperationalError
 assert 'rejected a row' in c.export_failure_message(IntegrityError('private-sql', {}, Exception('private-row-value')))
 assert c.export_failure_message(OperationalError('private-sql', {}, Exception('private-row-value'))) == c.EXPORT_FAILED


def test_export_failure_unwraps_the_pandas_database_error():
 import pandas as pd
 from sqlalchemy.exc import DataError
 try:
  try:
   raise DataError('INSERT private-sql', {}, _PgError('value too long for type character varying(2)', '22001'))
  except DataError as inner:
   raise pd.errors.DatabaseError('Execution failed on sql private-sql') from inner
 except pd.errors.DatabaseError as wrapped:
  message = c.export_failure_message(wrapped)
 assert 'character varying(2)' in message and 'private' not in message


def test_export_names_the_column_and_value_that_are_too_long_before_writing(tmp_path, monkeypatch):
 from unittest.mock import MagicMock
 from app.models.entities import JobRecord
 import pandas as pd
 db, user = MagicMock(), MagicMock()
 job = JobRecord(id='too-long-job', status='complete', scenario={'schemas': {
  'orders': {'order_id': 'integer', 'status': {'type': 'string', 'max_length': 20}},
 }})
 db.query.return_value.filter.return_value.first.return_value = job
 directory = tmp_path / job.id
 directory.mkdir()
 pd.DataFrame({'order_id': [1, 2], 'status': ["['paid', 'shipped', 'delivered']", 'cancelled']}).to_csv(directory / 'orders.csv', index=False)
 engine = create_engine(f'sqlite:///{tmp_path / "destination.db"}')
 with engine.begin() as conn:
  conn.exec_driver_sql('CREATE TABLE orders (order_id INTEGER PRIMARY KEY, status VARCHAR(20) NOT NULL)')
 monkeypatch.setattr(c, 'DATA_DIR', tmp_path)
 monkeypatch.setattr(c, 'connection_engine', lambda *args, **kwargs: engine)
 req = c.ConnectionExportRequest(dialect='PostgreSQL', host='localhost', port=5432,
  database='test', username='user', password='test-only', jobId=job.id)
 with pytest.raises(HTTPException) as caught:
  c.export_connection(req, db=db, user=user)
 assert caught.value.status_code == 400
 assert caught.value.detail == ("Could not export dataset. Column orders.status allows 20 characters, but 1 generated value "
  "is longer, such as \"['paid', 'shipped', 'delivered']\" (32 characters). "
  "Fix that field's values in the scenario, or raise the column length.")
 with engine.connect() as conn:
  assert conn.exec_driver_sql('SELECT COUNT(*) FROM orders').scalar() == 0
