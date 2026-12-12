"""Local SQLite storage. Files are immutable so runs retain their original inputs."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

SCHEMA = """
CREATE TABLE IF NOT EXISTS workspaces (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, notes TEXT NOT NULL, settings TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS datasets (
    workspace_id TEXT NOT NULL REFERENCES workspaces(id),
    id TEXT NOT NULL, name TEXT NOT NULL, content BLOB NOT NULL,
    PRIMARY KEY (workspace_id, id)
);
CREATE TABLE IF NOT EXISTS runs (
    workspace_id TEXT NOT NULL REFERENCES workspaces(id),
    id TEXT NOT NULL, created_at TEXT NOT NULL, name TEXT NOT NULL,
    engine_version TEXT NOT NULL, parameters TEXT NOT NULL, result TEXT NOT NULL,
    PRIMARY KEY (workspace_id, id)
);
CREATE TABLE IF NOT EXISTS scenarios (
    workspace_id TEXT NOT NULL REFERENCES workspaces(id),
    id TEXT NOT NULL, name TEXT NOT NULL, parameters TEXT NOT NULL,
    PRIMARY KEY (workspace_id, id)
);
"""


class MissingRecord(Exception):
    pass


class Store:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as database:
            database.execute("PRAGMA journal_mode = WAL")
            database.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        database = sqlite3.connect(self.path, timeout=10)
        database.row_factory = sqlite3.Row
        database.execute("PRAGMA foreign_keys = ON")
        try:
            with database:
                yield database
        finally:
            database.close()

    @staticmethod
    def require(row):
        if row is None:
            raise MissingRecord()
        return dict(row)

    @staticmethod
    def decode(row):
        result = dict(row)
        for field in ("settings", "parameters", "result"):
            if field in result:
                result[field] = json.loads(result[field])
        return result

    def workspaces(self):
        with self.connect() as db:
            return [self.decode(row) for row in db.execute("SELECT * FROM workspaces ORDER BY name, id")]

    def save_workspace(self, id, fields, create=False):
        with self.connect() as db:
            data = (fields["name"], fields["notes"], json.dumps(fields["settings"]), id)
            if create:
                db.execute("INSERT INTO workspaces(name, notes, settings, id) VALUES (?, ?, ?, ?)", data)
            elif not db.execute("UPDATE workspaces SET name=?, notes=?, settings=? WHERE id=?", data).rowcount:
                raise MissingRecord()
        return {"id": id, **fields}

    def collection(self, workspace, kind):
        if kind not in {"datasets", "runs", "scenarios"}:
            raise ValueError("Invalid collection")
        fields = {"datasets": "id, name", "runs": "id, name, created_at, engine_version, parameters",
                  "scenarios": "id, name, parameters"}[kind]
        order = "created_at DESC, id" if kind == "runs" else "name, id"
        with self.connect() as db:
            self.require(db.execute("SELECT id FROM workspaces WHERE id=?", (workspace,)).fetchone())
            return [self.decode(row) for row in db.execute(
                f"SELECT {fields} FROM {kind} WHERE workspace_id=? ORDER BY {order}", (workspace,))]

    def dataset(self, workspace, id):
        with self.connect() as db:
            return self.require(db.execute("SELECT name, content FROM datasets WHERE workspace_id=? AND id=?",
                                           (workspace, id)).fetchone())

    def add_dataset(self, workspace, name, content):
        id = uuid4().hex
        with self.connect() as db:
            self.require(db.execute("SELECT id FROM workspaces WHERE id=?", (workspace,)).fetchone())
            db.execute("INSERT INTO datasets VALUES (?, ?, ?, ?)", (workspace, id, name, content))
        return {"id": id, "name": name}

    def add_run(self, workspace, name, engine_version, params, result):
        id = uuid4().hex
        created = datetime.now(timezone.utc).isoformat()
        with self.connect() as db:
            db.execute("INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?)",
                       (workspace, id, created, name, engine_version, json.dumps(params),
                        json.dumps(result, allow_nan=False)))
        return {"id": id, "name": name, "created_at": created, "engine_version": engine_version,
                "parameters": params, "result": result}

    def run(self, workspace, id):
        with self.connect() as db:
            return self.decode(self.require(db.execute(
                "SELECT id, name, created_at, engine_version, parameters, result FROM runs WHERE workspace_id=? AND id=?",
                (workspace, id)).fetchone()))

    def save_scenario(self, workspace, id, name, params):
        with self.connect() as db:
            self.require(db.execute("SELECT id FROM workspaces WHERE id=?", (workspace,)).fetchone())
            db.execute("INSERT INTO scenarios VALUES (?, ?, ?, ?) ON CONFLICT(workspace_id, id) DO UPDATE "
                       "SET name=excluded.name, parameters=excluded.parameters",
                       (workspace, id, name, json.dumps(params)))
        return {"id": id, "name": name, "parameters": params}
