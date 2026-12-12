"""Versioned, portable workspace archives. Restore always creates a distinct workspace."""

import io
import json
from uuid import uuid4
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

FORMAT = 1
MAX_BACKUP_BYTES = 100 * 1024 * 1024
MAX_EXPANDED_BYTES = 200 * 1024 * 1024


def make_backup(store, workspace):
    output = io.BytesIO()
    with store.connect() as db, ZipFile(output, "w", ZIP_DEFLATED) as archive:
        db.execute("BEGIN")
        client = store.decode(store.require(db.execute(
            "SELECT name, notes, settings FROM workspaces WHERE id=?", (workspace,)).fetchone()))
        datasets = db.execute("SELECT id, name, content FROM datasets WHERE workspace_id=?", (workspace,))
        manifest = {"version": FORMAT, "workspace": client, "datasets": []}
        for row in datasets:
            manifest["datasets"].append({"id": row["id"], "name": row["name"]})
            archive.writestr(f"data/{row['id']}", row["content"])
        manifest["runs"] = [store.decode(row) for row in db.execute(
            "SELECT id, name, created_at, engine_version, parameters, result FROM runs WHERE workspace_id=?",
            (workspace,))]
        manifest["scenarios"] = [store.decode(row) for row in db.execute(
            "SELECT id, name, parameters FROM scenarios WHERE workspace_id=?", (workspace,))]
        archive.writestr("workspace.json", json.dumps(manifest, allow_nan=False))
        if sum(item.file_size for item in archive.infolist()) > MAX_EXPANDED_BYTES:
            raise ValueError("This workspace is too large for a portable backup.")
    if output.tell() > MAX_BACKUP_BYTES:
        raise ValueError("This workspace is too large for a portable backup.")
    return output.getvalue()


def restore_backup(store, data):
    try:
        with ZipFile(io.BytesIO(data)) as archive:
            if sum(item.file_size for item in archive.infolist()) > MAX_EXPANDED_BYTES:
                raise ValueError("The expanded backup is too large.")
            document = json.loads(archive.read("workspace.json"))
            if document["version"] != FORMAT:
                raise ValueError("Unsupported backup version.")
            workspace = document["workspace"]
            id = uuid4().hex
            with store.connect() as db:
                db.execute("INSERT INTO workspaces VALUES (?, ?, ?, ?)",
                           (id, workspace["name"], workspace["notes"], json.dumps(workspace["settings"])))
                for dataset in document["datasets"]:
                    content = archive.read(f"data/{dataset['id']}")
                    db.execute("INSERT INTO datasets VALUES (?, ?, ?, ?)",
                               (id, dataset["id"], dataset["name"], content))
                for run in document["runs"]:
                    db.execute("INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?)",
                               (id, run["id"], run["created_at"], run["name"], run["engine_version"],
                                json.dumps(run["parameters"]), json.dumps(run["result"], allow_nan=False)))
                for scenario in document["scenarios"]:
                    db.execute("INSERT INTO scenarios VALUES (?, ?, ?, ?)",
                               (id, scenario["id"], scenario["name"], json.dumps(scenario["parameters"])))
            return {"id": id, "name": workspace["name"], "notes": workspace["notes"],
                    "settings": workspace["settings"]}
    except (BadZipFile, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("This file is not a valid CC-Excellence workspace backup.") from exc
