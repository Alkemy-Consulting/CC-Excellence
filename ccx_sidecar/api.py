"""JSON API and file import for a single local desktop session."""

from dataclasses import asdict
import hmac
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4
from zipfile import BadZipFile
from xml.etree.ElementTree import ParseError

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from openpyxl.utils.exceptions import InvalidFileException
from pydantic import BaseModel, Field, StringConstraints, TypeAdapter
from xlrd import XLRDError

from ccx_engine import __version__
from ccx_engine.data import excel_sheets, quality_report, read_table, suggest_mapping
from .compute import Adherence, COMPUTE, Forecast, RunParameters, records
from .model_downloads import ModelDownloads
from .backup import MAX_BACKUP_BYTES, make_backup, restore_backup
from .storage import MissingRecord, Store
from .export import FORMATS

MAX_DATASET_BYTES = 25 * 1024 * 1024
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]
PARAMS = TypeAdapter(RunParameters)


class Workspace(BaseModel):
    name: Name
    notes: str = Field(default="", max_length=100_000)
    settings: dict = Field(default_factory=dict)


class RunRequest(BaseModel):
    name: Name
    parameters: RunParameters


class DownloadRequest(BaseModel):
    size: Literal["5M", "28M", "123M", "209M"]
    license_confirmed: bool


class QualityMapping(BaseModel):
    date_column: str
    value_column: str
    sheet: str | None = None


def create_app(database: Path, token: str) -> FastAPI:
    store = Store(database)
    models = ModelDownloads(database.parent / 'models')

    def authorized(request: Request):
        header = request.headers.get("authorization", "")
        expected = f"Bearer {token}".encode("utf-8")
        if not hmac.compare_digest(header.encode("utf-8"), expected):
            raise HTTPException(401, "A valid desktop session token is required.")

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None,
                  dependencies=[Depends(authorized)])

    @app.exception_handler(MissingRecord)
    async def missing(request: Request, exc: MissingRecord):
        return JSONResponse({"detail": "Record not found in this workspace."}, status_code=404)

    @app.exception_handler(ValueError)
    async def invalid(request: Request, exc: ValueError):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    def table(name, content, sheet=None):
        try:
            frame = read_table(content, name, sheet)
        except (BadZipFile, ParseError, InvalidFileException, XLRDError) as exc:
            raise ValueError("The Excel workbook is invalid or unreadable.") from exc
        frame.columns = frame.columns.map(str)
        if frame.empty:
            raise ValueError("The dataset contains no rows.")
        return frame

    def preview(name, content, sheet=None):
        frame = table(name, content, sheet)
        sheets = excel_sheets(content) if name.lower().endswith((".xlsx", ".xlsm", ".xls")) else []
        return {"columns": list(frame.columns), "rows": len(frame), "preview": records(frame.head(8)),
                "sheets": sheets, "suggested_mapping": suggest_mapping(frame)}

    @app.get("/health")
    def health():
        return {"engine_version": __version__}

    @app.get("/timestral")
    def timestral_catalog():
        return models.catalog()

    @app.post("/timestral/download", status_code=202)
    def timestral_download(body: DownloadRequest):
        if not body.license_confirmed:
            raise HTTPException(422, "Confirm that your use is permitted by the weights license.")
        models.start(body.size)
        return models.catalog()

    @app.get("/workspaces")
    def workspaces():
        return store.workspaces()

    @app.post("/workspaces", status_code=201)
    def create_workspace(body: Workspace):
        return store.save_workspace(uuid4().hex, body.model_dump(), create=True)

    @app.post("/workspace-import", status_code=201)
    def import_workspace(file: Annotated[UploadFile, File()]):
        content = file.file.read(MAX_BACKUP_BYTES + 1)
        if len(content) > MAX_BACKUP_BYTES:
            raise HTTPException(413, "Maximum workspace backup size is 100 MiB.")
        return restore_backup(store, content)

    @app.get("/workspaces/{workspace}/backup")
    def backup_workspace(workspace: str):
        return Response(make_backup(store, workspace), media_type="application/zip")

    @app.put("/workspaces/{workspace}")
    def update_workspace(workspace: str, body: Workspace):
        return store.save_workspace(workspace, body.model_dump())

    @app.post("/workspaces/{workspace}/datasets", status_code=201)
    def upload(workspace: str, file: Annotated[UploadFile, File()]):
        content = file.file.read(MAX_DATASET_BYTES + 1)
        if len(content) > MAX_DATASET_BYTES:
            raise HTTPException(413, "Maximum dataset size is 25 MiB.")
        name = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
        info = preview(name, content)
        return {**store.add_dataset(workspace, name, content), **info}

    @app.get("/workspaces/{workspace}/datasets/{id}")
    def inspect_dataset(workspace: str, id: str, sheet: str | None = None):
        return preview(**store.dataset(workspace, id), sheet=sheet)

    @app.post("/workspaces/{workspace}/datasets/{id}/quality")
    def check_quality(workspace: str, id: str, mapping: QualityMapping):
        frame = table(**store.dataset(workspace, id), sheet=mapping.sheet or None)
        result = quality_report(frame, mapping.date_column, mapping.value_column)
        return {**asdict(result), "blocking": result.blocking}

    @app.get("/workspaces/{workspace}/{kind}")
    def collection(workspace: str, kind: Literal["datasets", "runs", "scenarios"]):
        return store.collection(workspace, kind)

    def verify_inputs(workspace, parameters):
        inputs = [parameters.schedule, parameters.activity] if isinstance(parameters, Adherence) else [parameters.file]
        for file in inputs:
            store.dataset(workspace, file.id)

    def execute(workspace, name, parameters):
        def load(file):
            return table(**store.dataset(workspace, file.id), sheet=file.sheet)

        options = {"model_root": models.path} if isinstance(parameters, Forecast) else {}
        result = COMPUTE[parameters.module](parameters, load, **options)
        return store.add_run(workspace, name, __version__, parameters.model_dump(mode="json"), result)

    @app.post("/workspaces/{workspace}/runs", status_code=201)
    def run(workspace: str, body: RunRequest):
        verify_inputs(workspace, body.parameters)
        return execute(workspace, body.name, body.parameters)

    @app.get("/workspaces/{workspace}/runs/{id}")
    def saved_run(workspace: str, id: str):
        return store.run(workspace, id)

    @app.get("/workspaces/{workspace}/runs/{id}/export/{format}")
    def export_run(workspace: str, id: str, format: Literal["csv", "xlsx", "pdf"]):
        media_type, render = FORMATS[format]
        return Response(render(store.run(workspace, id)), media_type=media_type)

    @app.post("/workspaces/{workspace}/runs/{id}/rerun", status_code=201)
    def rerun(workspace: str, id: str, license_confirmed: bool = False):
        original = store.run(workspace, id)
        parameters = PARAMS.validate_python(original["parameters"])
        if isinstance(parameters, Forecast) and "timestral" in parameters.models:
            if not license_confirmed:
                raise HTTPException(422, "Confirm that your current use of Timestral is permitted by its weights license.")
            parameters.timestral_license_confirmed = license_confirmed
        return execute(workspace, original["name"], parameters)

    @app.post("/workspaces/{workspace}/scenarios", status_code=201)
    def add_scenario(workspace: str, body: RunRequest):
        verify_inputs(workspace, body.parameters)
        return store.save_scenario(workspace, uuid4().hex, body.name, body.parameters.model_dump(mode="json"))

    @app.put("/workspaces/{workspace}/scenarios/{id}")
    def update_scenario(workspace: str, id: str, body: RunRequest):
        verify_inputs(workspace, body.parameters)
        return store.save_scenario(workspace, id, body.name, body.parameters.model_dump(mode="json"))

    return app
