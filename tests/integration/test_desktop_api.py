from io import BytesIO
from pathlib import Path
import json
import subprocess
import sys

from fastapi.testclient import TestClient
import httpx
from openpyxl import Workbook
import pytest

from ccx_sidecar.api import create_app

ROOT = Path(__file__).resolve().parents[2]
AUTH = {"Authorization": "Bearer test-session"}


@pytest.fixture
def desktop(tmp_path):
    with TestClient(create_app(tmp_path / "workspaces.sqlite3", "test-session"), headers=AUTH) as client:
        response = client.post("/workspaces", json={"name": "Demo client", "notes": "Local notes"})
        assert response.status_code == 201
        yield client, "/workspaces/" + response.json()["id"]


def upload(client, workspace, name, content=None):
    if content is None:
        content = (ROOT / "data" / name).read_bytes()
    response = client.post(workspace + "/datasets", files={"file": (name, content)})
    assert response.status_code == 201, response.text
    return response.json()


def run(client, workspace, parameters):
    response = client.post(workspace + "/runs", json={"name": "Demo run", "parameters": parameters})
    assert response.status_code == 201, response.text
    return response.json()


def test_session_auth_persistence_and_workspace_isolation(desktop, tmp_path):
    client, workspace = desktop
    assert client.get("/health", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/health").status_code == 200
    data = upload(client, workspace, "test_data.csv")
    other = client.post("/workspaces", json={"name": "Another client"}).json()["id"]
    assert client.get(f"/workspaces/{other}/datasets/{data['id']}").status_code == 404
    assert client.get(f"/workspaces/{other}/datasets").json() == []
    with TestClient(create_app(tmp_path / "workspaces.sqlite3", "next"),
                    headers={"Authorization": "Bearer next"}) as reopened:
        assert reopened.get(workspace + "/datasets").json()[0]["id"] == data["id"]
        assert {w["name"]: w["notes"] for w in reopened.get("/workspaces").json()}["Demo client"] == "Local notes"


def test_forecast_validation_rerun_and_scenario(desktop):
    client, workspace = desktop
    data = upload(client, workspace, "DB_FORECAST.csv")
    assert data["suggested_mapping"]["date_col"] == "DATA_CHIAMATA"
    quality = client.post(f"{workspace}/datasets/{data['id']}/quality",
                          json={"date_column": "DATA_CHIAMATA", "value_column": "TOTALE_CHIAMATE_RICEVUTE"})
    assert quality.json()["frequency"] == "D"
    assert not quality.json()["blocking"]
    params = {"module": "forecast", "file": {"id": data["id"]}, "date_column": "DATA_CHIAMATA",
              "value_column": "TOTALE_CHIAMATE_RICEVUTE", "horizon": 7, "models": ["seasonal_naive"]}
    original = run(client, workspace, params)
    result = original["result"]
    assert result["summary"]["holdout"] == 7
    validation = result["tables"]["Seasonal naive validation"]
    forecast = result["tables"]["Seasonal naive forecast"]
    assert len(validation) == len(forecast) == 7
    assert validation[-1]["ds"] < forecast[0]["ds"]
    assert client.get(f"{workspace}/runs/{original['id']}").json() == original
    rerun = client.post(f"{workspace}/runs/{original['id']}/rerun").json()
    assert rerun["id"] != original["id"]
    assert rerun["parameters"] == original["parameters"]
    assert rerun["result"]["tables"]["Seasonal naive forecast"] == forecast
    scenario = client.post(workspace + "/scenarios", json={"name": "Baseline", "parameters": params})
    assert scenario.status_code == 201
    copy = client.post(workspace + "/scenarios", json={"name": "Longer horizon", "parameters": dict(params, horizon=14)})
    assert copy.status_code == 201
    assert [s["parameters"]["horizon"] for s in client.get(workspace + "/scenarios").json()] == [7, 14]


def test_capacity_erlang_a_and_c(desktop):
    client, workspace = desktop
    data = upload(client, workspace, "capacity_sizing_example.csv")
    params = {"module": "capacity", "file": {"id": data["id"]}, "slot_column": "SLOT ORARIO",
              "volume_column": "LUN", "hourly_cost": 25}
    erlang_c = run(client, workspace, params)["result"]
    erlang_a = run(client, workspace, dict(params, method="erlang_a"))["result"]
    assert erlang_c["summary"]["paid_hours"] > 0
    assert erlang_c["summary"]["cost"] == 25 * erlang_c["summary"]["paid_hours"]
    assert erlang_c["tables"]["Capacity slots"][0]["abandonment"] == 0
    assert erlang_a["tables"]["Capacity slots"][0]["abandonment"] > 0


def test_scheduling_demo_and_adherence(desktop):
    client, workspace = desktop
    data = upload(client, workspace, "capacity_sizing_example.csv")
    schedule = run(client, workspace, {
        "module": "schedule", "file": {"id": data["id"]}, "slot_column": "SLOT ORARIO",
        "day_columns": {"LUN": "LUN"}, "first_slot": "08:00", "last_slot": "11:30",
        "full_time": 3, "max_seconds": 5, "max_deficit": 35, "workers": 1,
    })["result"]
    assert schedule["summary"]["status"] in {"OPTIMAL", "FEASIBLE"}
    assert schedule["summary"]["shifts"] > 0
    assert schedule["tables"]["Weekly summary"][-1]["Domanda (Ore)"] > 0

    shifts = upload(client, workspace, "shifts.csv", b"Agent,Start,End\nA,2025-01-01 09:00,2025-01-01 10:00\n")
    events = upload(client, workspace, "events.csv",
                    b"Agent,Time,State\nA,2025-01-01 09:00,Available\nA,2025-01-01 09:45,Break\n")
    adherence = run(client, workspace, {
        "module": "adherence", "schedule": {"id": shifts["id"]}, "activity": {"id": events["id"]},
        "schedule_columns": {"Agent": "Agent", "ShiftStart": "Start", "ShiftEnd": "End"},
        "activity_columns": {"Agent": "Agent", "Timestamp": "Time", "Status": "State"},
    })["result"]
    assert adherence["summary"]["adherence_percent"] == 75
    assert adherence["tables"]["Adherence"][0]["Adherent Time (min)"] == 45


def test_excel_sheet_preview_and_quality(desktop):
    client, workspace = desktop
    workbook = Workbook()
    workbook.active.title = "Summary"
    workbook.active.append(["Name", "Value"])
    workbook.active.append(["Volume", 42])
    sheet = workbook.create_sheet("Daily volume")
    sheet.append(["Date", "Contacts"])
    for date, contacts in [("2026-01-05", 16), ("2026-01-06", 17), ("2026-01-07", 18)]:
        sheet.append([date, contacts])
    stream = BytesIO()
    workbook.save(stream)
    data = upload(client, workspace, "demo.xlsx", stream.getvalue())
    assert data["sheets"] == ["Summary", "Daily volume"]
    path = f"{workspace}/datasets/{data['id']}"
    setup = client.get(path, params={"sheet": "Daily volume"})
    assert setup.json()["columns"] == ["Date", "Contacts"]
    result = client.post(path + "/quality", json={
        "sheet": "Daily volume", "date_column": "Date", "value_column": "Contacts",
    })
    assert result.status_code == 200 and result.json()["frequency"] == "D"


def test_workspace_backup_and_result_exports(desktop):
    client, workspace = desktop
    dataset = upload(client, workspace, "capacity_sizing_example.csv")
    original = run(client, workspace, {
        "module": "capacity", "file": {"id": dataset["id"]},
        "slot_column": "SLOT ORARIO", "volume_column": "LUN",
    })
    for extension, prefix in {"pdf": b"%PDF", "xlsx": b"PK", "csv": b"\xef\xbb\xbfSummary"}.items():
        export = client.get(f"{workspace}/runs/{original['id']}/export/{extension}")
        assert export.status_code == 200 and export.content.startswith(prefix)
    backup = client.get(workspace + "/backup")
    restore = client.post("/workspace-import", files={"file": ("demo.ccx.zip", backup.content)})
    assert restore.status_code == 201
    restored = "/workspaces/" + restore.json()["id"]
    assert workspace != restored
    copied = client.get(f"{restored}/runs/{original['id']}").json()
    assert copied == original
    rerun = client.post(f"{restored}/runs/{original['id']}/rerun")
    assert rerun.status_code == 201
    assert rerun.json()["result"] == original["result"]


def test_timestral_download_requires_license_confirmation(desktop):
    client, _ = desktop
    catalog = client.get("/timestral").json()
    assert catalog["models"][0]["bytes"] == 20_843_960
    assert catalog["models"][0]["state"] == "missing"
    response = client.post("/timestral/download", json={"size": "5M", "license_confirmed": False})
    assert response.status_code == 422
    assert client.get("/timestral").json()["models"][0]["state"] == "missing"


def test_sidecar_uses_loopback_and_exits_when_parent_closes_stdin(tmp_path):
    process = subprocess.Popen(
        [sys.executable, "-m", "ccx_sidecar", "--data-dir", str(tmp_path), "--parent-pipe"],
        cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    try:
        session = json.loads(process.stdout.readline())
        response = httpx.get(f"http://127.0.0.1:{session['port']}/health",
                             headers={"Authorization": "Bearer " + session["token"]}, timeout=5)
        assert response.status_code == 200
        process.stdin.close()
        assert process.wait(timeout=8) == 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=8)
        process.stdout.close()
