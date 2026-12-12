"""Desktop run dispatch. Convert tabular engine results to JSON records."""

from dataclasses import asdict
from importlib.metadata import version
import json
import math
from typing import Annotated, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from ccx_engine.adherence import calculate_adherence
from ccx_engine.capacity.erlang import erlang_calculator
from ccx_engine.data import prepare_series, quality_report
from ccx_engine.forecast import compare
from ccx_engine.scheduling import demand_from_frame, solve_schedule

Model = Literal["seasonal_naive", "holt_winters", "arima", "sarima", "prophet", "timestral"]


class InputFile(BaseModel):
    id: str
    sheet: str | None = None


class Parameters(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Forecast(Parameters):
    file: InputFile
    date_column: str
    value_column: str
    horizon: int = Field(default=14, ge=1, le=1024)
    holdout: int | None = Field(default=None, ge=1)
    models: list[Model] = Field(min_length=1, max_length=6)
    holidays_country: str | None = None
    timestral_size: Literal["5M", "28M", "123M", "209M"] = "5M"
    timestral_license_confirmed: bool = False
    module: Literal["forecast"]


class Capacity(Parameters):
    file: InputFile
    volume_column: str
    slot_column: str
    interval_minutes: int = Field(default=30, ge=5, le=1440)
    aht: float = Field(default=300, gt=0, le=7200)
    sla: float = Field(default=0.8, gt=0, lt=1)
    answer_seconds: float = Field(default=20, ge=0, le=3600)
    occupancy: float = Field(default=0.85, gt=0, le=1)
    shrinkage: float = Field(default=0.25, ge=0, lt=0.95)
    patience: float = Field(default=120, gt=0, le=7200)
    hours_per_fte: float = Field(default=40, gt=0, le=168)
    hourly_cost: float = Field(default=0, ge=0)
    method: Literal["erlang_c", "erlang_a"] = "erlang_c"
    module: Literal["capacity"]


class Schedule(Parameters):
    file: InputFile
    slot_column: str
    day_columns: dict[Literal["LUN", "MAR", "MER", "GIO", "VEN", "SAB"], str]
    first_slot: str = "00:00"
    last_slot: str = "23:30"
    full_time: int = Field(default=22, ge=0, le=200)
    part_time: list[str] = Field(default_factory=list, max_length=100)
    full_time_hours: int = Field(default=40, ge=1, le=60)
    part_time_hours: int = Field(default=32, ge=1, le=60)
    split_shifts: bool = True
    max_deficit: int = Field(default=13, ge=0, le=200)
    max_seconds: float = Field(default=30, ge=1, le=3600)
    workers: int = Field(default=8, ge=1, le=32)
    module: Literal["schedule"]


class Adherence(Parameters):
    schedule: InputFile
    activity: InputFile
    schedule_columns: dict[Literal["Agent", "ShiftStart", "ShiftEnd"], str]
    activity_columns: dict[Literal["Agent", "Timestamp", "Status"], str]
    module: Literal["adherence"]


RunParameters = Annotated[Forecast | Capacity | Schedule | Adherence, Field(discriminator="module")]


def records(frame):
    if frame is None:
        return []
    return json.loads(frame.to_json(orient="records", date_format="iso", double_precision=12))


def remap(frame, mapping, required):
    if set(mapping) != set(required) or len(set(mapping.values())) != len(required):
        raise ValueError(f"Map distinct input columns to {', '.join(required)}.")
    missing = set(mapping.values()) - set(frame.columns)
    if missing:
        raise ValueError(f"Columns not found: {', '.join(sorted(missing))}.")
    return frame[list(mapping.values())].rename(columns={source: target for target, source in mapping.items()})


def forecast(params, load, model_root=None):
    frame = load(params.file)
    quality = quality_report(frame, params.date_column, params.value_column)
    if quality.blocking:
        raise ValueError(" ".join(i["message"] for i in quality.issues if i["level"] == "error"))
    series = prepare_series(frame, params.date_column, params.value_column, quality.frequency)
    result = compare(series, params.horizon, params.models, params.holdout,
                     {"prophet": {"holidays_country": params.holidays_country},
                      "timestral": {"size": params.timestral_size, "model_root": model_root,
                                    "license_confirmed": params.timestral_license_confirmed}})
    tables = {"Comparison": records(result.table())}
    for run in result.runs:
        if run.ok:
            tables[f"{run.label} validation"] = records(run.validation)
            tables[f"{run.label} forecast"] = records(run.forecast)
    return {
        "summary": {"best": result.best, "frequency": result.frequency, "holdout": result.holdout,
                    "train_end": result.train_end},
        "quality": asdict(quality), "tables": tables,
        "models": {r.key: {k: v for k, v in r.info.items() if k != "traceback"} for r in result.runs},
        "versions": {package: version(package) for package in ("prophet", "pmdarima", "statsmodels")},
    }


def capacity(params, load):
    frame = remap(load(params.file), {"slot": params.slot_column, "volume": params.volume_column}, ("slot", "volume"))
    if frame.empty or frame["slot"].isna().any():
        raise ValueError("Provide at least one row and a slot label for every row.")
    volumes = pd.to_numeric(frame["volume"], errors="coerce")
    if any(not math.isfinite(value) or value < 0 for value in volumes.astype(float)):
        raise ValueError("Contact volumes must be finite non-negative numbers.")
    rows = []
    for slot, volume in zip(frame["slot"], volumes):
        rate = volume * 60 / params.interval_minutes
        if rate * params.aht / 3600 > 1000:
            raise ValueError("Offered load exceeds 1,000 Erlangs in a slot. Check the duration and volume.")
        args = (params.sla, params.answer_seconds, params.occupancy)
        if not volume:
            agents, sla, occ, asa, abandon = 0, 1, 0, 0, 0
        elif params.method == "erlang_a":
            agents, sla, occ, asa, abandon = erlang_calculator.erlang_a_agents(rate, params.aht, params.patience, *args)
        else:
            agents, sla, occ, asa = erlang_calculator.erlang_c_agents(rate, params.aht, *args)
            abandon = 0
        paid_agents = math.ceil(agents / (1 - params.shrinkage))
        rows.append({"slot": str(slot), "contacts": float(volume), "agents": agents, "paid_agents": paid_agents,
                     "sla": sla, "occupancy": occ, "asa_seconds": asa, "abandonment": abandon,
                     "meets_targets": bool(sla >= params.sla and occ <= params.occupancy)})
    hours = sum(row["paid_agents"] for row in rows) * params.interval_minutes / 60
    total = sum(volumes)
    return {"summary": {"paid_hours": hours, "fte_equivalent": hours / params.hours_per_fte,
                        "weighted_sla": float(sum(r["sla"] * r["contacts"] for r in rows) / total) if total else None,
                        "cost": hours * params.hourly_cost, "peak_agents": max(r["paid_agents"] for r in rows)},
            "tables": {"Capacity slots": records(pd.DataFrame(rows))}}


def schedule(params, load):
    columns = {"slot": params.slot_column, **params.day_columns}
    frame = remap(load(params.file), columns, columns)
    demand, slots = demand_from_frame(frame, "slot", list(params.day_columns), params.first_slot, params.last_slot)
    if len(set(params.part_time)) != len(params.part_time) or any(
        name in {f"FT{i:02d}" for i in range(1, params.full_time + 1)} for name in params.part_time
    ):
        raise ValueError("Part-time names must be distinct and different from generated full-time names.")
    result = solve_schedule(demand, slots, {
        "N_FT_NORMAL": params.full_time, "PT32_NAMES": params.part_time,
        "FT_WEEKLY_HOURS_MAX": params.full_time_hours, "PT_WEEKLY_HOURS_MAX": params.part_time_hours,
        "ALLOW_8H_FRAGMENTED": params.split_shifts, "MAX_TIME_SECONDS": params.max_seconds,
        "MAX_DEFICIT_PER_SLOT": params.max_deficit,
        "REQUIRE_NON_FRAGMENTED_GUARD": False, "NUM_WORKERS": params.workers,
    })
    tables = {"Weekly summary": records(result.weekly_summary.rename_axis("Day").reset_index()),
              "Coverage": records(result.coverage), "Assignments": records(result.roster),
              "Operators": records(result.operator_summary.reset_index())}
    return {"summary": {"status": result.status, "seconds": result.wall_time_s, "objective": result.objective,
                        "bound": result.best_bound, "shifts": len(result.roster)}, "tables": tables,
            "versions": {"ortools": version("ortools")}}


def adherence(params, load):
    shifts = remap(load(params.schedule), params.schedule_columns, ("Agent", "ShiftStart", "ShiftEnd"))
    events = remap(load(params.activity), params.activity_columns, ("Agent", "Timestamp", "Status"))
    results = calculate_adherence(shifts, events)
    return {"summary": {"agents": len(results), "adherence_percent": float(
        results["Adherent Time (min)"].sum() / results["Scheduled Time (min)"].sum() * 100)},
        "tables": {"Adherence": records(results)}}


COMPUTE = {"forecast": forecast, "capacity": capacity, "schedule": schedule, "adherence": adherence}
