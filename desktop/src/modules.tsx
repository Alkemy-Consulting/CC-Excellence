import { useEffect, useState, type FormEvent } from "react";
import { download, request, type Dataset, type Module, type Parameters, type Preview, type Quality, type Run, type RunSummary, type Scenario, type Workspace } from "./api";
import { ErrorNote, Table, format } from "./components";
import { ForecastChart } from "./forecast-chart";
import { Timestral } from "./timestral";

const modelOptions = [
  ["seasonal_naive", "Seasonal naive"], ["holt_winters", "Holt-Winters"],
  ["arima", "ARIMA"], ["sarima", "SARIMA"], ["prophet", "Prophet"],
];
const days = ["LUN", "MAR", "MER", "GIO", "VEN", "SAB"];
type FileMapping = { id: string; sheet?: string };

function DataMapping({ name, label, base, datasets, fields, initial, optional = [], suggest = {}, onPreview }: {
  name: string; label: string; base: string; datasets: Dataset[];
  fields: Record<string, string>; initial?: Parameters; optional?: string[]; suggest?: Record<string, string>;
  onPreview?: (preview: Preview | undefined) => void;
}) {
  const saved = initial?.[name] as FileMapping | undefined;
  const [id, setId] = useState(saved?.id ?? "");
  const [sheet, setSheet] = useState(saved?.sheet ?? "");
  const [preview, setPreview] = useState<Preview>();
  const [error, setError] = useState("");
  useEffect(() => {
    let active = true;
    setPreview(undefined); setError(""); onPreview?.(undefined);
    if (id) request<Preview>(`${base}/datasets/${id}${sheet ? `?sheet=${encodeURIComponent(sheet)}` : ""}`)
      .then(result => { if (active) { setPreview(result); onPreview?.(result); } })
      .catch(reason => { if (active) setError(String(reason)); });
    return () => { active = false; };
  }, [base, id, sheet]);

  return <fieldset>
    <legend>{label}</legend>
    <div className="fields">
      <label>Dataset<select name={name} value={id} onChange={e => { setId(e.target.value); setSheet(""); }} required>
        <option value="">Select a file</option>
        {datasets.map(file => <option key={file.id} value={file.id}>{file.name}</option>)}
      </select></label>
      {!!preview?.sheets.length && <label>Sheet<select name={name + "_sheet"} value={sheet} onChange={e => setSheet(e.target.value)}>
        <option value="">First sheet</option>{preview.sheets.map(tab => <option key={tab}>{tab}</option>)}
      </select></label>}
      {preview && Object.entries(fields).map(([field, title]) => {
        const savedField = (initial?.[name + "_columns"] as Record<string, string> | undefined)?.[field] ?? initial?.[field];
        const detected = suggest[field] ?? (field in preview.suggested_mapping ?
          preview.suggested_mapping[field as keyof Preview["suggested_mapping"]] : undefined);
        const defaultValue = [savedField, detected, field, title].find(value => typeof value === "string" && preview.columns.includes(value));
        return <label key={field}>{title}<select name={name + "_" + field} defaultValue={String(defaultValue ?? "")} required={!optional.includes(field)}>
          <option value="">Select a column</option>
          {preview.columns.map(column => <option key={column}>{column}</option>)}
        </select></label>;
      })}
    </div>
    {id && !preview && !error && <p role="status">Reading dataset…</p>}
    <ErrorNote error={error} />
  </fieldset>;
}

function Numeric({ name, label, value, min, max, step = 1 }: { name: string; label: string; value: number; min: number; max?: number; step?: number }) {
  return <label>{label}<input type="number" name={name} defaultValue={value} min={min} max={max} step={step} required /></label>;
}

export function ModulePanel({ module, workspace, datasets, history, onRun }: {
  module: Module; workspace: Workspace; datasets: Dataset[]; history: RunSummary[]; onRun: (run: Run) => void;
}) {
  const base = `/workspaces/${workspace.id}`;
  const [run, setRun] = useState<Run>();
  const [scenarios, setScenarios] = useState<Scenario[]>([]);
  const [baseline, setBaseline] = useState<Run>();
  const [editor, setEditor] = useState<{ key: number; parameters?: Parameters; name?: string; id?: string }>({ key: 0 });
  const [preview, setPreview] = useState<Preview>();
  const [quality, setQuality] = useState<Quality>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [status, setStatus] = useState("");
  const params = editor.parameters;
  const runUsedTimestral = (run?.parameters.models as string[] | undefined)?.includes("timestral");
  const [timestral, setTimestral] = useState({ size: "5M", enabled: false, confirmed: false });

  useEffect(() => {
    let active = true;
    request<Scenario[]>(base + "/scenarios").then(items => {
      if (active) setScenarios(items.filter(item => item.parameters.module === module));
    }).catch(reason => { if (active) setError(String(reason)); });
    return () => { active = false; };
  }, [base, module]);

  async function action(message: string, callback: () => Promise<void>) {
    setError(""); setStatus(message); setBusy(true);
    try { await callback(); } catch (reason) { setStatus(""); setError(String(reason)); } finally { setBusy(false); }
  }
  function payload(form: FormData): Parameters {
    const str = (key: string) => String(form.get(key) ?? "").trim();
    const num = (key: string) => Number(form.get(key));
    function file(key: string) {
      if (!str(key)) throw new Error("Select the datasets before continuing.");
      return { id: str(key), sheet: str(key + "_sheet") || null };
    }
    function columns(key: string, keys: string[]) {
      return Object.fromEntries(keys.map(field => [field, str(key + "_" + field)]).filter(([, column]) => column));
    }
    if (module === "adherence") return {
      module, schedule: file("schedule"), activity: file("activity"),
      schedule_columns: columns("schedule", ["Agent", "ShiftStart", "ShiftEnd"]),
      activity_columns: columns("activity", ["Agent", "Timestamp", "Status"]),
    };
    if (!preview) throw new Error("Wait for the dataset to finish loading.");
    if (module === "forecast") {
      const models = form.getAll("models");
      if (timestral.enabled && timestral.confirmed) models.push("timestral");
      if (!models.length) throw new Error("Select at least one forecasting model.");
      return { module, file: file("file"), date_column: str("file_date_column"),
        value_column: str("file_value_column"), horizon: num("horizon"), models,
        holidays_country: str("holidays_country") || null,
        timestral_size: timestral.size, timestral_license_confirmed: timestral.confirmed };
    }
    if (module === "capacity") return {
      module, file: file("file"), slot_column: str("file_slot_column"), volume_column: str("file_volume_column"),
      aht: num("aht"), sla: num("sla") / 100, answer_seconds: num("answer_seconds"), occupancy: num("occupancy") / 100,
      shrinkage: num("shrinkage") / 100, hourly_cost: num("hourly_cost"), interval_minutes: num("interval_minutes"),
      patience: num("patience"), hours_per_fte: num("hours_per_fte"), method: str("method"),
    };
    return {
      module, file: file("file"), slot_column: str("file_slot_column"),
      day_columns: columns("file", days), first_slot: str("first_slot"), last_slot: str("last_slot"),
      full_time: num("full_time"), part_time: str("part_time").split(",").map(name => name.trim()).filter(Boolean),
      split_shifts: form.has("split_shifts"), max_seconds: num("max_seconds"), max_deficit: num("max_deficit"),
    };
  }
  async function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = new FormData(e.currentTarget);
    const intent = (e.nativeEvent as SubmitEvent).submitter?.getAttribute("value") ?? "run";
    await action(intent === "run" ? "Calculating locally…" : "Validating input…", async () => {
      if (intent === "quality") {
        const dataset = String(form.get("file"));
        const results = await request<Quality>(`${base}/datasets/${dataset}/quality`, "POST", {
          date_column: form.get("file_date_column"), value_column: form.get("file_value_column"), sheet: form.get("file_sheet"),
        });
        setQuality(results); setStatus("Quality checks complete."); return;
      }
      const parameters = payload(form);
      const name = String(form.get("name"));
      if (intent === "scenario" || intent === "copy") {
        const existing = intent === "scenario" ? editor.id : undefined;
        const saved = await request<Scenario>(base + "/scenarios" + (existing ? `/${existing}` : ""),
          existing ? "PUT" : "POST", { name, parameters });
        setScenarios(items => [...items.filter(item => item.id !== saved.id), saved]);
        setEditor(current => ({ ...current, id: saved.id, parameters, name }));
        setStatus("Scenario saved."); return;
      }
      const result = await request<Run>(base + "/runs", "POST", { name, parameters });
      setRun(result); onRun(result); setStatus("Run saved.");
    });
  }
  const numeric = (name: string, label: string, value: number, min: number, max?: number, step?: number) =>
    <Numeric key={name} name={name} label={label} value={value} min={min} max={max} step={step} />;
  const amount = (name: string, fallback: number, multiplier = 1) => Number(params?.[name] ?? fallback) * multiplier;
  const input = (name: string, label: string, value: string, type = "text") =>
    <label key={name}>{label}<input name={name} type={type} defaultValue={String(params?.[name] ?? value)} /></label>;
  const forecastFields = { date_column: "Timestamp", value_column: "Contact volume" };
  const capacityFields = { slot_column: "Slot or date", volume_column: "Contacts in slot" };
  const scheduleFields = { slot_column: "Half-hour slot", ...Object.fromEntries(days.map(day => [day, day])) };
  const initial = module === "schedule" && params ? { ...params, file_columns: { ...(params.day_columns as Record<string, string>), slot_column: String(params.slot_column) } } : params;
  return <>
    <ErrorNote error={error} />
    <p role="status">{status}</p>
    {!datasets.length ? <p>Import a dataset from Workspace to start an analysis.</p> : <>
      <div className="workspace-grid">
        <form className="panel" onSubmit={submit} key={editor.key}>
          <h2>Run settings</h2>
          <label>Run or scenario name<input name="name" defaultValue={editor.name ?? "Baseline"} maxLength={160} required /></label>
          {module === "adherence" ? <>
            <DataMapping name="schedule" label="Scheduled shifts" base={base} datasets={datasets} initial={params}
              fields={{ Agent: "Agent", ShiftStart: "Shift start", ShiftEnd: "Shift end" }} />
            <DataMapping name="activity" label="Activity log" base={base} datasets={datasets} initial={params}
              fields={{ Agent: "Agent", Timestamp: "Timestamp", Status: "Status" }} />
            <p>Available and On Call count as adherent time during a shift.</p>
          </> : <DataMapping name="file" label="Input mapping" base={base} datasets={datasets} initial={initial}
            fields={module === "forecast" ? forecastFields : module === "capacity" ? capacityFields : scheduleFields}
            optional={module === "schedule" ? days : []} onPreview={setPreview}
            suggest={{ date_column: preview?.suggested_mapping.date_col ?? "", value_column: preview?.suggested_mapping.value_col ?? "",
              slot_column: "SLOT ORARIO", volume_column: "LUN" }} />}
          {module === "forecast" && <>
            <div className="fields">{numeric("horizon", "Forecast steps", amount("horizon", 14), 1, 1024)}
              {input("holidays_country", "Prophet holidays (country code)", workspace.settings.holidays_country ?? "")}</div>
            <fieldset><legend>Models to compare</legend><div className="row checks">
              {modelOptions.map(([key, title]) => <label key={key}><input name="models" value={key} type="checkbox"
                defaultChecked={(params?.models as string[] | undefined)?.includes(key) ?? ["seasonal_naive", "holt_winters", "prophet"].includes(key)} />{title}</label>)}
            </div>
              <Timestral selectedSize={timestral.size} enabled={timestral.enabled} confirmed={timestral.confirmed}
                change={(size, enabled, confirmed) => setTimestral({ size, enabled, confirmed })} />
            </fieldset>
          </>}
          {module === "capacity" && <div className="fields">
            <label>Queue model<select name="method" defaultValue={String(params?.method ?? "erlang_c")}>
              <option value="erlang_c">Erlang C</option><option value="erlang_a">Erlang A</option></select></label>
            {numeric("interval_minutes", "Slot minutes", amount("interval_minutes", 30), 5, 1440)}
            {numeric("aht", "AHT (s)", amount("aht", workspace.settings.aht ?? 300), 1, 7200)}
            {numeric("sla", "SLA (%)", amount("sla", workspace.settings.sla ?? .8, 100), 1, 99)}
            {numeric("answer_seconds", "Answer target (s)", amount("answer_seconds", 20), 0, 3600)}
            {numeric("occupancy", "Maximum occupancy (%)", amount("occupancy", .85, 100), 1, 100)}
            {numeric("shrinkage", "Shrinkage (%)", amount("shrinkage", workspace.settings.shrinkage ?? .25, 100), 0, 94)}
            {numeric("patience", "Patience (s, Erlang A)", amount("patience", 120), 1, 7200)}
            {numeric("hours_per_fte", "Hours per FTE", amount("hours_per_fte", 40), 1, 168, .5)}
            {numeric("hourly_cost", "Hourly cost", amount("hourly_cost", workspace.settings.hourly_cost ?? 0), 0, undefined, .01)}
          </div>}
          {module === "schedule" && <>
            <div className="fields">
              {input("first_slot", "First slot", workspace.settings.first_slot ?? "08:00", "time")}
              {input("last_slot", "Last slot", workspace.settings.last_slot ?? "19:30", "time")}
              {numeric("full_time", "Full-time staff", amount("full_time", 22), 0, 200)}
              {input("part_time", "Part-time staff names (CSV)", "")}
              {numeric("max_seconds", "Solver limit (s)", amount("max_seconds", 30), 1, 3600)}
              {numeric("max_deficit", "Maximum deficit per slot", amount("max_deficit", 13), 0, 200)}
            </div>
            <div className="checks"><label><input name="split_shifts" type="checkbox" defaultChecked={Boolean(params?.split_shifts ?? true)} />Allow split shifts</label></div>
          </>}
          <div className="row">
            <button type="submit" className="primary" value="run" disabled={busy}>Run analysis</button>
            {module === "forecast" && <button type="submit" value="quality" disabled={busy || !preview}>Check data quality</button>}
            <button type="submit" value="scenario" disabled={busy}>Save scenario</button>
            {editor.id && <button type="submit" value="copy" disabled={busy}>Duplicate scenario</button>}
          </div>
        </form>
        <section className="panel">
          <h2>Scenarios</h2>
          {scenarios.length ? <ul className="list">{scenarios.map(item => <li key={item.id}>
            <button disabled={busy} onClick={() => {
              setEditor(current => ({ key: current.key + 1, ...item }));
              setQuality(undefined);
              setTimestral({ size: String(item.parameters.timestral_size ?? "5M"), enabled: false, confirmed: false });
            }}>{item.name}</button>
          </li>)}</ul> : <p>No saved scenarios.</p>}
          <h2>Run history</h2>
          {history.length ? <ul className="list">{history.map(item => <li key={item.id} className="row">
            <button disabled={busy} onClick={() => action("Opening run…", async () => {
              setRun(await request<Run>(`${base}/runs/${item.id}`)); setStatus("");
            })}>{item.name} · {new Date(item.created_at).toLocaleString()}</button>
            {module === "capacity" && <button disabled={busy} onClick={() => action("Opening baseline…", async () => {
              setBaseline(await request<Run>(`${base}/runs/${item.id}`)); setStatus("Comparison baseline selected.");
            })}>Set baseline</button>}
          </li>)}</ul> : <p>No saved runs.</p>}
        </section>
      </div>
      {preview && <details><summary>Preview input · {preview.rows.toLocaleString()} rows</summary>
        <Table key={JSON.stringify(preview.preview)} title="Input rows" rows={preview.preview} /></details>}
      {(quality ?? run?.result.quality) && <section className="panel"><h2>Data quality</h2>
        <p>Frequency { (quality ?? run?.result.quality)?.frequency_label }</p>
        {(quality ?? run?.result.quality)?.issues.map(issue => <p key={issue.code}><strong>{issue.level}</strong> · {issue.message}</p>)}
      </section>}
    </>}
    {run && <section aria-label="Run results">
      <div className="panel"><h2>{run.name}</h2><p>{new Date(run.created_at).toLocaleString()} · Engine {run.engine_version}</p>
        <dl className="stats">{Object.entries(run.result.summary).map(([label, value]) => <div key={label}>
          <dt>{label.replaceAll("_", " ")}</dt><dd>{format(value)}</dd></div>)}</dl>
        <div className="row">
          <button disabled={busy} onClick={() => action("Re-running locally…", async () => {
            const result = await request<Run>(`${base}/runs/${run.id}/rerun?license_confirmed=${timestral.confirmed}`, "POST");
            setRun(result); onRun(result); setStatus("Run saved.");
          })}>Run again</button>
          {["csv", "xlsx", "pdf"].map(extension => <button key={extension} disabled={busy} onClick={() =>
            action("Preparing export…", async () => {
              await download(`${base}/runs/${run.id}/export/${extension}`, run.name + "." + extension);
              setStatus("Export ready.");
            })}>Export {extension.toUpperCase()}</button>)}
        </div>
      </div>
      {baseline && module === "capacity" && <Table key={baseline.id + run.id} title="Scenario comparison"
        rows={Object.keys(run.result.summary).map(metric => ({
          metric: metric.replaceAll("_", " "), baseline: baseline.result.summary[metric], current: run.result.summary[metric],
        }))} />}
      {module === "forecast" && Object.entries(run.result.tables).filter(([title]) => title.endsWith(" forecast")).map(([title, rows]) =>
        <ForecastChart key={run.id + title} title={title} forecast={rows}
          validation={run.result.tables[title.replace(/ forecast$/, " validation")] ?? []} />)}
      {Object.entries(run.result.tables).map(([name, rows]) => <Table key={run.id + name} title={name} rows={rows} />)}
    </section>}
  </>;
}
