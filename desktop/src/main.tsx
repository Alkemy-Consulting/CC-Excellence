import { useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import { createRoot } from "react-dom/client";
import { download, request, upload, type Dataset, type Module, type Preview, type RunSummary, type Workspace } from "./api";
import { ModulePanel } from "./modules";
import { ErrorNote, Table } from "./components";
import "../../design-system/cc-excellence/tokens.css";
import "./style.css";

type View = "workspace" | Module;
const tabs: Record<View, string> = {
  workspace: "Workspace", forecast: "Forecasting", capacity: "Capacity Sizing",
  schedule: "Workforce Management", adherence: "Adherence",
};

export function BusinessFields({ workspace }: { workspace: Workspace }) {
  return <div className="fields">
    <label>Default AHT (s)<input name="aht" type="number" min="1" defaultValue={workspace.settings.aht ?? 300} required /></label>
    <label>Default SLA (%)<input name="sla" type="number" min="1" max="99" defaultValue={(workspace.settings.sla ?? .8) * 100} required /></label>
    <label>Default shrinkage (%)<input name="shrinkage" type="number" min="0" max="94" defaultValue={(workspace.settings.shrinkage ?? .25) * 100} required /></label>
    <label>Hourly cost<input name="hourly_cost" type="number" min="0" step=".01" defaultValue={workspace.settings.hourly_cost ?? 0} required /></label>
    <label>Opening time<input name="first_slot" type="time" step="1800" defaultValue={workspace.settings.first_slot ?? "08:00"} required /></label>
    <label>Last staffed slot<input name="last_slot" type="time" step="1800" defaultValue={workspace.settings.last_slot ?? "19:30"} required /></label>
    <label>Holiday country code<input name="holidays_country" maxLength={2} placeholder="IT" defaultValue={workspace.settings.holidays_country ?? ""} /></label>
  </div>;
}

function WorkspacePanel({ workspace, data, uploadFile, update }: { workspace: Workspace; data: Dataset[]; uploadFile: (file: File) => Promise<void>; update: (workspace: Workspace) => void }) {
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");
  const [preview, setPreview] = useState<Preview>();
  const [busy, setBusy] = useState(false);
  const base = `/workspaces/${workspace.id}`;
  async function action(fn: () => Promise<void>) {
    setBusy(true); setError(""); setStatus("");
    try { await fn(); } catch (reason) { setError(String(reason)); } finally { setBusy(false); }
  }
  function save(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = new FormData(e.currentTarget);
    void action(async () => {
      const updated = await request<Workspace>(base, "PUT", {
        name: form.get("name"), notes: form.get("notes"),
        settings: { aht: Number(form.get("aht")), sla: Number(form.get("sla")) / 100,
          shrinkage: Number(form.get("shrinkage")) / 100, hourly_cost: Number(form.get("hourly_cost")),
          first_slot: form.get("first_slot"), last_slot: form.get("last_slot"),
          holidays_country: String(form.get("holidays_country")).toUpperCase() },
      });
      update(updated); setStatus("Workspace saved.");
    });
  }
  return <>
    <ErrorNote error={error} />
    <p role="status">{status}</p>
    <div className="workspace-grid">
      <form className="panel" onSubmit={save}>
        <h2>Client details</h2>
        <label>Client name<input name="name" defaultValue={workspace.name} maxLength={160} required /></label>
        <BusinessFields workspace={workspace} />
        <label>Notes<textarea name="notes" rows={4} defaultValue={workspace.notes} /></label>
        <div className="row">
          <button type="submit" className="primary" disabled={busy}>Save workspace</button>
          <button type="button" disabled={busy} onClick={() => action(() => download(base + "/backup", workspace.name + ".ccx.zip"))}>Back up workspace</button>
        </div>
      </form>
      <section className="panel">
        <h2>Datasets</h2>
        <label>Import CSV or Excel<input type="file" accept=".csv,.tsv,.txt,.xlsx,.xlsm,.xls" disabled={busy} onChange={(e) => {
          const file = e.target.files?.[0]; e.target.value = "";
          if (file) void action(async () => { await uploadFile(file); setStatus(`Imported ${file.name}.`); });
        }} /></label>
        {data.length ? <ul className="list">{data.map(file => <li key={file.id}>
          <button disabled={busy} onClick={() => action(async () => { setPreview(await request<Preview>(`${base}/datasets/${file.id}`)); })}>{file.name}</button>
        </li>)}</ul> : <p>Import a file to begin a run.</p>}
      </section>
    </div>
    {preview && <Table key={JSON.stringify(preview.preview)} title={`Dataset preview · ${preview.rows.toLocaleString()} rows`} rows={preview.preview} />}
  </>;
}

function Palette({ setView, close }: { setView: (view: View) => void; close: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [query, setQuery] = useState("");
  const dismiss = () => dialog.current?.close();
  const matching = (Object.keys(tabs) as View[]).filter(view => tabs[view].toLowerCase().includes(query.toLowerCase()));
  useEffect(() => { dialog.current?.showModal(); }, []);
  return <dialog ref={dialog} onClose={close} aria-labelledby="commands-title">
    <h2 id="commands-title">Go to</h2>
    <label>Find a module<input autoFocus value={query} onChange={e => setQuery(e.target.value)}
      onKeyDown={e => { if (e.key === "Enter" && matching.length) { setView(matching[0]); dismiss(); } }} /></label>
    {matching.map(view => <button key={view} className="command" onClick={() => { setView(view); dismiss(); }}>{tabs[view]}</button>)}
    {!matching.length && <p>No matching module.</p>}
    <button className="command" onClick={dismiss}>Close</button>
  </dialog>;
}

function ClientView({ workspace, view, update }: { workspace: Workspace; view: View; update: (workspace: Workspace) => void }) {
  const [data, setData] = useState<Dataset[]>([]);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [error, setError] = useState("");
  const base = `/workspaces/${workspace.id}`;
  useEffect(() => {
    let active = true;
    Promise.all([request<Dataset[]>(base + "/datasets"), request<RunSummary[]>(base + "/runs")])
      .then(([files, history]) => { if (active) { setData(files); setRuns(history); } })
      .catch(reason => { if (active) setError(String(reason)); });
    return () => { active = false; };
  }, [base]);
  async function uploadFile(file: File) {
    const dataset = await upload<Dataset>(base + "/datasets", file);
    setData(previous => [...previous, dataset].sort((a, b) => a.name.localeCompare(b.name)));
  }
  return <>
    <ErrorNote error={error} />
    {view === "workspace" ? <WorkspacePanel workspace={workspace} data={data} uploadFile={uploadFile} update={update} /> :
      <ModulePanel key={view} module={view} workspace={workspace} datasets={data} history={runs.filter(r => r.parameters.module === view)}
        onRun={run => setRuns(previous => [run, ...previous])} />}
  </>;
}

function App() {
  const [workspaces, setWorkspaces] = useState<Workspace[]>([]);
  const [selected, setSelected] = useState(() => localStorage.getItem("ccx.workspace") ?? "");
  const [view, setView] = useState<View>("workspace");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [working, setWorking] = useState(false);
  const [palette, setPalette] = useState(false);
  const [theme, setTheme] = useState(() => localStorage.getItem("ccx.theme") ?? "light");
  const themeToggle = () => setTheme(value => value === "light" ? "dark" : "light");

  useEffect(() => {
    request("/health").then(() => request<Workspace[]>("/workspaces")).then(items => {
      setWorkspaces(items);
      setSelected(id => items.some(item => item.id === id) ? id : items[0]?.id ?? "");
    }).catch(reason => setError(String(reason))).finally(() => setLoading(false));
  }, []);
  useEffect(() => { localStorage.setItem("ccx.workspace", selected); }, [selected]);
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("ccx.theme", theme);
  }, [theme]);
  useEffect(() => {
    function keyboard(e: KeyboardEvent) {
      if (!(e.ctrlKey || e.metaKey)) return;
      if (e.key.toLowerCase() === "k") { e.preventDefault(); setPalette(true); }
      if (e.altKey && /^[1-5]$/.test(e.key)) { e.preventDefault(); setView((Object.keys(tabs) as View[])[Number(e.key) - 1]); }
    }
    window.addEventListener("keydown", keyboard);
    return () => window.removeEventListener("keydown", keyboard);
  }, []);

  const workspace = workspaces.find(item => item.id === selected);
  function openClient(client: Workspace) {
    setWorkspaces(items => [...items, client].sort((a, b) => a.name.localeCompare(b.name)));
    setSelected(client.id);
    setView("workspace");
  }
  async function changeClient(fn: () => Promise<Workspace>) {
    setWorking(true); setError("");
    try { openClient(await fn()); } catch (reason) { setError(String(reason)); } finally { setWorking(false); }
  }
  let content: ReactNode;
  if (loading) content = <p role="status">Starting local engine…</p>;
  else if (workspace) content = <ClientView key={workspace.id} workspace={workspace} view={view}
    update={next => setWorkspaces(items => items.map(item => item.id === next.id ? next : item))} />;
  else content = <p>Create a client workspace or restore a backup to get started.</p>;

  return <>
    <a className="skip" href="#main">Skip to content</a>
    <header className="top"><strong>CC Excellence</strong><div className="row">
      <button onClick={() => setPalette(true)}>Go to <kbd>Ctrl K</kbd></button>
      <button onClick={themeToggle}>{theme === "light" ? "Dark mode" : "Light mode"}</button>
    </div></header>
    <div className="layout">
      <aside className="sidebar">
        <label>Active client<select value={selected} disabled={loading || !workspaces.length} onChange={e => setSelected(e.target.value)}>
          {!selected && <option value="">Select a client</option>}
          {workspaces.map(client => <option key={client.id} value={client.id}>{client.name}</option>)}
        </select></label>
        <nav aria-label="Modules">{(Object.keys(tabs) as View[]).map(key =>
          <button key={key} aria-current={key === view ? "page" : undefined} onClick={() => setView(key)}>{tabs[key]}</button>)}</nav>
        <form className="new-client" onSubmit={e => {
          e.preventDefault();
          const form = e.currentTarget;
          const name = new FormData(form).get("client-name");
          void changeClient(async () => { const client = await request<Workspace>("/workspaces", "POST", { name }); form.reset(); return client; });
        }}>
          <label>New client<input name="client-name" maxLength={160} required /></label>
          <button type="submit" disabled={working || loading}>Create workspace</button>
        </form>
        <label>Restore backup<input type="file" accept=".zip" disabled={working || loading} onChange={e => {
          const file = e.target.files?.[0]; e.target.value = "";
          if (file) void changeClient(() => upload<Workspace>("/workspace-import", file));
        }} /></label>
      </aside>
      <main id="main" tabIndex={-1}>
        {workspace && <p className="client-name">{workspace.name}</p>}
        <h1>{tabs[view]}</h1>
        <ErrorNote error={error} />
        {content}
      </main>
    </div>
    {palette && <Palette setView={setView} close={() => setPalette(false)} />}
  </>;
}

createRoot(document.getElementById("root")!).render(<App />);
