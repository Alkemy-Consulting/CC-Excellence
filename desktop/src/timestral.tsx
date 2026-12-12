import { useEffect, useState } from "react";
import { request } from "./api";

type Model = { size: string; bytes: number; revision: string; license_url: string; state: string; downloaded: number; message?: string };
type Catalog = { runtime_available: boolean; models: Model[] };

export function Timestral({ selectedSize, enabled, confirmed, change }: {
  selectedSize: string; enabled: boolean; confirmed: boolean;
  change: (size: string, enabled: boolean, confirmed: boolean) => void;
}) {
  const [catalog, setCatalog] = useState<Catalog>();
  const [error, setError] = useState("");
  useEffect(() => {
    let active = true;
    const load = () => request<Catalog>("/timestral").then(value => {
      if (active) setCatalog(value);
      return value;
    }).catch(reason => { if (active) setError(String(reason)); });
    void load();
    const timer = window.setInterval(() => { if (catalog?.models.some(model => model.state === "downloading")) void load(); }, 600);
    return () => { active = false; window.clearInterval(timer); };
  }, [catalog?.models.some(model => model.state === "downloading")]);
  const model = catalog?.models.find(value => value.size === selectedSize);
  async function getWeights() {
    setError("");
    try { setCatalog(await request<Catalog>("/timestral/download", "POST", { size: selectedSize, license_confirmed: confirmed })); }
    catch (reason) { setError(String(reason)); }
  }
  return <details>
    <summary>Timestral · Optional local model</summary>
    <p>The weights use Mistral’s Modified MIT license. The previous month’s global consolidated revenue of your
      company or employer must be at most US$20 million unless your use is covered by a commercial license.</p>
    {model && <p><a href={model.license_url} target="_blank" rel="noreferrer">Read the weights license</a></p>}
    {catalog && !catalog.runtime_available && <p>Timestral requires the optional CPU inference runtime.</p>}
    <label>Checkpoint<select value={selectedSize} disabled={!catalog?.runtime_available}
      onChange={event => change(event.target.value, false, confirmed)}>
      {catalog?.models.map(item => <option key={item.size} value={item.size}>
        {item.size} · {(item.bytes / 1e6).toFixed(1)} MB
      </option>)}
    </select></label>
    <div className="checks">
      <label><input type="checkbox" checked={confirmed} disabled={!catalog?.runtime_available}
        onChange={event => change(selectedSize, enabled && event.target.checked, event.target.checked)} />
        I confirm that my use is permitted by the weights license</label>
      <label><input type="checkbox" checked={enabled && confirmed && model?.state === "ready"}
        disabled={!confirmed || model?.state !== "ready"}
        onChange={event => change(selectedSize, event.target.checked, confirmed)} />Include Timestral in this run</label>
    </div>
    {model?.state === "downloading" ? <p role="status">
      <progress aria-label="Timestral download" max={model.bytes} value={model.downloaded} />
      {" "}{(model.downloaded / 1e6).toFixed(1)} MB downloaded
    </p> : model?.state === "ready" ? <p role="status">Checkpoint ready for offline inference.</p> :
      <button type="button" disabled={!confirmed || !catalog?.runtime_available} onClick={getWeights}>Download checkpoint</button>}
    {(error || model?.message) && <p className="error" role="alert">{error || model?.message}</p>}
  </details>;
}
