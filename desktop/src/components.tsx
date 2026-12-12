import { useEffect, useRef, useState } from "react";
import type { Row } from "./api";

export function ErrorNote({ error }: { error: string }) {
  const ref = useRef<HTMLParagraphElement>(null);
  useEffect(() => { if (error) ref.current?.focus(); }, [error]);
  return error ? <p className="error" role="alert" tabIndex={-1} ref={ref}>{error}</p> : null;
}

export function format(value: Row[string]) {
  if (value === null || value === undefined) return "—";
  if (typeof value === "number") return value.toLocaleString(undefined, { maximumFractionDigits: 3 });
  if (typeof value === "boolean") return value ? "Yes" : "No";
  if (Array.isArray(value)) return value.join(", ");
  return value;
}

export function Table({ title, rows }: { title: string; rows: Row[] }) {
  const [offset, setOffset] = useState(0);
  const fields = Object.keys(rows[0] ?? {});
  const size = 25;
  return <section className="panel">
    <h3>{title}</h3>
    {rows.length ? <>
      <div className="table-scroll" tabIndex={0} role="region" aria-label={title}>
        <table aria-label={title}>
          <thead><tr>{fields.map(field => <th scope="col" key={field}>{field}</th>)}</tr></thead>
          <tbody>{rows.slice(offset, offset + size).map((row, i) =>
            <tr key={offset + i}>{fields.map(field => <td key={field}>{format(row[field])}</td>)}</tr>)}</tbody>
        </table>
      </div>
      {rows.length > size && <div className="row pagination">
        <button type="button" disabled={!offset} onClick={() => setOffset(offset - size)}>Previous</button>
        <span aria-live="polite">{offset + 1}–{Math.min(offset + size, rows.length)} of {rows.length}</span>
        <button type="button" disabled={offset + size >= rows.length} onClick={() => setOffset(offset + size)}>Next</button>
      </div>}
    </> : <p>No rows.</p>}
  </section>;
}
