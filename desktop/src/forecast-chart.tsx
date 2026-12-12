import { useEffect, useRef } from "react";
import type { Row } from "./api";

export function ForecastChart({ title, validation, forecast }: { title: string; validation: Row[]; forecast: Row[] }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    function draw() {
      if (!canvas || !ctx) return;
      const rows = [...validation, ...forecast];
      const max = Math.max(1, ...rows.flatMap(row => [Number(row.actual ?? 0), Number(row.upper ?? row.yhat)]));
      const colors = getComputedStyle(canvas);
      const text = colors.getPropertyValue("--color-muted-foreground").trim();
      const primary = colors.getPropertyValue("--color-accent").trim();
      const height = canvas.height - 44;
      const width = canvas.width - 80;
      const x = (index: number) => 56 + width * index / Math.max(1, rows.length - 1);
      const y = (value: number) => 12 + height * (1 - value / max);
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.font = "14px sans-serif";
      ctx.fillStyle = text;
      ctx.strokeStyle = colors.getPropertyValue("--color-border").trim();
      ctx.setLineDash([]);
      for (let step = 0; step <= 4; step++) {
        const value = max * step / 4;
        ctx.fillText(Math.round(value).toLocaleString(), 0, y(value) + 4, 50);
        ctx.beginPath(); ctx.moveTo(x(0), y(value)); ctx.lineTo(x(rows.length - 1), y(value)); ctx.stroke();
      }
      ctx.fillText(String(rows[0]?.ds ?? "").slice(0, 10), x(0), height + 38);
      ctx.textAlign = "right";
      ctx.fillText(String(rows.at(-1)?.ds ?? "").slice(0, 10), x(rows.length - 1), height + 38);
      ctx.textAlign = "left";
      ctx.fillStyle = primary;
      ctx.globalAlpha = .18;
      ctx.beginPath();
      rows.forEach((row, i) => ctx.lineTo(x(i), y(Number(row.upper ?? row.yhat))));
      for (let i = rows.length - 1; i >= 0; i--) ctx.lineTo(x(i), y(Number(rows[i].lower ?? rows[i].yhat)));
      ctx.closePath(); ctx.fill(); ctx.globalAlpha = 1;
      function trace(series: Row[], key: string, color: string, dash: number[]) {
        if (!ctx) return;
        ctx.beginPath(); ctx.strokeStyle = color; ctx.lineWidth = 2.5; ctx.setLineDash(dash);
        series.forEach((row, index) => ctx.lineTo(x(index), y(Number(row[key]))));
        ctx.stroke(); ctx.setLineDash([]);
      }
      trace(validation, "actual", text, []);
      trace(rows, "yhat", primary, [8, 5]);
    }
    draw();
    const observer = new MutationObserver(draw);
    observer.observe(document.documentElement, { attributeFilter: ["data-theme"] });
    return () => observer.disconnect();
  }, [validation, forecast]);

  return <section className="panel">
    <h3>{title}</h3>
    <p>Solid line · Actual holdout. Dashed line · Model forecast. Shaded area · 80% prediction interval.</p>
    <canvas className="forecast-chart" width={1000} height={260} ref={ref} role="img"
      aria-label="Actual and forecast contact volumes. The exact values are available in the tables below." />
  </section>;
}
