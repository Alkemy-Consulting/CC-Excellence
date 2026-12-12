import type { Dataset, Module, Run, RunSummary, Workspace } from "./api";

export function ModulePanel(props: {
  module: Module; workspace: Workspace; datasets: Dataset[];
  history: RunSummary[]; onRun: (run: Run) => void;
}) {
  return <section className="panel"><h2>Input datasets</h2>
    {props.datasets.length ? <ul>{props.datasets.map(file => <li key={file.id}>{file.name}</li>)}</ul> :
      <p>Import a dataset for {props.workspace.name} in Workspace.</p>}
  </section>;
}
