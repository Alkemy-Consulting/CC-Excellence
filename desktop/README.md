# CC Excellence on Windows

A Tauri 2 shell hosts the React/TypeScript interface. Rust starts the frozen Python process and keeps its stdin pipe open. The Python process binds to an OS-assigned port on `127.0.0.1` and passes a fresh bearer token to Rust over the process pipe. The webview calls Rust commands. Workspace and result data are stored in SQLite in the Windows local app data directory. Closing the desktop app closes the pipe and stops the sidecar.

## Build on Windows x64

Prerequisites are Node.js LTS, the stable Rust MSVC toolchain, Microsoft C++ Build Tools with the Windows SDK, WebView2, Python 3.12 and Git. Run these commands from the repository root in a Developer PowerShell:

```powershell
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r ccx_sidecar/requirements.txt pyinstaller
.venv/Scripts/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
.venv/Scripts/python -m pip install -r ccx_sidecar/requirements-timestral.txt
npm.cmd --prefix desktop ci
powershell -ExecutionPolicy Bypass -File desktop/scripts/build-sidecar.ps1
npm.cmd --prefix desktop run tauri build
```

The current-user NSIS installer is generated under `desktop/src-tauri/target/release/bundle/nsis/`. The installer includes the WebView2 offline installer for computers without the runtime. Neither Python nor Node is required to run the installed application.

To run the desktop API integration tests and shared engine tests from the same environment:

```powershell
.venv/Scripts/python -m pip install -r requirements.txt pytest httpx
.venv/Scripts/python -m pytest -q tests
```

## Timestral

The build uses [Mistral's official inference package](https://github.com/mistralai/timestral/tree/a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff), licensed under Apache 2.0. Checkpoints are separate and use [Mistral's Modified MIT license](https://huggingface.co/mistralai/Timestral-5M/raw/bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f/LICENSE). The license requires the attribution and permission notice to accompany the checkpoint and restricts use based on the previous month's global consolidated revenue of the user's company or employer.

Timestral is opt-in. The initial CPU checkpoint choice is 5M (20.8 MB). A confirmed download retrieves the versioned config, weight file and license from Hugging Face and verifies the weight file before making it available locally. Forecasting then reads the checkpoint from disk and uses the same chronological holdout and scoring as the other models. The official inference runtime is a build-time dependency. Its omission yields a smaller build with Timestral unavailable.
