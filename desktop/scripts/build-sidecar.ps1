$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
Push-Location $root
try {
    $bin = 'desktop/src-tauri/binaries'
    $python = '.venv/Scripts/python.exe'
    $timestral = @()
    & $python -c "import importlib.util,sys; sys.exit(importlib.util.find_spec('timestral') is None)"
    if ($LASTEXITCODE -eq 0) {
        $timestral = @('--copy-metadata', 'timestral', '--copy-metadata', 'torch')
    }
    $ortools = & $python -c "import importlib.util,pathlib; print(pathlib.Path(importlib.util.find_spec('ortools').origin).parent / '.libs')"
    & $python -m PyInstaller --noconfirm --onefile --console --noupx --name 'ccx-sidecar-x86_64-pc-windows-msvc' --distpath $bin --workpath 'desktop/build/sidecar' --specpath 'desktop/build' --paths $root --collect-data prophet --copy-metadata prophet --add-binary "$ortools/*.dll:ortools/.libs" --exclude-module plotly --exclude-module pyarrow --exclude-module matplotlib --exclude-module pytest --copy-metadata pmdarima --copy-metadata statsmodels --copy-metadata ortools @timestral 'ccx_sidecar/__main__.py'
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}
