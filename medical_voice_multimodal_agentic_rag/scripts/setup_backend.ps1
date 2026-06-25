param(
  [string]$PythonExe = "python"
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$backend = Join-Path $root "backend"
$projectPython = Join-Path $env:USERPROFILE "miniconda3\envs\medical-agentic-rag\python.exe"

if ($PythonExe -eq "python" -and (Test-Path $projectPython)) {
  $PythonExe = $projectPython
}

Write-Host "Using Python: $PythonExe"
& $PythonExe --version
& $PythonExe -m pip install -r (Join-Path $backend "requirements.txt")
& $PythonExe -c "import fastapi, uvicorn; print('backend deps ok:', fastapi.__version__, uvicorn.__version__)"
