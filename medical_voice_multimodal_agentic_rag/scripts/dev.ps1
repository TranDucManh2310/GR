param(
  [int]$BackendPort = 8090,
  [int]$FrontendPort = 5174,
  [string]$PythonExe = "python",
  [switch]$Reload
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$backend = Join-Path $root "backend"
$frontend = Join-Path $root "frontend"
$projectPython = Join-Path $env:USERPROFILE "miniconda3\envs\medical-agentic-rag\python.exe"

if ($PythonExe -eq "python" -and (Test-Path $projectPython)) {
  $PythonExe = $projectPython
}

Write-Host "Starting Medical Agentic RAG backend on port $BackendPort..."
Write-Host "Using Python: $PythonExe"
$backendArgs = @("-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "$BackendPort")
if ($Reload) {
  $backendArgs += "--reload"
}
Start-Process -FilePath $PythonExe `
  -ArgumentList $backendArgs `
  -WorkingDirectory $backend `
  -WindowStyle Hidden

Write-Host "Starting Medical Agentic RAG frontend on port $FrontendPort..."
Start-Process -FilePath "npm.cmd" `
  -ArgumentList @("run", "dev", "--", "--host", "0.0.0.0", "--port", "$FrontendPort") `
  -WorkingDirectory $frontend `
  -WindowStyle Hidden

Write-Host "Backend:  http://127.0.0.1:$BackendPort/health"
Write-Host "API:      http://127.0.0.1:$BackendPort/api/v1/status"
Write-Host "Frontend: http://127.0.0.1:$FrontendPort/"
