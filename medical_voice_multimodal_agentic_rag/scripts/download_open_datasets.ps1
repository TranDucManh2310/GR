param(
    [string]$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [switch]$SkipExtract
)

$ErrorActionPreference = "Stop"

$manifestPath = Join-Path $ProjectRoot "data\datasets_manifest.json"
$rawRoot = Join-Path $ProjectRoot "data\raw"
$archiveRoot = Join-Path $rawRoot "_archives"

New-Item -ItemType Directory -Force -Path $rawRoot | Out-Null
New-Item -ItemType Directory -Force -Path $archiveRoot | Out-Null

$manifest = Get-Content -Raw -Path $manifestPath | ConvertFrom-Json
$downloadable = $manifest.datasets | Where-Object {
    $_.access -eq "auto_download" -or $_.access -eq "auto_download_code_only"
} | Sort-Object priority

foreach ($dataset in $downloadable) {
    $archivePath = Join-Path $archiveRoot $dataset.archive
    $targetPath = Join-Path $rawRoot $dataset.target_dir

    Write-Host "==> $($dataset.id): $($dataset.name)"

    if (-not (Test-Path $archivePath)) {
        Write-Host "Downloading $($dataset.url)"
        Invoke-WebRequest -Uri $dataset.url -OutFile $archivePath
    } else {
        Write-Host "Archive exists: $archivePath"
    }

    if (-not $SkipExtract) {
        if (Test-Path $targetPath) {
            Write-Host "Extracted directory exists: $targetPath"
        } else {
            $tmpPath = Join-Path $rawRoot ("_tmp_" + $dataset.id)
            if (Test-Path $tmpPath) {
                Remove-Item -LiteralPath $tmpPath -Recurse -Force
            }
            New-Item -ItemType Directory -Force -Path $tmpPath | Out-Null
            Expand-Archive -LiteralPath $archivePath -DestinationPath $tmpPath -Force
            $expanded = Get-ChildItem -Path $tmpPath -Directory | Select-Object -First 1
            if ($null -eq $expanded) {
                throw "No expanded directory found for $($dataset.id)"
            }
            Move-Item -LiteralPath $expanded.FullName -Destination $targetPath
            Remove-Item -LiteralPath $tmpPath -Recurse -Force
            Write-Host "Extracted to $targetPath"
        }
    }
}

$manual = $manifest.datasets | Where-Object {
    $_.access -ne "auto_download" -and $_.access -ne "auto_download_code_only"
} | Sort-Object priority

Write-Host ""
Write-Host "Manual or credentialed datasets:"
foreach ($dataset in $manual) {
    Write-Host "- $($dataset.id) [$($dataset.access)]: $($dataset.url)"
}
