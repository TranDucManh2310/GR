param(
    [string]$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [string]$CrawlManifest = "",
    [string]$OutputRoot = "",
    [bool]$IncludeHtmlPages = $true,
    [int]$MaxHtmlPagesPerSource = 60
)

Write-Warning "This compatibility entry point now uses provenance-aware trusted-source curation."
$curator = Join-Path $PSScriptRoot "curate_trusted_medical_sources.ps1"
$params = @{
    ProjectRoot = $ProjectRoot
    IncludeHtmlPages = $IncludeHtmlPages
    MaxHtmlPagesPerSource = $MaxHtmlPagesPerSource
}
if ($CrawlManifest) { $params.CrawlManifest = $CrawlManifest }
if ($OutputRoot) { $params.OutputRoot = $OutputRoot }
& $curator @params
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
