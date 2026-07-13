param(
    [string]$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [ValidateSet("Vietnam", "International", "All")]
    [string]$Scope = "All",
    [string[]]$SourceIds = @(),
    [int]$MaxDownloadsPerSource = 120,
    [int]$MaxPagesPerSource = 100,
    [int]$MaxDepth = 2,
    [int]$DelayMs = 0,
    [switch]$IncludeHtmlPages,
    [switch]$DryRun
)

$crawler = Join-Path $PSScriptRoot "download_vietnam_official_sources.ps1"
& $crawler -ProjectRoot $ProjectRoot -Scope $Scope -SourceIds $SourceIds `
    -MaxDownloadsPerSource $MaxDownloadsPerSource -MaxPagesPerSource $MaxPagesPerSource `
    -MaxDepth $MaxDepth -DelayMs $DelayMs -IncludeHtmlPages:$IncludeHtmlPages -DryRun:$DryRun
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
