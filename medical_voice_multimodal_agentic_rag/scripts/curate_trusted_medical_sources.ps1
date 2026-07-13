param(
    [string]$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [string]$CrawlManifest = "",
    [string]$OutputRoot = "",
    [bool]$IncludeHtmlPages = $true,
    [int]$MaxHtmlPagesPerSource = 60
)

$ErrorActionPreference = "Stop"
if (-not $CrawlManifest) { $CrawlManifest = Join-Path $ProjectRoot "data\raw\trusted_medical\crawl_manifest.csv" }
if (-not $OutputRoot) { $OutputRoot = Join-Path $ProjectRoot "data\processed\trusted_medical_curated" }
if (-not (Test-Path -LiteralPath $CrawlManifest)) { throw "Crawl manifest does not exist: $CrawlManifest" }

$manifestPath = Join-Path $OutputRoot "curation_manifest.csv"
$summaryPath = Join-Path $OutputRoot "README.md"
$supportedExtensions = @(".pdf", ".html", ".htm", ".txt", ".md", ".json", ".xml", ".docx", ".xlsx", ".pptx")
$clinicalTerms = @(
    "chan doan", "dieu tri", "phac do", "guideline", "clinical", "benh", "trieu chung", "xet nghiem",
    "procedure", "treatment", "thuoc", "duoc", "dosage", "dose", "contraindication", "warning",
    "adr", "adverse", "canh bao", "an toan", "vaccine", "vac-xin", "tiem chung", "prevention"
)
$noiseTerms = @("tuyen dung", "tuyen sinh", "moi thau", "du thao")

function New-Dir([string]$Path) { New-Item -ItemType Directory -Force -Path $Path | Out-Null }
function Clean-FileName([string]$Value) {
    $safe = ($Value -replace "[^A-Za-z0-9._-]+", "-").Trim("-")
    if ($safe.Length -gt 150) { $safe = $safe.Substring($safe.Length - 150) }
    if (-not $safe) { return "document" }
    return $safe
}
function Contains-Any([string]$Text, [string[]]$Terms) {
    $lower = $Text.ToLowerInvariant()
    foreach ($term in $Terms) { if ($lower.Contains($term.ToLowerInvariant())) { return $true } }
    return $false
}
function Get-TextSample([string]$Path) {
    if ([IO.Path]::GetExtension($Path).ToLowerInvariant() -notin @(".html", ".htm", ".txt", ".md", ".json", ".xml")) { return "" }
    try {
        $text = Get-Content -Raw -LiteralPath $Path -ErrorAction Stop
        $text = $text -replace '(?is)<(script|style|nav|footer|header)[^>]*>.*?</\1>', ' '
        $text = $text -replace '(?is)<[^>]+>', ' '
        if ($text.Length -gt 200000) { return $text.Substring(0, 200000) }
        return $text
    } catch { return "" }
}
function Get-Category([string]$SourceId, [string]$Topics, [string]$Url, [string]$SearchText) {
    if ($SourceId -in @("who_guidelines", "nice_guidance")) {
        if ($Url -match '(?i)(medicines-practice|drug|medicine|pharmac|dosage)') { return "medication" }
        return "clinical_guideline"
    }
    $key = ($Topics + " " + $SearchText).ToLowerInvariant()
    if ($key -match 'drug|medicine|medication|pharmac|adr|thuoc|duoc|dosage|contraindication') { return "medication" }
    if ($key -match 'vaccin|prevention|public_health|infectious|tiem.chung|phong.chong') { return "prevention_public_health" }
    if ($key -match 'procedure|quy.trinh|surgery|phau.thuat') { return "clinical_procedure" }
    if ($key -match 'diagnosis|treatment|clinical|guideline|chan.doan|dieu.tri|phac.do') { return "clinical_guideline" }
    return "medical_reference"
}

New-Dir $OutputRoot
$priorByHash = @{}
if (Test-Path -LiteralPath $manifestPath) {
    foreach ($priorRow in (Import-Csv -LiteralPath $manifestPath)) {
        if ($priorRow.sha256 -and $priorRow.status -eq "included") {
            $key = [string]$priorRow.sha256
            $priorByHash[$key] = $priorRow
        }
    }
}
$filesRoot = Join-Path $OutputRoot "files"
# Curated files are derived output. Rebuild this directory so a second run
# cannot leave stale files in an old category and ingest duplicates.
if (Test-Path -LiteralPath $filesRoot) {
    $resolvedOutput = [IO.Path]::GetFullPath($OutputRoot).TrimEnd([IO.Path]::DirectorySeparatorChar)
    $resolvedFiles = [IO.Path]::GetFullPath($filesRoot)
    if (-not $resolvedFiles.StartsWith($resolvedOutput + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to clean derived files outside OutputRoot: $resolvedFiles"
    }
    Remove-Item -LiteralPath $resolvedFiles -Recurse -Force
}
New-Dir $filesRoot
$rows = New-Object 'System.Collections.Generic.List[object]'
$seenHashes = @{}
$htmlCounts = @{}

foreach ($crawl in (Import-Csv -LiteralPath $CrawlManifest | Sort-Object source_id, url)) {
    if ($crawl.status -ne "downloaded" -or -not $crawl.local_path) { continue }
    $path = [string]$crawl.local_path
    if (-not (Test-Path -LiteralPath $path)) { continue }
    $extension = [IO.Path]::GetExtension($path).ToLowerInvariant()
    $searchText = "$($crawl.url) $([IO.Path]::GetFileName($path)) $(Get-TextSample $path)"
    $category = Get-Category $crawl.source_id $crawl.topics $crawl.url $searchText
    $status = "included"
    $reason = "trusted_document_requires_clinical_review"

    if ($supportedExtensions -notcontains $extension) { $status = "excluded"; $reason = "unsupported_or_archive_format" }
    elseif (Contains-Any $searchText $noiseTerms) { $status = "excluded"; $reason = "administrative_draft_or_procurement_noise" }
    elseif ($crawl.kind -eq "page") {
        if (-not $IncludeHtmlPages) { $status = "excluded"; $reason = "html_pages_disabled" }
        elseif (-not (Contains-Any $searchText $clinicalTerms)) { $status = "excluded"; $reason = "html_without_clinical_content_signal" }
        else {
            if (-not $htmlCounts.ContainsKey($crawl.source_id)) { $htmlCounts[$crawl.source_id] = 0 }
            if ($htmlCounts[$crawl.source_id] -ge $MaxHtmlPagesPerSource) { $status = "excluded"; $reason = "html_page_limit_reached" }
            else { $htmlCounts[$crawl.source_id]++ }
        }
    }

    $hash = ""
    $curatedPath = ""
    if ($status -eq "included") {
        $hash = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($seenHashes.ContainsKey($hash)) { $status = "excluded"; $reason = "duplicate_content" }
        else {
            $seenHashes[$hash] = $true
            $categoryDir = Join-Path $filesRoot $category
            New-Dir $categoryDir
            $name = Clean-FileName ("$($hash.Substring(0,12))-$($crawl.source_id)-$([IO.Path]::GetFileName($path))")
            $curatedPath = Join-Path $categoryDir $name
            Copy-Item -LiteralPath $path -Destination $curatedPath -Force
        }
    }

    $prior = if ($hash -and $priorByHash.ContainsKey($hash)) { $priorByHash[$hash] } else { $null }
    $reviewStatus = if ($prior -and $prior.review_status) { $prior.review_status } else { "pending_human_review" }
    $rows.Add([pscustomobject]@{
        status=$status; reason=$reason; review_status=$reviewStatus; source_id=$crawl.source_id
        tier=$crawl.tier; jurisdiction=$crawl.jurisdiction; languages=$crawl.languages; topics=$crawl.topics
        category=$category; source_url=$crawl.url
        publication_date=$(if ($prior) { $prior.publication_date } else { "" })
        effective_date=$(if ($prior) { $prior.effective_date } else { "" })
        superseded_status=$(if ($prior -and $prior.superseded_status) { $prior.superseded_status } else { "unknown" })
        review_reason=$(if ($prior) { $prior.review_reason } else { "" })
        review_method=$(if ($prior) { $prior.review_method } else { "" })
        reviewed_at=$(if ($prior) { $prior.reviewed_at } else { "" })
        approval_scope=$(if ($prior) { $prior.approval_scope } else { "" })
        extension=$extension; bytes=(Get-Item -LiteralPath $path).Length; sha256=$hash
        original_path=$path; curated_path=$curatedPath
    })
}

$rows | Export-Csv -LiteralPath $manifestPath -NoTypeInformation -Encoding UTF8
$included = @($rows | Where-Object status -eq "included")
$excluded = @($rows | Where-Object status -eq "excluded")
$summary = New-Object 'System.Collections.Generic.List[string]'
$summary.Add("# Curated Trusted Medical Corpus")
$summary.Add("")
$summary.Add("Generated: $(Get-Date -Format s)")
$summary.Add("")
$summary.Add("Included: $($included.Count); excluded: $($excluded.Count). Review decisions are preserved by SHA-256 across rebuilds.")
$summary.Add("")
$summary.Add("## Coverage")
$summary.Add("")
$summary.Add("| Dimension | Value | Files |")
$summary.Add("|---|---|---:|")
foreach ($group in ($included | Group-Object category | Sort-Object Name)) { $summary.Add("| category | $($group.Name) | $($group.Count) |") }
foreach ($group in ($included | Group-Object jurisdiction | Sort-Object Name)) { $summary.Add("| jurisdiction | $($group.Name) | $($group.Count) |") }
foreach ($group in ($included | Group-Object source_id | Sort-Object Name)) { $summary.Add("| source | $($group.Name) | $($group.Count) |") }
$summary.Add("")
$summary.Add("Before ingestion, fill publication/effective dates, mark superseded documents, and change review_status only after clinical review.")
$summary | Set-Content -LiteralPath $summaryPath -Encoding UTF8
Write-Host "Curation manifest: $manifestPath"
Write-Host "Summary: $summaryPath"
