param(
    [string]$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [string]$SourceCatalog = "",
    [ValidateSet("Vietnam", "International", "All")]
    [string]$Scope = "Vietnam",
    [string[]]$SourceIds = @(),
    [int]$MaxDownloadsPerSource = 120,
    [int]$MaxPagesPerSource = 100,
    [int]$MaxDepth = 2,
    [int]$DelayMs = 0,
    [int]$Retries = 2,
    [switch]$IncludeHtmlPages,
    [switch]$DryRun,
    [switch]$IgnoreRobots,
    [switch]$Force
)

$ErrorActionPreference = "Stop"

if (-not $SourceCatalog) {
    $SourceCatalog = Join-Path $ProjectRoot "data\trusted_medical_sources.json"
}
if (-not (Test-Path -LiteralPath $SourceCatalog)) {
    throw "Source catalog does not exist: $SourceCatalog"
}

$catalog = Get-Content -Raw -LiteralPath $SourceCatalog | ConvertFrom-Json
$SourceIds = @($SourceIds | ForEach-Object { ([string]$_).Split(",") } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
if ($DelayMs -le 0) {
    $DelayMs = [int]$catalog.policy.default_delay_ms
}
$userAgent = [string]$catalog.policy.user_agent
$rawRoot = Join-Path $ProjectRoot "data\raw\trusted_medical"
$summaryPath = Join-Path $ProjectRoot "data\trusted_medical_downloaded.md"
$globalManifestPath = Join-Path $rawRoot "crawl_manifest.csv"
$robotsCache = @{}

function New-Dir([string]$Path) {
    New-Item -ItemType Directory -Force -Path $Path | Out-Null
}

function Safe-FileName([string]$Value) {
    $decoded = [System.Uri]::UnescapeDataString($Value)
    $safe = $decoded -replace "https?://", ""
    $safe = $safe -replace "[^A-Za-z0-9._-]+", "-"
    $safe = $safe.Trim("-")
    if ([string]::IsNullOrWhiteSpace($safe)) { $safe = "document" }
    # Keep the complete path below the legacy Windows MAX_PATH limit. Preserve
    # a readable suffix and add a stable URL hash to prevent collisions.
    if ($safe.Length -gt 80) {
        $sha = [Security.Cryptography.SHA256]::Create()
        try {
            $hashBytes = $sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($Value))
            $shortHash = ([BitConverter]::ToString($hashBytes) -replace '-', '').Substring(0, 12).ToLowerInvariant()
        } finally {
            $sha.Dispose()
        }
        $safe = "$shortHash-$($safe.Substring($safe.Length - 64))"
    }
    return $safe
}

function Get-CanonicalUrl([string]$BaseUrl, [string]$Href) {
    if ([string]::IsNullOrWhiteSpace($Href) -or $Href -match '^(#|mailto:|tel:|javascript:|data:)') {
        return $null
    }
    try {
        $absolute = [System.Uri]::new([System.Uri]::new($BaseUrl), $Href)
        $builder = [System.UriBuilder]::new($absolute)
        $builder.Fragment = ""
        if ($builder.Query) {
            $kept = @($builder.Query.TrimStart("?").Split("&") | Where-Object {
                $_ -and $_ -notmatch '^(utm_|fbclid=|gclid=|mc_)'
            })
            $builder.Query = $kept -join "&"
        }
        return $builder.Uri.AbsoluteUri.TrimEnd("/")
    } catch {
        return $null
    }
}

function Get-HostName([string]$Url) {
    try { return ([System.Uri]::new($Url)).Host.ToLowerInvariant() } catch { return "" }
}

function Test-AllowedHost([string]$Url, [object[]]$Hosts) {
    $hostName = Get-HostName $Url
    foreach ($allowed in $Hosts) {
        $allowedText = ([string]$allowed).ToLowerInvariant()
        if ($hostName -eq $allowedText) { return $true }
    }
    return $false
}

function Test-DocumentUrl([string]$Url) {
    try {
        return ([System.Uri]::new($Url)).AbsolutePath.ToLowerInvariant() -match '\.(pdf|doc|docx|xls|xlsx|ppt|pptx|xml|zip)$'
    } catch { return $false }
}

function Test-HtmlUrl([string]$Url) {
    try {
        $path = ([System.Uri]::new($Url)).AbsolutePath.ToLowerInvariant()
        return ($path -notmatch '\.[a-z0-9]{2,5}$') -or ($path -match '\.(html|htm|aspx?)$')
    } catch { return $false }
}

function Contains-Any([string]$Text, [object[]]$Terms) {
    $lower = [System.Uri]::UnescapeDataString($Text).ToLowerInvariant()
    foreach ($term in $Terms) {
        if ($lower.Contains(([string]$term).ToLowerInvariant())) { return $true }
    }
    return $false
}

function Test-RelevantUrl([string]$Url, [object[]]$IncludeTerms, [object[]]$ExcludeTerms) {
    if (Contains-Any $Url $ExcludeTerms) { return $false }
    if (@($IncludeTerms).Count -eq 0) { return $true }
    return Contains-Any $Url $IncludeTerms
}

function Get-RobotsRules([string]$Url) {
    $hostName = Get-HostName $Url
    if ($robotsCache.ContainsKey($hostName)) { return $robotsCache[$hostName] }
    $rules = New-Object System.Collections.Generic.List[string]
    if ($IgnoreRobots) {
        $robotsCache[$hostName] = $rules
        return $rules
    }
    try {
        $robotsUrl = ([System.Uri]::new($Url)).GetLeftPart([System.UriPartial]::Authority) + "/robots.txt"
        $response = Invoke-WebRequest -UseBasicParsing -Uri $robotsUrl -Headers @{ "User-Agent" = $userAgent } -TimeoutSec 30
        $applies = $false
        foreach ($line in ($response.Content -split "`n")) {
            $clean = ($line -replace '#.*$', '').Trim()
            if ($clean -match '(?i)^user-agent\s*:\s*(.+)$') {
                $applies = $Matches[1].Trim() -eq "*"
            } elseif ($applies -and $clean -match '(?i)^disallow\s*:\s*(.*)$') {
                $path = $Matches[1].Trim()
                if ($path) { $rules.Add($path) }
            }
        }
    } catch {
        Write-Warning "Could not read robots.txt for $hostName; continuing with conservative rate limit."
    }
    $robotsCache[$hostName] = $rules
    return $rules
}

function Test-RobotsAllowed([string]$Url) {
    if ($IgnoreRobots) { return $true }
    $path = ([System.Uri]::new($Url)).PathAndQuery
    foreach ($rule in (Get-RobotsRules $Url)) {
        if ($rule -eq "/" -or $path.StartsWith([string]$rule, [System.StringComparison]::OrdinalIgnoreCase)) {
            return $false
        }
    }
    return $true
}

function Invoke-CrawlRequest([string]$Url, [string]$OutFile = "") {
    if (-not (Test-RobotsAllowed $Url)) {
        return @{ Status = "robots_disallowed"; Response = $null; Error = "robots.txt disallow" }
    }
    for ($attempt = 0; $attempt -le $Retries; $attempt++) {
        try {
            Start-Sleep -Milliseconds $DelayMs
            $params = @{
                UseBasicParsing = $true
                Uri = $Url
                Headers = @{ "User-Agent" = $userAgent; "Accept-Language" = "vi,en;q=0.8" }
                TimeoutSec = 90
                MaximumRedirection = 8
            }
            if ($OutFile) { $params.OutFile = $OutFile }
            $response = Invoke-WebRequest @params
            return @{ Status = "downloaded"; Response = $response; Error = "" }
        } catch {
            if ($attempt -ge $Retries) {
                return @{ Status = "failed"; Response = $null; Error = $_.Exception.Message }
            }
            Start-Sleep -Milliseconds ([Math]::Min(10000, $DelayMs * [Math]::Pow(2, $attempt + 1)))
        }
    }
}

function Find-Links([string]$Html, [string]$BaseUrl, [object[]]$AllowedHosts) {
    $links = New-Object System.Collections.Generic.List[string]
    foreach ($match in [regex]::Matches($Html, '(?i)\b(?:href|src)=["'']([^"'']+)["'']')) {
        $resolved = Get-CanonicalUrl $BaseUrl $match.Groups[1].Value
        if ($resolved -and (Test-AllowedHost $resolved $AllowedHosts)) { $links.Add($resolved) }
    }
    return @($links | Sort-Object -Unique)
}

function Get-Extension([string]$Url, [string]$ContentType) {
    $extension = [System.IO.Path]::GetExtension(([System.Uri]::new($Url)).AbsolutePath).ToLowerInvariant()
    if ($extension -match '^\.(pdf|doc|docx|xls|xlsx|ppt|pptx|xml|zip|html|htm)$') { return $extension }
    if ($ContentType -match 'pdf') { return ".pdf" }
    if ($ContentType -match 'wordprocessingml') { return ".docx" }
    if ($ContentType -match 'spreadsheetml') { return ".xlsx" }
    if ($ContentType -match 'presentationml') { return ".pptx" }
    if ($ContentType -match 'xml') { return ".xml" }
    return ".bin"
}

$sources = @($catalog.sources | Where-Object {
    ($Scope -eq "All" -or ($Scope -eq "Vietnam" -and $_.tier -eq "vietnam_primary") -or ($Scope -eq "International" -and $_.tier -eq "international_secondary")) -and
    ($SourceIds.Count -eq 0 -or $SourceIds -contains $_.id)
} | Sort-Object priority)

if ($sources.Count -eq 0) { throw "No sources matched Scope/SourceIds." }

if ($DryRun) {
    Write-Host "Dry run; no network or filesystem writes will occur."
    foreach ($source in $sources) {
        Write-Host "[$($source.tier)] $($source.id): $($source.name)"
        foreach ($seed in $source.seeds) { Write-Host "  - $seed" }
    }
    return
}

New-Dir $rawRoot
$allRows = New-Object 'System.Collections.Generic.List[object]'
$selectedSourceIds = @($sources | ForEach-Object { [string]$_.id })
if (Test-Path -LiteralPath $globalManifestPath) {
    foreach ($existingRow in (Import-Csv -LiteralPath $globalManifestPath)) {
        if ($selectedSourceIds -notcontains [string]$existingRow.source_id) {
            $allRows.Add($existingRow)
        }
    }
}
$summary = New-Object 'System.Collections.Generic.List[string]'
$summary.Add("# Trusted Medical Sources Downloaded")
$summary.Add("")
$summary.Add("Generated: $(Get-Date -Format s)")
$summary.Add("")
$summary.Add("International sources are secondary evidence and must not silently override Vietnam guidance.")
$summary.Add("This table covers sources processed in the latest invocation; the CSV manifest preserves other previously crawled sources.")
$summary.Add("")
$summary.Add("| Source | Tier | Documents | HTML pages | Failed/blocked | Local path |")
$summary.Add("|---|---|---:|---:|---:|---|")

foreach ($source in $sources) {
    Write-Host "==> $($source.id): $($source.name)"
    $sourceDir = Join-Path $rawRoot $source.id
    $pageDir = Join-Path $sourceDir "pages"
    $documentDir = Join-Path $sourceDir "documents"
    New-Dir $pageDir
    New-Dir $documentDir

    $visited = New-Object 'System.Collections.Generic.HashSet[string]'
    $queued = New-Object 'System.Collections.Generic.HashSet[string]'
    $documents = New-Object 'System.Collections.Generic.HashSet[string]'
    $queue = New-Object System.Collections.Queue
    foreach ($seed in $source.seeds) {
        $canonical = Get-CanonicalUrl ([string]$seed) ([string]$seed)
        $queue.Enqueue(@{ Url = $canonical; Depth = 0 })
        [void]$queued.Add($canonical)
    }

    $pagesSaved = 0
    $failed = 0
    while ($queue.Count -gt 0 -and $pagesSaved -lt $MaxPagesPerSource) {
        $item = $queue.Dequeue()
        $pageUrl = [string]$item.Url
        $depth = [int]$item.Depth
        if ($visited.Contains($pageUrl)) { continue }
        [void]$visited.Add($pageUrl)

        $pagePath = ""
        if ($IncludeHtmlPages) { $pagePath = Join-Path $pageDir ((Safe-FileName $pageUrl) + ".html") }
        if ($pagePath -and (Test-Path -LiteralPath $pagePath) -and -not $Force) {
            $html = Get-Content -Raw -LiteralPath $pagePath
        } else {
            $result = Invoke-CrawlRequest $pageUrl
            if ($result.Status -ne "downloaded") {
                $failed++
                $allRows.Add([pscustomobject]@{ source_id=$source.id; tier=$source.tier; jurisdiction=$source.jurisdiction; languages=($source.languages -join ','); topics=($source.topics -join ','); url=$pageUrl; kind="page"; status=$result.Status; local_path=""; content_type=""; bytes=0; sha256=""; fetched_at=(Get-Date -Format o); error=$result.Error })
                continue
            }
            $html = [string]$result.Response.Content
            if ($pagePath) { Set-Content -LiteralPath $pagePath -Value $html -Encoding UTF8 }
        }
        $pagesSaved++
        $allRows.Add([pscustomobject]@{ source_id=$source.id; tier=$source.tier; jurisdiction=$source.jurisdiction; languages=($source.languages -join ','); topics=($source.topics -join ','); url=$pageUrl; kind="page"; status="downloaded"; local_path=$pagePath; content_type="text/html"; bytes=([Text.Encoding]::UTF8.GetByteCount($html)); sha256=""; fetched_at=(Get-Date -Format o); error="" })

        foreach ($link in (Find-Links $html $pageUrl $source.hosts)) {
            if (Contains-Any $link $source.exclude_terms) { continue }
            if (Test-DocumentUrl $link) {
                [void]$documents.Add($link)
            } elseif ($depth -lt $MaxDepth -and (Test-HtmlUrl $link) -and (Test-RelevantUrl $link $source.include_terms $source.exclude_terms) -and -not $queued.Contains($link)) {
                $queue.Enqueue(@{ Url = $link; Depth = ($depth + 1) })
                [void]$queued.Add($link)
            }
        }
    }

    $downloaded = 0
    foreach ($url in @($documents | Sort-Object | Select-Object -First $MaxDownloadsPerSource)) {
        $provisional = Join-Path $documentDir (Safe-FileName $url)
        $cached = Get-ChildItem -LiteralPath $documentDir -File | Where-Object { $_.BaseName -eq [IO.Path]::GetFileName($provisional) } | Select-Object -First 1
        if ($null -ne $cached -and -not $Force) {
            $hash = (Get-FileHash -LiteralPath $cached.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
            $downloaded++
            $allRows.Add([pscustomobject]@{ source_id=$source.id; tier=$source.tier; jurisdiction=$source.jurisdiction; languages=($source.languages -join ','); topics=($source.topics -join ','); url=$url; kind="document"; status="downloaded"; local_path=$cached.FullName; content_type=""; bytes=$cached.Length; sha256=$hash; fetched_at=(Get-Date -Format o); error="" })
            continue
        }
        $result = Invoke-CrawlRequest $url $provisional
        if ($result.Status -ne "downloaded") {
            $failed++
            $allRows.Add([pscustomobject]@{ source_id=$source.id; tier=$source.tier; jurisdiction=$source.jurisdiction; languages=($source.languages -join ','); topics=($source.topics -join ','); url=$url; kind="document"; status=$result.Status; local_path=""; content_type=""; bytes=0; sha256=""; fetched_at=(Get-Date -Format o); error=$result.Error })
            continue
        }
        $contentType = ""
        if ($null -ne $result.Response -and $null -ne $result.Response.Headers) {
            $contentType = [string]$result.Response.Headers["Content-Type"]
        }
        $extension = Get-Extension $url $contentType
        $finalPath = $provisional
        if (-not $finalPath.EndsWith($extension, [StringComparison]::OrdinalIgnoreCase)) { $finalPath = "$provisional$extension" }
        if ($finalPath -ne $provisional) {
            if (Test-Path -LiteralPath $finalPath) { Remove-Item -LiteralPath $provisional -Force }
            else { Move-Item -LiteralPath $provisional -Destination $finalPath }
        }
        $file = Get-Item -LiteralPath $finalPath
        $hash = (Get-FileHash -LiteralPath $finalPath -Algorithm SHA256).Hash.ToLowerInvariant()
        $downloaded++
        $allRows.Add([pscustomobject]@{ source_id=$source.id; tier=$source.tier; jurisdiction=$source.jurisdiction; languages=($source.languages -join ','); topics=($source.topics -join ','); url=$url; kind="document"; status="downloaded"; local_path=$finalPath; content_type=$contentType; bytes=$file.Length; sha256=$hash; fetched_at=(Get-Date -Format o); error="" })
    }

    $sourceManifest = [ordered]@{
        id=$source.id; name=$source.name; tier=$source.tier; jurisdiction=$source.jurisdiction
        languages=$source.languages; source_type=$source.source_type; topics=$source.topics
        seeds=$source.seeds; pages_visited=$visited.Count; pages_saved=$pagesSaved
        documents_found=$documents.Count; documents_downloaded=$downloaded; failed_or_blocked=$failed
        generated_at=(Get-Date -Format o)
    }
    $sourceManifest | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $sourceDir "source_manifest.json") -Encoding UTF8
    $summary.Add("| $($source.name) | $($source.tier) | $downloaded | $pagesSaved | $failed | ``data/raw/trusted_medical/$($source.id)`` |")
}

$allRows | Export-Csv -LiteralPath $globalManifestPath -NoTypeInformation -Encoding UTF8
$summary.Add("")
$summary.Add("Review licenses, publication dates, superseded status and clinical applicability before ingestion.")
$summary | Set-Content -LiteralPath $summaryPath -Encoding UTF8
Write-Host "Crawl manifest: $globalManifestPath"
Write-Host "Summary: $summaryPath"
