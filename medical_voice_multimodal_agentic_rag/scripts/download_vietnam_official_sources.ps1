param(
    [string]$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [int]$MaxDownloadsPerSource = 80,
    [int]$MaxPagesPerSource = 80,
    [int]$MaxDepth = 2,
    [switch]$IncludeHtmlPages
)

$ErrorActionPreference = "Stop"

$rawRoot = Join-Path $ProjectRoot "data\raw\vietnam_official"
$summaryPath = Join-Path $ProjectRoot "data\vietnam_official_downloaded.md"
$userAgent = "medical-agentic-rag-vietnam-official-corpus/1.0"

function New-Dir([string]$Path) {
    New-Item -ItemType Directory -Force -Path $Path | Out-Null
}

function Safe-FileName([string]$Value) {
    $decoded = [System.Uri]::UnescapeDataString($Value)
    $safe = $decoded -replace "https?://", ""
    $safe = $safe -replace "[^A-Za-z0-9._-]+", "-"
    $safe = $safe.Trim("-")
    if ([string]::IsNullOrWhiteSpace($safe)) {
        $safe = "document"
    }
    if ($safe.Length -gt 170) {
        $safe = $safe.Substring($safe.Length - 170)
    }
    return $safe
}

function Resolve-Link([string]$BaseUrl, [string]$Href) {
    if ([string]::IsNullOrWhiteSpace($Href)) {
        return $null
    }
    if ($Href.StartsWith("#") -or $Href.StartsWith("mailto:") -or $Href.StartsWith("tel:") -or $Href.StartsWith("javascript:")) {
        return $null
    }
    try {
        $base = [System.Uri]::new($BaseUrl)
        return ([System.Uri]::new($base, $Href)).AbsoluteUri.Split("#")[0]
    } catch {
        return $null
    }
}

function Get-HostName([string]$Url) {
    try {
        return ([System.Uri]::new($Url)).Host.ToLowerInvariant()
    } catch {
        return ""
    }
}

function Is-DocumentUrl([string]$Url) {
    try {
        $path = ([System.Uri]::new($Url)).AbsolutePath.ToLowerInvariant()
        return $path -match '\.(pdf|doc|docx|xls|xlsx|ppt|pptx)$'
    } catch {
        return $false
    }
}

function Is-HtmlUrl([string]$Url) {
    try {
        $path = ([System.Uri]::new($Url)).AbsolutePath.ToLowerInvariant()
        return ($path -notmatch '\.[a-z0-9]{2,5}$') -or ($path -match '\.(html|htm)$')
    } catch {
        return $false
    }
}

function Is-RelevantPage([string]$Url, [string[]]$Filters) {
    if ($Filters.Count -eq 0) {
        return $true
    }
    $lower = [System.Uri]::UnescapeDataString($Url).ToLowerInvariant()
    foreach ($filter in $Filters) {
        if ($lower.Contains($filter.ToLowerInvariant())) {
            return $true
        }
    }
    return $false
}

function Save-Url([string]$Url, [string]$OutFile) {
    if (Test-Path $OutFile) {
        return @{ Status = "exists"; Bytes = (Get-Item -LiteralPath $OutFile).Length }
    }
    try {
        Invoke-WebRequest -Uri $Url -OutFile $OutFile -Headers @{ "User-Agent" = $userAgent } -TimeoutSec 90
        return @{ Status = "downloaded"; Bytes = (Get-Item -LiteralPath $OutFile).Length }
    } catch {
        return @{ Status = "failed:$($_.Exception.GetType().Name)"; Bytes = 0 }
    }
}

function Find-Links([string]$Html, [string]$BaseUrl, [string[]]$AllowedHosts) {
    $links = New-Object System.Collections.Generic.List[string]
    $matches = [regex]::Matches($Html, '(?i)\b(?:href|src)=["'']([^"'']+)["'']')
    foreach ($match in $matches) {
        $resolved = Resolve-Link $BaseUrl $match.Groups[1].Value
        if ($null -eq $resolved) {
            continue
        }
        $linkHost = Get-HostName $resolved
        if ($AllowedHosts -notcontains $linkHost) {
            continue
        }
        $links.Add($resolved)
    }
    return $links | Sort-Object -Unique
}

New-Dir $rawRoot

$sources = @(
    @{
        Id = "bo_y_te_moh";
        Name = "Bo Y te";
        Hosts = @("moh.gov.vn", "www.moh.gov.vn");
        Seeds = @("https://moh.gov.vn/", "https://moh.gov.vn/web/guest/van-ban");
        Filters = @("van-ban", "huong-dan", "quyet-dinh", "thong-tu", "benh", "phong-chong", "suc-khoe", "duoc", "kham");
        SourceType = "guideline";
        Notes = "Vietnam Ministry of Health official portal."
    },
    @{
        Id = "cuc_kham_chua_benh_kcb";
        Name = "Cuc Quan ly Kham, chua benh";
        Hosts = @("kcb.vn", "www.kcb.vn");
        Seeds = @("https://kcb.vn/", "https://kcb.vn/tai-lieu", "https://kcb.vn/tai-lieu/huong-dan-chan-doan-dieu-tri", "https://kcb.vn/phac-do", "https://kcb.vn/quy-trinh", "https://kcb.vn/van-ban");
        Filters = @("tai-lieu", "phac-do", "huong-dan", "chan-doan", "dieu-tri", "quy-trinh", "van-ban", "kham-chua-benh", "thuoc", "benh");
        SourceType = "guideline";
        Notes = "Clinical management and diagnosis/treatment guidance."
    },
    @{
        Id = "cuc_quan_ly_duoc_dav";
        Name = "Cuc Quan ly Duoc";
        Hosts = @("dav.gov.vn", "www.dav.gov.vn");
        Seeds = @("https://dav.gov.vn/");
        Filters = @("thuoc", "duoc", "canh-giac", "an-toan", "van-ban", "thong-bao", "huong-dan", "danh-muc", "quan-ly");
        SourceType = "local_policy";
        Notes = "Drug administration, medication safety, official announcements."
    },
    @{
        Id = "y_te_du_phong_vncdc";
        Name = "Cuc Phong benh / preventive health portal";
        Hosts = @("vncdc.gov.vn", "www.vncdc.gov.vn");
        Seeds = @("https://vncdc.gov.vn/");
        Filters = @("benh", "dich", "du-phong", "phong-chong", "tiem-chung", "suc-khoe", "huong-dan", "van-ban");
        SourceType = "patient_education";
        Notes = "Preventive health and public-health guidance."
    },
    @{
        Id = "tiem_chung_mo_rong";
        Name = "Chuong trinh Tiem chung mo rong";
        Hosts = @("tiemchungmorong.vn", "www.tiemchungmorong.vn");
        Seeds = @("https://tiemchungmorong.vn/");
        Filters = @("tiem-chung", "vac-xin", "vaccine", "lich-tiem", "huong-dan", "benh", "an-toan");
        SourceType = "patient_education";
        Notes = "Official immunization education and schedule content."
    },
    @{
        Id = "canh_giac_duoc_adr";
        Name = "Trung tam DI & ADR Quoc gia";
        Hosts = @("canhgiacduoc.org.vn", "www.canhgiacduoc.org.vn");
        Seeds = @("https://canhgiacduoc.org.vn/");
        Filters = @("adr", "canh-giac", "duoc", "thuoc", "an-toan", "huong-dan", "thong-tin", "bao-cao");
        SourceType = "local_policy";
        Notes = "Pharmacovigilance and adverse drug reaction guidance."
    }
)

$summary = New-Object System.Collections.Generic.List[string]
$summary.Add("# Vietnam Official Sources Downloaded")
$summary.Add("")
$summary.Add("Generated: $(Get-Date -Format s)")
$summary.Add("")
$summary.Add("| Source | Domain(s) | Downloaded | Failed | Local Path | Notes |")
$summary.Add("|---|---|---:|---:|---|---|")

foreach ($source in $sources) {
    $sourceDir = Join-Path $rawRoot $source.Id
    $pageDir = Join-Path $sourceDir "pages"
    $documentDir = Join-Path $sourceDir "documents"
    New-Dir $sourceDir
    New-Dir $pageDir
    New-Dir $documentDir

    $visitedPages = New-Object 'System.Collections.Generic.HashSet[string]'
    $queuedPages = New-Object 'System.Collections.Generic.HashSet[string]'
    $documentLinks = New-Object 'System.Collections.Generic.HashSet[string]'
    $pageQueue = New-Object System.Collections.Queue

    foreach ($seed in $source.Seeds) {
        $pageQueue.Enqueue(@{ Url = $seed; Depth = 0 })
        [void]$queuedPages.Add($seed)
    }

    $pagesSaved = 0
    while ($pageQueue.Count -gt 0 -and $pagesSaved -lt $MaxPagesPerSource) {
        $item = $pageQueue.Dequeue()
        $pageUrl = [string]$item.Url
        $depth = [int]$item.Depth
        if ($visitedPages.Contains($pageUrl)) {
            continue
        }
        [void]$visitedPages.Add($pageUrl)

        $pageFile = Join-Path $pageDir ((Safe-FileName $pageUrl) + ".html")
        $result = Save-Url $pageUrl $pageFile
        if ($result.Status -notin @("downloaded", "exists")) {
            continue
        }
        $pagesSaved += 1

        $html = Get-Content -Raw -LiteralPath $pageFile
        $links = Find-Links -Html $html -BaseUrl $pageUrl -AllowedHosts $source.Hosts
        foreach ($link in $links) {
            if (Is-DocumentUrl $link) {
                [void]$documentLinks.Add($link)
                continue
            }
            if ($depth -lt $MaxDepth -and (Is-HtmlUrl $link) -and (Is-RelevantPage -Url $link -Filters $source.Filters) -and -not $queuedPages.Contains($link)) {
                $pageQueue.Enqueue(@{ Url = $link; Depth = ($depth + 1) })
                [void]$queuedPages.Add($link)
            }
        }
    }

    $downloaded = 0
    $failed = 0
    $selectedLinks = $documentLinks | Sort-Object -Unique | Select-Object -First $MaxDownloadsPerSource
    foreach ($url in $selectedLinks) {
        $uri = [System.Uri]::new($url)
        $ext = [System.IO.Path]::GetExtension($uri.AbsolutePath)
        if ([string]::IsNullOrWhiteSpace($ext)) {
            $ext = ".html"
        }
        $outName = (Safe-FileName $url)
        if (-not $outName.EndsWith($ext, [System.StringComparison]::OrdinalIgnoreCase)) {
            $outName = "$outName$ext"
        }
        $outFile = Join-Path $documentDir $outName
        $result = Save-Url $url $outFile
        if ($result.Status -in @("downloaded", "exists")) {
            $downloaded += 1
        } else {
            $failed += 1
        }
    }

    $manifest = [ordered]@{
        id = $source.Id
        name = $source.Name
        hosts = $source.Hosts
        seeds = $source.Seeds
        filters = $source.Filters
        source_type = $source.SourceType
        notes = $source.Notes
        pages_saved = $pagesSaved
        pages_visited = $visitedPages.Count
        selected_links = @($selectedLinks)
        downloaded = $downloaded
        failed = $failed
    }
    $manifest | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $sourceDir "source_manifest.json") -Encoding UTF8
    $hostsText = ($source.Hosts -join ", ")
    $summary.Add("| $($source.Name) | $hostsText | $downloaded docs, $pagesSaved pages | $failed | ``data/raw/vietnam_official/$($source.Id)`` | $($source.Notes) |")
}

$summary.Add("")
$summary.Add("Review downloaded files before ingestion. Some official portals expose index/news pages; ingest only stable clinical documents, guidance pages, PDFs, DOC/DOCX, and XLS/XLSX tables that match product scope.")
$summary | Set-Content -LiteralPath $summaryPath -Encoding UTF8

Write-Host "Vietnam official source summary:"
Write-Host $summaryPath
