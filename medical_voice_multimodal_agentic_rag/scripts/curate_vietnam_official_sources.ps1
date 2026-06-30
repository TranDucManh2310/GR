param(
    [string]$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [string]$SourceRoot = "",
    [string]$OutputRoot = "",
    [bool]$IncludeHtmlPages = $true,
    [int]$MaxHtmlPagesPerSource = 40
)

$ErrorActionPreference = "Stop"

if (-not $SourceRoot) {
    $SourceRoot = Join-Path $ProjectRoot "data\raw\vietnam_official"
}
if (-not $OutputRoot) {
    $OutputRoot = Join-Path $ProjectRoot "data\processed\vietnam_official_curated"
}

$manifestPath = Join-Path $OutputRoot "curation_manifest.csv"
$summaryPath = Join-Path $OutputRoot "README.md"

$positiveTerms = @(
    "huong-dan", "huong_dan", "chan-doan", "chan_doan", "dieu-tri", "dieu_tri",
    "phac-do", "phac_do", "quy-trinh", "quy_trinh", "qtkt", "qd-byt", "qd_byt",
    "byt__qd", "benh", "ung-thu", "ung_thu", "viem-gan", "viem_gan", "covid",
    "noi-khoa", "noi_khoa", "ho-hap", "ho_hap", "tam-than", "tam_than",
    "vi-sinh", "vi_sinh", "thuoc", "duoc", "adr", "canh-giac", "canh_giac",
    "an-toan", "an_toan", "qld_cl", "ttt_", "progestin", "ansm", "clorocid",
    "tiem-chung", "tiem_chung", "vac-xin", "vaccine", "lich-tiem", "lich_tiem",
    "du-phong", "du_phong", "phong-chong", "phong_chong"
)

$excludeTerms = @(
    "du-thao", "du_thao", "xin-y-kien", "xin_y_kien", "lay-y-kien", "lay_y_kien",
    "tuyen-sinh", "tuyen_sinh", "tuyen-dung", "tuyen_dung", "thi-sinh", "thi_sinh",
    "thi-tuyen", "thi_tuyen", "cong-chuc", "cong_chuc", "noi-quy-thi", "noi_quy_thi",
    "pctn", "tham-nhung", "tham_nhung", "ky-thi", "ky_thi", "tot-nghiep",
    "tot_nghiep", "luat-sua-doi", "luat_sua_doi", "du-thao-sdbs", "sdbs",
    "bao-cao-tong-ket", "bao_cao_tong_ket", "danh-gia-tac-dong", "danh_gia_tac_dong",
    "tthc", "nghi-quyet", "nghi_quyet", "giam-dinh-tu-phap", "giam_dinh_tu_phap",
    "ke-hoach", "ke_hoach", "bao-dam-cong-tac", "bao_dam_cong_tac"
)

$supportedExtensions = @(".pdf", ".html", ".htm", ".txt", ".md", ".json")
$unsupportedOfficeExtensions = @(".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx")

function New-Dir([string]$Path) {
    New-Item -ItemType Directory -Force -Path $Path | Out-Null
}

function Clean-FileName([string]$Value) {
    $safe = $Value -replace "[^A-Za-z0-9._-]+", "-"
    $safe = $safe.Trim("-")
    if ($safe.Length -gt 90) {
        $safe = $safe.Substring($safe.Length - 90)
    }
    if ([string]::IsNullOrWhiteSpace($safe)) {
        return "document"
    }
    return $safe
}

function Contains-Any([string]$Text, [string[]]$Terms) {
    foreach ($term in $Terms) {
        if ($Text.Contains($term)) {
            return $true
        }
    }
    return $false
}

function Get-SourceId([string]$Path) {
    $relative = Resolve-Path -LiteralPath $Path -Relative
    $relativeFromSource = $Path.Substring($SourceRoot.Length).TrimStart("\", "/")
    return ($relativeFromSource -split "[\\/]", 2)[0]
}

function Get-SourceType([string]$SourceId) {
    $sourceManifest = Join-Path $SourceRoot "$SourceId\source_manifest.json"
    if (Test-Path $sourceManifest) {
        try {
            $parsed = Get-Content -Raw -LiteralPath $sourceManifest | ConvertFrom-Json
            if ($parsed.source_type) {
                return [string]$parsed.source_type
            }
        } catch {
            return "unknown"
        }
    }
    return "unknown"
}

function Get-Category([string]$SourceId, [string]$NameKey, [string]$SourceType) {
    if ($SourceId -match "duoc|adr" -or (Contains-Any $NameKey @("thuoc", "duoc", "adr", "qld_cl", "progestin", "clorocid", "ansm"))) {
        return "medication_safety"
    }
    if ($SourceId -match "tiem|vncdc" -or (Contains-Any $NameKey @("tiem-chung", "tiem_chung", "vaccine", "vac-xin", "du-phong", "phong-chong"))) {
        return "prevention_vaccine"
    }
    if ($SourceType -eq "patient_education") {
        return "patient_education"
    }
    if ($SourceType -eq "guideline" -or (Contains-Any $NameKey @("huong-dan", "chan-doan", "dieu-tri", "phac-do", "quy-trinh", "qtkt"))) {
        return "clinical_guideline"
    }
    return "official_reference"
}

function Add-Row(
    [System.Collections.Generic.List[object]]$Rows,
    [string]$Status,
    [string]$SourceId,
    [string]$SourceType,
    [string]$Category,
    [string]$OriginalPath,
    [string]$CuratedPath,
    [string]$Reason
) {
    $item = Get-Item -LiteralPath $OriginalPath
    $Rows.Add([pscustomobject]@{
        status = $Status
        source_id = $SourceId
        source_type = $SourceType
        category = $Category
        extension = $item.Extension.ToLowerInvariant()
        bytes = $item.Length
        original_path = $OriginalPath
        curated_path = $CuratedPath
        reason = $Reason
    })
}

if (-not (Test-Path $SourceRoot)) {
    throw "Source root does not exist: $SourceRoot"
}

New-Dir $OutputRoot
New-Dir (Join-Path $OutputRoot "files")

$rows = New-Object 'System.Collections.Generic.List[object]'
$htmlPerSource = @{}
$seenHashes = @{}

$files = Get-ChildItem -LiteralPath $SourceRoot -Recurse -File |
    Where-Object { $_.Name -ne "source_manifest.json" -and $_.Name -notlike "seed-*" } |
    Sort-Object FullName

foreach ($file in $files) {
    $extension = $file.Extension.ToLowerInvariant()
    $sourceId = Get-SourceId $file.FullName
    $sourceType = Get-SourceType $sourceId
    $nameKey = ($file.Name + " " + $file.DirectoryName).ToLowerInvariant()
    $category = Get-Category -SourceId $sourceId -NameKey $nameKey -SourceType $sourceType

    if ($unsupportedOfficeExtensions -contains $extension) {
        Add-Row $rows "excluded" $sourceId $sourceType $category $file.FullName "" "unsupported_office_format_convert_before_ingest"
        continue
    }
    if ($supportedExtensions -notcontains $extension) {
        Add-Row $rows "excluded" $sourceId $sourceType $category $file.FullName "" "unsupported_extension"
        continue
    }
    if ($extension -eq ".json") {
        Add-Row $rows "excluded" $sourceId $sourceType $category $file.FullName "" "metadata_not_rag_source"
        continue
    }
    if (Contains-Any $nameKey $excludeTerms) {
        Add-Row $rows "excluded" $sourceId $sourceType $category $file.FullName "" "administrative_or_draft_noise"
        continue
    }
    if (-not (Contains-Any $nameKey $positiveTerms)) {
        Add-Row $rows "excluded" $sourceId $sourceType $category $file.FullName "" "no_clinical_keyword_match"
        continue
    }
    if ($extension -in @(".html", ".htm")) {
        if (-not $IncludeHtmlPages) {
            Add-Row $rows "excluded" $sourceId $sourceType $category $file.FullName "" "html_pages_disabled"
            continue
        }
        if (-not $htmlPerSource.ContainsKey($sourceId)) {
            $htmlPerSource[$sourceId] = 0
        }
        if ($htmlPerSource[$sourceId] -ge $MaxHtmlPagesPerSource) {
            Add-Row $rows "excluded" $sourceId $sourceType $category $file.FullName "" "html_page_limit_reached"
            continue
        }
        $htmlPerSource[$sourceId] += 1
    }

    $hash = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($seenHashes.ContainsKey($hash)) {
        Add-Row $rows "excluded" $sourceId $sourceType $category $file.FullName "" "duplicate_content"
        continue
    }
    $seenHashes[$hash] = $true

    $categoryDir = Join-Path (Join-Path $OutputRoot "files") $category
    New-Dir $categoryDir
    $curatedName = Clean-FileName ("$($hash.Substring(0, 12))-$sourceId-$($file.Name)")
    $curatedPath = Join-Path $categoryDir $curatedName
    Copy-Item -LiteralPath $file.FullName -Destination $curatedPath -Force
    Add-Row $rows "included" $sourceId $sourceType $category $file.FullName $curatedPath "matched_clinical_official_criteria"
}

$rows | Export-Csv -LiteralPath $manifestPath -NoTypeInformation -Encoding UTF8

$included = @($rows | Where-Object { $_.status -eq "included" })
$excluded = @($rows | Where-Object { $_.status -eq "excluded" })
$byCategory = $included | Group-Object category | Sort-Object Name
$bySource = $included | Group-Object source_id | Sort-Object Name

$summary = New-Object 'System.Collections.Generic.List[string]'
$summary.Add("# Curated Vietnam Official Corpus")
$summary.Add("")
$summary.Add("Generated: $(Get-Date -Format s)")
$summary.Add("")
$summary.Add("Source root: ``$SourceRoot``")
$summary.Add("")
$summary.Add("Included files: $($included.Count)")
$summary.Add("Excluded files: $($excluded.Count)")
$summary.Add("")
$summary.Add("## Included By Category")
$summary.Add("")
$summary.Add("| Category | Files |")
$summary.Add("|---|---:|")
foreach ($group in $byCategory) {
    $summary.Add("| $($group.Name) | $($group.Count) |")
}
$summary.Add("")
$summary.Add("## Included By Source")
$summary.Add("")
$summary.Add("| Source | Files |")
$summary.Add("|---|---:|")
foreach ($group in $bySource) {
    $summary.Add("| $($group.Name) | $($group.Count) |")
}
$summary.Add("")
$summary.Add("## Notes")
$summary.Add("")
$summary.Add("- Raw data is preserved under ``data/raw/vietnam_official``.")
$summary.Add("- Curated ingest-ready files are under ``data/processed/vietnam_official_curated/files``.")
$summary.Add("- Office files such as DOC/DOCX/XLS/XLSX are excluded by default because the backend currently ingests PDF/HTML/TXT/MD/JSON only.")
$summary.Add("- Review ``curation_manifest.csv`` before production ingestion, especially publication date and clinical scope.")
$summary | Set-Content -LiteralPath $summaryPath -Encoding UTF8

Write-Host "Curated Vietnam official corpus:"
Write-Host $summaryPath
