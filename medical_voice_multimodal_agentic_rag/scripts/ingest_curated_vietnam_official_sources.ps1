param(
    [string]$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [string]$CuratedRoot = "",
    [string]$CurationManifest = "",
    [string]$ApiBaseUrl = "http://127.0.0.1:8090/api/v1",
    [string]$AdminToken = $env:ADMIN_TOKEN,
    [switch]$AllowPendingReview
)

$ErrorActionPreference = "Stop"

if (-not $CuratedRoot) {
    $CuratedRoot = Join-Path $ProjectRoot "data\processed\trusted_medical_curated\files"
}
if (-not $AdminToken) {
    throw "AdminToken is required. Pass -AdminToken or set ADMIN_TOKEN."
}
if (-not $CurationManifest) {
    $CurationManifest = Join-Path (Split-Path -Parent $CuratedRoot) "curation_manifest.csv"
}
if (-not (Test-Path $CuratedRoot)) {
    throw "Curated root does not exist: $CuratedRoot"
}

$reportPath = Join-Path (Split-Path -Parent $CuratedRoot) "ingest_report.csv"
$ingestUrl = "$($ApiBaseUrl.TrimEnd('/'))/documents/ingest"
$allowedExtensions = @(".pdf", ".html", ".htm", ".txt", ".md", ".json", ".xml", ".docx", ".xlsx", ".pptx")

$rows = New-Object 'System.Collections.Generic.List[object]'
$files = Get-ChildItem -LiteralPath $CuratedRoot -Recurse -File |
    Where-Object { $allowedExtensions -contains $_.Extension.ToLowerInvariant() } |
    Sort-Object FullName

$metadataByPath = @{}
if (Test-Path -LiteralPath $CurationManifest) {
    foreach ($row in (Import-Csv -LiteralPath $CurationManifest)) {
        if ($row.status -eq "included" -and $row.curated_path) {
            $metadataByPath[[IO.Path]::GetFullPath($row.curated_path).ToLowerInvariant()] = $row
        }
    }
}

Add-Type -AssemblyName System.Net.Http
$client = [System.Net.Http.HttpClient]::new()
$client.Timeout = [TimeSpan]::FromMinutes(10)
$client.DefaultRequestHeaders.Add("X-Admin-Token", $AdminToken)

foreach ($file in $files) {
    Write-Host "Ingesting: $($file.Name)"
    $metadataRow = $metadataByPath[$file.FullName.ToLowerInvariant()]
    if ($null -eq $metadataRow) {
        $rows.Add([pscustomobject]@{
            status = "skipped_missing_manifest"
            file = $file.FullName
            document_id = ""
            source_name = ""
            chunks_indexed = 0
            source_type = ""
            error = "The file has no included record in curation_manifest.csv and was not sent to the index."
        })
        continue
    }
    if (-not $AllowPendingReview -and $metadataRow.review_status -ne "approved") {
        $rows.Add([pscustomobject]@{
            status = "skipped_pending_review"
            file = $file.FullName
            document_id = ""
            source_name = ""
            chunks_indexed = 0
            source_type = ""
            error = "Set review_status=approved in curation_manifest.csv after clinical review, or explicitly pass -AllowPendingReview for non-production experiments."
        })
        continue
    }
    try {
        $multipart = [System.Net.Http.MultipartFormDataContent]::new()
        $bytes = [System.IO.File]::ReadAllBytes($file.FullName)
        $fileContent = [System.Net.Http.ByteArrayContent]::new($bytes)
        $fileContent.Headers.ContentType = [System.Net.Http.Headers.MediaTypeHeaderValue]::Parse("application/octet-stream")
        $multipart.Add($fileContent, "file", $file.Name)
        if ($null -ne $metadataRow) {
            $metadata = [ordered]@{
                source_id = $metadataRow.source_id
                source_url = $metadataRow.source_url
                source_tier = $metadataRow.tier
                jurisdiction = $metadataRow.jurisdiction
                languages = $metadataRow.languages
                topics = $metadataRow.topics
                category = $metadataRow.category
                publication_date = $metadataRow.publication_date
                effective_date = $metadataRow.effective_date
                superseded_status = $metadataRow.superseded_status
                review_status = $metadataRow.review_status
                content_sha256 = $metadataRow.sha256
            }
            $metadataContent = [System.Net.Http.StringContent]::new(($metadata | ConvertTo-Json -Compress), [Text.Encoding]::UTF8, "application/json")
            $sourceNameContent = [System.Net.Http.StringContent]::new("$($metadataRow.source_id): $($file.Name)", [Text.Encoding]::UTF8)
            $multipart.Add($metadataContent, "metadata_json")
            $multipart.Add($sourceNameContent, "source_name")
        }

        $httpResponse = $client.PostAsync($ingestUrl, $multipart).GetAwaiter().GetResult()
        $body = $httpResponse.Content.ReadAsStringAsync().GetAwaiter().GetResult()
        if (-not $httpResponse.IsSuccessStatusCode) {
            throw "HTTP $([int]$httpResponse.StatusCode): $body"
        }
        $response = $body | ConvertFrom-Json

        $rows.Add([pscustomobject]@{
            status = if ($response.status) { $response.status } else { "ok" }
            file = $file.FullName
            document_id = $response.document_id
            source_name = $response.source_name
            chunks_indexed = $response.chunks_indexed
            source_type = $response.source_type
            error = ""
        })
    } catch {
        $rows.Add([pscustomobject]@{
            status = "failed"
            file = $file.FullName
            document_id = ""
            source_name = ""
            chunks_indexed = 0
            source_type = ""
            error = $_.Exception.Message
        })
    } finally {
        if ($null -ne $multipart) {
            $multipart.Dispose()
        }
    }
}

$client.Dispose()
$rows | Export-Csv -LiteralPath $reportPath -NoTypeInformation -Encoding UTF8

Write-Host "Ingest report:"
Write-Host $reportPath
