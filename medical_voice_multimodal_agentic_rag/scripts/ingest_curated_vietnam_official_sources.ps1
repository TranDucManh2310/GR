param(
    [string]$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [string]$CuratedRoot = "",
    [string]$ApiBaseUrl = "http://127.0.0.1:8090/api/v1",
    [string]$AdminToken = $env:ADMIN_TOKEN
)

$ErrorActionPreference = "Stop"

if (-not $CuratedRoot) {
    $CuratedRoot = Join-Path $ProjectRoot "data\processed\vietnam_official_curated\files"
}
if (-not $AdminToken) {
    throw "AdminToken is required. Pass -AdminToken or set ADMIN_TOKEN."
}
if (-not (Test-Path $CuratedRoot)) {
    throw "Curated root does not exist: $CuratedRoot"
}

$reportPath = Join-Path (Split-Path -Parent $CuratedRoot) "ingest_report.csv"
$ingestUrl = "$($ApiBaseUrl.TrimEnd('/'))/documents/ingest"
$allowedExtensions = @(".pdf", ".html", ".htm", ".txt", ".md", ".json")

$rows = New-Object 'System.Collections.Generic.List[object]'
$files = Get-ChildItem -LiteralPath $CuratedRoot -Recurse -File |
    Where-Object { $allowedExtensions -contains $_.Extension.ToLowerInvariant() } |
    Sort-Object FullName

Add-Type -AssemblyName System.Net.Http
$client = [System.Net.Http.HttpClient]::new()
$client.Timeout = [TimeSpan]::FromMinutes(10)
$client.DefaultRequestHeaders.Add("X-Admin-Token", $AdminToken)

foreach ($file in $files) {
    Write-Host "Ingesting: $($file.Name)"
    try {
        $multipart = [System.Net.Http.MultipartFormDataContent]::new()
        $bytes = [System.IO.File]::ReadAllBytes($file.FullName)
        $fileContent = [System.Net.Http.ByteArrayContent]::new($bytes)
        $fileContent.Headers.ContentType = [System.Net.Http.Headers.MediaTypeHeaderValue]::Parse("application/octet-stream")
        $multipart.Add($fileContent, "file", $file.Name)

        $httpResponse = $client.PostAsync($ingestUrl, $multipart).GetAwaiter().GetResult()
        $body = $httpResponse.Content.ReadAsStringAsync().GetAwaiter().GetResult()
        if (-not $httpResponse.IsSuccessStatusCode) {
            throw "HTTP $([int]$httpResponse.StatusCode): $body"
        }
        $response = $body | ConvertFrom-Json

        $rows.Add([pscustomobject]@{
            status = "ok"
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
