param(
    [string]$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [string]$CurationManifest = "",
    [string]$ReportPath = "",
    [double]$MaxCategoryShare = 0.55,
    [int]$MinVietnamSources = 4,
    [int]$MinClinicalGuidelines = 50,
    [int]$MinMedicationDocuments = 50,
    [switch]$FailOnSafetyIssues
)

$ErrorActionPreference = "Stop"
if (-not $CurationManifest) { $CurationManifest = Join-Path $ProjectRoot "data\processed\trusted_medical_curated\curation_manifest.csv" }
if (-not $ReportPath) { $ReportPath = Join-Path $ProjectRoot "data\processed\trusted_medical_curated\coverage_audit.md" }
if (-not (Test-Path -LiteralPath $CurationManifest)) { throw "Curation manifest does not exist: $CurationManifest" }

$included = @(Import-Csv -LiteralPath $CurationManifest | Where-Object status -eq "included")
$issues = New-Object 'System.Collections.Generic.List[string]'
$categoryGroups = @($included | Group-Object category | Sort-Object Count -Descending)
$sourceGroups = @($included | Group-Object source_id | Sort-Object Count -Descending)
$vnSources = @($included | Where-Object jurisdiction -eq "VN" | Select-Object -ExpandProperty source_id -Unique)
$clinicalCount = @($included | Where-Object category -in @("clinical_guideline", "clinical_procedure")).Count
$medicationCount = @($included | Where-Object category -eq "medication").Count
$unknownDates = @($included | Where-Object { -not $_.publication_date }).Count
$unknownSuperseded = @($included | Where-Object superseded_status -eq "unknown").Count
$pendingReview = @($included | Where-Object review_status -ne "approved").Count
$approved = @($included | Where-Object review_status -eq "approved")
$automatedApproved = @($approved | Where-Object review_method -eq "automated_conservative_source_and_content_screening").Count

if ($included.Count -eq 0) { $issues.Add("BLOCKER: no included documents.") }
if ($categoryGroups.Count -gt 0 -and ($categoryGroups[0].Count / [Math]::Max(1, $included.Count)) -gt $MaxCategoryShare) { $issues.Add("BIAS: category '$($categoryGroups[0].Name)' exceeds $([Math]::Round($MaxCategoryShare*100))% of the corpus.") }
if ($vnSources.Count -lt $MinVietnamSources) { $issues.Add("COVERAGE: only $($vnSources.Count) Vietnam sources; minimum target is $MinVietnamSources.") }
if ($clinicalCount -lt $MinClinicalGuidelines) { $issues.Add("COVERAGE: clinical guideline/procedure count is $clinicalCount; target is $MinClinicalGuidelines.") }
if ($medicationCount -lt $MinMedicationDocuments) { $issues.Add("COVERAGE: medication count is $medicationCount; target is $MinMedicationDocuments.") }
if ($unknownDates -gt 0) { $issues.Add("GOVERNANCE: $unknownDates documents have no publication date.") }
if ($unknownSuperseded -gt 0) { $issues.Add("SAFETY: $unknownSuperseded documents have unknown superseded status.") }
if ($pendingReview -gt 0) { $issues.Add("REVIEW: $pendingReview documents are not clinically approved.") }
if ($automatedApproved -gt 0) { $issues.Add("SCOPE: $automatedApproved approvals are automated and limited to research RAG; they are not clinician validation.") }

$report = New-Object 'System.Collections.Generic.List[string]'
$report.Add("# Dataset Coverage and Bias Audit")
$report.Add("")
$report.Add("Generated: $(Get-Date -Format s)")
$report.Add("")
$report.Add("Included documents: $($included.Count)")
$report.Add("Approved for research RAG: $($approved.Count)")
$report.Add("")
$report.Add("## Findings")
$report.Add("")
if ($issues.Count -eq 0) { $report.Add("- No configured threshold was violated.") } else { foreach ($issue in $issues) { $report.Add("- $issue") } }
$report.Add("")
$report.Add("## By category")
$report.Add("")
$report.Add("| Category | Files | Share |")
$report.Add("|---|---:|---:|")
foreach ($g in $categoryGroups) { $report.Add("| $($g.Name) | $($g.Count) | $([Math]::Round(100*$g.Count/[Math]::Max(1,$included.Count),1))% |") }
$report.Add("")
$report.Add("## By source")
$report.Add("")
$report.Add("| Source | Files |")
$report.Add("|---|---:|")
foreach ($g in $sourceGroups) { $report.Add("| $($g.Name) | $($g.Count) |") }
$report.Add("")
$report.Add("## Review status")
$report.Add("")
$report.Add("| Status | Files |")
$report.Add("|---|---:|")
foreach ($g in ($included | Group-Object review_status | Sort-Object Name)) { $report.Add("| $($g.Name) | $($g.Count) |") }
$report | Set-Content -LiteralPath $ReportPath -Encoding UTF8
Write-Host "Audit report: $ReportPath"
if ($FailOnSafetyIssues -and ($issues | Where-Object { $_ -match '^(BLOCKER|SAFETY):' })) { exit 2 }
