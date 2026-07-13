param(
    [string]$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [string]$CurationManifest = "",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
if (-not $CurationManifest) {
    $CurationManifest = Join-Path $ProjectRoot "data\processed\trusted_medical_curated\curation_manifest.csv"
}
if (-not (Test-Path -LiteralPath $CurationManifest)) { throw "Curation manifest does not exist: $CurationManifest" }

$hardReject = '(?i)(tuyen-dung|tuyen-sinh|thi-tuyen|cong-chuc|moi-thau|dau-thau|moi-bao-gia|bao-gia|giai-thuong|ngoi-sao-thuoc-viet|con-duong-thuoc-viet|gioi-thieu-cac-phong|lich-su-|co-cau-to-chuc|contact|privacy|cookie|terms|login|book-orders|career|jobs|cost-saving-resource-planning-and-audit|nhan-su|vinh-danh|hoi-nghi|hoi-thao|tap-huan|xuat-ban-ban-tin|hanh-trinh-chuyen-doi-so|xu-phat-vi-pham|hop-tac-quoc-te|khac-phuc-hau-qua|rss\.xml|phieu-cau-hoi|dang-ky-lop)'
$medicalSignal = '(?i)(huong-dan|guideline|chan-doan|diagnos|dieu-tri|treatment|phac-do|quy-trinh|qtkt|clinical|benh|disease|thuoc|drug|medicine|duoc|pharmac|adr|adverse|canh-bao|warning|thu-hoi|recall|lieu|dosage|contraindication|vaccine|vac-xin|tiem-chung|outbreak)'

function Fold-Text([string]$Value) {
    $normalized = [Text.NormalizationForm]::FormD
    $builder = New-Object Text.StringBuilder
    foreach ($character in $Value.Normalize($normalized).ToCharArray()) {
        if ([Globalization.CharUnicodeInfo]::GetUnicodeCategory($character) -ne [Globalization.UnicodeCategory]::NonSpacingMark) {
            [void]$builder.Append($character)
        }
    }
    return $builder.ToString().Normalize([Text.NormalizationForm]::FormC).ToLowerInvariant()
}

function Get-Decision([object]$Row) {
    $url = [string]$Row.source_url
    $uri = try { [Uri]::new($url) } catch { $null }
    $path = if ($uri) { [Uri]::UnescapeDataString($uri.AbsolutePath) } else { $url }
    $key = Fold-Text "$path $([IO.Path]::GetFileName([string]$Row.original_path))"
    $extension = [string]$Row.extension

    $allowedHosts = switch ([string]$Row.source_id) {
        "cuc_kham_chua_benh_kcb" { @("kcb.vn", "www.kcb.vn") }
        "cuc_quan_ly_duoc_dav" { @("dav.gov.vn", "www.dav.gov.vn") }
        "canh_giac_duoc_adr" { @("canhgiacduoc.org.vn", "www.canhgiacduoc.org.vn") }
        "nice_guidance" { @("nice.org.uk", "www.nice.org.uk") }
        "who_guidelines" { @("who.int", "www.who.int", "iris.who.int") }
        "tiem_chung_mo_rong" { @("tiemchungmorong.vn", "www.tiemchungmorong.vn") }
        default { @() }
    }
    if (-not $uri -or $allowedHosts.Count -eq 0 -or $allowedHosts -notcontains $uri.Host.ToLowerInvariant()) {
        return @("rejected_non_medical", "source_url_is_not_on_the_approved_host_whitelist")
    }

    if ($key -match $hardReject) { return @("rejected_non_medical", "administrative_recruitment_procurement_or_site_operation") }

    switch ([string]$Row.source_id) {
        "cuc_kham_chua_benh_kcb" {
            if ($key -match '(?i)^/kham-chua-benh/?\s|^/kham-chua-benh/[^/]+/?\s') {
                return @("rejected_non_medical", "navigation_or_topic_landing_page")
            }
            if ($key -match '(?i)/tin-tuc/' -and $key -notmatch '(?i)(ban-hanh-huong-dan|chan-doan|dieu-tri|phac-do)') {
                return @("rejected_non_medical", "news_or_hospital_activity_not_a_professional_reference")
            }
            if ($extension -in @(".pdf", ".docx", ".xlsx", ".xml") -and $key -match $medicalSignal) {
                return @("approved", "official_kcb_professional_document")
            }
            if ($key -match '(?i)(/phac-do/|/quy-trinh/|huong-dan-chan-doan|huong-dan-dieu-tri|tai-lieu-chuyen-mon|quy-trinh-ky-thuat|qtkt|mau-benh-an)') {
                return @("approved", "official_kcb_clinical_guidance_or_procedure")
            }
            return @("approved", "trusted_official_kcb_medical_domain_after_non_medical_exclusion")
        }
        "cuc_quan_ly_duoc_dav" {
            if ($key -match '(?i)(doanh-nghiep|hoi-nghi|hoi-thao|thi-dua|khen-thuong|my-pham|to-chuc-hoat-dong|kiem-tra-danh-gia-viec-thuc-hien-cac-quy-dinh-quan-ly-nha-nuoc)') {
                return @("rejected_non_medical", "administrative_business_or_non_clinical_regulatory_content")
            }
            if ($key -match '(?i)(canh-bao|an-toan|thu-hoi|thuoc|duoc-lam-sang|dang-ky-luu-hanh|danh-muc|huong-dan-su-dung|chat-luong-thuoc|thong-tin-thuoc|adr|pharmac)') {
                return @("approved", "official_dav_medicine_safety_registration_or_professional_content")
            }
            return @("approved", "trusted_official_dav_pharmaceutical_domain_after_non_medical_exclusion")
        }
        "canh_giac_duoc_adr" {
            if ($key -match '(?i)(baocaotongket|dichvu|diemtincgd\.aspx)') {
                return @("rejected_non_medical", "index_service_or_summary_page_not_a_clinical_reference")
            }
            if ($key -match '(?i)(/diemtin/\d+|/thongtinthuoc/tinyduoc/\d+|howtoreportadr|adronline|tuong-tac-thuoc|hieu-chinh-lieu-thuoc|adr|canhgiac)') {
                return @("approved", "official_pharmacovigilance_or_drug_safety_content")
            }
            return @("approved", "trusted_official_pharmacovigilance_domain_after_non_medical_exclusion")
        }
        "nice_guidance" {
            if ($path -match '(?i)^/guidance/(cg|ng|ta|qs|ipg|dg|mtg|hst|ph)\d+/?$') {
                return @("approved", "published_nice_guidance_identifier")
            }
            return @("rejected_non_medical", "nice_navigation_category_or_non_guidance_page")
        }
        "who_guidelines" {
            if ($path -match '(?i)(/publications/i/item/|/bitstream/handle/|/disease-outbreak-toolboxes/)') {
                return @("approved", "who_publication_or_disease_guidance")
            }
            return @("rejected_non_medical", "who_navigation_committee_or_general_publication_page")
        }
        "tiem_chung_mo_rong" {
            if ($path -match '(?i)^/?$') { return @("rejected_non_medical", "portal_home_page") }
            if ($key -match $medicalSignal) { return @("approved", "official_vaccination_or_prevention_education") }
            return @("rejected_insufficient_medical_evidence", "vaccination_page_without_specific_medical_signal")
        }
        default { return @("rejected_insufficient_medical_evidence", "source_has_no_approval_rule") }
    }
}

$rows = @(Import-Csv -LiteralPath $CurationManifest)
$now = Get-Date -Format o
foreach ($row in $rows) {
    foreach ($property in @("review_reason", "review_method", "reviewed_at", "approval_scope")) {
        if ($row.PSObject.Properties.Name -notcontains $property) { $row | Add-Member -NotePropertyName $property -NotePropertyValue "" }
    }
    if ($row.status -ne "included") { continue }
    $decision = Get-Decision $row
    $row.review_status = $decision[0]
    $row.review_reason = $decision[1]
    $row.review_method = "automated_conservative_source_and_content_screening"
    $row.reviewed_at = $now
    $row.approval_scope = if ($decision[0] -eq "approved") { "research_rag_not_clinical_device" } else { "" }
}

$summary = $rows | Where-Object status -eq "included" | Group-Object review_status | Sort-Object Name | Select-Object Count, Name
$summary | Format-Table -AutoSize
if (-not $DryRun) {
    $rows | Export-Csv -LiteralPath $CurationManifest -NoTypeInformation -Encoding UTF8
    Write-Host "Updated review decisions: $CurationManifest"
} else {
    Write-Host "Dry run; manifest was not changed."
}
