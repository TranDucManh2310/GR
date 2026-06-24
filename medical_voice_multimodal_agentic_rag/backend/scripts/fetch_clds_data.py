"""
Fetch CLDS (Clinical Decision Support System) data from free public APIs.

Sources:
  - NCBI PubMed E-utilities (no auth required, limit 3 req/s)
  - OpenFDA Drug Labels API (no auth required)

Usage:
    cd backend
    python scripts/fetch_clds_data.py
    python scripts/fetch_clds_data.py --max-per-topic 30 --email your@email.com
"""

import argparse
import asyncio
import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx

DATA_ROOT = Path(__file__).resolve().parents[2] / "data" / "raw" / "clds"
PUBMED_OUT = DATA_ROOT / "pubmed"
DRUG_OUT = DATA_ROOT / "drugs"

NCBI_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
OPENFDA_BASE = "https://api.fda.gov/drug/label.json"

# Clinical topics relevant for Vietnamese CLDS
PUBMED_TOPICS: list[tuple[str, str]] = [
    ("dengue fever Vietnam treatment", "sot_xuat_huyet"),
    ("tuberculosis Vietnam clinical management", "lao_phoi"),
    ("hypertension guidelines Vietnam", "tang_huyet_ap"),
    ("type 2 diabetes mellitus Vietnam", "dai_thao_duong"),
    ("COVID-19 clinical management", "covid19"),
    ("COPD asthma treatment guidelines", "copd_hen"),
    ("stroke cerebrovascular disease management", "dot_quy"),
    ("sepsis management guidelines", "nhiem_khuan_huyet"),
    ("typhoid fever Vietnam", "thuong_han"),
    ("malaria treatment Vietnam", "sot_ret"),
    ("hepatitis B Vietnam treatment", "viem_gan_b"),
    ("drug adverse effects medication safety", "an_toan_thuoc"),
    ("antibiotic resistance clinical", "khang_khang_sinh"),
    ("acute kidney injury management", "ton_thuong_than"),
    ("heart failure treatment guidelines", "suy_tim"),
]

# Common drugs in Vietnam (generic names for OpenFDA lookup)
OPENFDA_DRUGS: list[str] = [
    "amoxicillin", "amoxicillin clavulanate", "ampicillin",
    "azithromycin", "ciprofloxacin", "ceftriaxone", "metronidazole",
    "doxycycline", "cotrimoxazole", "levofloxacin",
    "metformin", "glibenclamide", "insulin",
    "amlodipine", "lisinopril", "losartan", "enalapril",
    "atorvastatin", "simvastatin",
    "aspirin", "clopidogrel", "warfarin",
    "furosemide", "spironolactone", "hydrochlorothiazide",
    "omeprazole", "ranitidine",
    "paracetamol", "ibuprofen", "diclofenac",
    "prednisolone", "dexamethasone",
    "salbutamol", "theophylline",
    "digoxin", "carvedilol", "bisoprolol",
    "chloroquine", "artesunate",
    "oseltamivir",
]


async def fetch_pubmed_ids(client: httpx.AsyncClient, query: str, max_results: int, email: str) -> list[str]:
    params = {
        "db": "pubmed",
        "term": query,
        "retmax": max_results,
        "retmode": "json",
        "sort": "relevance",
        "tool": "clds_rag_fetcher",
        "email": email,
    }
    try:
        r = await client.get(f"{NCBI_BASE}/esearch.fcgi", params=params, timeout=30)
        r.raise_for_status()
        data = r.json()
        return data.get("esearchresult", {}).get("idlist", [])
    except Exception as exc:
        print(f"  [WARN] esearch failed for '{query}': {exc}")
        return []


async def fetch_pubmed_abstracts(client: httpx.AsyncClient, ids: list[str], email: str) -> list[dict]:
    if not ids:
        return []
    params = {
        "db": "pubmed",
        "id": ",".join(ids),
        "retmode": "xml",
        "rettype": "abstract",
        "tool": "clds_rag_fetcher",
        "email": email,
    }
    try:
        r = await client.get(f"{NCBI_BASE}/efetch.fcgi", params=params, timeout=60)
        r.raise_for_status()
        return _parse_pubmed_xml(r.text)
    except Exception as exc:
        print(f"  [WARN] efetch failed: {exc}")
        return []


def _parse_pubmed_xml(xml_text: str) -> list[dict]:
    articles = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []

    for article in root.findall(".//PubmedArticle"):
        pmid_el = article.find(".//PMID")
        pmid = pmid_el.text if pmid_el is not None else ""

        title_el = article.find(".//ArticleTitle")
        title = "".join(title_el.itertext()) if title_el is not None else ""

        abstract_texts = article.findall(".//AbstractText")
        abstract = " ".join("".join(el.itertext()) for el in abstract_texts).strip()

        journal_el = article.find(".//Journal/Title")
        journal = journal_el.text if journal_el is not None else ""

        year_el = article.find(".//PubDate/Year")
        year = year_el.text if year_el is not None else ""

        author_els = article.findall(".//Author")
        authors = []
        for a in author_els[:5]:
            last = a.findtext("LastName", "")
            fore = a.findtext("ForeName", "")
            if last:
                authors.append(f"{last} {fore}".strip())

        mesh_els = article.findall(".//MeshHeading/DescriptorName")
        mesh = [m.text for m in mesh_els if m.text][:10]

        if not abstract:
            continue

        articles.append({
            "pmid": pmid,
            "title": title,
            "abstract": abstract,
            "journal": journal,
            "year": year,
            "authors": authors,
            "mesh": mesh,
        })
    return articles


async def fetch_openfda_drug(client: httpx.AsyncClient, drug_name: str) -> dict | None:
    params = {
        "search": f'openfda.generic_name:"{drug_name}"',
        "limit": 1,
    }
    try:
        r = await client.get(OPENFDA_BASE, params=params, timeout=30)
        if r.status_code == 404:
            # Try brand name search
            params["search"] = f'openfda.brand_name:"{drug_name}"'
            r = await client.get(OPENFDA_BASE, params=params, timeout=30)
        if r.status_code != 200:
            return None
        results = r.json().get("results", [])
        if not results:
            return None
        label = results[0]
        openfda = label.get("openfda", {})

        def first(field: str) -> str:
            val = label.get(field, [])
            return val[0] if val else ""

        def clean(text: str) -> str:
            return re.sub(r"\s+", " ", text).strip()[:3000]

        return {
            "drug_name": drug_name,
            "generic_names": openfda.get("generic_name", [])[:3],
            "brand_names": openfda.get("brand_name", [])[:3],
            "indications": clean(first("indications_and_usage")),
            "contraindications": clean(first("contraindications")),
            "warnings": clean(first("warnings") or first("warnings_and_cautions")),
            "dosage": clean(first("dosage_and_administration")),
            "interactions": clean(first("drug_interactions")),
            "adverse_reactions": clean(first("adverse_reactions")),
            "mechanism": clean(first("clinical_pharmacology")),
        }
    except Exception as exc:
        print(f"  [WARN] OpenFDA failed for '{drug_name}': {exc}")
        return None


async def run(max_per_topic: int, email: str) -> None:
    PUBMED_OUT.mkdir(parents=True, exist_ok=True)
    DRUG_OUT.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Fetching PubMed clinical evidence ({len(PUBMED_TOPICS)} topics, {max_per_topic} per topic) ===")
    async with httpx.AsyncClient() as client:
        for query, slug in PUBMED_TOPICS:
            out_path = PUBMED_OUT / f"{slug}.json"
            if out_path.exists():
                existing = json.loads(out_path.read_text("utf-8"))
                print(f"  [SKIP] {slug}: {len(existing)} articles already fetched")
                continue

            print(f"  Fetching: {query} → {slug}.json")
            ids = await fetch_pubmed_ids(client, query, max_per_topic, email)
            await asyncio.sleep(0.35)  # NCBI rate limit: 3 req/s without API key

            if ids:
                articles = await fetch_pubmed_abstracts(client, ids, email)
                await asyncio.sleep(0.35)
            else:
                articles = []

            out_path.write_text(json.dumps(articles, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"    → {len(articles)} articles saved to {out_path.name}")

    print(f"\n=== Fetching OpenFDA drug labels ({len(OPENFDA_DRUGS)} drugs) ===")
    all_drugs: list[dict] = []
    out_path = DRUG_OUT / "openfda_labels.json"

    if out_path.exists():
        all_drugs = json.loads(out_path.read_text("utf-8"))
        fetched_names = {d["drug_name"] for d in all_drugs}
        remaining = [d for d in OPENFDA_DRUGS if d not in fetched_names]
        print(f"  Resuming: {len(all_drugs)} already fetched, {len(remaining)} remaining")
    else:
        remaining = list(OPENFDA_DRUGS)

    async with httpx.AsyncClient() as client:
        for drug in remaining:
            print(f"  Fetching: {drug}")
            result = await fetch_openfda_drug(client, drug)
            if result:
                all_drugs.append(result)
                print(f"    → OK: {result['brand_names']}")
            else:
                print(f"    → not found")
            out_path.write_text(json.dumps(all_drugs, ensure_ascii=False, indent=2), encoding="utf-8")
            await asyncio.sleep(0.4)  # OpenFDA rate limit

    print(f"\n=== Done ===")
    print(f"  PubMed articles: {PUBMED_OUT}")
    print(f"  Drug labels: {out_path}")
    print("\nNext step: rebuild the index so the new data is loaded:")
    print("  POST /api/v1/documents/rebuild_index  (or delete storage/indexes/medical_lexical_index.json)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch CLDS data from public APIs")
    parser.add_argument("--max-per-topic", type=int, default=25, help="Max PubMed articles per topic (default: 25)")
    parser.add_argument("--email", default="clds@example.com", help="Email for NCBI E-utilities (recommended)")
    args = parser.parse_args()
    asyncio.run(run(args.max_per_topic, args.email))
