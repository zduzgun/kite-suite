"""Build complete, evidence-tiered laboratory and source-institution provenance for SP_Bench.

Combines:
1. Direct measurement evidence (verified provider/team/program attributions, explicit CRO/platform
   mentions in ChEMBL assay descriptions, and named consortium datasets).
2. Primary study institution and patent assignee evidence (OpenAlex, PubMed, Google Patents, and
   primary publisher records for pre-1998 articles lacking indexed affiliations).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAB_DIR = Path(__file__).resolve().parent
DEFAULT_CACHE = Path(tempfile.gettempdir()) / "sp-bench-affil-cache"

# Primary publisher-verified affiliations for 11 legacy (1976-1997) papers lacking OpenAlex/PubMed affiliation fields.
LEGACY_PUBLISHER_VERIFIED: dict[str, tuple[str, str, str]] = {
    "CHEMBL3272185": (
        "ICN Pharmaceuticals",
        "US",
        "ICN Pharmaceuticals, Inc., Nucleic Acid Research Institute, Irvine, California, USA",
    ),
    "CHEMBL1130515": (
        "Merck Sharp & Dohme",
        "GB",
        "Merck Sharp & Dohme Research Laboratories, Neuroscience Research Centre, Terlings Park, Harlow, Essex, United Kingdom",
    ),
    "CHEMBL3244317": (
        "Center for Blood Research",
        "US",
        "Center for Blood Research, Boston, Massachusetts, USA",
    ),
    "CHEMBL3244366": (
        "University of Michigan",
        "US",
        "Departments of Pharmacology and Internal Medicine, University of Michigan Medical School, Ann Arbor, Michigan, USA",
    ),
    "CHEMBL1122863": (
        "Merck Sharp & Dohme",
        "US",
        "Merck Sharp & Dohme Research Laboratories, West Point, Pennsylvania & Rahway, New Jersey, USA",
    ),
    "CHEMBL1130368": (
        "DuPont Merck Pharmaceutical",
        "US",
        "DuPont Merck Research Laboratories, Experimental Station, Wilmington, Delaware, USA",
    ),
    "CHEMBL1122806": (
        "University of Wisconsin-Madison",
        "US",
        "School of Pharmacy / Department of Chemistry, University of Wisconsin-Madison, Madison, Wisconsin, USA",
    ),
    "CHEMBL1121806": (
        "Bristol Myers Squibb",
        "US",
        "The Squibb Institute for Medical Research, Princeton, New Jersey, USA",
    ),
    "CHEMBL1123676": (
        "University of Wisconsin-Madison",
        "US",
        "Department of Chemistry, University of Wisconsin-Madison, Madison, Wisconsin, USA",
    ),
    "CHEMBL1123156": (
        "Cardiff University (UWIST)",
        "GB",
        "Welsh School of Pharmacy, University of Wales Institute of Science and Technology (UWIST), Cardiff, United Kingdom",
    ),
    "CHEMBL3272312": (
        "Merck Sharp & Dohme",
        "US",
        "Merck Sharp & Dohme Research Laboratories, Department of Medicinal Chemistry and Department of Biochemistry, Rahway, New Jersey, USA",
    ),
    "CHEMBL1147675": (
        "Celera Genomics",
        "US",
        "Department of Medicinal Chemistry, Celera, 180 Kimball Way, South San Francisco, California 94080, USA",
    ),
}

CANONICAL_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^(Merck\s*&\s*Co|Merck Sharp\s*(&|and)\s*Dohme|Merck Research Laboratories|MSD\b|Merck Canada|Merck Frosst)", re.I), "Merck Sharp & Dohme"),
    (re.compile(r"^(Merck KGaA|Merck Serono|EMD Serono)", re.I), "Merck KGaA / Serono"),
    (re.compile(r"^(Bristol[- ]Myers Squibb|Squibb Institute)", re.I), "Bristol Myers Squibb"),
    (re.compile(r"^Pfizer\b", re.I), "Pfizer"),
    (re.compile(r"^(GlaxoSmithKline|GSK\b)", re.I), "GlaxoSmithKline"),
    (re.compile(r"^Glaxo\s*Wellcome\b", re.I), "GlaxoWellcome"),
    (re.compile(r"^SmithKline Beecham\b|SmithKline Beecham Pharmaceuticals", re.I), "SmithKline Beecham"),
    (re.compile(r"^AstraZeneca\b", re.I), "AstraZeneca"),
    (re.compile(r"^Novartis\b", re.I), "Novartis"),
    (re.compile(r"^(F\.?\s*)?Hoffmann[- ]La Roche\b|^Roche\b", re.I), "Hoffmann-La Roche"),
    (re.compile(r"^Genentech\b", re.I), "Genentech"),
    (re.compile(r"^Janssen\b|^Johnson\s*&\s*Johnson Pharmaceutical", re.I), "Janssen / Johnson & Johnson"),
    (re.compile(r"^Eli Lilly\b", re.I), "Eli Lilly"),
    (re.compile(r"^AbbVie\b", re.I), "AbbVie"),
    (re.compile(r"^Abbott\b", re.I), "Abbott Laboratories"),
    (re.compile(r"^Amgen\b", re.I), "Amgen"),
    (re.compile(r"^Boehringer Ingelheim\b", re.I), "Boehringer Ingelheim"),
    (re.compile(r"^Sanofi([ -]Aventis|[ -]Synthélabo|[ -]Synthelabo)?\b", re.I), "Sanofi"),
    (re.compile(r"^Schering[- ]Plough\b", re.I), "Schering-Plough"),
    (re.compile(r"^Wyeth\b", re.I), "Wyeth"),
    (re.compile(r"^Takeda\b", re.I), "Takeda Pharmaceutical"),
    (re.compile(r"^Bayer\b", re.I), "Bayer"),
    (re.compile(r"^Vertex Pharmaceuticals\b", re.I), "Vertex Pharmaceuticals"),
    (re.compile(r"^Neurocrine Biosciences\b", re.I), "Neurocrine Biosciences"),
    (re.compile(r"^Allergan\b", re.I), "Allergan"),
    (re.compile(r"^Cephalon\b", re.I), "Cephalon"),
    (re.compile(r"^Adolor\b", re.I), "Adolor Corporation"),
    (re.compile(r"^Astellas\b", re.I), "Astellas Pharma"),
    (re.compile(r"^Fujisawa Pharmaceutical\b", re.I), "Fujisawa Pharmaceutical"),
    (re.compile(r"^Shionogi\b", re.I), "Shionogi"),
    (re.compile(r"^Eisai\b", re.I), "Eisai"),
    (re.compile(r"^Otsuka\b", re.I), "Otsuka Pharmaceutical"),
    (re.compile(r"^Daiichi Sankyo\b", re.I), "Daiichi Sankyo"),
    (re.compile(r"^Chugai Pharmaceutical\b", re.I), "Chugai Pharmaceutical"),
    (re.compile(r"^H\.?\s*Lundbeck\b|^Lundbeck\b", re.I), "H. Lundbeck"),
    (re.compile(r"^Grünenthal\b|^Grunenthal\b", re.I), "Grünenthal"),
    (re.compile(r"^Almirall\b", re.I), "Almirall"),
    (re.compile(r"^UCB\b", re.I), "UCB"),
    (re.compile(r"^Servier\b|^Institut de Recherches Servier\b", re.I), "Servier"),
    (re.compile(r"^Gilead Sciences\b", re.I), "Gilead Sciences"),
    (re.compile(r"^Biogen\b", re.I), "Biogen"),
    (re.compile(r"^Celgene\b", re.I), "Celgene"),
    (re.compile(r"^Incyte\b", re.I), "Incyte"),
    (re.compile(r"^Ligand Pharmaceuticals\b", re.I), "Ligand Pharmaceuticals"),
    (re.compile(r"^Vernalis\b", re.I), "Vernalis"),
    (re.compile(r"^Heptares Therapeutics\b", re.I), "Heptares Therapeutics"),
    (re.compile(r"^Purdue Pharma\b", re.I), "Purdue Pharma"),
    (re.compile(r"^Probiodrug\b", re.I), "Probiodrug"),
    (re.compile(r"^DuPont Merck\b", re.I), "DuPont Merck Pharmaceutical"),
    (re.compile(r"^DuPont\b", re.I), "DuPont"),
    (re.compile(r"^Parke[- ]Davis\b", re.I), "Parke-Davis"),
    (re.compile(r"^Pharmacia\b", re.I), "Pharmacia"),
    (re.compile(r"^Upjohn\b", re.I), "Upjohn"),
    (re.compile(r"^Berlex Biosciences\b", re.I), "Berlex Biosciences"),
    (re.compile(r"^Celera\b", re.I), "Celera Genomics"),
    (re.compile(r"^Neurogen\b", re.I), "Neurogen Corporation"),
    (re.compile(r"^CV Therapeutics\b", re.I), "CV Therapeutics"),
    (re.compile(r"^Advinus Therapeutics\b", re.I), "Advinus Therapeutics"),
    (re.compile(r"^Organon\b", re.I), "Organon"),
    (re.compile(r"^Targacept\b", re.I), "Targacept"),
    (re.compile(r"^Agouron Pharmaceuticals\b", re.I), "Agouron Pharmaceuticals"),
    (re.compile(r"^Synaptic Pharmaceutical\b", re.I), "Synaptic Pharmaceutical"),
    (re.compile(r"^3-Dimensional Pharmaceuticals\b", re.I), "3-Dimensional Pharmaceuticals"),
    (re.compile(r"^NeuroSearch\b", re.I), "NeuroSearch"),
    (re.compile(r"^Pharmacopeia\b", re.I), "Pharmacopeia"),
    (re.compile(r"^Indivior\b", re.I), "Indivior"),
    (re.compile(r"^Ranbaxy\b", re.I), "Ranbaxy Research Laboratories"),
    (re.compile(r"^Sterling Winthrop\b", re.I), "Sterling Winthrop"),
    (re.compile(r"^Marion Merrell Dow\b", re.I), "Marion Merrell Dow"),
    (re.compile(r"^LG Life Sciences\b|^LG$", re.I), "LG Life Sciences"),
    (re.compile(r"^Département de Pharmacochimie Moléculaire et Structurale INSERM U266", re.I), "INSERM U266 / CNRS UMR 8600 (Université Paris Descartes)"),
    (re.compile(r"^The University of Texas System$", re.I), "University of Texas System"),
    (re.compile(r"^University of Tennessee-Memphis$", re.I), "University of Tennessee Health Science Center"),
]

TRAILING_COUNTRY_RE = re.compile(
    r"\s*\((United States|United Kingdom|Switzerland|Germany|France|Italy|Japan|Sweden|Canada|Spain|Denmark|Netherlands|Belgium|China|South Korea|Australia|India|Poland|Austria|Israel|Norway|Finland|Ireland|Singapore|Taiwan|Brazil|Czechia|Hungary|Greece|Portugal|Russia|New Zealand)\)$",
    re.I,
)
TRAILING_LEGAL_RE = re.compile(
    r",?\s*\b(Inc\.?|Ltd\.?|Limited|LLC|L\.L\.C\.|L\.P\.|LP|Corp\.?|Corporation|GmbH|AG|S\.p\.A\.|S\.A\.|N\.V\.|NV|B\.V\.|BV|A/S|AS|AB|PLC|plc|Co\.?,?\s*Ltd\.?|K\.K\.)$",
    re.I,
)

ORG_KEYWORDS = re.compile(
    r"\b(University|Universität|Universitat|Universit[éèe]|Università|Universidad|Universiteit|"
    r"Institute|Institut|Instituto|Istituto|Hospital|Medical Center|Medical Centre|"
    r"Pharmaceuticals?|Pharma|Therapeutics|Biosciences|Biopharma|Laboratories|Laboratory|"
    r"Corp\.?|Corporation|Inc\.?|Ltd\.?|LLC|GmbH|AG|S\.p\.A\.|S\.A\.|B\.V\.|N\.V\.|Co\.|K\.K\.|PLC|plc|"
    r"Merck|Pfizer|Novartis|AstraZeneca|GlaxoSmithKline|GlaxoWellcome|Glaxo|SmithKline|Roche|Janssen|"
    r"Bristol-Myers|Bristol Myers|Squibb|Eli Lilly|Lilly|AbbVie|Abbott|Amgen|Sanofi|Aventis|Boehringer|"
    r"Takeda|Eisai|Astellas|Fujisawa|Shionogi|Sankyo|Daiichi|Otsuka|Chugai|Kyowa|Kissei|Ono|Teijin|"
    r"Schering|Wyeth|Cephalon|Adolor|Synaptic|Axys|Agouron|Allergan|Lundbeck|Almirall|Servier|UCB|"
    r"Grünenthal|Grunenthal|Ferring|Neurocrine|Arena|Vertex|Genentech|Gilead|Biogen|Celgene|Incyte|"
    r"Johnson & Johnson|Bayer|Dupont|DuPont|Parke-Davis|Warner-Lambert|Upjohn|Pharmacia|Searle|Syntex|"
    r"Hoechst|Ciba-Geigy|Ciba|Sandoz|Zeneca|Wellcome|Rhône-Poulenc|Roussel|Marion Merrell|Lederle|"
    r"Burroughs|Sterling|Solvay|Organon|Fisons|Chiron|Celltech|Vernalis|Heptares|Evotec|Astex|Trigen|Celera|"
    r"CNRS|INSERM|NIH|NIDA|NIDDK|NCI|NIAID|NIMH|CSIC|CNR|RIKEN|AIST|Max Planck|Fraunhofer|Helmholtz|"
    r"Scripps|Salk|Broad|Dana-Farber|Sloan Kettering|Mayo Clinic|Research Centre|Research Center|Drug Research)\b",
    re.I,
)
DEPT_PREFIX = re.compile(
    r"^(Departments?|Depts?\.|Divisions?|Sections?|Units?|Groups?|College of Pharmacy|School of Pharmacy|"
    r"Global Discovery|Worldwide Medicinal|Discovery Research|Medicinal Chemistry|Chemistry|"
    r"Chemical Research|Biology|Pharmacology|Biochemistry|Molecular|Lead Discovery|"
    r"Neuroscience|Oncology|Cardiovascular|Inflammation|Infectious|CNS|Research and Development|"
    r"Pharmaceutical Research|Preclinical|Drug Discovery|Structural Biology|Computational|"
    r"Facult[yé]|Dipartimento|Fachbereich|Abteilung|Laboratoire de|Laboratory of)\b",
    re.I,
)

COUNTRY_HINTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(USA|U\.S\.A\.|United States|California|Massachusetts|New Jersey|Pennsylvania|Connecticut|Illinois|New York|Maryland|Michigan|Wisconsin|Delaware|Texas|North Carolina|Indiana|Ohio|Florida|Georgia|Virginia|Colorado|Washington|Oregon|Minnesota|Arizona|Tennessee)\b", re.I), "US"),
    (re.compile(r"\b(United Kingdom|U\.K\.|UK|England|Scotland|Wales|Essex|Kent|Hertfordshire|Cambridge|Oxford|London|Cardiff|Harlow|Sandwich|Stevenage|Epsom)\b", re.I), "GB"),
    (re.compile(r"\b(Germany|Deutschland|Berlin|Munich|München|Frankfurt|Marburg|Erlangen|Bonn|Heidelberg|Hamburg|Leipzig|Biberach|Planegg|Martinsried)\b", re.I), "DE"),
    (re.compile(r"\b(Italy|Italia|Florence|Firenze|Milan|Milano|Rome|Roma|Pisa|Siena|Bari|Naples|Napoli|Padova|Bologna|Camerino|Turin|Torino)\b", re.I), "IT"),
    (re.compile(r"\b(Japan|Tokyo|Osaka|Kyoto|Tsukuba|Kanagawa|Shizuoka|Ibaraki|Saitama|Chiba|Tohoku|Yokohama)\b", re.I), "JP"),
    (re.compile(r"\b(France|Paris|Lyon|Strasbourg|Lille|Toulouse|Montpellier|Marseille|INSERM|CNRS)\b", re.I), "FR"),
    (re.compile(r"\b(Switzerland|Basel|Zurich|Zürich|Geneva|Lausanne|Bern)\b", re.I), "CH"),
    (re.compile(r"\b(Sweden|Stockholm|Uppsala|Gothenburg|Göteborg|Mölndal|Lund)\b", re.I), "SE"),
    (re.compile(r"\b(Spain|España|Madrid|Barcelona|Toledo|Santiago de Compostela|Valencia)\b", re.I), "ES"),
    (re.compile(r"\b(Netherlands|Leiden|Amsterdam|Utrecht|Groningen|Oss|Nijmegen)\b", re.I), "NL"),
    (re.compile(r"\b(Belgium|Beerse|Brussels|Leuven|Ghent|Antwerp)\b", re.I), "BE"),
    (re.compile(r"\b(Denmark|Copenhagen|Valby|Ballerup)\b", re.I), "DK"),
    (re.compile(r"\b(Canada|Montreal|Montréal|Toronto|Vancouver|Quebec|Alberta)\b", re.I), "CA"),
    (re.compile(r"\b(India|Bangalore|Bengaluru|Hyderabad|Mumbai|Pune|Gurgaon|New Delhi)\b", re.I), "IN"),
    (re.compile(r"\b(China|Beijing|Shanghai|Guangzhou|Shenzhen|Wuhan|Nanjing|Hangzhou)\b", re.I), "CN"),
    (re.compile(r"\b(South Korea|Korea|Seoul|Daejeon)\b", re.I), "KR"),
    (re.compile(r"\b(Poland|Krakow|Kraków|Warsaw|Warszawa)\b", re.I), "PL"),
    (re.compile(r"\b(Australia|Melbourne|Sydney|Brisbane|Queensland)\b", re.I), "AU"),
]


def infer_country(raw: str) -> str:
    if not raw:
        return ""
    for pat, code in COUNTRY_HINTS:
        if pat.search(raw):
            return code
    return ""


def clean_canonical_name(raw_name: str, is_patent: bool = False) -> str:
    s = re.sub(r"\s+", " ", (raw_name or "").strip(" .;,-"))
    if not s:
        return ""
    s = TRAILING_COUNTRY_RE.sub("", s).strip(" .,")
    for pat, repl in CANONICAL_PATTERNS:
        if pat.search(s):
            return repl
    if is_patent:
        s2 = TRAILING_LEGAL_RE.sub("", s).strip(" .,")
        if len(s2) >= 4:
            s = s2
            for pat, repl in CANONICAL_PATTERNS:
                if pat.search(s):
                    return repl
    return s


def extract_org_from_raw(raw: str) -> str:
    s = re.sub(r"\s*Electronic address:.*$", "", raw, flags=re.I)
    s = re.sub(r"\s*\S+@\S+\.?\s*", " ", s).strip(" .;,")
    first_chunk = s.split(";")[0].strip()
    parts = [p.strip(" .") for p in first_chunk.split(",") if p.strip(" .")]
    merged: list[str] = []
    for p in parts:
        if merged and re.fullmatch(
            r"(Inc\.?|Ltd\.?|LLC|L\.L\.C\.|Co\.?|Corp\.?|GmbH|AG|S\.p\.A\.|S\.A\.|PLC|plc|L\.P\.|LP)",
            p,
            re.I,
        ):
            merged[-1] = merged[-1] + ", " + p
        else:
            merged.append(p)
    # Pass 1: segment matching ORG_KEYWORDS and not starting with a pure department prefix
    for p in merged:
        if ORG_KEYWORDS.search(p) and not DEPT_PREFIX.search(p):
            return clean_canonical_name(p, is_patent=True)
    # Pass 2: segment containing a known major organization name even with a department prefix
    for p in merged:
        for pat, repl in CANONICAL_PATTERNS:
            if pat.search(p):
                return repl
    # Pass 3: any segment matching ORG_KEYWORDS
    for p in merged:
        if ORG_KEYWORDS.search(p):
            return clean_canonical_name(p, is_patent=True)
    return clean_canonical_name(merged[0] if merged else raw[:80], is_patent=True)


def pick_openalex_institution(work: dict | None) -> tuple[str, str, str, bool]:
    """Return (canonical_institution, country_code, raw_affiliation, is_structured_ror)."""
    if not work:
        return "", "", "", False
    auths = work.get("authorships") or []
    for pred in (
        lambda a: a.get("is_corresponding") and a.get("institutions"),
        lambda a: a.get("position") == "last" and a.get("institutions"),
        lambda a: a.get("position") == "first" and a.get("institutions"),
        lambda a: bool(a.get("institutions")),
    ):
        cands = [a for a in auths if pred(a)]
        if cands:
            chosen = cands[-1]
            inst = chosen["institutions"][0]
            name = clean_canonical_name(inst.get("name", ""))
            country = (inst.get("country") or "").strip().upper()
            raw = (chosen.get("raw_affiliations") or [""])[0]
            return name, country, raw, True
    for pred in (
        lambda a: a.get("is_corresponding") and a.get("raw_affiliations"),
        lambda a: a.get("position") == "last" and a.get("raw_affiliations"),
        lambda a: bool(a.get("raw_affiliations")),
    ):
        cands = [a for a in auths if pred(a)]
        if cands:
            raw = cands[-1]["raw_affiliations"][0]
            return extract_org_from_raw(raw), infer_country(raw), raw, False
    return "", "", "", False


def pick_pubmed_raw(pm_entry: dict | None) -> str:
    if not pm_entry:
        return ""
    auths = pm_entry.get("authors") or []
    for a in reversed(auths):
        if a.get("affiliations"):
            return a["affiliations"][0]
    return (pm_entry.get("top_affiliation") or "").strip()


def write_reproducible_gzip_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    tmp = path.with_suffix(".gz.tmp")
    with tmp.open("wb") as raw_fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, compresslevel=9, mtime=0) as gz_fh:
            with io.TextIOWrapper(gz_fh, encoding="utf-8", newline="") as text_fh:
                w = csv.DictWriter(text_fh, fieldnames=fieldnames, lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="Directory holding cached PubMed, OpenAlex, and patent JSON files.")
    args = ap.parse_args()

    pm = json.loads((args.cache / "pubmed_affils.json").read_text(encoding="utf-8"))
    oa = json.loads((args.cache / "openalex_works.json").read_text(encoding="utf-8"))
    pats = json.loads((args.cache / "patent_assignees.json").read_text(encoding="utf-8"))

    with gzip.open(LAB_DIR / "assay-laboratory-evidence.csv.gz", "rt", encoding="utf-8-sig") as f:
        old_ev = list(csv.DictReader(f))
    with gzip.open(LAB_DIR / "native-chembl-assay-documents.csv.gz", "rt", encoding="utf-8-sig") as f:
        nat = {r["series_id"]: r for r in csv.DictReader(f)}
    with gzip.open(ROOT / "data/series.csv.gz", "rt", encoding="utf-8-sig") as f:
        series_rows = list(csv.DictReader(f))
    ser = {r["series_id"]: r for r in series_rows}

    ligands_by_series: dict[str, set[str]] = defaultdict(set)
    with gzip.open(ROOT / "data/affinities.csv.gz", "rt", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            ligands_by_series[r["series_id"]].add(r["inchi_key"])

    contacts_by_series: dict[str, list[dict]] = defaultdict(list)
    with gzip.open(ROOT / "provenance/experimental-complexes/target-contacts.csv.gz", "rt", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            for sid in r["series_ids"].split("|"):
                sid = sid.strip()
                if sid:
                    contacts_by_series[sid].append(r)

    EXISTING_DIRECT_EVIDENCE = {
        "named_provider_in_study",
        "named_team_and_method",
        "named_program_in_source",
        "matched_reviewed_series",
    }
    EXISTING_COUNTRIES = {
        "NIMH Psychoactive Drug Screening Program": "US",
        "UNC Chapel Hill · Roth / NIMH PDSP": "US",
        "Bristol Myers Squibb · Princeton": "US",
        "Stanford University · Conti laboratory": "US",
    }

    pdsp_re = re.compile(r"\b(PDSP|Psychoactive Drug Screening Program)\b", re.I)
    kinomescan_re = re.compile(r"\bKINOMEscan\b", re.I)
    cerep_re = re.compile(r"\bCerep\b", re.I)

    out_rows: list[dict] = []
    tier_counts = Counter()
    ev_counts = Counter()
    tier_ligs: dict[str, set[str]] = defaultdict(set)
    ev_ligs: dict[str, set[str]] = defaultdict(set)
    lab_counts = Counter()
    unassigned = []

    for row in old_ev:
        sid = row["series_id"]
        m = nat[sid]
        s = ser[sid]
        doi = s["doi"].strip().lower()
        pmid = m["pubmed_id"].strip()
        patent = m["patent_id"].strip()
        doc_type = m["doc_type"].strip().upper()
        desc = m["assay_description"] or ""
        src_short = m["src_short_name"].strip().upper()

        pm_raw = pick_pubmed_raw(pm.get(pmid)) if pmid else ""
        oa_name, oa_country, oa_raw, oa_structured = pick_openalex_institution(oa.get(doi)) if doi else ("", "", "", False)
        # Prefer raw affiliation paired with the chosen OpenAlex author; fallback to PubMed raw
        paired_raw = oa_raw or pm_raw

        if row["evidence"].strip() in EXISTING_DIRECT_EVIDENCE and row["laboratory"].strip():
            lab = row["laboratory"].strip()
            tier = "direct_measurement_evidence"
            evidence = row["evidence"].strip()
            interp = row["interpretation"].strip()
            country = EXISTING_COUNTRIES.get(lab, oa_country or infer_country(paired_raw))
            raw_affil = paired_raw or lab
        elif pdsp_re.search(desc):
            lab = "NIMH Psychoactive Drug Screening Program"
            tier = "direct_measurement_evidence"
            evidence = "named_provider_in_assay"
            country = "US"
            raw_affil = paired_raw or "NIMH Psychoactive Drug Screening Program (PDSP), UNC-Chapel Hill, USA"
            interp = "Assay description explicitly names the NIMH Psychoactive Drug Screening Program (PDSP)."
        elif kinomescan_re.search(desc):
            lab = "Eurofins DiscoverX (KINOMEscan)"
            tier = "direct_measurement_evidence"
            evidence = "named_provider_in_assay"
            country = "US"
            raw_affil = paired_raw or "KINOMEscan competitive binding assay (DiscoverX / Eurofins)"
            interp = "Assay description explicitly specifies the KINOMEscan competitive binding platform; primary study affiliation preserved in raw_affiliation."
        elif cerep_re.search(desc):
            lab = "Eurofins Cerep"
            tier = "direct_measurement_evidence"
            evidence = "named_provider_in_assay"
            country = "FR"
            raw_affil = paired_raw or "Cerep (Eurofins) radioligand binding protocol"
            interp = "Assay description explicitly cites a Cerep protocol-based assay; primary study affiliation preserved in raw_affiliation."
        elif doc_type == "DATASET" and src_short == "K4DD":
            lab = "IMI K4DD Consortium"
            tier = "direct_measurement_evidence"
            evidence = "dataset_consortium_source"
            country = "EU"
            raw_affil = "Innovative Medicines Initiative (IMI) Kinetics for Drug Discovery (K4DD) Consortium (ChEMBL CHEMBL3885741)"
            interp = "Measured and deposited under the IMI K4DD (Kinetics for Drug Discovery) consortium dataset."
        elif doc_type == "DATASET" and src_short == "SARS_COV_2":
            lab = "QBI Coronavirus Research Group (UCSF)"
            tier = "direct_measurement_evidence"
            evidence = "dataset_consortium_source"
            country = "US"
            raw_affil = "Quantitative Biosciences Institute (QBI) Coronavirus Research Group, UCSF / Gordon et al. (ChEMBL CHEMBL4303773)"
            interp = "Deposited from the Gordon et al. (2020) SARS-CoV-2 protein interaction map drug-repurposing screen."
        elif doc_type == "PATENT" or patent:
            prec = pats.get(patent, {})
            orig_list = [x for x in (prec.get("original_assignees") or []) if x.lower() != "individual"]
            curr_list = [x for x in (prec.get("current_assignees") or []) if x.lower() != "individual"]
            meta_list = [x for x in (prec.get("meta_assignees") or []) if x.lower() != "individual"]
            chosen_list = orig_list or curr_list or meta_list
            raw_assignee = "; ".join(chosen_list)
            lab = clean_canonical_name(chosen_list[0], is_patent=True) if chosen_list else ""
            tier = "source_institution_evidence" if lab else "unassigned"
            evidence = "patent_original_assignee" if orig_list else ("patent_current_assignee" if curr_list else "patent_meta_assignee")
            country = infer_country(raw_assignee) or ("US" if patent.startswith("US") else "")
            raw_affil = raw_assignee
            interp = "Original patent assignee from patent registry; individual physical testing facility may be internal or contracted."
        elif m["document"] in LEGACY_PUBLISHER_VERIFIED:
            lab, country, raw_affil = LEGACY_PUBLISHER_VERIFIED[m["document"]]
            tier = "source_institution_evidence"
            evidence = "author_affiliation_publisher"
            interp = "Primary study institution verified from original publisher bibliographic record."
        elif oa_name and oa_structured:
            lab = oa_name
            tier = "source_institution_evidence"
            evidence = "author_affiliation_openalex"
            country = oa_country or infer_country(paired_raw)
            raw_affil = paired_raw or lab
            interp = "Primary study institution from corresponding/senior author OpenAlex affiliation (with source raw affiliation preserved); physical assay facility may be internal or contracted."
        elif pm_raw:
            lab = extract_org_from_raw(pm_raw)
            tier = "source_institution_evidence"
            evidence = "author_affiliation_pubmed"
            country = infer_country(pm_raw)
            raw_affil = pm_raw
            interp = "Primary study institution parsed from PubMed author affiliation; physical assay facility may be internal or contracted."
        elif oa_name:
            lab = oa_name
            tier = "source_institution_evidence"
            evidence = "author_affiliation_openalex"
            country = oa_country or infer_country(oa_raw)
            raw_affil = oa_raw or lab
            interp = "Primary study institution parsed from OpenAlex raw author affiliation; physical assay facility may be internal or contracted."
        else:
            lab = ""
            tier = "unassigned"
            evidence = "source_document_and_assay"
            country = ""
            raw_affil = ""
            interp = "Source document and assay preserved; institution not assigned."
            unassigned.append((sid, m["document"]))

        tier_counts[tier] += 1
        ev_counts[evidence] += 1
        tier_ligs[tier].update(ligands_by_series[sid])
        ev_ligs[evidence].update(ligands_by_series[sid])
        if lab:
            lab_counts[lab] += 1

        out_rows.append(
            {
                "series_id": sid,
                "assay": row["assay"],
                "document": row["document"],
                "doi": row["doi"],
                "pmid": row["pmid"],
                "accession": row["accession"],
                "endpoint": row["endpoint"],
                "ligands": row["ligands"],
                "attribution_tier": tier,
                "evidence": evidence,
                "laboratory": lab,
                "raw_affiliation": raw_affil,
                "institution_country": country,
                "interpretation": interp,
                "source_url": row["source_url"],
                "assay_url": row["assay_url"],
                "matched_curated_series": row["matched_curated_series"],
                "title": row["title"],
                "registry_source": row["registry_source"],
            }
        )

    assert len(out_rows) == 419
    assert len(unassigned) == 0, f"Unexpected unassigned: {unassigned[:10]}"

    write_reproducible_gzip_csv(LAB_DIR / "assay-laboratory-evidence.csv.gz", list(out_rows[0].keys()), out_rows)

    summary_obj = {
        "series": len(out_rows),
        "series_attributed": sum(1 for r in out_rows if r["laboratory"]),
        "series_unassigned": sum(1 for r in out_rows if not r["laboratory"]),
        "unique_institutions_or_groups": len(lab_counts),
        "unique_ligands_attributed": len(set().union(*tier_ligs.values())),
        "tiers": {
            t: {
                "series": tier_counts[t],
                "distinct_ligands": len(tier_ligs[t]),
            }
            for t in ("direct_measurement_evidence", "source_institution_evidence")
        },
        "evidence_classes": {
            e: {
                "series": n,
                "distinct_ligands": len(ev_ligs[e]),
            }
            for e, n in ev_counts.most_common()
        },
        "top_25_institutions_or_groups": [
            {"name": name, "series": cnt} for name, cnt in lab_counts.most_common(25)
        ],
    }
    (LAB_DIR / "summary.json").write_text(
        json.dumps(summary_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )

    ev_by_sid = {r["series_id"]: r for r in out_rows}
    joint_rows = []
    direct_series, direct_accs, direct_ligs, direct_pdbs, direct_pairs, direct_labs = set(), set(), set(), set(), set(), set()
    all_series, all_accs, all_ligs, all_pdbs, all_pairs, all_labs = set(), set(), set(), set(), set(), set()
    seen_joint = set()

    for sid, clist in sorted(contacts_by_series.items()):
        er = ev_by_sid[sid]
        for c in clist:
            acc = c["uniprot_accession"]
            key = c["full_inchi_key"]
            pdb = c["pdb_id"]
            all_series.add(sid)
            all_accs.add(acc)
            all_ligs.add(key)
            all_pdbs.add(pdb)
            all_pairs.add((acc, key))
            all_labs.add(er["laboratory"])
            if er["attribution_tier"] == "direct_measurement_evidence":
                direct_series.add(sid)
                direct_accs.add(acc)
                direct_ligs.add(key)
                direct_pdbs.add(pdb)
                direct_pairs.add((acc, key))
                direct_labs.add(er["laboratory"])
            uniq_key = (sid, acc, key, pdb)
            if uniq_key not in seen_joint:
                seen_joint.add(uniq_key)
                joint_rows.append(
                    {
                        "series_id": sid,
                        "uniprot": acc,
                        "inchi_key": key,
                        "pdb_id": pdb,
                        "attribution_tier": er["attribution_tier"],
                        "lab_or_institution": er["laboratory"],
                        "attribution_evidence": er["evidence"],
                    }
                )

    write_reproducible_gzip_csv(
        LAB_DIR / "assigned-group-and-crystal.csv.gz",
        ["series_id", "uniprot", "inchi_key", "pdb_id", "attribution_tier", "lab_or_institution", "attribution_evidence"],
        joint_rows,
    )

    joint_summary = {
        "all_attributed_with_crystal_contact": {
            "series": len(all_series),
            "accessions": len(all_accs),
            "different_ligands": len(all_ligs),
            "pdb_entries": len(all_pdbs),
            "target_ligand_pairs": len(all_pairs),
            "distinct_institutions_or_groups": len(all_labs),
        },
        "direct_measurement_evidence_with_crystal_contact": {
            "series": len(direct_series),
            "accessions": len(direct_accs),
            "different_ligands": len(direct_ligs),
            "pdb_entries": len(direct_pdbs),
            "target_ligand_pairs": len(direct_pairs),
            "named_groups": sorted(direct_labs),
        },
    }
    (LAB_DIR / "joint-summary.json").write_text(
        json.dumps(joint_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )

    old_series_cols = list(series_rows[0].keys())
    add_cols = ["attribution_tier", "laboratory", "laboratory_evidence", "institution_country"]
    new_series_cols = [c for c in old_series_cols if c not in add_cols]
    if "physical_measurement_site_status" in new_series_cols:
        idx = new_series_cols.index("physical_measurement_site_status")
        new_series_cols = new_series_cols[:idx] + add_cols + new_series_cols[idx:]
    else:
        new_series_cols = new_series_cols + add_cols

    updated_series = []
    for r in series_rows:
        er = ev_by_sid[r["series_id"]]
        nr = dict(r)
        nr["attribution_tier"] = er["attribution_tier"]
        nr["laboratory"] = er["laboratory"]
        nr["laboratory_evidence"] = er["evidence"]
        nr["institution_country"] = er["institution_country"]
        nr["physical_measurement_site_status"] = (
            "direct_group_or_provider" if er["attribution_tier"] == "direct_measurement_evidence" else "source_institution_only"
        )
        updated_series.append(nr)

    write_reproducible_gzip_csv(ROOT / "data/series.csv.gz", new_series_cols, updated_series)
    print(f"Built full attribution: {summary_obj['series_attributed']}/{len(out_rows)} series, {summary_obj['unique_institutions_or_groups']} unique institutions/groups.")


if __name__ == "__main__":
    main()
