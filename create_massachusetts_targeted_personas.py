#!/usr/bin/env python3
"""
Replicate the entire pipeline that produced massachusetts_targeted_personas.jsonl,
end-to-end, in a single run.

Original pipeline (two scripts, combined here without changing logic):
  Stage 1 (filter_massachusetts.py):
    Download nvidia/Nemotron-Personas-USA (11 parquet shards, 1M rows),
    stream-filter state == "MA" with pyarrow (batch_size=2000, snappy),
    materialise the Massachusetts subset as parquet (+ JSONL side artifact).
  Stage 2 (filter_targeted.py):
    Load the Massachusetts parquet with pandas, add `county` via the
    city->county mapping (Middlesex/Suffolk/Norfolk), keep only those
    counties, keep only the 172 white-collar/high-skill non-software
    occupations, add `occupation_category`, and write the targeted
    subset with pandas `to_json(orient="records", lines=True,
    force_ascii=False)` -- the exact call that produced the original
    massachusetts_targeted_personas.jsonl, so output is byte-identical
    (same rows, same order, same column order, same formatting).

Usage:
    python3 create_massachusetts_targeted_personas.py <output_jsonl_path>
    python3 create_massachusetts_targeted_personas.py --output <output_jsonl_path>
    python3 create_massachusetts_targeted_personas.py ./out.jsonl --workdir ./work --keep-intermediate

The output path is taken from the command line (positional argument,
or --output/-o). Parent directories are created as needed. An existing
file at that path is overwritten.

Hugging Face authentication (automatic, no prompting):
  The script detects whether the user has already authenticated with the
  official Hugging Face CLI (`hf auth login` / `huggingface-cli login`)
  and, if so, sends authenticated requests; otherwise it sends
  unauthenticated requests. Detection, in order, without ever asking
  the user and without printing the token:
    1. Environment variables: HF_TOKEN, HUGGING_FACE_HUB_TOKEN,
       HF_HUB_TOKEN, HUGGINGFACE_TOKEN
    2. huggingface_hub.get_token() / HfApi().get_token(), if the
       huggingface_hub package is installed (this is what the official
       CLI itself uses, and it reads the same env vars + token file)
    3. Token files written by the official CLI:
       $HF_HOME/token, ~/.cache/huggingface/token,
       ~/.huggingface/token, $XDG_CACHE_HOME/huggingface/token
  If a token is found, every request to huggingface.co carries
  `Authorization: Bearer <token>`. If none is found, requests are
  unauthenticated (the dataset is public, so this also works).
  The script works with or without huggingface_hub installed; only
  the standard library is used for auth detection and downloading.

Intermediate files (downloaded shards + Massachusetts parquet/JSONL)
are written to a temporary work directory and deleted when the run
finishes, unless --keep-intermediate / --workdir is given. Only the
file at the requested output path is kept.

Requires: Python 3, pyarrow, pandas (same as the original pipeline).
Source: https://huggingface.co/datasets/nvidia/Nemotron-Personas-USA
License: CC BY 4.0
"""

import argparse
import gc
import json
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

# ---------------------------------------------------------------- constants
DATASET = "nvidia/Nemotron-Personas-USA"
BASE_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/main/data"
NUM_SHARDS = 11
TARGET_STATE = "MA"  # Massachusetts; `state` uses 2-letter codes
BATCH_SIZE = 2000

# ---------------------------------------------------------------- HF auth detection
def detect_hf_token():
    """Return (token_or_None, source_description). Never prints the token.

    Mirrors what the official Hugging Face CLI / huggingface_hub do:
    environment variables first, then the token file the CLI writes
    on `hf auth login`. Works without huggingface_hub installed.
    """
    # 1) Environment variables (also honoured by huggingface_hub / hf CLI)
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_TOKEN", "HUGGINGFACE_TOKEN"):
        val = os.environ.get(var)
        if val and val.strip():
            return val.strip(), f"environment variable {var}"

    # 2) huggingface_hub, if installed (official CLI's own library)
    try:
        try:
            from huggingface_hub import get_token  # huggingface_hub >= 0.20
            tok = get_token()
        except Exception:
            from huggingface_hub import HfApi  # older versions
            tok = HfApi().get_token()
        if tok and str(tok).strip():
            return str(tok).strip(), "huggingface_hub (official HF CLI auth)"
    except Exception:
        pass  # huggingface_hub not installed / no token: fall through to files

    # 3) Token files written by `hf auth login` / `huggingface-cli login`
    candidates = []
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        candidates.append(Path(hf_home) / "token")
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache:
        candidates.append(Path(xdg_cache) / "huggingface" / "token")
    candidates.append(Path.home() / ".cache" / "huggingface" / "token")
    candidates.append(Path.home() / ".huggingface" / "token")
    for path in candidates:
        try:
            if path.is_file():
                tok = path.read_text(encoding="utf-8").strip()
                if tok:
                    return tok, f"HF CLI token file {path}"
        except OSError:
            continue
    return None, None


def build_headers(token):
    headers = {"User-Agent": "Mozilla/5.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def download(url: str, dest: Path, headers: dict):
    """Download one shard, streaming in 1 MB chunks (as original script)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  [download] {dest.name} ...", flush=True)
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req) as resp, open(dest, "wb") as f:
        total = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            total += len(chunk)
    print(f"  [done] {dest.name} ({total/1e6:.0f} MB)", flush=True)


# ---------------------------------------------------------------- county mapping (verbatim from filter_targeted.py)
MIDDLESEX_CITIES = [
    "Acton","Arlington","Ashby","Ashland","Ayer","Bedford","Belmont","Billerica","Boxborough","Burlington",
    "Cambridge","Carlisle","Chelmsford","Concord","Dracut","Dunstable","Everett","Framingham","Groton","Holliston",
    "Hopkinton","Hudson","Lexington","Lincoln","Littleton","Lowell","Malden","Marlborough","Maynard","Medford",
    "Melrose","Natick","Newton","North Reading","Pepperell","Reading","Sherborn","Shirley","Somerville","Stoneham",
    "Stow","Sudbury","Tewksbury","Townsend","Tyngsboro","Wakefield","Waltham","Watertown","Wayland","Westford",
    "Weston","Wilmington","Winchester","Woburn",
    "Newton Center","Newtonville","West Newton","Auburndale","Waban","Newton Highlands","Newton Upper Falls","Newton Lower Falls",
    "Chestnut Hill","North Chelmsford","North Billerica","Hanscom Afb","Devens",
]
NORFOLK_CITIES = [
    "Avon","Bellingham","Braintree","Brookline","Canton","Cohasset","Dedham","Dover","Foxboro","Foxborough","Franklin",
    "Holbrook","Medfield","Medway","Millis","Milton","Needham","Norfolk","Norwood","Plainville","Quincy","Randolph",
    "Sharon","Stoughton","Walpole","Wellesley","Westwood","Weymouth","Wrentham",
    "Needham Heights","Wellesley Hills","South Walpole","East Walpole",
]
SUFFOLK_CITIES = [
    "Boston","Chelsea","Revere","Winthrop",
    "Dorchester","Dorchester Center","Brighton","Hyde Park","Jamaica Plain","South Boston","East Boston","Roxbury",
    "Roslindale","Mattapan","West Roxbury","Charlestown","Allston","Roxbury Crossing",
]
CITY_TO_COUNTY = {}
for _c in MIDDLESEX_CITIES: CITY_TO_COUNTY[_c] = "Middlesex"
for _c in NORFOLK_CITIES: CITY_TO_COUNTY[_c] = "Norfolk"
for _c in SUFFOLK_CITIES: CITY_TO_COUNTY[_c] = "Suffolk"

# ---------------------------------------------------------------- occupation mapping (verbatim from filter_targeted.py)
CATEGORY_OCCUPATIONS = {
    "Management / Business Operations": [
        "manager","general_or_operations_manager","financial_manager","marketing_manager","sales_manager","human_resources_manager",
        "medical_or_health_services_manager","food_service_manager","construction_manager","industrial_production_manager",
        "administrative_services_manager","education_or_childcare_administrator","chief_executive","management_analyst",
        "project_management_specialist","business_operations_specialist","training_or_development_specialist","training_or_development_manager",
        "compensation_benefits_or_job_analysis_specialist","social_or_community_service_manager","facilities_manager","lodging_manager",
        "personal_service_manager","agent_or_business_manager_of_artist_performer_or_athlete","architectural_or_engineering_manager",
        "natural_sciences_manager","public_relations_or_fundraising_manager","advertising_or_promotions_manager","purchasing_manager",
        "transportation_storage_or_distribution_manager","emergency_management_director","director_religious_activities_or_education",
        "entertainment_or_recreation_manager","property_real_estate_or_community_association_manager","human_resources_worker","logistician",
    ],
    "Finance / Accounting / Insurance": [
        "accountant_or_auditor","financial_or_investment_analyst","personal_financial_advisor","credit_counselor_or_loan_officer",
        "claims_adjuster_appraiser_examiner_or_investigator","insurance_underwriter","securities_commodities_or_financial_services_sales_agent",
        "financial_specialist","credit_analyst","budget_analyst","actuary","tax_examiner_collector_or_revenue_agent",
        "real_estate_broker_or_sales_agent","property_appraiser_or_assessor","compliance_officer","financial_examiner",
    ],
    "Education": [
        "elementary_or_middle_school_teacher","secondary_school_teacher","postsecondary_teacher","special_education_teacher",
        "preschool_or_kindergarten_teacher","teacher_or_instructor","educational_guidance_or_career_counselor_or_advisor",
        "librarian_or_media_collections_specialist","school_psychologist","tutor",
    ],
    "Healthcare": [
        "registered_nurse","physician","surgeon","emergency_medicine_physician","radiologist","nurse_practitioner","nurse_anesthetist",
        "physician_assistant","pharmacist","dentist","veterinarian","physical_therapist","occupational_therapist","speech_language_pathologist",
        "audiologist","optometrist","chiropractor","psychologist","clinical_or_counseling_psychologist","counselor","mental_health_counselor",
        "substance_abuse_or_behavioral_disorder_counselor","rehabilitation_counselor","marriage_or_family_therapist","therapist",
        "social_worker","child_family_or_school_social_worker","mental_health_or_substance_abuse_social_worker","healthcare_social_worker",
        "medical_scientist","clinical_laboratory_technologist_or_technician","radiologic_technologist_or_technician",
        "diagnostic_medical_sonographer","cardiovascular_technologist_or_technician","surgical_technologist","veterinary_technologist_or_technician",
        "dental_hygienist","dietitian_or_nutritionist","respiratory_therapist","radiation_therapist","nuclear_medicine_technologist_or_medical_dosimetrist",
        "magnetic_resonance_imaging_technologist","miscellaneous_health_technologist_or_technician","healthcare_practitioner_or_technical_occupation",
        "licensed_practical_or_licensed_vocational_nurse",
    ],
    "Legal": [
        "lawyer","judge_magistrate_or_judicial_worker","paralegal_or_legal_assistant","judicial_law_clerk","court_reporter_or_simultaneous_captioner",
    ],
    "Engineering / Architecture / Technical": [
        "engineer","civil_engineer","mechanical_engineer","electrical_or_electronics_engineer","industrial_engineer_including_health_or_safety",
        "chemical_engineer","aerospace_engineer","environmental_engineer","marine_engineer_or_naval_architect","petroleum_engineer","materials_engineer",
        "bioengineer_or_biomedical_engineer","sales_engineer","architect","landscape_architect","engineering_technologist_or_technician",
        "electrical_or_electronic_engineering_technologist_or_technician","drafter","architectural_or_civil_drafter","surveyor_cartographer_or_photogrammetrist",
        "surveying_or_mapping_technician","cost_estimator","urban_or_regional_planner","construction_or_building_inspector","occupational_health_or_safety_specialist_or_technician",
    ],
    "Science / Research / Math": [
        "physical_scientist","biological_scientist","chemist_or_materials_scientist","life_scientist","astronomer_or_physicist","atmospheric_or_space_scientist",
        "geoscientist_or_hydrologist","environmental_scientist_or_specialist_including_health","conservation_scientist_or_forester",
        "miscellaneous_social_scientist_or_related_worker","economist","statistician","mathematician","mathematical_science_occupation",
        "operations_research_analyst","market_research_analyst_or_marketing_specialist",
    ],
    "Creative / Media / Communications": [
        "graphic_designer","designer","interior_designer","fashion_designer","writer_or_author","editor","producer_or_director","technical_writer",
        "public_relations_specialist","news_analyst_reporter_or_journalist","archivist_curator_or_museum_technician","photographer","floral_designer",
    ],
    "Other Professional / Public Service": [
        "detective_or_criminal_investigator","clergy","community_or_social_service_specialist","fundraiser","meeting_convention_or_event_planner","interpreter_or_translator",
    ],
}
OCC_TO_CATEGORY = {}
for _cat, _occs in CATEGORY_OCCUPATIONS.items():
    for _o in _occs:
        assert _o not in OCC_TO_CATEGORY, f"duplicate occupation {_o}"
        OCC_TO_CATEGORY[_o] = _cat
INCLUDE = set(OCC_TO_CATEGORY)


# ---------------------------------------------------------------- Stage 1: HF -> Massachusetts
def stage1_massachusetts(workdir: Path, headers: dict) -> Path:
    """Stream all 11 shards, keep state == 'MA', write MA parquet (+ JSONL side artifact).

    Exactly mirrors filter_massachusetts.py: pyarrow ParquetFile.iter_batches
    (batch_size=2000), pc.equal(state, 'MA'), ParquetWriter(compression='snappy'),
    shard-by-shard order, source shard deleted after each shard.
    Returns the path to the intermediate Massachusetts parquet.
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    ma_parquet = workdir / "massachusetts_personas.parquet"
    ma_jsonl = workdir / "massachusetts_personas.jsonl"  # side artifact, as original
    shards_dir = workdir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    total_scanned = 0
    total_kept = 0
    schema = None
    writer = None
    jsonl_f = open(ma_jsonl, "w", encoding="utf-8")
    try:
        for i in range(NUM_SHARDS):
            fname = f"train-{i:05d}-of-{NUM_SHARDS:05d}.parquet"
            url = f"{BASE_URL}/{fname}"
            local = shards_dir / fname
            print(f"\n=== Stage 1, shard {i+1}/{NUM_SHARDS}: {fname} ===", flush=True)
            download(url, local, headers)

            pf = pq.ParquetFile(local)
            if schema is None:
                schema = pf.schema_arrow
                print(f"  schema: {schema.names}", flush=True)
                writer = pq.ParquetWriter(str(ma_parquet), schema, compression="snappy")
            shard_scanned = 0
            shard_kept = 0
            for batch in pf.iter_batches(batch_size=BATCH_SIZE):
                shard_scanned += batch.num_rows
                mask = pc.equal(batch.column("state"), TARGET_STATE)
                filtered = batch.filter(mask)
                if filtered.num_rows == 0:
                    continue
                shard_kept += filtered.num_rows
                writer.write_table(pa.Table.from_batches([filtered]))
                for r in filtered.to_pylist():
                    jsonl_f.write(json.dumps(r, ensure_ascii=False) + "\n")
                del filtered, batch
                gc.collect()
            total_scanned += shard_scanned
            total_kept += shard_kept
            print(f"  scanned={shard_scanned:,}  kept_MA={shard_kept:,}  running_total_kept={total_kept:,}", flush=True)
            try:
                local.unlink()  # delete source shard immediately, as original
            except OSError:
                pass
            del pf
            gc.collect()
    finally:
        if writer is not None:
            writer.close()
        jsonl_f.close()
    print(f"\nStage 1 done: scanned={total_scanned:,}  kept_MA={total_kept:,}", flush=True)
    return ma_parquet


# ---------------------------------------------------------------- Stage 2: Massachusetts -> targeted JSONL
def stage2_targeted(ma_parquet: Path, output_jsonl: Path):
    """County + occupation filter, exactly as filter_targeted.py.

    Column order (original 23 + county + occupation_category), row order,
    and the pandas to_json call are identical to the original, so the
    output is byte-identical to the original targeted JSONL.
    """
    import pandas as pd

    ma = pd.read_parquet(ma_parquet)
    print(f"MA input: {len(ma):,} rows", flush=True)
    ma["county"] = ma["city"].map(CITY_TO_COUNTY)
    county_sub = ma[ma["county"].notna()].copy()
    print(f"County subset: {len(county_sub):,} ({county_sub.county.value_counts().to_dict()})", flush=True)

    final = county_sub[county_sub["occupation"].isin(INCLUDE)].copy()
    final["occupation_category"] = final["occupation"].map(OCC_TO_CATEGORY)
    print(f"Final targeted subset: {len(final):,} rows, {final.occupation.nunique()} occupations, {final.city.nunique()} cities", flush=True)
    assert not final["occupation"].str.contains(
        "computer|software|programmer|web_developer|database|information_security", case=False
    ).any(), "computer leakage!"

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    # EXACT original call:
    final.to_json(output_jsonl, orient="records", lines=True, force_ascii=False)
    print(f"Saved {output_jsonl} ({output_jsonl.stat().st_size/1e6:.1f} MB, {len(final):,} records)", flush=True)
    return len(final)


# ---------------------------------------------------------------- main
def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Replicate the full Nemotron-Personas-USA -> Massachusetts -> "
                    "Middlesex/Suffolk/Norfolk white-collar non-software pipeline "
                    "and write massachusetts_targeted_personas.jsonl to the given path.",
    )
    parser.add_argument("output_jsonl", nargs="?", default=None,
                        help="filepath to save the targeted JSONL to (positional; required unless --output is given)")
    parser.add_argument("--output", "-o", dest="output_opt", default=None,
                        help="same as the positional argument")
    parser.add_argument("--workdir", default=None,
                        help="directory for intermediate shards/MA parquet (default: temporary directory, deleted afterwards)")
    parser.add_argument("--keep-intermediate", action="store_true",
                        help="keep intermediate shards/MA files in the workdir instead of deleting them")
    args = parser.parse_args(argv)

    output = args.output_opt or args.output_jsonl
    if not output:
        parser.error("an output JSONL filepath is required (positional argument or --output)")
    output_jsonl = Path(output).expanduser()
    if output_jsonl.suffix.lower() != ".jsonl":
        print(f"warning: output path does not end in .jsonl: {output_jsonl}", file=sys.stderr)

    # --- Automatic HF authentication (no prompting) ---
    token, source = detect_hf_token()
    if token:
        print(f"HF auth: authenticated requests (token found via {source}; token not shown)", flush=True)
    else:
        print("HF auth: no HF token found (checked env vars, huggingface_hub, and HF CLI token files); "
              "using unauthenticated requests", flush=True)
    headers = build_headers(token)

    # --- Work directory ---
    if args.workdir:
        workdir = Path(args.workdir).expanduser()
        workdir.mkdir(parents=True, exist_ok=True)
        cleanup_workdir = not args.keep_intermediate
    else:
        workdir = Path(tempfile.mkdtemp(prefix="nemotron_replicate_"))
        cleanup_workdir = not args.keep_intermediate
    print(f"Workdir: {workdir} (intermediates {'kept' if not cleanup_workdir else 'deleted afterwards'})", flush=True)

    try:
        ma_parquet = stage1_massachusetts(workdir, headers)
        n = stage2_targeted(ma_parquet, output_jsonl)
    finally:
        if cleanup_workdir:
            import shutil
            shutil.rmtree(workdir, ignore_errors=True)
            print(f"Cleaned up workdir: {workdir}", flush=True)
        else:
            print(f"Intermediates kept in: {workdir}", flush=True)

    print(f"\n=== DONE === Wrote {n:,} records to {output_jsonl}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
