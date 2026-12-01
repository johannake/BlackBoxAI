import base64
import html
import hashlib
import hmac
import io
import json
import math
import os
import re
import sys
import threading
import time
import urllib.request
import uuid
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Compatibility wrapper for st.fragment on newer/older Streamlit versions
fragment_decorator = getattr(st, "fragment", lambda f: f)

# ==========================================
# DIRECTORIES, CONSTANTS & PERSISTENT AUDIT LOG
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HUB_DATA_DIR = os.path.join(BASE_DIR, "hub_data")
LOCAL_VAULT_DIR = os.path.join(BASE_DIR, "local_vaults")
INBOX_DIR = os.path.join(HUB_DATA_DIR, "inbox")
RELEASES_DIR = os.path.join(HUB_DATA_DIR, "releases")
HUB_AUTH_FILE = os.path.join(HUB_DATA_DIR, "hub_auth.json")
HIDDEN_FILES_INDEX = os.path.join(HUB_DATA_DIR, "hidden_inbox_files.json")
AUDIT_DIR = os.path.join(BASE_DIR, "audit_logs")
AUDIT_LOG_FILE = os.path.join(AUDIT_DIR, "blackbox_audit.jsonl")

os.makedirs(INBOX_DIR, exist_ok=True)
os.makedirs(RELEASES_DIR, exist_ok=True)
os.makedirs(AUDIT_DIR, exist_ok=True)

HUB_API_HOST = os.environ.get("HUB_API_HOST", "127.0.0.1")
HUB_API_PORT = int(os.environ.get("HUB_API_PORT", "8765"))
DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
LLM_MODEL = "qwen2.5:3b"
MAX_QUERIES_PER_SESSION = 6
LOGIN_ROLE_OPTIONS = ["Scout / Analyst", "Deal Approver", "Compliance Auditor"]
DEFAULT_LOGIN_ROLE = "Deal Approver"

# Public, neutral R&D domain & capability themes used ONLY inside the Hub to label shared vector areas (0 raw text exported)
NEUTRAL_THEME_TAXONOMY: list[tuple[str, str]] = [
    ("Clean Propulsion & Alternative Fuels", "clean maritime propulsion hydrogen ammonia methanol biofuel green fuel engines"),
    ("Hydrogen & Fuel Cell Systems", "hydrogen storage fuel cell stack electrolysis PEM solid oxide fuel system"),
    ("Cryogenic & Thermal Engineering", "cryogenic tanks liquefied gas LNG thermal insulation heat recovery heat exchanger"),
    ("Battery & Electrification", "battery energy storage power electronics hybrid electric drivetrain grid charging"),
    ("Safety, Valves & Pressure Systems", "high pressure safety valves leak detection explosion protection hazard mitigation"),
    ("Testing, Validation & Certification", "laboratory testbed sea trials qualification testing compliance certification standards"),
    ("Maritime & Naval Architecture", "vessel hull design hydrodynamics shipbuilding marine engineering offshore structures"),
    ("Autonomous Systems & Robotics", "autonomous navigation unmanned vehicles robotics motion control path planning"),
    ("Industrial Automation & Control", "PLC SCADA industrial automation process control actuator instrumentation"),
    ("AI, Machine Learning & Analytics", "artificial intelligence machine learning predictive analytics computer vision neural models"),
    ("Digital Twins & Simulation", "digital twin finite element CFD physics simulation virtual prototyping modeling"),
    ("IoT, Sensors & Diagnostics", "sensor networks edge telemetry condition monitoring predictive maintenance diagnostics"),
    ("Cybersecurity & Privacy Tech", "cybersecurity zero trust encryption privacy preserving computation federated security"),
    ("Advanced Materials & Coatings", "lightweight composites corrosion resistant alloys marine coatings nanomaterials"),
    ("Additive & Smart Manufacturing", "3D printing additive manufacturing precision machining smart factory production"),
    ("Energy Efficiency & Emissions", "decarbonization emission reduction carbon capture energy optimization waste heat"),
    ("Circular Economy & Recycling", "circular economy material recycling remanufacturing lifecycle sustainability waste reduction"),
    ("Logistics & Supply Chain", "port logistics freight optimization supply chain visibility fleet routing scheduling"),
    ("Software & Cloud Platforms", "enterprise software architecture API integration cloud platform data pipeline"),
    ("Wireless & Connectivity", "5G satellite communications maritime connectivity telemetry mesh networks"),
    ("Power Generation & Renewables", "wind propulsion solar offshore wind microgrid renewable power generation"),
    ("Structural & Mechanical Engineering", "structural integrity fatigue analysis vibration damping mechanical design"),
    ("Fluid Dynamics & Hydraulics", "fluid mechanics pumps piping hydraulics flow control cavitation"),
    ("Bioengineering & Life Sciences", "biotechnology biomaterials sustainable bio-based processes biochemical R&D"),
    ("Quality Assurance & Standards", "ISO regulatory compliance quality assurance auditing traceability verification"),
]

# Security Hardening Constants (Vector Integrity, Brute-Force Protection, Payload Limits, KDF)
EXPECTED_VECTOR_DIM = 384
VECTOR_NORM_MIN = 0.85
VECTOR_NORM_MAX = 1.15
ZERO_VECTOR_NORM_EPS = 1e-5
MAX_PAYLOAD_BYTES = 10 * 1024 * 1024  # 10 MB maximum HTTP POST body
PBKDF2_ITERATIONS = 200_000
AUTH_MAX_FAILED_ATTEMPTS = 5
AUTH_LOCKOUT_SECONDS = 60
FORBIDDEN_RAW_NODE_FIELDS = {
    "raw_description",
    "description",
    "contact",
    "email",
    "real_name",
    "source_file",
    "raw_text",
}

_AUDIT_LOCK = threading.Lock()
_HIDDEN_LOCK = threading.Lock()
_AUTH_RATE_LOCK = threading.Lock()
_AUTH_FAILURES: dict[str, dict] = {}


def safe_slug(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", str(text).strip().lower()).strip("_")
    return cleaned or "company"


# ==========================================
# HUB PASSWORD AUTHENTICATION & BRUTE-FORCE PROTECTION
# ==========================================
def hash_password(password: str, salt: str, iterations: int = PBKDF2_ITERATIONS) -> str:
    """Derives a salted PBKDF2-HMAC-SHA256 key hash (200,000 iterations)."""
    derived = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        iterations,
    )
    return derived.hex()


def save_hub_auth_password(password: str, username: str, company: str, role: str):
    """Stores a salted PBKDF2-HMAC-SHA256 hash of the Hub sign-in password so Private Data Gateways must match it."""
    salt = uuid.uuid4().hex
    auth_record = {
        "kdf": "pbkdf2_hmac_sha256",
        "iterations": PBKDF2_ITERATIONS,
        "salt": salt,
        "password_hash": hash_password(password, salt, PBKDF2_ITERATIONS),
        "configured_by": username,
        "company": company,
        "role": role,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(HUB_AUTH_FILE, "w", encoding="utf-8") as f:
        json.dump(auth_record, f, ensure_ascii=False, indent=2)
    with _AUTH_RATE_LOCK:
        _AUTH_FAILURES.clear()


def clear_hub_auth_password():
    """Removes any stale Hub auth file so a fresh Black Box Hub sign-in is required first."""
    try:
        if os.path.exists(HUB_AUTH_FILE):
            os.remove(HUB_AUTH_FILE)
    except Exception:
        pass
    with _AUTH_RATE_LOCK:
        _AUTH_FAILURES.clear()


def check_auth_lockout(rate_key: str) -> tuple[bool, int]:
    """Returns (is_locked, remaining_seconds) for the given client/user rate-limit key."""
    now = time.time()
    with _AUTH_RATE_LOCK:
        entry = _AUTH_FAILURES.get(rate_key)
        if not entry:
            return False, 0
        locked_until = float(entry.get("locked_until", 0.0))
        if locked_until > now:
            return True, max(1, int(math.ceil(locked_until - now)))
        if locked_until > 0.0 and locked_until <= now:
            _AUTH_FAILURES.pop(rate_key, None)
        return False, 0


def record_auth_failure(rate_key: str) -> tuple[bool, int]:
    """
    Records a failed password attempt for rate_key (scoped per IP + user/company so one Plug-In never locks out another).
    Returns (just_locked_out, lockout_seconds_or_attempts_remaining).
    """
    now = time.time()
    with _AUTH_RATE_LOCK:
        entry = _AUTH_FAILURES.get(rate_key, {"count": 0, "locked_until": 0.0})
        if entry["locked_until"] > now:
            return True, max(1, int(math.ceil(entry["locked_until"] - now)))
        entry["count"] = int(entry.get("count", 0)) + 1
        if entry["count"] >= AUTH_MAX_FAILED_ATTEMPTS:
            entry["count"] = 0
            entry["locked_until"] = now + AUTH_LOCKOUT_SECONDS
            _AUTH_FAILURES[rate_key] = entry
            return True, AUTH_LOCKOUT_SECONDS
        _AUTH_FAILURES[rate_key] = entry
        return False, AUTH_MAX_FAILED_ATTEMPTS - entry["count"]


def reset_auth_failures(rate_key: str):
    """Clears failed login counter for rate_key upon successful authentication."""
    with _AUTH_RATE_LOCK:
        _AUTH_FAILURES.pop(rate_key, None)


def get_hub_auth_metadata() -> dict:
    """Returns non-sensitive metadata about the active Hub password configuration."""
    if not os.path.exists(HUB_AUTH_FILE):
        return {"auth_configured": False, "configured_by": "", "company": ""}
    try:
        with open(HUB_AUTH_FILE, "r", encoding="utf-8") as f:
            rec = json.load(f)
        return {
            "auth_configured": bool(rec.get("salt") and rec.get("password_hash")),
            "configured_by": str(rec.get("configured_by", "")),
            "company": str(rec.get("company", "")),
        }
    except Exception:
        return {"auth_configured": False, "configured_by": "", "company": ""}


def verify_hub_auth_password(candidate_password: str) -> tuple[bool, int, str]:
    """
    Verifies a candidate password against the Hub's configured PBKDF2-HMAC-SHA256 password hash.
    Returns (is_valid, http_status_code, message).
    """
    if not os.path.exists(HUB_AUTH_FILE):
        return (
            False,
            403,
            "Black Box Hub has not been signed into yet. Please sign in to Black Box Hub first to establish the active session password.",
        )
    try:
        with open(HUB_AUTH_FILE, "r", encoding="utf-8") as f:
            auth_record = json.load(f)
        salt = str(auth_record.get("salt", ""))
        expected_hash = str(auth_record.get("password_hash", ""))
        iterations = int(auth_record.get("iterations", PBKDF2_ITERATIONS))
        kdf = str(auth_record.get("kdf", "pbkdf2_hmac_sha256"))
        if not salt or not expected_hash:
            return (
                False,
                403,
                "Black Box Hub authentication record is incomplete. Please sign in to Black Box Hub first.",
            )
    except Exception as e:
        return False, 500, f"Could not read Hub authentication config: {e}"

    if not candidate_password:
        return False, 401, "Black Box Hub password is required."

    if kdf == "pbkdf2_hmac_sha256":
        candidate_hash = hash_password(candidate_password, salt, iterations)
    else:
        candidate_hash = hashlib.sha256(f"{salt}:{candidate_password}".encode("utf-8")).hexdigest()

    if hmac.compare_digest(candidate_hash, expected_hash):
        return True, 200, "Black Box Hub authentication succeeded."
    return (
        False,
        401,
        "Invalid Black Box Hub password. It must match the exact password used to sign in to Black Box Hub.",
    )


# ==========================================
# STRICT 384-DIM MATHEMATICAL VECTOR VALIDATOR
# ==========================================
def validate_single_vector(
    vec,
    field_name: str,
    node_label: str,
    allow_zero: bool = False,
    expect_zero: bool = False,
) -> np.ndarray:
    """
    Enforces strict mathematical integrity on an incoming embedding vector:
    - Exact 1D list of length EXPECTED_VECTOR_DIM (384)
    - Finite numeric values only (rejects bool, str, nested structures, NaN, +Inf, -Inf)
    - Valid L2 norm bounds (unit vector within [0.85, 1.15], or zero vector when explicitly allowed/expected)
    """
    if not isinstance(vec, list):
        raise ValueError(f"Node '{node_label}' field '{field_name}' must be a JSON array of {EXPECTED_VECTOR_DIM} numbers.")
    if len(vec) != EXPECTED_VECTOR_DIM:
        raise ValueError(
            f"Node '{node_label}' field '{field_name}' has invalid dimension {len(vec)} (expected exactly {EXPECTED_VECTOR_DIM})."
        )

    cleaned_vals = []
    for idx, val in enumerate(vec):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(
                f"Node '{node_label}' field '{field_name}' contains non-numeric value at index {idx}."
            )
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(
                f"Node '{node_label}' field '{field_name}' contains non-finite value (NaN/Inf) at index {idx}."
            )
        cleaned_vals.append(fval)

    arr = np.asarray(cleaned_vals, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm):
        raise ValueError(f"Node '{node_label}' field '{field_name}' produced a non-finite L2 norm.")

    if expect_zero:
        if norm > ZERO_VECTOR_NORM_EPS:
            raise ValueError(
                f"Node '{node_label}' field '{field_name}' must be a zero vector when its presence flag is false (got norm={norm:.4f})."
            )
        return arr

    if allow_zero and norm <= ZERO_VECTOR_NORM_EPS:
        return arr

    if norm < VECTOR_NORM_MIN or norm > VECTOR_NORM_MAX:
        raise ValueError(
            f"Node '{node_label}' field '{field_name}' has out-of-bounds L2 norm {norm:.4f} "
            f"(expected unit-normalized vector in [{VECTOR_NORM_MIN:.2f}, {VECTOR_NORM_MAX:.2f}])."
        )
    return arr


def validate_vector_package_schema(pkg: dict, source_label: str) -> tuple[bool, str]:
    """
    Validates an entire .vectors.json payload for Zero-Raw-Text compliance and mathematical vector integrity.
    Returns (is_valid, error_message).
    """
    if not isinstance(pkg, dict):
        return False, f"Package ({source_label}) must be a JSON object."
    if pkg.get("raw_text_included", True) is not False:
        return False, f"Security block ({source_label}): Package must declare `raw_text_included: false`."
    if pkg.get("contacts_included", False) is not False:
        return False, f"Security block ({source_label}): Package must declare `contacts_included: false`."

    nodes_raw = pkg.get("vector_nodes")
    if not isinstance(nodes_raw, list) or len(nodes_raw) == 0:
        return False, f"Package ({source_label}) must contain a non-empty `vector_nodes` list."

    for idx, item in enumerate(nodes_raw):
        if not isinstance(item, dict):
            return False, f"Node #{idx + 1} in {source_label} must be a JSON object."
        node_label = str(item.get("node_id") or f"node_{idx + 1}")

        leaked_fields = FORBIDDEN_RAW_NODE_FIELDS.intersection(item.keys())
        if leaked_fields:
            return (
                False,
                f"Security block ({source_label}): Node '{node_label}' contains forbidden raw field(s): {', '.join(sorted(leaked_fields))}.",
            )

        if "concept_vec" not in item:
            return False, f"Node '{node_label}' in {source_label} is missing required `concept_vec`."

        has_needs = bool(item.get("has_needs", False))
        has_offers = bool(item.get("has_offers", False))

        try:
            validate_single_vector(item["concept_vec"], "concept_vec", node_label, allow_zero=False, expect_zero=False)

            if "needs_vec" in item and item["needs_vec"] is not None:
                validate_single_vector(
                    item["needs_vec"], "needs_vec", node_label, allow_zero=not has_needs, expect_zero=not has_needs
                )
            elif has_needs:
                return False, f"Node '{node_label}' declares `has_needs: true` but is missing `needs_vec`."

            if "offers_vec" in item and item["offers_vec"] is not None:
                validate_single_vector(
                    item["offers_vec"], "offers_vec", node_label, allow_zero=not has_offers, expect_zero=not has_offers
                )
            elif has_offers:
                return False, f"Node '{node_label}' declares `has_offers: true` but is missing `offers_vec`."
        except ValueError as ve:
            return False, f"Vector integrity error ({source_label}): {ve}"

    return True, "OK"


# ==========================================
# HIDDEN JSON FILES MANAGEMENT (NON-DESTRUCTIVE)
# ==========================================
def load_hidden_inbox_files() -> set[str]:
    """Loads filenames hidden from the Hub UI (files remain safely stored on disk in hub_data/inbox/)."""
    with _HIDDEN_LOCK:
        if os.path.exists(HIDDEN_FILES_INDEX):
            try:
                with open(HIDDEN_FILES_INDEX, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    return {str(item) for item in data}
            except Exception:
                pass
    return set()


def save_hidden_inbox_files(hidden_files: set[str]):
    with _HIDDEN_LOCK:
        try:
            with open(HIDDEN_FILES_INDEX, "w", encoding="utf-8") as f:
                json.dump(sorted(hidden_files), f, ensure_ascii=False, indent=2)
        except Exception:
            pass


def hide_inbox_files(filenames: list[str]):
    hidden = load_hidden_inbox_files()
    hidden.update(filenames)
    save_hidden_inbox_files(hidden)


def restore_inbox_files(filenames: list[str]):
    hidden = load_hidden_inbox_files()
    hidden.difference_update(filenames)
    save_hidden_inbox_files(hidden)


def unhide_inbox_file(filename: str):
    """Automatically un-hides a file when a fresh package with that filename is pushed via HTTP."""
    hidden = load_hidden_inbox_files()
    if filename in hidden:
        hidden.discard(filename)
        save_hidden_inbox_files(hidden)


def list_all_inbox_packages() -> list[str]:
    if not os.path.exists(INBOX_DIR):
        return []
    return sorted([f for f in os.listdir(INBOX_DIR) if f.endswith(".vectors.json")])


def list_visible_inbox_packages() -> list[str]:
    hidden = load_hidden_inbox_files()
    return [f for f in list_all_inbox_packages() if f not in hidden]


def list_hidden_existing_packages() -> list[str]:
    all_files = set(list_all_inbox_packages())
    hidden = load_hidden_inbox_files()
    return sorted([f for f in hidden if f in all_files])


def discover_inbox_companies(include_hidden: bool = False) -> list[dict]:
    """Scans hub_data/inbox/ and extracts safe metadata for received vector packages."""
    filenames = list_all_inbox_packages() if include_hidden else list_visible_inbox_packages()
    discovered = []
    for filename in filenames:
        path = os.path.join(INBOX_DIR, filename)
        try:
            with open(path, "r", encoding="utf-8") as f:
                pkg = json.load(f)
            if pkg.get("raw_text_included", True) is not False:
                continue
            nodes = pkg.get("vector_nodes", [])
            if not isinstance(nodes, list) or not nodes:
                continue
            comp_name = str(pkg.get("company_name") or filename.replace(".vectors.json", "")).strip()
            has_any_abstract = any(bool(str(n.get("sanitized_abstract") or "").strip()) for n in nodes)
            is_strict = bool(pkg.get("strict_vector_only", False)) or not has_any_abstract
            discovered.append({
                "filename": filename,
                "company_name": comp_name,
                "node_count": len(nodes),
                "strict_vector_only": is_strict,
                "generated_at": str(pkg.get("generated_at", "Unknown")),
            })
        except Exception:
            continue
    return discovered


# ==========================================
# PERSISTENT AUDIT LOGGING
# ==========================================
def load_persistent_audit_logs() -> list[dict]:
    logs = []
    if os.path.exists(AUDIT_LOG_FILE):
        try:
            with open(AUDIT_LOG_FILE, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        logs.append(json.loads(line))
        except Exception:
            pass
    return logs


def append_audit_log_to_disk(role: str, action: str, target_entity: str, status: str = "ALLOWED") -> dict:
    """Thread-safe append to persistent JSONL audit ledger."""
    log_entry = {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Active_Role": role,
        "Action_Type": action,
        "Target_Context": target_entity,
        "Security_Status": status,
    }
    with _AUDIT_LOCK:
        try:
            with open(AUDIT_LOG_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
        except Exception:
            pass
    return log_entry


def log_governance_event(role: str, action: str, target_entity: str, status: str = "ALLOWED"):
    log_entry = append_audit_log_to_disk(role, action, target_entity, status)
    if "audit_logs" in st.session_state:
        st.session_state.audit_logs.append(log_entry)


# ==========================================
# COMPANY DATA SOVEREIGNTY (HUB STATUS & ERASURE)
# ==========================================
def get_company_hub_status(company_name: str) -> dict:
    """Returns what vector nodes and released contacts currently exist in Black Box Hub for a specific company."""
    target_slug = safe_slug(company_name)
    pkg_filename = f"{target_slug}.vectors.json"
    pkg_path = os.path.join(INBOX_DIR, pkg_filename)

    package_exists = False
    nodes_summary = []
    if os.path.exists(pkg_path):
        try:
            with open(pkg_path, "r", encoding="utf-8") as f:
                pkg = json.load(f)
            package_exists = True
            for item in pkg.get("vector_nodes", []):
                nodes_summary.append({
                    "node_id": str(item.get("node_id", "")),
                    "masked_label": str(item.get("masked_label", "")),
                    "trl": str(item.get("trl", "Not specified")),
                    "has_abstract": bool(str(item.get("sanitized_abstract") or "").strip()),
                })
        except Exception:
            package_exists = True

    released_contacts = []
    if os.path.exists(RELEASES_DIR):
        for fname in sorted(os.listdir(RELEASES_DIR)):
            if not fname.endswith(".json"):
                continue
            fpath = os.path.join(RELEASES_DIR, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    rel = json.load(f)
                if safe_slug(rel.get("company_name", "")) == target_slug:
                    released_contacts.append({
                        "node_id": str(rel.get("node_id", "")),
                        "real_name": str(rel.get("real_name", "")),
                        "released_at": str(rel.get("released_at", "")),
                        "filename": fname,
                    })
            except Exception:
                continue

    return {
        "status": "ok",
        "company_name": company_name,
        "package_exists": package_exists,
        "package_filename": pkg_filename,
        "nodes": nodes_summary,
        "released_contacts": released_contacts,
    }


def delete_company_data_from_hub(
    company_name: str,
    mode: str = "all",
    node_ids: list[str] | None = None,
    include_releases: bool = True,
) -> dict:
    """
    Deletes ONLY the requesting company's own vector data and/or released contacts from Black Box Hub.
    Strictly scoped by safe_slug(company_name) so a company can never remove another organization's data.
    """
    target_slug = safe_slug(company_name)
    pkg_filename = f"{target_slug}.vectors.json"
    pkg_path = os.path.join(INBOX_DIR, pkg_filename)
    requested_ids = {str(nid) for nid in (node_ids or []) if str(nid).strip()}

    removed_nodes = 0
    remaining_nodes = 0
    package_deleted = False
    removed_releases = 0

    if mode == "all":
        if os.path.exists(pkg_path):
            try:
                with open(pkg_path, "r", encoding="utf-8") as f:
                    pkg = json.load(f)
                removed_nodes = len(pkg.get("vector_nodes", []))
            except Exception:
                removed_nodes = 0
            os.remove(pkg_path)
            package_deleted = True
            unhide_inbox_file(pkg_filename)

        if include_releases and os.path.exists(RELEASES_DIR):
            for fname in list(os.listdir(RELEASES_DIR)):
                if not fname.endswith(".json"):
                    continue
                fpath = os.path.join(RELEASES_DIR, fname)
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        rel = json.load(f)
                    if safe_slug(rel.get("company_name", "")) == target_slug:
                        os.remove(fpath)
                        removed_releases += 1
                except Exception:
                    continue

        msg = (
            f"Deleted all Hub data for '{company_name}': "
            f"{removed_nodes} vector node(s) removed (package deleted: {package_deleted}), "
            f"{removed_releases} released contact record(s) removed."
        )
    elif mode == "nodes":
        if os.path.exists(pkg_path) and requested_ids:
            with open(pkg_path, "r", encoding="utf-8") as f:
                pkg = json.load(f)
            original_nodes = pkg.get("vector_nodes", [])
            kept_nodes = [n for n in original_nodes if str(n.get("node_id", "")) not in requested_ids]
            removed_nodes = len(original_nodes) - len(kept_nodes)
            remaining_nodes = len(kept_nodes)
            if remaining_nodes == 0:
                os.remove(pkg_path)
                package_deleted = True
                unhide_inbox_file(pkg_filename)
            else:
                pkg["vector_nodes"] = kept_nodes
                pkg["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                with open(pkg_path, "w", encoding="utf-8") as f:
                    json.dump(pkg, f, ensure_ascii=False, indent=2)

        if include_releases and requested_ids and os.path.exists(RELEASES_DIR):
            for fname in list(os.listdir(RELEASES_DIR)):
                if not fname.endswith(".json"):
                    continue
                fpath = os.path.join(RELEASES_DIR, fname)
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        rel = json.load(f)
                    if (
                        safe_slug(rel.get("company_name", "")) == target_slug
                        and str(rel.get("node_id", "")) in requested_ids
                    ):
                        os.remove(fpath)
                        removed_releases += 1
                except Exception:
                    continue

        msg = (
            f"Removed {removed_nodes} vector node(s) and {removed_releases} released contact(s) "
            f"for '{company_name}' from Black Box Hub ({remaining_nodes} node(s) remaining)."
        )
    elif mode == "releases_only":
        if os.path.exists(RELEASES_DIR):
            for fname in list(os.listdir(RELEASES_DIR)):
                if not fname.endswith(".json"):
                    continue
                fpath = os.path.join(RELEASES_DIR, fname)
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        rel = json.load(f)
                    is_own = safe_slug(rel.get("company_name", "")) == target_slug
                    id_match = (not requested_ids) or (str(rel.get("node_id", "")) in requested_ids)
                    if is_own and id_match:
                        os.remove(fpath)
                        removed_releases += 1
                except Exception:
                    continue
        if os.path.exists(pkg_path):
            try:
                with open(pkg_path, "r", encoding="utf-8") as f:
                    remaining_nodes = len(json.load(f).get("vector_nodes", []))
            except Exception:
                remaining_nodes = 0
        msg = f"Revoked {removed_releases} released contact record(s) for '{company_name}' from Black Box Hub."
    else:
        raise ValueError(f"Unsupported deletion mode: {mode}")

    return {
        "status": "deleted",
        "company_name": company_name,
        "mode": mode,
        "removed_nodes": removed_nodes,
        "remaining_nodes": remaining_nodes,
        "package_deleted": package_deleted,
        "removed_releases": removed_releases,
        "message": msg,
    }


# ==========================================
# BUILT-IN PUSH-ONLY HYBRID HTTP RECEIVER (WITH AUTH LAYER)
# ==========================================
class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    # On Windows, SO_REUSEADDR can allow two processes to bind the same port simultaneously
    allow_reuse_address = (os.name != "nt")
    daemon_threads = True


def decode_header_value(headers, b64_name: str, plain_name: str, default: str = "") -> str:
    """Safely decodes UTF-8 Base64 HTTP headers with fallback to plain headers."""
    b64_val = headers.get(b64_name)
    if b64_val:
        try:
            return base64.b64decode(b64_val.encode("ascii")).decode("utf-8")
        except Exception:
            pass
    return headers.get(plain_name, default)


class HubIntakeHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def _send_json(self, status_code: int, payload: dict):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/health":
            auth_meta = get_hub_auth_metadata()
            self._send_json(200, {
                "status": "ok",
                "service": "BlackBoxHub",
                "api_mode": "push_only",
                "auth_configured": auth_meta["auth_configured"],
                "configured_by": auth_meta["configured_by"],
                "configured_company": auth_meta["company"],
            })
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        client_ip = self.client_address[0] if self.client_address else "unknown"

        # Enforce strict HTTP request payload size limit before reading into memory
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length header."})
            return
        if length < 0:
            self._send_json(400, {"error": "Invalid negative Content-Length header."})
            return
        if length > MAX_PAYLOAD_BYTES:
            append_audit_log_to_disk(
                "HTTP Receiver",
                "OVERSIZED_PAYLOAD_BLOCKED",
                f"{self.path} from {client_ip} ({length} bytes > {MAX_PAYLOAD_BYTES})",
                "BLOCKED",
            )
            self._send_json(
                413,
                {"error": f"Payload too large ({length} bytes). Maximum allowed size is {MAX_PAYLOAD_BYTES // (1024 * 1024)} MB."},
            )
            return

        try:
            raw_body = self.rfile.read(length)
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception as e:
            self._send_json(400, {"error": f"Invalid JSON payload: {e}"})
            return

        if not isinstance(payload, dict):
            self._send_json(400, {"error": "JSON payload root must be an object."})
            return

        if self.path == "/api/verify_auth":
            candidate_pw = str(payload.get("password", ""))
            req_user = str(payload.get("username", "Gateway User")).strip() or "Gateway User"
            req_comp = str(payload.get("company_name", "Unknown")).strip() or "Unknown"
            req_role = str(payload.get("role", "Unknown")).strip() or "Unknown"
            rate_key = f"{client_ip}:{safe_slug(req_user)}:{safe_slug(req_comp)}"

            is_locked, retry_after = check_auth_lockout(rate_key)
            if is_locked:
                append_audit_log_to_disk(
                    f"Private Data Gateway ({req_role})",
                    "AUTH_BRUTEFORCE_LOCKOUT",
                    f"{req_user} @ {req_comp} from {client_ip} ({retry_after}s remaining)",
                    "BLOCKED",
                )
                self._send_json(
                    429,
                    {"error": f"Too many failed authentication attempts for {req_user} @ {req_comp}. Locked out for {retry_after} second(s)."},
                )
                return

            ok, status_code, msg = verify_hub_auth_password(candidate_pw)
            if ok:
                reset_auth_failures(rate_key)
                append_audit_log_to_disk(
                    f"Private Data Gateway ({req_role})",
                    "PLUGIN_HUB_AUTH_SUCCESS",
                    f"{req_user} @ {req_comp}",
                    "AUTHORIZED",
                )
                self._send_json(200, {"status": "authenticated", "message": msg})
            else:
                if status_code == 401:
                    locked_now, info_val = record_auth_failure(rate_key)
                    if locked_now:
                        append_audit_log_to_disk(
                            f"Private Data Gateway ({req_role})",
                            "AUTH_BRUTEFORCE_LOCKOUT",
                            f"{req_user} @ {req_comp} from {client_ip} (locked {info_val}s)",
                            "BLOCKED",
                        )
                        self._send_json(
                            429,
                            {"error": f"Too many failed password attempts for {req_user} @ {req_comp}. Locked out for {info_val} second(s)."},
                        )
                        return
                    msg = f"{msg} ({info_val} attempt(s) remaining before temporary lockout.)"
                append_audit_log_to_disk(
                    f"Private Data Gateway ({req_role})",
                    "PLUGIN_HUB_AUTH_FAILED",
                    f"{req_user} @ {req_comp}",
                    "BLOCKED",
                )
                self._send_json(status_code, {"error": msg})
            return

        # Enforce exact Black Box Hub password verification on all push endpoints
        header_pw = decode_header_value(self.headers, "X-Hub-Password-B64", "X-Hub-Password", "")
        header_user = decode_header_value(self.headers, "X-Hub-Username-B64", "X-Hub-Username", "Gateway User")
        header_role = decode_header_value(self.headers, "X-Hub-Role-B64", "X-Hub-Role", "Private Data Gateway")
        payload_comp = str(payload.get("company_name", "Unknown")).strip() or "Unknown"
        rate_key = f"{client_ip}:{safe_slug(header_user)}:{safe_slug(payload_comp)}"

        is_locked, retry_after = check_auth_lockout(rate_key)
        if is_locked:
            append_audit_log_to_disk(
                f"Private Data Gateway ({header_role})",
                "AUTH_BRUTEFORCE_LOCKOUT",
                f"{self.path} by {header_user} @ {payload_comp} ({retry_after}s remaining)",
                "BLOCKED",
            )
            self._send_json(
                429,
                {"error": f"Too many failed authentication attempts. Locked out for {retry_after} second(s)."},
            )
            return

        auth_ok, auth_status, auth_msg = verify_hub_auth_password(header_pw)
        if not auth_ok:
            if auth_status == 401:
                locked_now, info_val = record_auth_failure(rate_key)
                if locked_now:
                    append_audit_log_to_disk(
                        f"Private Data Gateway ({header_role})",
                        "AUTH_BRUTEFORCE_LOCKOUT",
                        f"{self.path} by {header_user} from {client_ip} (locked {info_val}s)",
                        "BLOCKED",
                    )
                    self._send_json(
                        429,
                        {"error": f"Too many failed authentication attempts. Locked out for {info_val} second(s)."},
                    )
                    return
            append_audit_log_to_disk(
                f"Private Data Gateway ({header_role})",
                "UNAUTHORIZED_PUSH_BLOCKED",
                f"{self.path} by {header_user}",
                "BLOCKED",
            )
            self._send_json(auth_status, {"error": f"Authentication required: {auth_msg}"})
            return

        reset_auth_failures(rate_key)

        # Strictly push-only API: only /api/ingest and /api/release_contact are exposed over HTTP
        if self.path == "/api/ingest":
            vec_ok, vec_err = validate_vector_package_schema(payload, "HTTP /api/ingest")
            if not vec_ok:
                action_tag = "RAW_API_INGEST_BLOCKED" if "Security block" in vec_err else "INVALID_VECTOR_PAYLOAD_BLOCKED"
                append_audit_log_to_disk(
                    f"Private Data Gateway ({header_role})",
                    action_tag,
                    f"{header_user}: {vec_err[:140]}",
                    "BLOCKED",
                )
                self._send_json(400, {"error": f"Rejected: {vec_err}"})
                return
            comp_name = payload.get("company_name", "Unknown_Company")
            filename = f"{safe_slug(comp_name)}.vectors.json"
            target_path = os.path.join(INBOX_DIR, filename)
            with open(target_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            unhide_inbox_file(filename)
            append_audit_log_to_disk(
                f"Private Data Gateway ({header_role})",
                "VECTOR_PACKAGE_INGESTED",
                f"{comp_name} ({len(payload['vector_nodes'])} node(s)) via {header_user}",
                "ALLOWED",
            )
            self._send_json(200, {
                "status": "accepted",
                "message": f"Authenticated transfer succeeded: package from '{comp_name}' ({len(payload['vector_nodes'])} node(s)) received by Black Box Hub!",
            })
        elif self.path == "/api/release_contact":
            node_id = payload.get("node_id")
            comp_name = payload.get("company_name", "Unknown")
            if not node_id or "contact" not in payload:
                self._send_json(400, {"error": "Missing node_id or contact field."})
                return
            release_file = os.path.join(RELEASES_DIR, f"release_{safe_slug(node_id)}.json")
            with open(release_file, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            append_audit_log_to_disk(
                f"Private Data Gateway ({header_role})",
                "PLUGIN_CONTACT_RELEASED",
                f"{node_id} ({comp_name}) via {header_user}",
                "AUTHORIZED",
            )
            self._send_json(200, {
                "status": "released",
                "message": f"Contact release for node {node_id} ({comp_name}) stored in release queue.",
            })
        else:
            self._send_json(404, {"error": "Unknown or disabled endpoint. Hub HTTP API is strictly push-only."})


def start_hybrid_http_receiver() -> tuple[bool, str]:
    """
    Starts the lightweight push-only HTTP intake server once per Hub process.
    Seamlessly updates RequestHandlerClass on Streamlit hot-reloads.
    """
    existing_srv = getattr(sys, "_bb_hub_http_server", None)
    if existing_srv is not None:
        existing_srv.RequestHandlerClass = HubIntakeHandler
        return True, f"http://{HUB_API_HOST}:{HUB_API_PORT}"

    probe_host = "127.0.0.1" if HUB_API_HOST == "0.0.0.0" else HUB_API_HOST
    try:
        with urllib.request.urlopen(f"http://{probe_host}:{HUB_API_PORT}/api/health", timeout=1.0) as resp:
            if resp.status == 200:
                return True, f"http://{HUB_API_HOST}:{HUB_API_PORT} (active)"
    except Exception:
        pass

    try:
        server = ReusableThreadingHTTPServer((HUB_API_HOST, HUB_API_PORT), HubIntakeHandler)
        sys._bb_hub_http_server = server
        clear_hub_auth_password()
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return True, f"http://{HUB_API_HOST}:{HUB_API_PORT}"
    except OSError:
        return True, f"http://{HUB_API_HOST}:{HUB_API_PORT} (active)"
    except Exception as e:
        return False, str(e)


# ==========================================
# SESSION STATE INITIALIZATION
# ==========================================
if "hub_authenticated" not in st.session_state:
    st.session_state.hub_authenticated = False
if "hub_username" not in st.session_state:
    st.session_state.hub_username = ""
if "hub_company_name" not in st.session_state:
    st.session_state.hub_company_name = ""
if "hub_login_role" not in st.session_state:
    st.session_state.hub_login_role = DEFAULT_LOGIN_ROLE
if "hub_partner_selected" not in st.session_state:
    st.session_state.hub_partner_selected = False
if "hub_selected_partner" not in st.session_state:
    st.session_state.hub_selected_partner = ""
if "hub_selected_partner_file" not in st.session_state:
    st.session_state.hub_selected_partner_file = None
if "hub_offline_partner_pkg" not in st.session_state:
    st.session_state.hub_offline_partner_pkg = None
if "hub_comparison_scope" not in st.session_state:
    st.session_state.hub_comparison_scope = "Cross-Company"
if "uploader_key_a" not in st.session_state:
    st.session_state.uploader_key_a = str(uuid.uuid4())
if "uploader_key_partner_fallback" not in st.session_state:
    st.session_state.uploader_key_partner_fallback = str(uuid.uuid4())
if "audit_logs" not in st.session_state:
    st.session_state.audit_logs = load_persistent_audit_logs()
if "deep_query_count" not in st.session_state:
    st.session_state.deep_query_count = 0
if "matrix_manual_query_count" not in st.session_state:
    st.session_state.matrix_manual_query_count = 0
if "analysis_results" not in st.session_state:
    st.session_state.analysis_results = None
if "generated_action_plans" not in st.session_state:
    st.session_state.generated_action_plans = {}
    st.session_state.post_approval_summaries = {}
if "post_approval_summaries" not in st.session_state:
    st.session_state.post_approval_summaries = {}
if "manual_releases" not in st.session_state:
    st.session_state.manual_releases = {}
if "loaded_release_file_sigs" not in st.session_state:
    st.session_state.loaded_release_file_sigs = set()


# ==========================================
# PAGE CONFIGURATION & STYLING
# ==========================================
st.set_page_config(page_title="Black Box Collaboration Hub (Federated)", layout="wide")
receiver_ok, receiver_info = start_hybrid_http_receiver()

st.markdown("""
    <style>
    html, body, [class*="css"] {
        font-family: 'Inter', 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
        font-size: 16px !important;
        line-height: 1.6 !important;
        color: #1E293B;
    }
    .stApp { background-color: #F8FAFC; }
    .block-container {
        max-width: 940px !important;
        background-color: #EDF5FD !important;
        padding: 2.6rem 3.2rem 4rem 3.2rem !important;
        margin-top: 1.5rem !important;
        margin-bottom: 2.5rem !important;
        border-radius: 14px !important;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
    }
    p, li, label, .stMarkdown, .stRadio label, .stSlider label { font-size: 16px !important; }
    section[data-testid="stSidebar"] {
        border-right: 3px solid #065F46 !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] { display: flex !important; flex-direction: column !important; gap: 1rem !important; }
    hr, [data-testid="stDivider"] {
        border-color: #065F46 !important;
        border-top-color: #065F46 !important;
        opacity: 0.45 !important;
    }
    .sidebar-user-card {
        background-color: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-left: 4px solid #065F46;
        border-radius: 8px;
        padding: 12px 14px;
        margin-bottom: 10px;
        font-size: 14.5px !important;
        line-height: 1.55 !important;
        color: #1E293B;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .main-header {
        font-size: 33px !important;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.02em;
        margin-bottom: 8px;
        padding-bottom: 8px;
        border-bottom: 2px solid #065F46;
        line-height: 1.25 !important;
    }
    .sub-header { font-size: 16px !important; color: #475569; margin-bottom: 20px; }
    .section-title { font-size: 23px !important; font-weight: 600; color: #1E3A8A; margin-top: 0; margin-bottom: 0; line-height: 1.3 !important; }
    .zero-raw-badge {
        background-color: #ECFDF5;
        border: 1px solid #A7F3D0;
        border-left: 5px solid #065F46;
        border-radius: 8px;
        padding: 10px 16px;
        color: #065F46;
        margin-bottom: 14px;
    }
    .partner-status-banner {
        background-color: #EFF6FF;
        border: 1px solid #BFDBFE;
        border-left: 5px solid #2563EB;
        border-radius: 8px;
        padding: 12px 16px;
        color: #1E3A8A;
        margin-bottom: 18px;
    }
    .analysis-summary-bar {
        background-color: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-left: 4px solid #065F46;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 14px;
        font-size: 14.5px !important;
        color: #1E293B;
        display: flex;
        flex-wrap: wrap;
        gap: 14px;
        align-items: center;
    }
    .summary-item {
        padding-right: 12px;
        border-right: 1px solid #E2E8F0;
    }
    .summary-item:last-child {
        border-right: none;
        padding-right: 0;
    }
    div.stButton > button[kind="primary"] { background-color: #16A34A !important; color: #FFFFFF !important; border: none !important; font-weight: 600 !important; border-radius: 8px !important; }
    div.stButton > button[kind="primary"]:hover { background-color: #15803D !important; }
    div.stButton > button[kind="secondary"] { background-color: #10B981 !important; color: #FFFFFF !important; border: none !important; font-weight: 600 !important; border-radius: 8px !important; }
    div.stButton > button[kind="secondary"]:hover { background-color: #059669 !important; }
    div.st-key-btn_clear_hub button,
    div.st-key-btn_hub_erase_nodes button,
    div.st-key-btn_hub_revoke_releases button,
    div.st-key-btn_hub_erase_all button { background-color: #DC2626 !important; color: #FFFFFF !important; border: none !important; font-weight: 600 !important; border-radius: 8px !important; }
    div.st-key-btn_clear_hub button:hover,
    div.st-key-btn_hub_erase_nodes button:hover,
    div.st-key-btn_hub_revoke_releases button:hover,
    div.st-key-btn_hub_erase_all button:hover { background-color: #B91C1C !important; }
    div.st-key-btn_hub_erase_nodes button:disabled,
    div.st-key-btn_hub_revoke_releases button:disabled,
    div.st-key-btn_hub_erase_all button:disabled { background-color: #FCA5A5 !important; color: #FFFFFF !important; }
    .result-card-high {
        background-color: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-left: 6px solid #065F46;
        border-radius: 10px 10px 0 0;
        padding: 20px 24px 14px 24px;
        margin-top: 18px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
    }
    .result-card-standard {
        background-color: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-left: 6px solid #64748B;
        border-radius: 10px 10px 0 0;
        padding: 20px 24px 14px 24px;
        margin-top: 18px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .result-title { font-size: 20px !important; font-weight: 700; color: #0F172A; margin-bottom: 10px; padding-bottom: 8px; border-bottom: 1px solid #E2E8F0; }
    .match-type-banner {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 6px;
        padding: 7px 12px;
        margin-bottom: 10px;
        font-size: 14.5px !important;
        color: #334155;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 4px;
        margin-bottom: 10px;
        align-items: center;
    }
    .metric-pill-green {
        display: inline-block;
        background-color: #ECFDF5;
        color: #065F46;
        border: 1px solid #A7F3D0;
        border-radius: 999px;
        padding: 3px 11px;
        font-size: 13.5px !important;
        font-weight: 600;
    }
    .metric-pill-blue {
        display: inline-block;
        background-color: #EFF6FF;
        color: #1E3A8A;
        border: 1px solid #BFDBFE;
        border-radius: 999px;
        padding: 3px 11px;
        font-size: 13.5px !important;
        font-weight: 600;
    }
    .metric-pill-slate {
        display: inline-block;
        background-color: #F1F5F9;
        color: #334155;
        border: 1px solid #CBD5E1;
        border-radius: 999px;
        padding: 3px 11px;
        font-size: 13.5px !important;
        font-weight: 500;
    }
    .theme-pill {
        display: inline-block;
        background-color: #F0FDF4;
        color: #14532D;
        border: 1px solid #BBF7D0;
        border-radius: 6px;
        padding: 2px 9px;
        font-size: 13px !important;
        font-weight: 500;
    }
    .field-label { font-weight: 600; color: #334155; font-size: 14.5px !important; margin-top: 8px; margin-bottom: 3px; }
    .field-value { font-size: 15px !important; color: #1E293B; margin-bottom: 6px; }
    .vector-box { background-color: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 6px; padding: 9px 12px; font-family: 'Consolas', 'Courier New', monospace; font-size: 13.5px !important; color: #334155; overflow-x: auto; margin-top: 4px; margin-bottom: 6px; }
    .ai-summary-box { background-color: #F0FDF4; border: 1px solid #BBF7D0; border-left: 4px solid #065F46; border-radius: 6px; padding: 12px 16px; font-size: 15px !important; color: #1E293B; margin-top: 6px; margin-bottom: 8px; }
    .locked-synthesis-note { background-color: #F8FAFC; border: 1px dashed #94A3B8; border-radius: 6px; padding: 8px 12px; font-size: 14px !important; color: #475569; margin-top: 6px; }
    .login-card-header { font-size: 28px !important; font-weight: 700; color: #0F172A; margin-bottom: 4px; }
    .login-card-sub { font-size: 15px !important; color: #475569; margin-bottom: 18px; }
    /* Action Plan uniform two-size typography (one heading size = smallest heading, one body size) */
    [class*="st-key-action_plan_doc_"] h1,
    [class*="st-key-action_plan_doc_"] h2,
    [class*="st-key-action_plan_doc_"] h3,
    [class*="st-key-action_plan_doc_"] h4,
    [class*="st-key-action_plan_doc_"] h5,
    [class*="st-key-action_plan_doc_"] h6 {
        font-size: 17px !important;
        font-weight: 700 !important;
        color: #0F172A !important;
        margin-top: 14px !important;
        margin-bottom: 6px !important;
        line-height: 1.35 !important;
    }
    [class*="st-key-action_plan_doc_"] p,
    [class*="st-key-action_plan_doc_"] li,
    [class*="st-key-action_plan_doc_"] ul,
    [class*="st-key-action_plan_doc_"] ol {
        font-size: 15px !important;
        line-height: 1.55 !important;
        color: #1E293B !important;
    }
    </style>
""", unsafe_allow_html=True)


# ==========================================
# UTILITY: MANAGE VISIBLE JSON FILES (NON-DESTRUCTIVE HIDE/RESTORE)
# ==========================================
def render_inbox_visibility_manager(key_prefix: str, in_sidebar: bool = False):
    """Allows hiding older .vectors.json files from the Hub view while keeping them safely stored on disk."""
    visible_files = list_visible_inbox_packages()
    hidden_files = list_hidden_existing_packages()
    container_target = st.sidebar if in_sidebar else st

    with container_target.expander(
        f"🗂️ Manage Visible JSON Files ({len(visible_files)} visible, {len(hidden_files)} hidden)",
        expanded=False,
    ):
        st.caption(
            "Remove older `.vectors.json` files from the Hub interface without deleting them. "
            "Hidden files remain safely stored on disk inside `hub_data/inbox/` and can be restored anytime."
        )
        if visible_files:
            to_hide = st.multiselect(
                "Select JSON file(s) to hide from view:",
                visible_files,
                key=f"{key_prefix}_ms_hide",
            )
            if st.button(
                "👁️‍🗨️ Hide Selected from View",
                key=f"{key_prefix}_btn_hide",
                disabled=(len(to_hide) == 0),
                width="stretch",
            ):
                hide_inbox_files(to_hide)
                if st.session_state.get("sel_inbox_a") in to_hide:
                    st.session_state["sel_inbox_a"] = "-- Select received package --"
                if st.session_state.get("hub_selected_partner_file") in to_hide:
                    st.session_state.hub_selected_partner_file = None
                log_governance_event(
                    st.session_state.get("hub_login_role", "User"),
                    "INBOX_FILES_HIDDEN",
                    ", ".join(to_hide),
                    "ALLOWED",
                )
                st.rerun()
        else:
            st.info("No visible `.vectors.json` files in inbox.")

        if hidden_files:
            st.markdown("---")
            to_restore = st.multiselect(
                "Hidden JSON file(s) safely kept on disk:",
                hidden_files,
                key=f"{key_prefix}_ms_restore",
            )
            c_res1, c_res2 = st.columns(2)
            with c_res1:
                if st.button(
                    "♻️ Restore Selected",
                    key=f"{key_prefix}_btn_restore_sel",
                    disabled=(len(to_restore) == 0),
                    width="stretch",
                ):
                    restore_inbox_files(to_restore)
                    st.rerun()
            with c_res2:
                if st.button(
                    "♻️ Restore All",
                    key=f"{key_prefix}_btn_restore_all",
                    width="stretch",
                ):
                    restore_inbox_files(hidden_files)
                    st.rerun()


# ==========================================
# UTILITY: PACKAGE PARSING (USED BY PARTNER GATE & WORKSPACE)
# ==========================================
def parse_vector_package_dict(pkg: dict, source_label: str) -> tuple[str, list[dict], dict]:
    """Strictly validates schema + 384-dim mathematical vector integrity and parses a .vectors.json package."""
    is_valid, err_msg = validate_vector_package_schema(pkg, source_label)
    if not is_valid:
        raise ValueError(err_msg)

    nodes_raw = pkg["vector_nodes"]
    comp_name = pkg.get("company_name") or source_label.replace(".vectors.json", "")
    parsed_nodes = []
    for idx, item in enumerate(nodes_raw):
        node_id = str(item.get("node_id", f"NODE_{idx + 1:03d}"))
        has_needs = bool(item.get("has_needs", False))
        has_offers = bool(item.get("has_offers", False))

        concept_arr = validate_single_vector(item["concept_vec"], "concept_vec", node_id, allow_zero=False, expect_zero=False)
        if item.get("needs_vec") is not None:
            needs_arr = validate_single_vector(
                item["needs_vec"], "needs_vec", node_id, allow_zero=not has_needs, expect_zero=not has_needs
            )
        else:
            needs_arr = np.zeros(EXPECTED_VECTOR_DIM, dtype=np.float32)

        if item.get("offers_vec") is not None:
            offers_arr = validate_single_vector(
                item["offers_vec"], "offers_vec", node_id, allow_zero=not has_offers, expect_zero=not has_offers
            )
        else:
            offers_arr = np.zeros(EXPECTED_VECTOR_DIM, dtype=np.float32)

        san_abstract = str(item.get("sanitized_abstract") or "").strip()
        parsed_nodes.append({
            "node_id": node_id,
            "masked_label": item.get("masked_label", f"{comp_name} Protected Initiative #{idx + 1}"),
            "trl": str(item.get("trl", "Not specified")),
            "ipr_status": item.get("ipr_status", "None declared"),
            "start": item.get("start", ""),
            "end": item.get("end", ""),
            "has_needs": has_needs,
            "has_offers": has_offers,
            "has_abstract": bool(san_abstract),
            "sanitized_abstract": san_abstract,
            "sanitizer_method": item.get("sanitizer_method", "Strict Vector-Only (No Text)"),
            "concept_vec": concept_arr,
            "needs_vec": needs_arr,
            "offers_vec": offers_arr,
        })

    is_strict = bool(pkg.get("strict_vector_only", False)) or not any(n["has_abstract"] for n in parsed_nodes)
    meta = {
        "schema": pkg.get("schema", "unknown"),
        "generated_at": pkg.get("generated_at", "Unknown"),
        "dp_noise_sigma": pkg.get("dp_noise_sigma", 0.0),
        "embedding_model": pkg.get("embedding_model", "all-MiniLM-L6-v2"),
        "contacts_included": pkg.get("contacts_included", False),
        "strict_vector_only": is_strict,
    }
    return comp_name, parsed_nodes, meta


def load_package_from_source(inbox_choice: str, uploaded_file, active_role: str) -> tuple[str | None, list[dict], dict | None]:
    """Loads a vector package either from an uploaded .vectors.json file or the HTTP inbox."""
    if uploaded_file is not None:
        if not uploaded_file.name.lower().endswith(".vectors.json"):
            log_governance_event(active_role, "RAW_FILE_UPLOAD_BLOCKED", uploaded_file.name, "BLOCKED")
            st.error(
                f"🚨 **Raw Data Blocked ({uploaded_file.name}):** Black Box Hub only accepts `.vectors.json` packages generated by the Private Data Gateway."
            )
            return None, [], None
        try:
            pkg = json.load(io.BytesIO(uploaded_file.getvalue()))
            return parse_vector_package_dict(pkg, uploaded_file.name)
        except Exception as e:
            log_governance_event(active_role, "INVALID_VECTOR_PAYLOAD_BLOCKED", f"{uploaded_file.name}: {str(e)[:120]}", "BLOCKED")
            st.error(f"🚨 Error validating package: {e}")
            return None, [], None

    if inbox_choice and inbox_choice != "-- Select received package --":
        path = os.path.join(INBOX_DIR, inbox_choice)
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    pkg = json.load(f)
                return parse_vector_package_dict(pkg, inbox_choice)
            except Exception as e:
                st.error(f"Error reading inbox package: {e}")
    return None, [], None


# ==========================================
# STEP 1 GATE: DEMO LOGIN (SETS SHARED HUB PASSWORD & ROLE FIRST)
# ==========================================
def render_hub_login_screen():
    st.markdown("<div class='login-card-header'>🛡️ Black Box Collaboration Hub — Sign In</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='login-card-sub'>Sign in to Black Box Hub first, select your user role, and set the active Hub password. "
        "<strong>The exact password you enter here will be required by every Private Data Gateway before vectors can be pushed to the Black Box Hub.</strong></div>",
        unsafe_allow_html=True,
    )
    with st.form("hub_login_form", border=True):
        username = st.text_input("Username:", placeholder="Enter username")
        password = st.text_input(
            "Black Box Hub Password:",
            type="password",
            placeholder="Set the password required for Hub & Private Data Gateway transfers",
            help="Demo mode: any non-empty password is accepted and enforced as the required password for Private Data Gateway transfers.",
        )
        company = st.text_input(
            "Company Name (Hub perspective):",
            value=st.session_state.hub_company_name,
        )
        default_role_idx = (
            LOGIN_ROLE_OPTIONS.index(st.session_state.hub_login_role)
            if st.session_state.hub_login_role in LOGIN_ROLE_OPTIONS
            else LOGIN_ROLE_OPTIONS.index(DEFAULT_LOGIN_ROLE)
        )
        selected_role = st.selectbox(
            "User Role:",
            LOGIN_ROLE_OPTIONS,
            index=default_role_idx,
            help="Defines your starting governance permissions inside the Black Box Hub.",
        )
        submitted = st.form_submit_button("Sign In & Continue", type="primary", width="stretch")

        if submitted:
            resolved_company = company.strip()
            if not password:
                st.error("Please enter a Black Box Hub password. Private Data Gateways must match this exact password when sending vectors.")
            elif not resolved_company:
                st.error("Please enter your Company Name before signing in.")
            else:
                resolved_user = username.strip() or "Demo User"
                save_hub_auth_password(password, resolved_user, resolved_company, selected_role)
                st.session_state.hub_authenticated = True
                st.session_state.hub_username = resolved_user
                st.session_state.hub_company_name = resolved_company
                st.session_state.resolved_comp_a = resolved_company
                st.session_state.hub_login_role = selected_role
                # Compliance Auditors go straight to the Audit Log; Analysts & Approvers select a partner first
                st.session_state.hub_partner_selected = (selected_role == "Compliance Auditor")
                st.session_state.hub_selected_partner = ""
                st.session_state.hub_selected_partner_file = None
                st.session_state.hub_offline_partner_pkg = None
                st.session_state.deep_query_count = 0
                st.session_state.matrix_manual_query_count = 0
                st.session_state.analysis_results = None
                st.session_state.generated_action_plans = {}
                st.session_state.post_approval_summaries = {}
                log_governance_event(
                    f"{selected_role} ({resolved_user})",
                    "USER_SIGNED_IN",
                    f"Perspective: {resolved_company} (Hub password configured)",
                    "ALLOWED",
                )
                st.rerun()


# ==========================================
# STEP 2 GATE: COLLABORATION PARTNER SELECTION WINDOW
# ==========================================
def render_partner_selection_screen():
    hub_company = st.session_state.hub_company_name
    hub_user = st.session_state.hub_username
    hub_role = st.session_state.hub_login_role

    col_hdr, col_ref = st.columns([3.2, 1.2], vertical_alignment="center")
    with col_hdr:
        st.markdown(
            f"<div class='login-card-header'>🤝 Select Collaboration Partner — {hub_company}</div>",
            unsafe_allow_html=True,
        )
    with col_ref:
        if st.button("🔄 Refresh Partners", key="btn_refresh_partners_gate", width="stretch"):
            st.rerun()

    st.markdown(
        f"<div class='login-card-sub'>Signed in as <strong>{hub_user}</strong> (<em>{hub_role}</em>). "
        f"Select the collaboration partner you want to compare <strong>{hub_company}</strong>'s data against. "
        "The selected partner is locked directly into the comparison workspace and marked as pre-approved for data sharing.</div>",
        unsafe_allow_html=True,
    )

    discovered = discover_inbox_companies(include_hidden=False)
    own_slug = safe_slug(hub_company)
    own_pkg = None
    partner_pkgs = []

    for item in discovered:
        if safe_slug(item["company_name"]) == own_slug or item["filename"] == f"{own_slug}.vectors.json":
            own_pkg = item
        else:
            partner_pkgs.append(item)

    with st.container(border=True):
        if own_pkg:
            st.success(
                f"✅ **{hub_company}'s vector package is ready in the Hub inbox:** `{own_pkg['filename']}` "
                f"({own_pkg['node_count']} node(s)) — it will be pre-selected automatically."
            )
        else:
            st.info(
                f"ℹ️ No visible HTTP vector package found yet for **{hub_company}** in `hub_data/inbox/`. "
                "You can push it from `edge_plugin.py` (using your Black Box Hub password) or upload it offline inside the workspace."
            )

        scope_choice = st.radio(
            "Select Collaboration Scope:",
            [
                "Cross-Company Collaboration (Compare with a partner company)",
                f"Internal Synergy (Compare initiatives within {hub_company})",
            ],
            index=0 if st.session_state.hub_comparison_scope == "Cross-Company" else 1,
        )
        is_internal_choice = scope_choice.startswith("Internal")

        selected_partner_name = ""
        selected_partner_file = None
        uploaded_partner_offline = None

        if not is_internal_choice:
            st.markdown("#### Choose Partner Company")
            offline_option = "-- Upload partner .vectors.json file offline / enter partner name --"
            partner_labels = []
            label_to_pkg = {}

            for pkg in partner_pkgs:
                mode_tag = "Strict Vector-Only" if pkg["strict_vector_only"] else "Pre-Sanitized Abstracts"
                lbl = f"{pkg['company_name']}  ({pkg['filename']} — {pkg['node_count']} node(s), {mode_tag})"
                partner_labels.append(lbl)
                label_to_pkg[lbl] = pkg

            if partner_labels:
                picked_option = st.selectbox(
                    "Available partners in Black Box Hub inbox:",
                    partner_labels + [offline_option],
                    key="partner_gate_select",
                )
                if picked_option == offline_option:
                    uploaded_partner_offline = st.file_uploader(
                        "Upload partner `.vectors.json` file (optional if partner will push via HTTP later):",
                        type=None,
                        accept_multiple_files=False,
                        key="partner_gate_offline_uploader",
                    )
                    selected_partner_name = st.text_input(
                        "Or enter Partner Company Name:",
                        value="",
                        key="partner_gate_custom_input",
                    ).strip()
                else:
                    chosen_pkg = label_to_pkg[picked_option]
                    selected_partner_name = chosen_pkg["company_name"]
                    selected_partner_file = chosen_pkg["filename"]
            else:
                st.warning(
                    "No visible partner company packages have arrived via HTTP yet. "
                    "Upload a partner `.vectors.json` file below or enter the partner company name to wait for their HTTP push."
                )
                uploaded_partner_offline = st.file_uploader(
                    "Upload partner `.vectors.json` file (optional):",
                    type=None,
                    accept_multiple_files=False,
                    key="partner_gate_empty_uploader",
                )
                selected_partner_name = st.text_input(
                    "Or enter Partner Company Name:",
                    value="",
                    key="partner_gate_empty_input",
                ).strip()

        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
        col_back, col_go = st.columns([1.2, 2.8], vertical_alignment="center")
        with col_back:
            if st.button("← Back to Sign In", key="btn_partner_back_login", width="stretch"):
                st.session_state.hub_authenticated = False
                st.session_state.hub_partner_selected = False
                st.rerun()
        with col_go:
            proceed_clicked = st.button(
                "Continue to Comparison Workspace →",
                type="primary",
                key="btn_partner_continue",
                width="stretch",
            )

        if proceed_clicked:
            if is_internal_choice:
                st.session_state.hub_comparison_scope = "Internal Synergy"
                st.session_state.hub_selected_partner = hub_company
                st.session_state.hub_selected_partner_file = None
                st.session_state.hub_offline_partner_pkg = None
                st.session_state.resolved_comp_a = hub_company
                st.session_state.resolved_comp_b = hub_company
                st.session_state.analysis_results = None
                st.session_state.generated_action_plans = {}
                st.session_state.post_approval_summaries = {}
                st.session_state["sel_inbox_a"] = own_pkg["filename"] if own_pkg else "-- Select received package --"
                st.session_state.hub_partner_selected = True
                log_governance_event(
                    f"{hub_role} ({hub_user})",
                    "PARTNER_SELECTED",
                    f"{hub_company} <-> Internal Synergy",
                    "ALLOWED",
                )
                st.rerun()
            else:
                offline_pkg_dict = None
                if uploaded_partner_offline is not None:
                    if not uploaded_partner_offline.name.lower().endswith(".vectors.json"):
                        log_governance_event(hub_role, "RAW_FILE_UPLOAD_BLOCKED", uploaded_partner_offline.name, "BLOCKED")
                        st.error(
                            f"🚨 **Raw Data Blocked ({uploaded_partner_offline.name}):** Only `.vectors.json` packages generated by the Private Data Gateway are accepted."
                        )
                        return
                    try:
                        raw_pkg = json.load(io.BytesIO(uploaded_partner_offline.getvalue()))
                        parsed_name, _, _ = parse_vector_package_dict(raw_pkg, uploaded_partner_offline.name)
                        offline_pkg_dict = {"pkg": raw_pkg, "source_label": uploaded_partner_offline.name}
                        selected_partner_name = selected_partner_name or parsed_name
                    except Exception as e:
                        st.error(f"Error reading partner package: {e}")
                        return

                if not selected_partner_name:
                    st.error("Please select a partner from the inbox, upload a partner `.vectors.json` file, or enter a partner company name.")
                else:
                    st.session_state.hub_comparison_scope = "Cross-Company"
                    st.session_state.hub_selected_partner = selected_partner_name
                    st.session_state.hub_selected_partner_file = selected_partner_file
                    st.session_state.hub_offline_partner_pkg = offline_pkg_dict
                    st.session_state.resolved_comp_a = hub_company
                    st.session_state.resolved_comp_b = selected_partner_name
                    st.session_state.analysis_results = None
                    st.session_state.generated_action_plans = {}
                    st.session_state.post_approval_summaries = {}
                    st.session_state["sel_inbox_a"] = own_pkg["filename"] if own_pkg else "-- Select received package --"
                    st.session_state.hub_partner_selected = True
                    log_governance_event(
                        f"{hub_role} ({hub_user})",
                        "PARTNER_SELECTED",
                        f"{hub_company} <-> {selected_partner_name} (Pre-Approved)",
                        "ALLOWED",
                    )
                    st.rerun()

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    render_inbox_visibility_manager(key_prefix="partner_gate", in_sidebar=False)


if not st.session_state.hub_authenticated:
    render_hub_login_screen()
    st.stop()

if not st.session_state.hub_partner_selected and st.session_state.hub_login_role != "Compliance Auditor":
    render_partner_selection_screen()
    st.stop()


# ==========================================
# LOCAL MODELS (EMBEDDER FOR QUERIES + CROSS-ENCODER + OLLAMA HTTP)
# ==========================================
@st.cache_resource
def load_query_embedder():
    try:
        return SentenceTransformer("all-MiniLM-L6-v2", device="cpu", local_files_only=True)
    except Exception:
        return SentenceTransformer("all-MiniLM-L6-v2", device="cpu")


@st.cache_resource
def load_cross_encoder():
    try:
        return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", local_files_only=True)
    except Exception:
        return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def ollama_complete(prompt: str, ollama_url: str = DEFAULT_OLLAMA_URL, timeout: float = 60.0) -> str:
    url = f"{ollama_url.rstrip('/')}/api/generate"
    payload = json.dumps({
        "model": LLM_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1},
    }).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data.get("response", "").strip()


def ollama_stream(prompt: str, fallback_body: str, ollama_url: str = DEFAULT_OLLAMA_URL):
    """Streams tokens from the local Ollama REST API (qwen2.5:3b) with deterministic fallback."""
    url = f"{ollama_url.rstrip('/')}/api/generate"
    payload = json.dumps({
        "model": LLM_MODEL,
        "prompt": prompt,
        "stream": True,
        "options": {"temperature": 0.1},
    }).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=90.0) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if not line:
                    continue
                chunk = json.loads(line)
                token = chunk.get("response", "")
                if token:
                    yield token
                if chunk.get("done", False):
                    break
    except Exception:
        yield fallback_body


@st.cache_resource
def load_theme_embeddings() -> tuple[list[str], np.ndarray]:
    """Computes normalized 384-dim embeddings for the public neutral theme taxonomy."""
    embedder = load_query_embedder()
    labels = [item[0] for item in NEUTRAL_THEME_TAXONOMY]
    descriptions = [item[1] for item in NEUTRAL_THEME_TAXONOMY]
    vecs = np.asarray(embedder.encode(descriptions), dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return labels, vecs / norms


def extract_shared_neutral_themes(
    vec_a: np.ndarray,
    vec_b: np.ndarray,
    top_k: int = 4,
    min_sim: float = 0.22,
) -> list[str]:
    """
    Identifies high-level public themes that align with BOTH 384-dim vectors simultaneously.
    Works in Strict Vector-Only mode with zero raw text leaving the company's environment.
    """
    try:
        labels, theme_vecs = load_theme_embeddings()
        va = np.asarray(vec_a, dtype=np.float32).reshape(1, -1)
        vb = np.asarray(vec_b, dtype=np.float32).reshape(1, -1)
        na = float(np.linalg.norm(va))
        nb = float(np.linalg.norm(vb))
        if na <= 1e-6 or nb <= 1e-6:
            return []
        sims_a = cosine_similarity(va / na, theme_vecs)[0]
        sims_b = cosine_similarity(vb / nb, theme_vecs)[0]

        scored = []
        for idx, lbl in enumerate(labels):
            sa = float(sims_a[idx])
            sb = float(sims_b[idx])
            if sa >= min_sim and sb >= min_sim:
                scored.append((min(sa, sb), 0.5 * (sa + sb), lbl))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [item[2] for item in scored[:top_k]]
    except Exception:
        return []


def load_own_vault_names(company_name: str) -> dict[str, str]:
    """
    Reads real project/document names strictly from the signed-in company's own local vault
    so analysis results show the user's own document names while partner nodes remain masked.
    """
    if not company_name:
        return {}
    vault_path = os.path.join(LOCAL_VAULT_DIR, f"vault_{safe_slug(company_name)}.json")
    if not os.path.exists(vault_path):
        return {}
    try:
        with open(vault_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        mapping = {}
        for nid, info in (data.get("nodes") or {}).items():
            if not isinstance(info, dict):
                continue
            real_name = str(info.get("real_name") or "").strip()
            source_file = str(info.get("source_file") or "").strip()
            display_name = real_name or source_file
            if display_name:
                mapping[str(nid)] = display_name
        return mapping
    except Exception:
        return {}


def parse_trl_numeric(trl_val) -> float | None:
    """Extracts a numeric TRL value (e.g. '5', 'TRL 4-5' -> 4.5) or returns None."""
    if not is_meaningful_field(trl_val):
        return None
    nums = re.findall(r"\d+(?:\.\d+)?", str(trl_val))
    if not nums:
        return None
    vals = [float(n) for n in nums[:2] if 1.0 <= float(n) <= 9.0]
    if not vals:
        return None
    return sum(vals) / len(vals)


def interpret_trl_compatibility(trl_a, trl_b) -> str | None:
    """Returns a concise plain-language TRL compatibility note when both TRLs are known."""
    na = parse_trl_numeric(trl_a)
    nb = parse_trl_numeric(trl_b)
    if na is None or nb is None:
        return None
    diff = abs(na - nb)
    if diff <= 1.0:
        return "Peer maturity — strong fit for joint co-development"
    if diff <= 3.0:
        return "Complementary maturity — R&D meets validation/piloting"
    return "Bridge opportunity — early research meets deployment partner"


def determine_match_type(
    c_score: float,
    a_needs_b: float,
    b_needs_a: float,
    is_manual: bool = False,
) -> tuple[str, str]:
    """Computes a plain-language match type label and short explanation from vector scores."""
    if is_manual:
        if a_needs_b >= 0.30:
            return "🎯 Your Need → Partner's Offer", "Your search need aligns directly with capabilities the partner offers."
        return "🧭 Shared R&D Domain", "Your search objective aligns with the partner's R&D domain."

    if a_needs_b >= 0.30 and b_needs_a >= 0.30:
        return "🔄 Mutual Exchange", "Both initiatives complement each other's declared needs and offers."
    if a_needs_b >= 0.30 and a_needs_b >= b_needs_a:
        return "🎯 Your Need → Partner's Offer", "Your initiative needs capabilities that the partner offers."
    if b_needs_a >= 0.30:
        return "💡 Partner's Need → Your Offer", "The partner needs capabilities that your initiative offers."
    return "🧭 Shared R&D Domain", "Strong thematic alignment — potential for joint research and co-development."


def build_post_approval_synthesis(
    comp_a_name: str,
    comp_b_name: str,
    label_a: str,
    label_b: str,
    context_details: dict,
    is_internal: bool,
    ollama_url: str,
) -> str:
    """
    Generates a concise 3-4 sentence plain-language summary explaining WHY a Deep Discovery match works,
    triggered strictly AFTER mutual consent approval (Progressive Disclosure).
    """
    target_org = comp_a_name if is_internal else comp_b_name
    abstract_a = str(context_details.get("abstract_a") or "").strip()
    abstract_b = str(context_details.get("abstract_b") or "").strip()
    trl_a = context_details.get("trl_a", "")
    trl_b = context_details.get("trl_b", "")
    match_type_lbl = context_details.get("match_type_label", "")
    themes = context_details.get("shared_themes") or []
    score_pct = context_details.get("score_pct")

    trl_note = interpret_trl_compatibility(trl_a, trl_b) or ""
    themes_str = ", ".join(themes) if themes else "Not specified"

    prompt = f"""You are a neutral Black Box R&D Synergy Mediator.
Both parties have approved mutual consent for this Deep Discovery match. Write a clear, concise 3-4 sentence plain-language summary explaining WHY this match works so stakeholders immediately understand the collaboration value.

Rules:
- Explain what need meets what capability/offer, comment briefly on TRL compatibility if provided, and suggest the most valuable focus for a first scoping call.
- Do NOT invent metrics, patent numbers, or facts not present below. Keep the tone clear and executive-ready.

[{comp_a_name} — {label_a}]
TRL: {trl_a if is_meaningful_field(trl_a) else 'Unknown'}
Sanitized Abstract: {abstract_a}

[{target_org} — {label_b}]
TRL: {trl_b if is_meaningful_field(trl_b) else 'Unknown'}
Sanitized Abstract: {abstract_b}

Match Type: {match_type_lbl}
Shared Neutral Themes: {themes_str}
TRL Assessment: {trl_note or 'Not applicable'}"""

    try:
        resp_text = ollama_complete(prompt, ollama_url=ollama_url)
        if resp_text:
            return resp_text
    except Exception:
        pass

    parts = []
    if score_pct is not None:
        parts.append(
            f"Verified Deep Discovery alignment ({score_pct:.1f}% hybrid confidence) between **{label_a}** ({comp_a_name}) and **{label_b}** ({target_org})."
        )
    else:
        parts.append(f"Verified Deep Discovery alignment between **{label_a}** ({comp_a_name}) and **{label_b}** ({target_org}).")
    if themes:
        parts.append(f"Shared focus areas identified from semantic vectors: {', '.join(themes)}.")
    if trl_note:
        parts.append(f"Maturity fit: {trl_note} (TRL {trl_a} vs. TRL {trl_b}).")
    if abstract_b:
        parts.append(f"Partner capability overview: {abstract_b}")
    return " ".join(parts)


def make_keyed_container(container_key: str):
    """Creates a Streamlit container with a CSS key (gracefully falls back if older Streamlit lacks key arg)."""
    try:
        return st.container(key=container_key)
    except TypeError:
        return st.container()


# ==========================================
# UTILITY FUNCTIONS
# ==========================================
def sigmoid_score(raw_score: float) -> float:
    clamped = max(-20.0, min(20.0, float(raw_score)))
    return 1.0 / (1.0 + math.exp(-clamped))


def is_meaningful_field(val) -> bool:
    empty_tokens = {"", "none", "not specified", "n/a", "none declared"}
    if isinstance(val, list):
        return any(str(item).strip().lower() not in empty_tokens for item in val)
    if val is None:
        return False
    return str(val).strip().lower() not in empty_tokens


def format_vector_preview(vec) -> str:
    arr = np.asarray(vec).flatten()
    first_vals = ", ".join(f"{x:.5f}" for x in arr[:6])
    last_vals = ", ".join(f"{x:.5f}" for x in arr[-4:])
    return f"[{first_vals},  ... ({len(arr)}-dim vector) ... ,  {last_vals}]"


def calculate_overlap(start_a: str, end_a: str, start_b: str, end_b: str):
    try:
        start_dt_a, end_dt_a = datetime.strptime(start_a, "%Y-%m"), datetime.strptime(end_a, "%Y-%m")
        start_dt_b, end_dt_b = datetime.strptime(start_b, "%Y-%m"), datetime.strptime(end_b, "%Y-%m")
        overlap_start, overlap_end = max(start_dt_a, start_dt_b), min(end_dt_a, end_dt_b)
        if overlap_start <= overlap_end:
            months = (overlap_end.year - overlap_start.year) * 12 + (overlap_end.month - overlap_start.month) + 1
            return f"{overlap_start.strftime('%Y-%m')} to {overlap_end.strftime('%Y-%m')} ({months} months)"
        return None
    except Exception:
        return None


def get_released_contact_for_node(node_id: str) -> dict | None:
    """Checks both session offline token uploads and HTTP-pushed releases from Private Data Gateway vaults."""
    if node_id in st.session_state.manual_releases:
        return st.session_state.manual_releases[node_id]
    release_path = os.path.join(RELEASES_DIR, f"release_{safe_slug(node_id)}.json")
    if os.path.exists(release_path):
        try:
            with open(release_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return None



def resolve_selected_partner_package(selected_partner: str, active_role: str) -> tuple[str, list[dict], dict | None]:
    """
    Loads the vector package strictly for the partner company chosen at login without allowing partner redefinition.
    Checks: (1) offline package uploaded at partner selection, (2) selected inbox filename, (3) auto-matched visible inbox file.
    """
    offline_entry = st.session_state.get("hub_offline_partner_pkg")
    if offline_entry is not None:
        try:
            comp_name, nodes, meta = parse_vector_package_dict(offline_entry["pkg"], offline_entry["source_label"])
            return selected_partner or comp_name, nodes, meta
        except Exception as e:
            st.error(f"Error reading pre-loaded partner package: {e}")
            return selected_partner, [], None

    partner_file = st.session_state.get("hub_selected_partner_file")
    visible_files = set(list_visible_inbox_packages())
    if partner_file and partner_file in visible_files:
        path = os.path.join(INBOX_DIR, partner_file)
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    pkg = json.load(f)
                comp_name, nodes, meta = parse_vector_package_dict(pkg, partner_file)
                return selected_partner or comp_name, nodes, meta
            except Exception as e:
                st.error(f"Error reading partner package: {e}")
                return selected_partner, [], None

    # Auto-detect if the selected partner pushed their package via HTTP after partner selection
    target_slug = safe_slug(selected_partner)
    for item in discover_inbox_companies(include_hidden=False):
        if safe_slug(item["company_name"]) == target_slug or item["filename"] == f"{target_slug}.vectors.json":
            st.session_state.hub_selected_partner_file = item["filename"]
            path = os.path.join(INBOX_DIR, item["filename"])
            try:
                with open(path, "r", encoding="utf-8") as f:
                    pkg = json.load(f)
                comp_name, nodes, meta = parse_vector_package_dict(pkg, item["filename"])
                return selected_partner or comp_name, nodes, meta
            except Exception:
                pass

    return selected_partner, [], None


# ==========================================
# COLLABORATION ACTION PLAN & CONFIDENTIALITY COMMITMENT
# ==========================================
def build_confidentiality_commitment_block(comp_a_name: str, comp_b_name: str, is_internal: bool) -> str:
    """Professionally worded closing commitment appended to every generated Collaboration Action Plan."""
    if is_internal:
        return (
            "\n\n## 5. Internal Confidentiality & Fair-Dealing Commitment\n"
            f"By proceeding with this internal collaboration process within **{comp_a_name}**, both participating teams "
            "expressly commit to safeguarding all proprietary technical information, trade secrets, and restricted project "
            "data exchanged during scoping and pilot activities. Neither team shall disclose confidential findings outside "
            "authorized internal channels nor use the other unit's proprietary know-how in an unauthorized or unfair manner "
            "beyond the mutually agreed scope of this initiative.\n"
        )
    return (
        "\n\n## 5. Mutual Confidentiality & Fair-Dealing Commitment\n"
        f"By proceeding with this collaboration process, both **{comp_a_name}** and **{comp_b_name}** expressly commit "
        "to upholding strict mutual confidentiality with respect to all proprietary information, trade secrets, technical "
        "know-how, and commercial insights shared during discussions and evaluations. Neither party shall disclose the "
        "other party's confidential information to any unauthorized third party, nor shall either party seek to "
        "misappropriate, reverse-engineer, or derive any unfair competitive or commercial advantage from the other "
        "party's proprietary knowledge outside the mutually agreed scope of this collaboration.\n"
    )


def build_action_plan_prompt_and_fallback(
    comp_a_name: str,
    comp_b_name: str,
    label_a: str,
    label_b: str,
    contact_a: str,
    contact_b: str,
    context_details: dict,
    is_internal: bool,
) -> tuple[str, str]:
    """Builds the LLM prompt and rich deterministic fallback for the Collaboration Action Plan (replaces NDA)."""
    today_str = datetime.now().strftime("%Y-%m-%d")
    trl_a = context_details.get("trl_a", "Not specified")
    trl_b = context_details.get("trl_b", "Not specified")
    ipr_a = context_details.get("ipr_a", "None declared")
    ipr_b = context_details.get("ipr_b", "None declared")
    synergy_summary = context_details.get("summary", "Verified vector alignment via Black Box Hub.")

    valid_a = is_meaningful_field(contact_a) and "Pending Plug-In" not in contact_a
    valid_b = is_meaningful_field(contact_b) and "Pending Plug-In" not in contact_b

    if valid_a and valid_b:
        workshop_parties = f"{contact_a} ({comp_a_name}) and {contact_b} ({comp_b_name if not is_internal else comp_a_name})"
        lead_a_str = f" (Lead: {contact_a})"
        lead_b_str = f" (Lead: {contact_b})"
    elif valid_a:
        workshop_parties = f"{contact_a} ({comp_a_name}) and the designated lead from {comp_b_name}"
        lead_a_str = f" (Lead: {contact_a})"
        lead_b_str = ""
    elif valid_b:
        workshop_parties = f"the designated lead from {comp_a_name} and {contact_b} ({comp_b_name})"
        lead_a_str = ""
        lead_b_str = f" (Lead: {contact_b})"
    else:
        workshop_parties = f"designated R&D leads from {comp_a_name} and {comp_b_name}"
        lead_a_str = ""
        lead_b_str = ""

    plan_title = "Internal R&D Collaboration Action Plan" if is_internal else "Joint R&D Collaboration Action Plan"

    prompt = f"""You are a senior R&D program director and innovation collaboration strategist.
Draft a thorough, practical, and professionally structured **{plan_title}** in Markdown format.
Do NOT draft a legal NDA contract — focus on concrete next steps, phased execution milestones, governance checkpoints, and technical validation activities.

Date: {today_str}
Party A: {comp_a_name} — {label_a}{lead_a_str} (TRL: {trl_a}, Background IPR: {ipr_a})
Party B: {comp_b_name if not is_internal else comp_a_name} — {label_b}{lead_b_str} (TRL: {trl_b}, Background IPR: {ipr_b})
Verified Synergy Basis: {synergy_summary}
Primary Workshop Leads: {workshop_parties}

Write ONLY sections 1 to 4 (do NOT write section 5, as the Mutual Confidentiality & Fair-Dealing Commitment will be appended automatically):
1. Collaboration Overview & Strategic Synergy Basis (summarize parties, designated leads, TRL compatibility, and existing Background IPR boundaries)
2. Phase 1 (Days 1–14): Technical Scoping & Alignment Workshop (concrete meeting agenda, interface & architecture review, TRL gap analysis, and initial success criteria)
3. Phase 2 (Days 15–45): Joint Feasibility Study & Proof-of-Concept (PoC) Design (shared technical workstreams, test environment & data requirements, resource allocation, and key technical risk mitigations)
4. Phase 3 (Days 46–90): Pilot Execution, Deliverables & Decision Gate (measurable KPIs, bi-weekly steering cadence, IP boundary review, and Go/No-Go gate toward a formal joint development project)"""

    fallback = f"""# {plan_title}
**Date:** {today_str}  

## 1. Collaboration Overview & Strategic Synergy Basis
- **Initiative A ({comp_a_name}):** *{label_a}*{lead_a_str} — TRL: **{trl_a}** | Background IPR: {ipr_a}
- **Initiative B ({comp_b_name if not is_internal else comp_a_name}):** *{label_b}*{lead_b_str} — TRL: **{trl_b}** | Background IPR: {ipr_b}
- **Verified Alignment Context:** {synergy_summary}
- **Strategic Objective:** Translate the verified zero-raw-data synergy signal into a structured 90-day technical validation and pilot roadmap while keeping both organizations' pre-existing Background IPR strictly separated.

## 2. Phase 1 (Days 1–14): Technical Scoping & Alignment Workshop
- **Kick-Off Participants:** {workshop_parties}, supported by domain specialists and IP/governance liaisons.
- **Workshop Agenda:**
  1. Confirm mutual technical problem statement, complementary capabilities, and target operational use case.
  2. Perform a **TRL compatibility & integration review** (aligning TRL {trl_a} and TRL {trl_b}) to identify interface dependencies, standards, and regulatory requirements.
  3. Define exact scope boundaries specifying which technical parameters may be exchanged during feasibility testing and which proprietary components remain black-boxed.
- **Phase 1 Deliverable:** Signed-off *Technical Scoping Brief* defining target performance metrics, roles, and Phase 2 test parameters.

## 3. Phase 2 (Days 15–45): Joint Feasibility Study & Proof-of-Concept (PoC) Design
- **Workstream A — Interface & Architecture Validation:** Design minimal-exposure integration specifications between both parties' systems or datasets.
- **Workstream B — Testbed & Resource Allocation:** Confirm laboratory facilities, simulation environments, engineering hours, and test material responsibilities across both teams.
- **Workstream C — Risk & Compliance Assessment:** Identify critical technical bottlenecks, safety/certification constraints, and data-governance requirements ahead of pilot execution.
- **Phase 2 Deliverable:** *Joint Feasibility Report & PoC Implementation Plan* including bill of activities, resource budget, and validation protocol.

## 4. Phase 3 (Days 46–90): Pilot Execution, Deliverables & Decision Gate
- **Controlled Pilot Execution:** Execute the agreed proof-of-concept using pre-defined test cases and evaluate outputs against quantitative KPIs (performance gain, reliability, scalability, and cost impact).
- **Governance & Review Cadence:** Hold bi-weekly technical syncs between project leads and a mid-pilot executive checkpoint at Day 65.
- **IP Boundary & Commercialization Review:** Clearly document any newly co-created foreground concepts separately from each party's Background IPR.
- **Day 90 Go/No-Go Decision Gate:** Executive sponsors review pilot results to decide whether to transition into a formal long-term Joint R&D Agreement, commercial licensing arrangement, or joint funding application."""
    return prompt, fallback


@fragment_decorator
def render_consent_gatekeeper(
    match_uid: str,
    node_id_a: str,
    node_id_b: str,
    label_a: str,
    label_b: str,
    is_internal: bool,
    role_a: str,
    comp_a_name: str,
    comp_b_name: str,
    context_details: dict,
    ollama_url: str,
):
    """
    Consent Gatekeeper with Partner Pre-Approved by default (since partner was selected after login)
    + Progressive Disclosure Deep Discovery Summary + Private Data Gateway Contact Release
    + Streaming Collaboration Action Plan (styled with uniform 2-size typography).
    """
    role_approver_a = f"Deal Approver ({comp_a_name})"

    target_org_display = comp_a_name if is_internal else comp_b_name
    abstract_a = str(context_details.get("abstract_a") or "").strip()
    abstract_b = str(context_details.get("abstract_b") or "").strip()

    with st.container(border=True):
        st.markdown("#### 🔐 Mutual Consent Gatekeeper & Next-Steps Action Plan")
        is_unlocked = False

        if is_internal:
            key_int = f"optin_int_{match_uid}"
            log_flag_int = f"logged_{key_int}"
            if key_int not in st.session_state:
                st.session_state[key_int] = False

            can_sign_int = role_a == role_approver_a
            signed_int = st.checkbox(
                f"{comp_a_name} Internal Executive Approval",
                value=st.session_state[key_int],
                disabled=not can_sign_int,
                key=f"chk_{key_int}",
            )
            st.session_state[key_int] = signed_int
            if signed_int and not st.session_state.get(log_flag_int, False):
                log_governance_event(role_a, "INTERNAL_CONTACT_UNLOCKED", f"{node_id_a} <-> {node_id_b}", "AUTHORIZED")
                st.session_state[log_flag_int] = True
            elif not signed_int:
                st.session_state[log_flag_int] = False

            if signed_int:
                is_unlocked = True
            else:
                st.info(f"🔒 **Identities Masked:** Sign out and sign in as **Deal Approver** ({comp_a_name}) to authorize internal contact release.")
        else:
            key_a = f"optin_a_{match_uid}"
            key_b = f"optin_b_{match_uid}"
            log_flag_a = f"logged_{key_a}"
            log_flag_both = f"logged_both_{match_uid}"

            if key_a not in st.session_state:
                st.session_state[key_a] = False
            # Partner company is pre-approved by default because it was selected right after sign-in
            if key_b not in st.session_state:
                st.session_state[key_b] = True

            col_opt_a, col_opt_b = st.columns(2)
            with col_opt_a:
                can_sign_a = role_a == role_approver_a
                signed_a = st.checkbox(
                    f"{comp_a_name} Executive Approval",
                    value=st.session_state[key_a],
                    disabled=not can_sign_a,
                    key=f"chk_{key_a}",
                )
                st.session_state[key_a] = signed_a
                if signed_a and not st.session_state.get(log_flag_a, False):
                    log_governance_event(role_a, "OPT_IN_SIGNED_A", node_id_a, "AUTHORIZED")
                    st.session_state[log_flag_a] = True
                elif not signed_a:
                    st.session_state[log_flag_a] = False

            with col_opt_b:
                signed_b = st.checkbox(
                    f"{comp_b_name} Data-Sharing Approval (Pre-Approved)",
                    value=st.session_state[key_b],
                    disabled=True,
                    key=f"chk_{key_b}",
                    help=f"{comp_b_name} is shown as pre-approved for data sharing based on partner selection.",
                )
                st.session_state[key_b] = signed_b

            if signed_a and signed_b:
                is_unlocked = True
                if not st.session_state.get(log_flag_both, False):
                    log_governance_event("Neutral Operator", "MUTUAL_CONTACT_UNLOCKED", f"{node_id_a} <-> {node_id_b}", "AUTHORIZED")
                    st.session_state[log_flag_both] = True
            else:
                st.session_state[log_flag_both] = False
                if not can_sign_a:
                    st.info(
                        f"⏳ **{comp_b_name} has already pre-approved data sharing.** "
                        f"Sign out and sign in as **Deal Approver** ({comp_a_name}) to check **{comp_a_name} Executive Approval** above, unlock contacts, and generate the Collaboration Action Plan."
                    )
                else:
                    st.info(
                        f"⏳ **{comp_b_name} has already pre-approved data sharing.** "
                        f"Check **{comp_a_name} Executive Approval** above to unlock details and generate the Collaboration Action Plan."
                    )

        # ONCE APPROVED: PROGRESSIVE DISCLOSURE SUMMARY (DEEP DISCOVERY) + VAULT CONTACTS + ACTION PLAN
        if is_unlocked:
            release_a = (
                get_released_contact_for_node(node_id_a)
                if node_id_a != "MANUAL_QUERY"
                else {"real_name": "Manual Search Query", "contact": f"Query Initiator ({comp_a_name})", "ipr": []}
            )
            release_b = get_released_contact_for_node(node_id_b)

            resolved_name_a = release_a["real_name"] if release_a else label_a
            resolved_name_b = release_b["real_name"] if release_b else label_b
            resolved_contact_a = release_a["contact"] if release_a else f"Pending Gateway Release (Node ID: {node_id_a})"
            resolved_contact_b = release_b["contact"] if release_b else f"Pending Gateway Release (Node ID: {node_id_b})"
            resolved_ipr_a = ", ".join(release_a.get("ipr", [])) if (release_a and release_a.get("ipr")) else context_details.get("ipr_a", "None declared")
            resolved_ipr_b = ", ".join(release_b.get("ipr", [])) if (release_b and release_b.get("ipr")) else context_details.get("ipr_b", "None declared")

            # Strict Mutual Disclosure: generate plain-language synthesis and allow viewing sanitized abstracts
            # ONLY when BOTH organizations exported sanitized abstracts from the Private Data Gateway AND approved mutual consent
            resolved_summary = context_details.get("summary", "")
            both_abstracts_ready = bool(abstract_a and abstract_b)
            if both_abstracts_ready:
                if match_uid not in st.session_state.post_approval_summaries:
                    with st.spinner(f"Generating mutual synergy explanation ({LLM_MODEL})..."):
                        st.session_state.post_approval_summaries[match_uid] = build_post_approval_synthesis(
                            comp_a_name=comp_a_name,
                            comp_b_name=comp_b_name,
                            label_a=resolved_name_a,
                            label_b=resolved_name_b,
                            context_details=context_details,
                            is_internal=is_internal,
                            ollama_url=ollama_url,
                        )
                resolved_summary = st.session_state.post_approval_summaries[match_uid]
                st.markdown(
                    f"<div class='ai-summary-box'>"
                    f"<strong>🤖 Why This Match Works — Mutual Synergy Summary ({LLM_MODEL})</strong><br>"
                    f"{html.escape(resolved_summary)}"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                with st.expander("📄 View Sanitized Abstracts (Both Parties Approved)", expanded=False):
                    st.markdown(f"**{comp_a_name} (`{node_id_a}`):** {abstract_a}")
                    st.markdown(f"**{target_org_display} (`{node_id_b}`):** {abstract_b}")
            elif bool(abstract_a) ^ bool(abstract_b):
                st.info(
                    "🔒 **Sanitized Abstracts Remain Hidden:** Neither company can view sanitized abstracts "
                    "unless **both** organizations chose to export sanitized abstracts in their Private Data Gateway."
                )

            st.success(
                f"🔓 **Mutual Data-Sharing Consent Verified!**\n\n"
                f"👤 **{comp_a_name} ({resolved_name_a} | `{node_id_a}`):** {resolved_contact_a}\n\n"
                f"👤 **{comp_b_name if not is_internal else comp_a_name} ({resolved_name_b} | `{node_id_b}`):** {resolved_contact_b}"
            )

            if (release_a is None) or (release_b is None):
                st.caption(
                    f"💡 **Zero-Raw-Data Security:** Because the Black Box does not pre-store contacts, release nodes `{node_id_a}` / `{node_id_b}` "
                    "from Step 3 of the Private Data Gateway (via authenticated HTTP and click 'Check HTTP Releases' below) OR upload an offline release key (.json)."
                )
                col_refresh, col_token = st.columns([1.4, 2], vertical_alignment="center")
                with col_refresh:
                    if st.button("🔄 Check HTTP Releases", key=f"chk_rel_{match_uid}", width="stretch"):
                        st.rerun()
                with col_token:
                    token_files = st.file_uploader(
                        "Upload offline release key (release_*.json):",
                        type=["json"],
                        accept_multiple_files=True,
                        key=f"tok_up_{match_uid}",
                        label_visibility="collapsed",
                    )
                    if token_files:
                        loaded_new_tok = False
                        for token_file in token_files:
                            raw_tok = token_file.getvalue()
                            tok_sig = f"{match_uid}:{token_file.name}:{hashlib.sha256(raw_tok).hexdigest()[:12]}"
                            if tok_sig in st.session_state.loaded_release_file_sigs:
                                continue
                            try:
                                token_data = json.load(io.BytesIO(raw_tok))
                                if token_data.get("schema") == "blackbox_contact_release_v1" and token_data.get("node_id"):
                                    st.session_state.manual_releases[token_data["node_id"]] = token_data
                                    st.session_state.loaded_release_file_sigs.add(tok_sig)
                                    log_governance_event(role_a, "OFFLINE_CONTACT_TOKEN_LOADED", token_data["node_id"], "AUTHORIZED")
                                    loaded_new_tok = True
                            except Exception as e:
                                st.error(f"Invalid release key: {e}")
                        if loaded_new_tok:
                            st.rerun()

            st.markdown("---")
            btn_label = "📋 Generate Internal Collaboration Action Plan" if is_internal else "📋 Generate Collaboration Action Plan"
            if st.button(btn_label, key=f"gen_plan_{match_uid}", width="stretch"):
                updated_ctx = dict(context_details)
                updated_ctx["ipr_a"] = resolved_ipr_a
                updated_ctx["ipr_b"] = resolved_ipr_b
                if resolved_summary:
                    updated_ctx["summary"] = resolved_summary
                prompt, fallback_body = build_action_plan_prompt_and_fallback(
                    comp_a_name=comp_a_name,
                    comp_b_name=comp_b_name,
                    label_a=resolved_name_a,
                    label_b=resolved_name_b,
                    contact_a=resolved_contact_a,
                    contact_b=resolved_contact_b,
                    context_details=updated_ctx,
                    is_internal=is_internal,
                )
                commitment_block = build_confidentiality_commitment_block(comp_a_name, comp_b_name, is_internal)

                with st.expander("📋 Preview Generated Collaboration Action Plan", expanded=True):
                    with make_keyed_container(f"action_plan_doc_{match_uid}_fresh"):
                        streamed_body = st.write_stream(ollama_stream(prompt, fallback_body, ollama_url))
                        cleaned_body = re.split(
                            r"\n##\s*5\.\s*(?:Mutual|Internal)?\s*Confidentiality",
                            str(streamed_body),
                            flags=re.IGNORECASE,
                        )[0].strip()
                        st.markdown(commitment_block)
                    full_doc = cleaned_body + commitment_block
                    st.session_state.generated_action_plans[match_uid] = full_doc
                    log_governance_event(role_a, "ACTION_PLAN_GENERATED", f"{node_id_a} <-> {node_id_b}", "AUTHORIZED")

                    file_prefix = (
                        f"Internal_Action_Plan_{safe_slug(comp_a_name)}"
                        if is_internal
                        else f"Collaboration_Action_Plan_{safe_slug(comp_a_name)}_{safe_slug(comp_b_name)}"
                    )
                    st.download_button(
                        label="📥 Download Collaboration Action Plan (.md)",
                        data=full_doc.encode("utf-8"),
                        file_name=f"{file_prefix}_{datetime.now().strftime('%Y%m%d')}.md",
                        mime="text/markdown",
                        key=f"dl_plan_{match_uid}_fresh",
                        width="stretch",
                    )
            elif match_uid in st.session_state.generated_action_plans:
                plan_md = st.session_state.generated_action_plans[match_uid]
                with st.expander("📋 Preview Generated Collaboration Action Plan", expanded=True):
                    with make_keyed_container(f"action_plan_doc_{match_uid}"):
                        st.markdown(plan_md)
                    file_prefix = (
                        f"Internal_Action_Plan_{safe_slug(comp_a_name)}"
                        if is_internal
                        else f"Collaboration_Action_Plan_{safe_slug(comp_a_name)}_{safe_slug(comp_b_name)}"
                    )
                    st.download_button(
                        label="📥 Download Collaboration Action Plan (.md)",
                        data=plan_md.encode("utf-8"),
                        file_name=f"{file_prefix}_{datetime.now().strftime('%Y%m%d')}.md",
                        mime="text/markdown",
                        key=f"dl_plan_{match_uid}",
                        width="stretch",
                    )


# ==========================================
# SIDEBAR NAVIGATION & GOVERNANCE
# ==========================================
hub_company = st.session_state.hub_company_name
selected_partner = st.session_state.hub_selected_partner
selected_scope = st.session_state.hub_comparison_scope
display_comp_a = st.session_state.get("resolved_comp_a", hub_company)

# User role is strictly locked to the role chosen at sign-in
if st.session_state.hub_login_role == "Deal Approver":
    active_role = f"Deal Approver ({display_comp_a})"
else:
    active_role = st.session_state.hub_login_role

partner_summary_line = (
    "🏢 **Scope:** Internal Synergy"
    if selected_scope == "Internal Synergy"
    else f"🤝 **Partner:** {selected_partner} *(Pre-Approved)*"
)

st.sidebar.title("🛡️ Black Box Hub")
partner_card_html = (
    "<div>🏢 <strong>Scope:</strong> Internal Synergy</div>"
    if selected_scope == "Internal Synergy"
    else f"<div>🤝 <strong>Partner:</strong> {html.escape(selected_partner)} <em>(Pre-Approved)</em></div>"
)
st.sidebar.markdown(
    f"<div class='sidebar-user-card'>"
    f"<div>👤 <strong>User:</strong> {html.escape(st.session_state.hub_username)}</div>"
    f"<div>🏢 <strong>Perspective:</strong> {html.escape(hub_company)}</div>"
    f"{partner_card_html}"
    f"<div>🎭 <strong>Role (Locked):</strong> {html.escape(st.session_state.hub_login_role)}</div>"
    f"</div>",
    unsafe_allow_html=True,
)

if active_role == "Scout / Analyst":
    st.sidebar.caption("🔍 Permissions: Can run vector and synergy queries. Contact details remain in each company's local vault.")
elif active_role.startswith("Deal Approver"):
    st.sidebar.caption(f"🔑 Permissions: Executive clearance for {display_comp_a} (Consent Gatekeeper & permanent data erasure).")
else:
    st.sidebar.caption("📋 Permissions: Read-only access to the immutable audit log.")

if st.session_state.hub_login_role != "Compliance Auditor":
    if st.sidebar.button("🤝 Change Partner", width="stretch"):
        st.session_state.hub_partner_selected = False
        st.session_state.analysis_results = None
        st.session_state.generated_action_plans = {}
        st.session_state.post_approval_summaries = {}
        st.rerun()

if st.sidebar.button("🚪 Sign Out / Switch User", width="stretch"):
    st.session_state.hub_authenticated = False
    st.session_state.hub_company_name = ""
    st.session_state.hub_partner_selected = False
    st.session_state.hub_selected_partner = ""
    st.session_state.hub_selected_partner_file = None
    st.session_state.hub_offline_partner_pkg = None
    st.session_state.deep_query_count = 0
    st.session_state.matrix_manual_query_count = 0
    st.session_state.analysis_results = None
    st.session_state.generated_action_plans = {}
    st.session_state.post_approval_summaries = {}
    st.rerun()

st.sidebar.divider()
if active_role == "Compliance Auditor":
    app_mode = st.sidebar.radio("Navigation:", ["Compliance & Security Audit Log"])
else:
    app_mode = st.sidebar.radio(
        "Select Analysis Mode:",
        [
            "1. Synergy Matcher (Pure 384-dim Vectors)",
            "2. Deep Discovery (Sanitized Abstracts + AI)",
            "3. Manage & Erase Own Company Data",
        ],
    )

st.sidebar.divider()
if receiver_ok:
    st.sidebar.success(f"🌐 Push-Only HTTP Receiver: `{receiver_info}`\n\n🔐 Requires this Hub's sign-in password")
else:
    st.sidebar.warning(f"Offline mode (HTTP receiver unavailable: {receiver_info})")

st.sidebar.divider()
st.sidebar.subheader("🤖 Local LLM Engine")
st.sidebar.caption(f"Fixed model (Mode 2 & Action Plan): `{LLM_MODEL}` via Ollama")
ollama_url = st.sidebar.text_input("Ollama API URL:", value=DEFAULT_OLLAMA_URL)

st.sidebar.divider()
render_inbox_visibility_manager(key_prefix="sidebar", in_sidebar=True)
inbox_files = list_visible_inbox_packages()


# ==========================================
# MAIN HEADER
# ==========================================
header_scope_text = (
    f"Internal Synergy ({hub_company})"
    if selected_scope == "Internal Synergy"
    else f"{hub_company} ↔ {selected_partner}"
)
st.markdown(f"<div class='main-header'>🛡️ {hub_company} — Black Box Collaboration Hub</div>", unsafe_allow_html=True)
st.markdown(
    f"<div class='sub-header'>Active session scope: <strong>{header_scope_text}</strong> — matches Private Data Gateway vectors and sanitized abstracts without handling raw source documents.</div>",
    unsafe_allow_html=True,
)
st.markdown(
    "<div class='zero-raw-badge'>✅ <strong>Zero-Raw-Data, Vector Integrity & Authenticated Transfer Enforcement:</strong> This hub rejects raw files, enforces strict 384-dim finite vector validation, protects sign-in against brute-force attempts (PBKDF2), and requires Private Data Gateway authentication matching this Hub's password.</div>",
    unsafe_allow_html=True,
)


# ==========================================
# AUDITOR VIEW: COMPLIANCE & SECURITY AUDIT LOG
# ==========================================
if app_mode == "Compliance & Security Audit Log":
    st.markdown("<div class='section-title'>📋 Black Box Governance & Flight Recorder</div>", unsafe_allow_html=True)
    st.markdown(f"Immutable append-only audit ledger (`{AUDIT_LOG_FILE}`) recording sign-ins, partner selections, Private Data Gateway authentication attempts, queries, raw-data blocks, anti-inference blocks, consent unlocks, data erasure requests, and Collaboration Action Plan generations.")
    st.divider()

    persisted_logs = load_persistent_audit_logs()
    if persisted_logs:
        st.session_state.audit_logs = persisted_logs

    if st.session_state.audit_logs:
        df_logs = pd.DataFrame(st.session_state.audit_logs)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Recorded Events", len(df_logs))
        m2.metric("Blocked Attempts", len(df_logs[df_logs["Security_Status"] == "BLOCKED"]))
        m3.metric("Contact Unlocks", len(df_logs[df_logs["Action_Type"].isin(["MUTUAL_CONTACT_UNLOCKED", "INTERNAL_CONTACT_UNLOCKED"])]))
        m4.metric("Action Plans Generated", len(df_logs[df_logs["Action_Type"] == "ACTION_PLAN_GENERATED"]))

        st.divider()
        st.dataframe(df_logs.iloc[::-1], width="stretch")

        st.download_button(
            label="📥 Export Full Audit Trail (.csv)",
            data=df_logs.to_csv(index=False).encode("utf-8"),
            file_name=f"blackbox_audit_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
        )
    else:
        st.info("No governance events recorded yet.")


# ==========================================
# MODE 3: HUB-SIDE OWN COMPANY DATA MANAGEMENT & ERASURE
# ==========================================
elif app_mode == "3. Manage & Erase Own Company Data":
    st.markdown(
        f"<div class='section-title' style='margin-bottom: 8px;'>🗑️ Manage & Erase {hub_company}'s Data in Black Box Hub</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"Data erasure is enforced directly inside Black Box Hub (keeping the Private Data Gateway HTTP API strictly **push-only**). "
        f"This view is scoped exclusively to **{hub_company}** — partner company datasets cannot be inspected or modified here. "
        "Original source files and local vaults on your machine remain untouched."
    )

    is_own_approver = active_role == f"Deal Approver ({display_comp_a})"
    hub_status = get_company_hub_status(hub_company)
    own_hub_nodes = hub_status.get("nodes", [])
    own_hub_releases = hub_status.get("released_contacts", [])
    own_pkg_exists = hub_status.get("package_exists", False)
    own_pkg_filename = hub_status.get("package_filename", "")

    st.divider()
    if not own_pkg_exists and not own_hub_releases:
        st.success(
            f"✅ **Clean State:** Black Box Hub currently holds **0** vector packages and **0** released contacts for **{hub_company}**."
        )
    else:
        c_m1, c_m2 = st.columns(2)
        c_m1.metric(f"{hub_company} Vector Nodes in Hub", len(own_hub_nodes))
        c_m2.metric(f"{hub_company} Released Contacts in Hub", len(own_hub_releases))
        if own_pkg_exists:
            st.caption(f"Stored Hub package: `{own_pkg_filename}` (scoped exclusively to **{hub_company}**)")

        if not is_own_approver:
            st.warning(
                f"🔒 **Role Restriction ({active_role}):** Permanent erasure of vector packages or released contacts requires the "
                f"**Deal Approver** role. Use **Sign Out / Switch User** in the sidebar to sign in as Deal Approver."
            )
        else:
            # Option 1: Remove specific vector nodes
            if own_hub_nodes:
                with st.container(border=True):
                    st.markdown(f"#### Option 1 — Remove Specific {hub_company} Vector Node(s)")
                    node_labels = {
                        n["node_id"]: f"{n['node_id']} — {n['masked_label']} (TRL: {n['trl']})"
                        for n in own_hub_nodes
                    }
                    selected_nodes = st.multiselect(
                        f"Select {hub_company} node(s) to permanently delete from Black Box Hub:",
                        list(node_labels.keys()),
                        format_func=lambda nid: node_labels[nid],
                        key="ms_hub_erase_nodes",
                    )
                    also_revoke_rel = st.checkbox(
                        "Also revoke any released contact record for the selected node(s)",
                        value=True,
                        key="chk_hub_also_revoke",
                    )
                    if st.button(
                        "🗑️ Delete Selected Node(s) from Hub",
                        key="btn_hub_erase_nodes",
                        disabled=(len(selected_nodes) == 0),
                        width="stretch",
                    ):
                        res = delete_company_data_from_hub(
                            company_name=hub_company,
                            mode="nodes",
                            node_ids=selected_nodes,
                            include_releases=also_revoke_rel,
                        )
                        log_governance_event(
                            active_role,
                            "COMPANY_NODES_ERASED",
                            f"{hub_company} (nodes={res['removed_nodes']}, releases={res['removed_releases']})",
                            "AUTHORIZED",
                        )
                        if res["package_deleted"]:
                            st.session_state["sel_inbox_a"] = "-- Select received package --"
                        st.session_state.analysis_results = None
                        st.session_state.generated_action_plans = {}
                        st.session_state.post_approval_summaries = {}
                        for nid in selected_nodes:
                            st.session_state.manual_releases.pop(nid, None)
                        st.success(f"✅ {res['message']}")
                        st.rerun()

            # Option 2: Revoke released contacts only
            if own_hub_releases:
                with st.container(border=True):
                    st.markdown(f"#### Option 2 — Revoke {hub_company}'s Released Contact(s) Only")
                    rel_text = ", ".join(f"`{r['node_id']}` ({r['real_name']})" for r in own_hub_releases)
                    st.markdown(f"Currently released to Hub: {rel_text}")
                    if st.button(
                        f"🔒 Revoke All {len(own_hub_releases)} Released Contact(s) from Hub",
                        key="btn_hub_revoke_releases",
                        width="stretch",
                    ):
                        res = delete_company_data_from_hub(
                            company_name=hub_company,
                            mode="releases_only",
                        )
                        log_governance_event(
                            active_role,
                            "COMPANY_RELEASES_REVOKED",
                            f"{hub_company} (releases={res['removed_releases']})",
                            "AUTHORIZED",
                        )
                        for r in own_hub_releases:
                            st.session_state.manual_releases.pop(r["node_id"], None)
                        st.success(f"✅ {res['message']}")
                        st.rerun()

            # Option 3: Permanently erase ALL own company data from Hub
            with st.container(border=True):
                st.markdown(f"#### Option 3 — Permanently Erase All {hub_company} Data from Hub")
                confirm_erase_all = st.checkbox(
                    f"I confirm that I want to permanently delete {hub_company}'s entire `.vectors.json` package and all released contact records from Black Box Hub.",
                    value=False,
                    key="chk_hub_confirm_erase_all",
                )
                if st.button(
                    f"🗑️ Erase All {hub_company} Data from Black Box Hub",
                    key="btn_hub_erase_all",
                    disabled=(not confirm_erase_all),
                    width="stretch",
                ):
                    res = delete_company_data_from_hub(
                        company_name=hub_company,
                        mode="all",
                        include_releases=True,
                    )
                    log_governance_event(
                        active_role,
                        "COMPANY_ALL_DATA_ERASED",
                        f"{hub_company} (nodes={res['removed_nodes']}, releases={res['removed_releases']})",
                        "AUTHORIZED",
                    )
                    st.session_state["sel_inbox_a"] = "-- Select received package --"
                    st.session_state.analysis_results = None
                    st.session_state.generated_action_plans = {}
                    st.session_state.post_approval_summaries = {}
                    for r in own_hub_releases:
                        st.session_state.manual_releases.pop(r["node_id"], None)
                    st.success(f"✅ {res['message']}")
                    st.rerun()


# ==========================================
# MODES 1 & 2: FEDERATED VECTOR & SANITIZED DISCOVERY
# ==========================================
else:
    remaining_deep_queries = MAX_QUERIES_PER_SESSION - st.session_state.deep_query_count
    remaining_matrix_manual_queries = MAX_QUERIES_PER_SESSION - st.session_state.matrix_manual_query_count
    if app_mode.startswith("2."):
        if remaining_deep_queries > 0:
            st.info(f"🛡️ **Anti-Inference Rate Limit:** **{remaining_deep_queries} of {MAX_QUERIES_PER_SESSION}** deep-discovery queries remaining in this session.")
        else:
            st.error("🔒 **Session Query Limit Reached:** Deep Discovery is locked after 6 queries to prevent systematic database probing.")

    # Resolve locked-in collaboration partner package automatically (NO partner redefinition inside workspace)
    comp_b_name, nodes_b, meta_b = (hub_company, [], None)
    if selected_scope == "Cross-Company":
        comp_b_name, nodes_b, meta_b = resolve_selected_partner_package(selected_partner, active_role)
        if nodes_b and meta_b:
            strict_label_b = "Strict Vector-Only (0 characters of text)" if meta_b["strict_vector_only"] else "Pre-Sanitized Abstracts (Option B)"
            st.markdown(
                f"<div class='partner-status-banner'>"
                f"🤝 <strong>Locked Collaboration Partner:</strong> {comp_b_name} &nbsp;|&nbsp; "
                f"✅ <strong>Data Sharing Pre-Approved</strong><br>"
                f"📦 Loaded <strong>{len(nodes_b)}</strong> vector node(s) &nbsp;|&nbsp; "
                f"Mode: <strong>{strict_label_b}</strong> &nbsp;|&nbsp; "
                f"DP noise σ=<code>{meta_b['dp_noise_sigma']:.3f}</code> &nbsp;|&nbsp; "
                f"Raw text: <code>False</code> &nbsp;|&nbsp; Contacts: <code>False</code>"
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<div class='partner-status-banner'>"
                f"🤝 <strong>Locked Collaboration Partner:</strong> {comp_b_name} &nbsp;|&nbsp; "
                f"✅ <strong>Data Sharing Pre-Approved</strong><br>"
                f"⏳ Waiting for <strong>{comp_b_name}</strong>'s `.vectors.json` package — click <strong>Refresh Inbox</strong> once pushed via HTTP, or upload {comp_b_name}'s offline file below."
                f"</div>",
                unsafe_allow_html=True,
            )
            fallback_partner_upload = st.file_uploader(
                f"Upload offline `.vectors.json` for {comp_b_name}:",
                type=None,
                accept_multiple_files=False,
                key=st.session_state.uploader_key_partner_fallback,
            )
            if fallback_partner_upload is not None:
                if not fallback_partner_upload.name.lower().endswith(".vectors.json"):
                    log_governance_event(active_role, "RAW_FILE_UPLOAD_BLOCKED", fallback_partner_upload.name, "BLOCKED")
                    st.error(f"🚨 **Raw Data Blocked ({fallback_partner_upload.name}):** Only `.vectors.json` packages are accepted.")
                else:
                    try:
                        raw_pkg = json.load(io.BytesIO(fallback_partner_upload.getvalue()))
                        _, nodes_b, meta_b = parse_vector_package_dict(raw_pkg, fallback_partner_upload.name)
                        st.session_state.hub_offline_partner_pkg = {
                            "pkg": raw_pkg,
                            "source_label": fallback_partner_upload.name,
                        }
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error reading partner package: {e}")

    # Ensure pre-selected inbox value for Company A remains valid
    inbox_options = ["-- Select received package --"] + inbox_files
    if st.session_state.get("sel_inbox_a") not in inbox_options:
        st.session_state["sel_inbox_a"] = "-- Select received package --"

    # SECTION 1: FIRST COMPANY VECTOR PACKAGE (ALIGNED HEADER + ACTION BUTTONS)
    col_title, col_refresh_inbox, col_clear = st.columns([2.4, 1.3, 1.0], vertical_alignment="center")
    with col_title:
        st.markdown(f"<div class='section-title'>1. {hub_company} Vector Package</div>", unsafe_allow_html=True)
    with col_refresh_inbox:
        if st.button("🔄 Refresh Inbox", key="btn_refresh_inbox", width="stretch"):
            st.rerun()
    with col_clear:
        if st.button("🗑️ Clear", key="btn_clear_hub", width="stretch"):
            st.session_state.uploader_key_a = str(uuid.uuid4())
            st.session_state["sel_inbox_a"] = "-- Select received package --"
            st.session_state.analysis_results = None
            st.session_state.generated_action_plans = {}
            st.session_state.post_approval_summaries = {}
            log_governance_event(active_role, "DATASETS_CLEARED", f"{hub_company} dataset cleared", "ALLOWED")
            st.rerun()

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    col_a1, col_a2 = st.columns(2)
    with col_a1:
        inbox_a = st.selectbox(
            f"Select package received via HTTP ({hub_company}):",
            inbox_options,
            key="sel_inbox_a",
        )
    with col_a2:
        upload_a = st.file_uploader(
            f"Or upload `.vectors.json` offline ({hub_company}):",
            type=None,
            accept_multiple_files=False,
            key=st.session_state.uploader_key_a,
        )

    comp_a_name, nodes_a, meta_a = load_package_from_source(inbox_a, upload_a, active_role)
    if comp_a_name:
        st.session_state.resolved_comp_a = comp_a_name
        strict_label_a = "Strict Vector-Only (0 characters of text)" if meta_a["strict_vector_only"] else "Pre-Sanitized Abstracts (Option B)"
        st.success(
            f"✅ **{comp_a_name}** loaded: **{len(nodes_a)}** vector node(s) | "
            f"Mode: **{strict_label_a}** | DP noise σ=`{meta_a['dp_noise_sigma']:.3f}` | Raw text: `False` | Contacts: `False`"
        )
        own_vault_names_preview = load_own_vault_names(comp_a_name)
        with st.expander(f"Preview {comp_a_name} safe vector nodes", expanded=False):
            for node in nodes_a:
                own_doc_lbl = own_vault_names_preview.get(node["node_id"], node["masked_label"])
                trl_part = f" — TRL: {node['trl']}" if is_meaningful_field(node["trl"]) else ""
                st.markdown(f"- **`{node['node_id']}`** ({own_doc_lbl}){trl_part} | Needs: {'Yes' if node['has_needs'] else '—'} | Offers: {'Yes' if node['has_offers'] else '—'}")
    else:
        comp_a_name = st.session_state.get("resolved_comp_a", hub_company)

    st.divider()

    # SECTION 2: SEARCH STRATEGY & THRESHOLDS
    st.markdown("<div class='section-title' style='margin-bottom: 10px;'>2. Search Strategy & Thresholds</div>", unsafe_allow_html=True)
    search_strategy = st.radio(
        "Search Strategy:",
        ["Automatic (Compare all vector nodes)", "Manual (Custom text-based need query)"],
    )
    is_manual = "Manual" in search_strategy

    custom_query = ""
    if is_manual:
        if app_mode.startswith("1."):
            if remaining_matrix_manual_queries > 0:
                st.info(
                    f"🛡️ **Anti-Inference Rate Limit (Manual Free-Text Search):** "
                    f"**{remaining_matrix_manual_queries} of {MAX_QUERIES_PER_SESSION}** manual queries remaining in this session."
                )
            else:
                st.error(
                    "🔒 **Manual Search Limit Reached:** Synergy Matcher manual free-text search is locked after 6 queries to prevent systematic database probing. "
                    "Switch back to Automatic search or start a new session."
                )
        custom_query = st.text_area(
            "Describe your technical need or collaboration objective (minimum 6 words):",
            height=80,
            placeholder="e.g., We need a testing partner for high-pressure hydrogen safety valves and cryogenic marine fuel systems...",
            disabled=(app_mode.startswith("1.") and remaining_matrix_manual_queries <= 0) or (app_mode.startswith("2.") and remaining_deep_queries <= 0),
        )

    if app_mode.startswith("1."):
        col_slider1, col_slider2 = st.columns(2)
        with col_slider1:
            sim_threshold = st.slider("Minimum Concept Similarity:", 0.0, 1.0, 0.30, 0.05)
        with col_slider2:
            comp_threshold = st.slider("Minimum Synergy (Needs ↔ Offers):", 0.0, 1.0, 0.30, 0.05)
        st.caption("Both minimum thresholds must be met simultaneously for a match to be accepted. (Set Minimum Synergy to 0.00 if your documents do not declare Needs/Offers.)")
    else:
        deep_threshold = st.slider("Hybrid Confidence Threshold:", 0.0, 1.0, 0.30, 0.05)

    # ANALYSIS EXECUTION BUTTONS DIRECTLY BELOW SECTION 2
    st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
    disable_execution = (
        (app_mode.startswith("2.") and remaining_deep_queries <= 0)
        or (app_mode.startswith("1.") and is_manual and remaining_matrix_manual_queries <= 0)
    )
    if selected_scope == "Cross-Company":
        col_btn1, col_btn2 = st.columns(2, vertical_alignment="center")
        with col_btn1:
            run_cross = st.button(
                f"Execute Analysis ({hub_company} ↔ {selected_partner})",
                type="primary",
                width="stretch",
                disabled=disable_execution,
            )
        with col_btn2:
            run_internal = st.button(
                "Execute Internal Synergy",
                type="secondary",
                width="stretch",
                disabled=disable_execution,
            )
    else:
        run_cross = False
        run_internal = st.button(
            f"Execute Internal Synergy ({hub_company})",
            type="primary",
            width="stretch",
            disabled=disable_execution,
        )

    status_placeholder = st.empty()
    results_container = st.container()

    # ==========================================
    # ANALYSIS EXECUTION
    # ==========================================
    validation_error = None

    if run_cross or run_internal:
        is_internal = run_internal
        comp_target = comp_a_name if is_internal else comp_b_name
        target_nodes = nodes_a if is_internal else nodes_b

        if not is_manual and not nodes_a:
            validation_error = f"Please select or upload **{hub_company}'s** `.vectors.json` package in Section 1 first."
        elif not target_nodes:
            if is_internal:
                validation_error = f"Please select or upload **{hub_company}'s** `.vectors.json` package in Section 1 first."
            else:
                validation_error = (
                    f"No vector package is loaded yet for **{comp_b_name}**. "
                    "Push it from the Private Data Gateway and click **Refresh Inbox**, or upload the offline `.vectors.json` file above."
                )
        elif is_manual and not custom_query.strip():
            validation_error = "Please enter a custom search query or switch to Automatic search."
        elif is_manual and len(custom_query.strip().split()) < 6:
            word_count = len(custom_query.strip().split())
            log_governance_event(active_role, "ANTI_FISHING_BLOCK", f"Short query ({word_count} words)", "BLOCKED")
            validation_error = "🚨 **Anti-Inference Guardrail Triggered:** Query is too broad (under 6 words). Please describe a specific technical context to prevent blind probing. Event logged."
        else:
            # --------------------------------------
            # MODE 1: SYNERGY MATCHER (PURE 384-DIM VECTORS, STRICT AND THRESHOLDS)
            # --------------------------------------
            own_vault_names = load_own_vault_names(comp_a_name)
            if app_mode.startswith("1."):
                if is_manual and st.session_state.matrix_manual_query_count >= MAX_QUERIES_PER_SESSION:
                    log_governance_event(
                        active_role,
                        "MATRIX_MANUAL_QUERY_LIMIT_BLOCK",
                        f"{comp_a_name} vs {comp_target} (limit={MAX_QUERIES_PER_SESSION})",
                        "BLOCKED",
                    )
                    validation_error = "🚨 **Session Query Limit Reached:** Maximum 6 manual free-text queries reached in this session."
                else:
                    if is_manual:
                        st.session_state.matrix_manual_query_count += 1
                    log_governance_event(
                        active_role,
                        "MATRIX_MANUAL_QUERY" if is_manual else "MATRIX_VECTOR_QUERY",
                        f"{comp_a_name} vs {comp_target} ({'manual free-text' if is_manual else f'{len(nodes_a)} vs {len(target_nodes)} vector nodes'})",
                        "ALLOWED",
                    )
                    with status_placeholder:
                        with st.spinner("Computing cosine similarity matrices from precomputed 384-dim vectors..."):
                            vecs_c_target = np.vstack([n["concept_vec"] for n in target_nodes])
                            vecs_n_target = np.vstack([n["needs_vec"] for n in target_nodes])
                            vecs_o_target = np.vstack([n["offers_vec"] for n in target_nodes])

                            computed_matches = []
                            evaluated_pairs = 0

                            if not is_manual:
                                vecs_c_source = np.vstack([n["concept_vec"] for n in nodes_a])
                                vecs_n_source = np.vstack([n["needs_vec"] for n in nodes_a])
                                vecs_o_source = np.vstack([n["offers_vec"] for n in nodes_a])

                                sim_concepts = cosine_similarity(vecs_c_source, vecs_c_target)
                                sim_a_needs_b = cosine_similarity(vecs_n_source, vecs_o_target)
                                sim_b_needs_a = cosine_similarity(vecs_n_target, vecs_o_source)

                                for i, node_a in enumerate(nodes_a):
                                    start_j = i + 1 if is_internal else 0
                                    for j in range(start_j, len(target_nodes)):
                                        evaluated_pairs += 1
                                        node_b = target_nodes[j]
                                        c_score = float(sim_concepts[i][j])
                                        score_a_needs_b = float(sim_a_needs_b[i][j]) if (node_a["has_needs"] and node_b["has_offers"]) else 0.0
                                        score_b_needs_a = float(sim_b_needs_a[j][i]) if (node_b["has_needs"] and node_a["has_offers"]) else 0.0
                                        comp_score = max(score_a_needs_b, score_b_needs_a)

                                        # Strict AND rule: BOTH minimum thresholds must be met
                                        if c_score >= sim_threshold and comp_score >= comp_threshold:
                                            overlap = calculate_overlap(node_a["start"], node_a["end"], node_b["start"], node_b["end"])
                                            shared_themes = extract_shared_neutral_themes(node_a["concept_vec"], node_b["concept_vec"])
                                            mtype_lbl, mtype_desc = determine_match_type(c_score, score_a_needs_b, score_b_needs_a, is_manual=False)
                                            display_label_a = own_vault_names.get(node_a["node_id"], node_a["masked_label"])
                                            display_label_b = own_vault_names.get(node_b["node_id"], node_b["masked_label"]) if is_internal else node_b["masked_label"]
                                            computed_matches.append({
                                                "uid": f"m1_{node_a['node_id']}_{node_b['node_id']}",
                                                "node_id_a": node_a["node_id"],
                                                "node_id_b": node_b["node_id"],
                                                "label_a": display_label_a,
                                                "label_b": display_label_b,
                                                "trl_a": node_a["trl"],
                                                "trl_b": node_b["trl"],
                                                "ipr_a": node_a["ipr_status"],
                                                "ipr_b": node_b["ipr_status"],
                                                "c_score": c_score,
                                                "comp_score": comp_score,
                                                "a_needs_b": score_a_needs_b,
                                                "b_needs_a": score_b_needs_a,
                                                "a_needs_b_active": bool(node_a["has_needs"] and node_b["has_offers"]),
                                                "b_needs_a_active": bool(node_b["has_needs"] and node_a["has_offers"]),
                                                "overlap": overlap,
                                                "shared_themes": shared_themes,
                                                "match_type_label": mtype_lbl,
                                                "match_type_desc": mtype_desc,
                                                "abstract_a": node_a["sanitized_abstract"],
                                                "abstract_b": node_b["sanitized_abstract"],
                                                "vector_preview": format_vector_preview(node_a["concept_vec"]),
                                            })
                            else:
                                embedder = load_query_embedder()
                                vec_query = embedder.encode([custom_query])
                                sim_concepts = cosine_similarity(vec_query, vecs_c_target)[0]
                                sim_offers = cosine_similarity(vec_query, vecs_o_target)[0]

                                for j, node_b in enumerate(target_nodes):
                                    evaluated_pairs += 1
                                    c_score = float(sim_concepts[j])
                                    comp_score = float(sim_offers[j]) if node_b["has_offers"] else 0.0
                                    if c_score >= sim_threshold and comp_score >= comp_threshold:
                                        shared_themes = extract_shared_neutral_themes(vec_query[0], node_b["concept_vec"])
                                        mtype_lbl, mtype_desc = determine_match_type(c_score, comp_score, 0.0, is_manual=True)
                                        display_label_b = own_vault_names.get(node_b["node_id"], node_b["masked_label"]) if is_internal else node_b["masked_label"]
                                        computed_matches.append({
                                            "uid": f"m1_man_{node_b['node_id']}",
                                            "node_id_a": "MANUAL_QUERY",
                                            "node_id_b": node_b["node_id"],
                                            "label_a": "Manual Search Query",
                                            "label_b": display_label_b,
                                            "trl_a": "N/A",
                                            "trl_b": node_b["trl"],
                                            "ipr_a": "N/A",
                                            "ipr_b": node_b["ipr_status"],
                                            "c_score": c_score,
                                            "comp_score": comp_score,
                                            "a_needs_b": comp_score,
                                            "b_needs_a": 0.0,
                                            "a_needs_b_active": bool(node_b["has_offers"]),
                                            "b_needs_a_active": False,
                                            "overlap": None,
                                            "shared_themes": shared_themes,
                                            "match_type_label": mtype_lbl,
                                            "match_type_desc": mtype_desc,
                                            "abstract_a": custom_query,
                                            "abstract_b": node_b["sanitized_abstract"],
                                            "vector_preview": format_vector_preview(vec_query[0]),
                                        })

                            computed_matches = sorted(computed_matches, key=lambda x: (x["comp_score"], x["c_score"]), reverse=True)
                            all_strict = not any(n["has_abstract"] for n in target_nodes) and (is_manual or not any(n["has_abstract"] for n in nodes_a))
                            st.session_state.analysis_results = {
                                "engine": "matrix",
                                "is_internal": is_internal,
                                "is_manual": is_manual,
                                "comp_a_name": comp_a_name,
                                "comp_b_name": comp_b_name,
                                "comp_target": comp_target,
                                "source_count": 1 if is_manual else len(nodes_a),
                                "target_count": len(target_nodes),
                                "evaluated_pairs": evaluated_pairs,
                                "threshold_summary": f"Concept ≥ {sim_threshold*100:.0f}% AND Synergy ≥ {comp_threshold*100:.0f}%",
                                "privacy_mode_label": "Strict Vector-Only (0 raw text)" if all_strict else "Pre-Sanitized Abstracts (Option B)",
                                "matches": computed_matches,
                            }
                    status_placeholder.empty()

            # --------------------------------------
            # MODE 2: DEEP DISCOVERY (SANITIZED ABSTRACTS + CROSS-ENCODER + PROGRESSIVE DISCLOSURE AI)
            # --------------------------------------
            elif not any(n["has_abstract"] for n in target_nodes) or (not is_manual and not any(n["has_abstract"] for n in nodes_a)):
                validation_error = (
                    "🔒 **Strict Vector-Only Package Detected:** At least one loaded vector package contains zero text abstracts "
                    "(0 characters of free text). Use **Mode 1 (Synergy Matcher)** for pure vector matching, "
                    "or disable *Strict Vector-Only* in the Private Data Gateway (for both companies) to run text-based Mode 2 Deep Discovery."
                )
            else:
                # Filter to nodes that actually have sanitized abstracts (supports both full Option B & selective post-match releases!)
                active_target_nodes = [n for n in target_nodes if n["has_abstract"]]
                active_source_nodes = [n for n in nodes_a if n["has_abstract"]] if not is_manual else []

                st.session_state.deep_query_count += 1
                log_governance_event(
                    active_role,
                    "DEEP_SANITIZED_AI_QUERY",
                    f"{comp_a_name} vs {comp_target} (model={LLM_MODEL}, nodes={len(active_source_nodes) if not is_manual else 1}x{len(active_target_nodes)})",
                    "ALLOWED",
                )
                with status_placeholder:
                    with st.spinner("Running vector retrieval and Cross-Encoder reranking on pre-sanitized abstracts..."):
                        cross_encoder = load_cross_encoder()
                        target_nodes = active_target_nodes
                        vecs_c_target = np.vstack([n["concept_vec"] for n in target_nodes])
                        vecs_n_target = np.vstack([n["needs_vec"] for n in target_nodes])
                        vecs_o_target = np.vstack([n["offers_vec"] for n in target_nodes])

                        query_items = []
                        if not is_manual:
                            for node_a in active_source_nodes:
                                query_vec = node_a["needs_vec"] if node_a["has_needs"] else node_a["concept_vec"]
                                query_items.append({
                                    "node_id": node_a["node_id"],
                                    "label": own_vault_names.get(node_a["node_id"], node_a["masked_label"]),
                                    "trl": node_a["trl"],
                                    "ipr": node_a["ipr_status"],
                                    "start": node_a["start"],
                                    "end": node_a["end"],
                                    "has_needs": node_a["has_needs"],
                                    "has_offers": node_a["has_offers"],
                                    "text": node_a["sanitized_abstract"],
                                    "vec": query_vec.reshape(1, -1),
                                    "concept_vec": node_a["concept_vec"].reshape(1, -1),
                                    "needs_vec": node_a["needs_vec"].reshape(1, -1),
                                    "offers_vec": node_a["offers_vec"].reshape(1, -1),
                                })
                        else:
                            embedder = load_query_embedder()
                            query_vec = embedder.encode([custom_query])
                            query_items.append({
                                "node_id": "MANUAL_QUERY",
                                "label": "Manual Search Query",
                                "trl": "N/A",
                                "ipr": "N/A",
                                "start": "",
                                "end": "",
                                "has_needs": True,
                                "has_offers": False,
                                "text": custom_query,
                                "vec": query_vec,
                                "concept_vec": query_vec,
                                "needs_vec": query_vec,
                                "offers_vec": np.zeros_like(query_vec),
                            })

                        computed_matches = []
                        seen_pairs = set()
                        evaluated_pairs = 0

                        for query_item in query_items:
                            sim_c = cosine_similarity(query_item["concept_vec"], vecs_c_target)[0]
                            sim_a_nb = cosine_similarity(query_item["needs_vec"], vecs_o_target)[0]
                            sim_b_na = cosine_similarity(vecs_n_target, query_item["offers_vec"]).flatten()
                            sim_o = cosine_similarity(query_item["vec"], vecs_o_target)[0]
                            combined_vec_scores = [
                                max(float(sim_c[j]), float(sim_o[j]) if target_nodes[j]["has_offers"] else 0.0)
                                for j in range(len(target_nodes))
                            ]

                            top_indices = np.argsort(combined_vec_scores)[::-1][:5]
                            candidate_indices = []
                            for j in top_indices:
                                node_b = target_nodes[j]
                                if is_internal and query_item["node_id"] == node_b["node_id"]:
                                    continue
                                pair_key = tuple(sorted([query_item["node_id"], node_b["node_id"]])) if is_internal else (query_item["node_id"], node_b["node_id"])
                                if pair_key in seen_pairs:
                                    continue
                                seen_pairs.add(pair_key)
                                candidate_indices.append(j)

                            if not candidate_indices:
                                continue

                            evaluated_pairs += len(candidate_indices)
                            pairs_for_ce = [(query_item["text"], target_nodes[j]["sanitized_abstract"]) for j in candidate_indices]
                            raw_ce_scores = cross_encoder.predict(pairs_for_ce)

                            for idx_pos, j in enumerate(candidate_indices):
                                node_b = target_nodes[j]
                                vec_sim = max(0.0, combined_vec_scores[j])
                                rerank_prob = sigmoid_score(raw_ce_scores[idx_pos])
                                hybrid_score = 0.5 * vec_sim + 0.5 * rerank_prob

                                if hybrid_score >= deep_threshold:
                                    a_needs_b = float(sim_a_nb[j]) if (query_item["has_needs"] and node_b["has_offers"]) else 0.0
                                    b_needs_a = float(sim_b_na[j]) if (node_b["has_needs"] and query_item["has_offers"]) else 0.0
                                    overlap = calculate_overlap(query_item["start"], query_item["end"], node_b["start"], node_b["end"])
                                    shared_themes = extract_shared_neutral_themes(query_item["concept_vec"][0], node_b["concept_vec"])
                                    mtype_lbl, mtype_desc = determine_match_type(float(sim_c[j]), a_needs_b, b_needs_a, is_manual=is_manual)
                                    display_label_b = own_vault_names.get(node_b["node_id"], node_b["masked_label"]) if is_internal else node_b["masked_label"]

                                    computed_matches.append({
                                        "uid": f"m2_{query_item['node_id']}_{node_b['node_id']}",
                                        "node_id_a": query_item["node_id"],
                                        "node_id_b": node_b["node_id"],
                                        "label_a": query_item["label"],
                                        "label_b": display_label_b,
                                        "trl_a": query_item["trl"],
                                        "trl_b": node_b["trl"],
                                        "ipr_a": query_item["ipr"],
                                        "ipr_b": node_b["ipr_status"],
                                        "score": float(hybrid_score),
                                        "vec_sim": float(vec_sim),
                                        "rerank_prob": float(rerank_prob),
                                        "a_needs_b": a_needs_b,
                                        "b_needs_a": b_needs_a,
                                        "a_needs_b_active": bool(query_item["has_needs"] and node_b["has_offers"]),
                                        "b_needs_a_active": bool(node_b["has_needs"] and query_item["has_offers"]),
                                        "overlap": overlap,
                                        "shared_themes": shared_themes,
                                        "match_type_label": mtype_lbl,
                                        "match_type_desc": mtype_desc,
                                        "abstract_a": query_item["text"],
                                        "abstract_b": node_b["sanitized_abstract"],
                                        "vector_preview": format_vector_preview(node_b["concept_vec"]),
                                    })

                        computed_matches = sorted(computed_matches, key=lambda x: x["score"], reverse=True)
                        st.session_state.analysis_results = {
                            "engine": "deep",
                            "is_internal": is_internal,
                            "is_manual": is_manual,
                            "comp_a_name": comp_a_name,
                            "comp_b_name": comp_b_name,
                            "comp_target": comp_target,
                            "source_count": 1 if is_manual else len(nodes_a),
                            "target_count": len(target_nodes),
                            "evaluated_pairs": evaluated_pairs,
                            "threshold_summary": f"Hybrid Confidence ≥ {deep_threshold*100:.0f}%",
                            "privacy_mode_label": "Pre-Sanitized Abstracts + Progressive Disclosure",
                            "matches": computed_matches,
                        }
                status_placeholder.empty()

    # ==========================================
    # RENDER ANALYSIS RESULTS (OMIT ANY MISSING FIELDS)
    # ==========================================
    with results_container:
        if validation_error:
            st.divider()
            if validation_error.startswith("🚨"):
                st.error(validation_error)
            else:
                st.warning(validation_error)

        saved_res = st.session_state.analysis_results
        if saved_res is not None:
            st.divider()
            scope_badge = "Internal Synergy" if saved_res["is_internal"] else f"Cross-Company ({saved_res['comp_a_name']} ↔ {saved_res['comp_b_name']})"
            st.markdown(f"<div class='section-title' style='margin-bottom: 10px;'>Analysis Results — {html.escape(scope_badge)}</div>", unsafe_allow_html=True)

            matches = saved_res["matches"]
            res_comp_a = saved_res["comp_a_name"]
            res_comp_b = saved_res["comp_b_name"]
            res_target = saved_res["comp_target"]
            res_internal = saved_res["is_internal"]
            res_engine = saved_res["engine"]

            # Analysis Summary Strip ("What was just analyzed?")
            eval_pairs = saved_res.get("evaluated_pairs", len(matches))
            if saved_res.get("is_manual"):
                scope_eval_txt = f"{saved_res.get('target_count', 0)} target node(s) vs. manual query ({eval_pairs} evaluated)"
            elif res_internal:
                scope_eval_txt = f"{eval_pairs} internal pair(s) evaluated"
            else:
                scope_eval_txt = f"{saved_res.get('source_count', 0)} × {saved_res.get('target_count', 0)} ({eval_pairs} pair(s) evaluated)"

            st.markdown(
                f"<div class='analysis-summary-bar'>"
                f"<span class='summary-item'><strong>Evaluated:</strong> {html.escape(scope_eval_txt)}</span>"
                f"<span class='summary-item'><strong>Matches:</strong> {len(matches)} ({html.escape(saved_res.get('threshold_summary', ''))})</span>"
                f"<span class='summary-item'><strong>Privacy:</strong> {html.escape(saved_res.get('privacy_mode_label', ''))}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

            if not matches:
                st.info("No synergies met the selected minimum thresholds.")
            else:
                for res in matches:
                    if res_engine == "matrix":
                        is_high_match = (res["comp_score"] >= 0.55) or (res["c_score"] >= 0.65 and res["comp_score"] >= 0.45)
                    else:
                        is_high_match = res["score"] >= 0.60
                    card_cls = "result-card-high" if is_high_match else "result-card-standard"

                    # Score Pills (show only populated metrics)
                    score_pills = []
                    if res_engine == "matrix":
                        score_pills.append(f"<span class='metric-pill-green'>Concept Similarity: {res['c_score']*100:.1f}%</span>")
                        if res.get("a_needs_b_active") and res["a_needs_b"] > 0:
                            score_pills.append(f"<span class='metric-pill-blue'>Your Need ↔ Partner Offer: {res['a_needs_b']*100:.1f}%</span>")
                        if res.get("b_needs_a_active") and res["b_needs_a"] > 0:
                            score_pills.append(f"<span class='metric-pill-blue'>Partner Need ↔ Your Offer: {res['b_needs_a']*100:.1f}%</span>")
                    else:
                        score_pills.append(f"<span class='metric-pill-green'>Hybrid Confidence: {res['score']*100:.1f}%</span>")
                        score_pills.append(f"<span class='metric-pill-slate'>Vector: {res['vec_sim']*100:.1f}%</span>")
                        score_pills.append(f"<span class='metric-pill-slate'>Cross-Encoder: {res['rerank_prob']*100:.1f}%</span>")
                        if res.get("a_needs_b_active") and res.get("a_needs_b", 0) > 0:
                            score_pills.append(f"<span class='metric-pill-blue'>Your Need ↔ Partner Offer: {res['a_needs_b']*100:.1f}%</span>")
                        if res.get("b_needs_a_active") and res.get("b_needs_a", 0) > 0:
                            score_pills.append(f"<span class='metric-pill-blue'>Partner Need ↔ Your Offer: {res['b_needs_a']*100:.1f}%</span>")

                    if res.get("overlap"):
                        score_pills.append(f"<span class='metric-pill-slate'>Timeline Overlap: {html.escape(res['overlap'])}</span>")

                    # Shared Neutral Themes (omit section completely if none matched)
                    themes_html = ""
                    if res.get("shared_themes"):
                        theme_badges = "".join(f"<span class='theme-pill'>{html.escape(t)}</span>" for t in res["shared_themes"])
                        themes_html = (
                            "<div class='field-label'>Shared Themes (Computed from Vectors)</div>"
                            f"<div class='pill-row'>{theme_badges}</div>"
                        )

                    # TRL & IPR Metadata (omit any missing side or entire section if no data exists)
                    meta_pills = []
                    trl_a_valid = is_meaningful_field(res.get("trl_a"))
                    trl_b_valid = is_meaningful_field(res.get("trl_b"))
                    if trl_a_valid:
                        meta_pills.append(f"<span class='metric-pill-slate'>{html.escape(res_comp_a)}: TRL {html.escape(str(res['trl_a']))}</span>")
                    if trl_b_valid:
                        meta_pills.append(f"<span class='metric-pill-slate'>{html.escape(res_target)}: TRL {html.escape(str(res['trl_b']))}</span>")
                    if is_meaningful_field(res.get("ipr_a")):
                        meta_pills.append(f"<span class='metric-pill-slate'>{html.escape(res_comp_a)} IPR: {html.escape(str(res['ipr_a']))}</span>")
                    if is_meaningful_field(res.get("ipr_b")):
                        meta_pills.append(f"<span class='metric-pill-slate'>{html.escape(res_target)} IPR: {html.escape(str(res['ipr_b']))}</span>")

                    trl_compat_note = interpret_trl_compatibility(res.get("trl_a"), res.get("trl_b")) if (trl_a_valid and trl_b_valid) else None
                    meta_html = ""
                    if meta_pills:
                        compat_line = f"<div class='field-value'>{html.escape(trl_compat_note)}</div>" if trl_compat_note else ""
                        meta_html = (
                            "<div class='field-label'>Readiness & IPR</div>"
                            f"<div class='pill-row'>{''.join(meta_pills)}</div>"
                            f"{compat_line}"
                        )

                    # Strict Mutual Progressive Disclosure:
                    # NEVER display any company's sanitized abstract on the result card before BOTH organizations
                    # have submitted/released their abstracts (2/2) AND confirmed mutual approval below.
                    context_html = ""
                    if res_engine == "matrix":
                        if res.get("abstract_a") or res.get("abstract_b"):
                            context_html = (
                                "<div class='locked-synthesis-note'>"
                                "🔒 <strong>Mutual Disclosure Lock:</strong> Sanitized abstracts and plain-language explanations remain strictly hidden "
                                "until <strong>both</strong> organizations have exported abstracts from their Private Data Gateway and confirmed mutual consent below."
                                "</div>"
                            )
                    else:
                        context_html = (
                            "<div class='locked-synthesis-note'>"
                            "🔒 <strong>Progressive Disclosure:</strong> Sanitized abstracts and the plain-language synergy explanation remain strictly hidden "
                            "until <strong>both</strong> organizations approve mutual disclosure below."
                            "</div>"
                        )

                    st.markdown(f"""
                        <div class='{card_cls}'>
                            <div class='result-title'>{html.escape(res['label_a'])} (<code>{html.escape(res['node_id_a'])}</code>) ↔ {html.escape(res['label_b'])} (<code>{html.escape(res['node_id_b'])}</code>)</div>
                            <div class='match-type-banner'><strong>{html.escape(res['match_type_label'])}</strong> — {html.escape(res['match_type_desc'])}</div>
                            <div class='pill-row'>{''.join(score_pills)}</div>
                            {themes_html}
                            {meta_html}
                            {context_html}
                        </div>
                    """, unsafe_allow_html=True)

                    with st.expander("🔍 Inspect Mathematical Proof (384-dim Vector)", expanded=False):
                        st.markdown(f"<div class='vector-box'>{html.escape(res['vector_preview'])}</div>", unsafe_allow_html=True)

                    if res_engine == "matrix":
                        summary_seed = (
                            f"{res['match_type_label']}: Concept similarity {res['c_score']*100:.1f}%"
                            + (f", Needs-Offers synergy {res['comp_score']*100:.1f}%" if res["comp_score"] > 0 else "")
                            + (f". Shared themes: {', '.join(res['shared_themes'])}." if res.get("shared_themes") else ".")
                        )
                        plan_ctx = {
                            "engine": "matrix",
                            "trl_a": res["trl_a"],
                            "trl_b": res["trl_b"],
                            "ipr_a": res["ipr_a"],
                            "ipr_b": res["ipr_b"],
                            "abstract_a": res.get("abstract_a", ""),
                            "abstract_b": res.get("abstract_b", ""),
                            "vec_sim": max(float(res["c_score"]), float(res["comp_score"])),
                            "shared_themes": res.get("shared_themes", []),
                            "match_type_label": res.get("match_type_label", ""),
                            "summary": summary_seed,
                        }
                    else:
                        plan_ctx = {
                            "engine": "deep",
                            "trl_a": res["trl_a"],
                            "trl_b": res["trl_b"],
                            "ipr_a": res["ipr_a"],
                            "ipr_b": res["ipr_b"],
                            "abstract_a": res.get("abstract_a", ""),
                            "abstract_b": res.get("abstract_b", ""),
                            "shared_themes": res.get("shared_themes", []),
                            "match_type_label": res.get("match_type_label", ""),
                            "score_pct": res["score"] * 100.0,
                            "summary": f"{res['match_type_label']}: Hybrid confidence {res['score']*100:.1f}%.",
                        }

                    render_consent_gatekeeper(
                        match_uid=res["uid"],
                        node_id_a=res["node_id_a"],
                        node_id_b=res["node_id_b"],
                        label_a=res["label_a"],
                        label_b=res["label_b"],
                        is_internal=res_internal,
                        role_a=active_role,
                        comp_a_name=res_comp_a,
                        comp_b_name=res_comp_b,
                        context_details=plan_ctx,
                        ollama_url=ollama_url,
                    )
