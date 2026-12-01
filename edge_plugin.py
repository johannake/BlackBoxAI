import base64
import html
import io
import json
import os
import re
import urllib.error
import urllib.request
import uuid
from datetime import datetime

import numpy as np
import pymupdf  # PyMuPDF for clean local PDF text extraction
import streamlit as st
from sentence_transformers import SentenceTransformer

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ==========================================
# DIRECTORIES & CONFIGURATION
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VAULT_DIR = os.path.join(BASE_DIR, "local_vaults")
os.makedirs(VAULT_DIR, exist_ok=True)

DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
DEFAULT_HUB_URL = os.environ.get("BLACKBOX_HUB_URL", "http://127.0.0.1:8765")
LLM_MODEL = "qwen2.5:3b"
ROLE_OPTIONS = ["Scout / Analyst", "Deal Approver", "Compliance Auditor"]
DEFAULT_ROLE = "Deal Approver"

STEP_INGEST = 1
STEP_REVIEW = 2
STEP_VAULT = 3

st.set_page_config(page_title="Private Data Gateway — On-Premise Analyzer", layout="wide")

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
        max-width: 960px !important;
        background-color: #FFFFFF !important;
        padding: 2.4rem 3rem 3.5rem 3rem !important;
        margin-top: 1.5rem !important;
        margin-bottom: 2.5rem !important;
        border-radius: 14px !important;
        border: 1px solid #E2E8F0;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
    }
    section[data-testid="stSidebar"] {
        border-right: 3px solid #065F46 !important;
    }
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
        font-size: 32px !important;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 8px;
        padding-bottom: 8px;
        border-bottom: 2px solid #065F46;
    }
    .sub-header { font-size: 16px !important; color: #475569; margin-bottom: 20px; }
    .privacy-banner {
        background-color: #ECFDF5;
        border: 1px solid #A7F3D0;
        border-left: 5px solid #059669;
        border-radius: 8px;
        padding: 12px 16px;
        color: #065F46;
        margin-bottom: 20px;
    }
    .strict-banner {
        background-color: #F0FDF4;
        border: 1px solid #86EFAC;
        border-left: 5px solid #15803D;
        border-radius: 8px;
        padding: 12px 16px;
        color: #14532D;
        margin-bottom: 14px;
    }
    .security-warning-banner {
        background-color: #FFFBEB;
        border: 1px solid #FCD34D;
        border-left: 5px solid #D97706;
        border-radius: 8px;
        padding: 12px 16px;
        color: #92400E;
        margin-bottom: 16px;
    }
    .vault-box {
        background-color: #FEF2F2;
        border: 1px solid #FECACA;
        border-left: 4px solid #DC2626;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 10px;
    }
    .safe-box {
        background-color: #EFF6FF;
        border: 1px solid #BFDBFE;
        border-left: 4px solid #2563EB;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 10px;
    }
    .vector-preview {
        background-color: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-radius: 6px;
        padding: 8px 12px;
        font-family: 'Consolas', 'Courier New', monospace;
        font-size: 13px !important;
        color: #334155;
        overflow-x: auto;
    }
    .login-card-header {
        font-size: 28px !important;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 4px;
    }
    .login-card-sub {
        font-size: 15px !important;
        color: #475569;
        margin-bottom: 18px;
    }
    /* Workflow step navigation bar styling */
    div.st-key-nav_step_1 button[kind="primary"],
    div.st-key-nav_step_2 button[kind="primary"],
    div.st-key-nav_step_3 button[kind="primary"] {
        background-color: #1E3A8A !important;
        color: #FFFFFF !important;
        border: 1px solid #1E3A8A !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
    }
    div.st-key-nav_step_1 button[kind="secondary"],
    div.st-key-nav_step_2 button[kind="secondary"],
    div.st-key-nav_step_3 button[kind="secondary"] {
        background-color: #F1F5F9 !important;
        color: #334155 !important;
        border: 1px solid #CBD5E1 !important;
        font-weight: 500 !important;
        border-radius: 8px !important;
    }
    div.st-key-nav_step_1 button[kind="secondary"]:hover,
    div.st-key-nav_step_2 button[kind="secondary"]:hover,
    div.st-key-nav_step_3 button[kind="secondary"]:hover {
        background-color: #E2E8F0 !important;
        color: #0F172A !important;
    }
    /* Abstract confirmation frame: RED before confirmation -> GREEN after confirmation */
    div[class*="st-key-abs_frame_unverified_"] {
        border: 2.5px solid #DC2626 !important;
        background-color: #FEF2F2 !important;
        border-radius: 10px !important;
        padding: 14px 16px !important;
        margin-top: 8px !important;
        margin-bottom: 10px !important;
    }
    div[class*="st-key-abs_frame_verified_"] {
        border: 2.5px solid #059669 !important;
        background-color: #ECFDF5 !important;
        border-radius: 10px !important;
        padding: 14px 16px !important;
        margin-top: 8px !important;
        margin-bottom: 10px !important;
    }
    .abs-status-red {
        font-weight: 700;
        color: #991B1B;
        font-size: 14px !important;
        margin-bottom: 6px;
    }
    .abs-status-green {
        font-weight: 700;
        color: #065F46;
        font-size: 14px !important;
        margin-bottom: 6px;
    }
    div[class*="st-key-btn_confirm_abs_"] button {
        background-color: #DC2626 !important;
        color: #FFFFFF !important;
        border: none !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
    }
    div[class*="st-key-btn_confirm_abs_"] button:hover {
        background-color: #B91C1C !important;
    }
    div[class*="st-key-btn_revoke_abs_"] button {
        background-color: #059669 !important;
        color: #FFFFFF !important;
        border: none !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
    }
    div[class*="st-key-btn_revoke_abs_"] button:hover {
        background-color: #047857 !important;
    }
    </style>
""", unsafe_allow_html=True)


# ==========================================
# SESSION STATE
# ==========================================
if "plugin_authenticated" not in st.session_state:
    st.session_state.plugin_authenticated = False
if "plugin_username" not in st.session_state:
    st.session_state.plugin_username = ""
if "plugin_company_name" not in st.session_state:
    st.session_state.plugin_company_name = ""
if "plugin_user_role" not in st.session_state:
    st.session_state.plugin_user_role = DEFAULT_ROLE
if "plugin_active_step" not in st.session_state:
    st.session_state.plugin_active_step = STEP_INGEST
if "plugin_flash_message" not in st.session_state:
    st.session_state.plugin_flash_message = None
if "plugin_hub_auth_verified" not in st.session_state:
    st.session_state.plugin_hub_auth_verified = False
if "plugin_hub_auth_username" not in st.session_state:
    st.session_state.plugin_hub_auth_username = ""
if "plugin_hub_auth_password" not in st.session_state:
    st.session_state.plugin_hub_auth_password = ""
if "plugin_uploader_key" not in st.session_state:
    st.session_state.plugin_uploader_key = str(uuid.uuid4())
if "analyzed_records" not in st.session_state:
    st.session_state.analyzed_records = []
if "plugin_prev_strict_mode" not in st.session_state:
    st.session_state.plugin_prev_strict_mode = True
if "plugin_review_confirmed" not in st.session_state:
    st.session_state.plugin_review_confirmed = False
if "plugin_abstract_approved" not in st.session_state:
    st.session_state.plugin_abstract_approved = {}
if "plugin_pending_widget_values" not in st.session_state:
    st.session_state.plugin_pending_widget_values = {}


# ==========================================
# DEMO LOGIN GATE (PRIVATE DATA GATEWAY)
# ==========================================
def render_login_screen():
    st.markdown("<div class='login-card-header'>🔌 Private Data Gateway — Sign In</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='login-card-sub'>Authenticate to launch the on-premise analyzer for your organization. "
        "(Demo mode: any username and local password are accepted here. Note: pushing vectors to Black Box Hub requires the exact password set when signing in to Black Box Hub first.)</div>",
        unsafe_allow_html=True,
    )
    with st.form("plugin_login_form", border=True):
        username = st.text_input("Username:", placeholder="Enter username")
        password = st.text_input("Password:", type="password", placeholder="Enter local password")
        company = st.text_input(
            "Company Name (your organization's perspective):",
            value=st.session_state.plugin_company_name,
        )
        default_role_idx = (
            ROLE_OPTIONS.index(st.session_state.plugin_user_role)
            if st.session_state.plugin_user_role in ROLE_OPTIONS
            else ROLE_OPTIONS.index(DEFAULT_ROLE)
        )
        selected_role = st.selectbox(
            "User Role:",
            ROLE_OPTIONS,
            index=default_role_idx,
            help="Scout / Analyst: analyze & push vectors. Deal Approver: full access including vault contact release. Compliance Auditor: read-only inspection.",
        )
        submitted = st.form_submit_button("Sign In", type="primary", width="stretch")

        if submitted:
            resolved_company = company.strip()
            if not resolved_company:
                st.error("Please enter your Company Name before signing in.")
            else:
                resolved_user = username.strip() or "Demo User"
                st.session_state.plugin_authenticated = True
                st.session_state.plugin_username = resolved_user
                st.session_state.plugin_company_name = resolved_company
                st.session_state.plugin_user_role = selected_role
                st.session_state.plugin_active_step = STEP_INGEST
                st.session_state.plugin_flash_message = None
                st.session_state.plugin_hub_auth_verified = False
                st.session_state.plugin_hub_auth_username = ""
                st.session_state.plugin_hub_auth_password = ""
                st.session_state.analyzed_records = []
                st.session_state.plugin_review_confirmed = False
                st.session_state.plugin_abstract_approved = {}
                st.session_state.plugin_pending_widget_values = {}
                st.session_state.plugin_uploader_key = str(uuid.uuid4())
                st.rerun()


if not st.session_state.plugin_authenticated:
    render_login_screen()
    st.stop()


# ==========================================
# LOCAL EMBEDDING & OLLAMA HELPERS
# ==========================================
@st.cache_resource
def load_local_embedder():
    try:
        return SentenceTransformer("all-MiniLM-L6-v2", device="cpu", local_files_only=True)
    except Exception:
        return SentenceTransformer("all-MiniLM-L6-v2", device="cpu")


def call_local_ollama(prompt: str, ollama_url: str = DEFAULT_OLLAMA_URL, timeout: float = 60.0) -> str:
    """Calls the local Ollama REST API directly using the fixed lightweight model."""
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


def apply_dp_noise(vec: np.ndarray, sigma: float) -> np.ndarray:
    """Adds optional Gaussian Differential Privacy noise and re-normalizes the vector to unit length."""
    arr = np.asarray(vec, dtype=np.float32)
    if sigma > 0.0:
        noise = np.random.normal(0.0, sigma, size=arr.shape).astype(np.float32)
        arr = arr + noise
    norm = np.linalg.norm(arr)
    if norm > 0:
        arr = arr / norm
    return arr


def format_vector_preview(vec) -> str:
    arr = np.asarray(vec).flatten()
    first_vals = ", ".join(f"{x:.4f}" for x in arr[:5])
    last_vals = ", ".join(f"{x:.4f}" for x in arr[-3:])
    return f"[{first_vals}, ... ({len(arr)}-dim) ..., {last_vals}]"


def safe_slug(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return cleaned or "company"


def make_keyed_container(container_key: str):
    """Creates a Streamlit container with a CSS key (falls back to bordered container on older Streamlit)."""
    try:
        return st.container(key=container_key)
    except TypeError:
        return st.container(border=True)


def advance_to_vault_after_download(exported_filename: str):
    """Callback triggered when the user downloads the offline .vectors.json package."""
    st.session_state.plugin_flash_message = (
        f"💾 Exported `{exported_filename}` for offline transfer. "
        "Automatically moved to Step 3: Local Vault & Double Opt-In Release."
    )
    st.session_state.plugin_active_step = STEP_VAULT


# ==========================================
# DOCUMENT PARSING (100% LOCAL)
# ==========================================
def parse_document_to_standard_dict(text: str, filename: str) -> dict:
    project = {
        "id": filename,
        "name": filename,
        "description": "",
        "technologies": [],
        "needs": [],
        "offers": [],
        "ipr": [],
        "trl": "Not specified",
        "contact": "Not specified",
        "start": "",
        "end": "",
        "share": True,
    }
    current_section = "description"

    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        lower = line.lower()
        if lower.startswith("project:") or lower.startswith("name:"):
            project["name"] = line.split(":", 1)[1].strip()
        elif lower.startswith("contact person:") or lower.startswith("contact:"):
            project["contact"] = line.split(":", 1)[1].strip()
        elif lower.startswith("trl:") or lower.startswith("technology readiness level:"):
            project["trl"] = line.split(":", 1)[1].strip()
        elif lower.startswith("ipr:") or lower.startswith("patents:"):
            val = line.split(":", 1)[1].strip()
            if val:
                project["ipr"].append(val)
            current_section = "ipr"
        elif lower.startswith("schedule:") or lower.startswith("timeline:"):
            val = line.split(":", 1)[1].strip()
            sep = "to" if "to" in val else "-"
            parts = val.split(sep)
            if len(parts) == 2:
                project["start"], project["end"] = parts[0].strip(), parts[1].strip()
        elif lower.startswith("start:"):
            project["start"] = line.split(":", 1)[1].strip()
        elif lower.startswith("end:"):
            project["end"] = line.split(":", 1)[1].strip()
        elif lower.startswith("description:"):
            project["description"] = line.split(":", 1)[1].strip()
            current_section = "description"
        elif lower.startswith("technologies:"):
            project["technologies"] = [t.strip() for t in line.split(":", 1)[1].strip().split(",") if t.strip()]
            current_section = None
        elif lower.startswith("needs:"):
            val = line.split(":", 1)[1].strip()
            if val:
                project["needs"].append(val)
            current_section = "needs"
        elif lower.startswith("offers:"):
            val = line.split(":", 1)[1].strip()
            if val:
                project["offers"].append(val)
            current_section = "offers"
        else:
            if current_section == "description":
                project["description"] = (project["description"] + " " + line).strip()
            elif current_section == "needs":
                project["needs"].append(line)
            elif current_section == "offers":
                project["offers"].append(line)
            elif current_section == "ipr":
                project["ipr"].append(line)
    return project


def parse_local_files(uploaded_files) -> tuple[list[dict], int]:
    """Parses raw files strictly inside local memory. Returns (projects, skipped_private_count)."""
    projects = []
    skipped_private = 0
    for file in uploaded_files:
        content = file.getvalue()
        filename = file.name
        lower_name = filename.lower()

        if lower_name.endswith(".json"):
            data = json.load(io.BytesIO(content))
            if isinstance(data, list):
                items = data
            elif isinstance(data, dict):
                items = data.get("projects", [data])
            else:
                items = []

            for item in items:
                if not isinstance(item, dict):
                    continue
                if not item.get("share", True):
                    skipped_private += 1
                    continue
                projects.append({
                    "id": str(item.get("id", filename)),
                    "name": str(item.get("name", filename)),
                    "description": str(item.get("description", "")),
                    "technologies": item.get("technologies", []) or [],
                    "needs": item.get("needs", []) or [],
                    "offers": item.get("offers", []) or [],
                    "trl": str(item.get("trl", "Not specified")),
                    "ipr": item.get("ipr", item.get("patents", [])) or [],
                    "contact": str(item.get("contact", "Not specified")),
                    "start": str(item.get("start", "")),
                    "end": str(item.get("end", "")),
                    "source_file": filename,
                })
        elif lower_name.endswith(".txt"):
            text = content.decode("utf-8", errors="replace")
            project = parse_document_to_standard_dict(text, filename)
            project["source_file"] = filename
            projects.append(project)
        elif lower_name.endswith(".pdf"):
            with pymupdf.open(stream=content, filetype="pdf") as doc:
                text = "\n".join(page.get_text() for page in doc)
            project = parse_document_to_standard_dict(text, filename)
            project["source_file"] = filename
            projects.append(project)
        else:
            st.warning(f"Unsupported file format skipped: {filename}")

    return projects, skipped_private


# ==========================================
# HARDENED ZERO-RAW-TEXT SANITIZATION ENGINE
# ==========================================
def rule_based_sanitize(project: dict) -> str:
    """
    Strictly Zero-Raw-Text metadata fallback.
    NEVER copies or quotes any text from raw descriptions, project names, technologies,
    contact fields, needs, offers, or filenames.
    """
    parts = ["Confidential R&D initiative (zero raw text included — encoded strictly in semantic vectors)."]
    if project.get("needs"):
        parts.append(f"Seeks external collaboration capabilities ({len(project['needs'])} need area(s) vectorized).")
    if project.get("offers"):
        parts.append(f"Offers R&D capabilities or infrastructure ({len(project['offers'])} offer area(s) vectorized).")
    trl = str(project.get("trl", "")).strip()
    if trl and trl.lower() not in {"not specified", "none", "n/a", ""}:
        parts.append(f"Estimated maturity level: TRL {trl}.")
    if project.get("ipr"):
        parts.append("Background IPR declared (details held strictly in local vault).")
    return " ".join(parts)


def scrub_sensitive_leaks(text: str, project: dict, company_name: str) -> str:
    """Defense-in-depth post-filter that scrubs accidental leaks from LLM abstracts."""
    cleaned = text
    cleaned = re.sub(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", "[REDACTED]", cleaned)
    cleaned = re.sub(r"\b[A-Z]{2,6}-\d{2,6}\b", "[REDACTED_CODE]", cleaned)
    cleaned = re.sub(
        r"\b\d+(?:[.,]\d+)?\s*(?:%|€|\$|EUR|USD|bar|MPa|kPa|kW|MW|GW|°C|K|kg|t|mm|cm|nm|ppm)\b",
        "[METRIC]",
        cleaned,
        flags=re.IGNORECASE,
    )
    sensitive_tokens = [
        company_name,
        project.get("name", ""),
        project.get("contact", ""),
        project.get("source_file", ""),
    ]
    for token in sensitive_tokens:
        tok = str(token).strip()
        if len(tok) >= 3 and tok.lower() not in {"not specified", "none", "company a", "partner company"}:
            cleaned = re.sub(re.escape(tok), "[REDACTED]", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def sanitize_project_locally(
    project: dict,
    company_name: str,
    strict_vector_only: bool,
    use_llm: bool,
    ollama_url: str,
) -> tuple[str | None, str]:
    """
    Runs 100% locally inside the company's environment.
    - If strict_vector_only=True: produces NO text abstract at all (returns None).
    - If use_llm=True: asks local Ollama (qwen2.5:3b) for a high-level conceptual abstract + runs leak scrubber.
    - Otherwise / if Ollama is offline: uses zero-raw-text metadata fallback (never quotes description).
    """
    if strict_vector_only:
        return None, "Strict Vector-Only (No Text Exported)"

    if not use_llm:
        return rule_based_sanitize(project), "Zero-Raw-Text Metadata Fallback"

    prompt = f"""You are a strict corporate IP sanitizer running locally inside a company's firewall.
Rewrite the confidential R&D project below into a 2-3 sentence HIGH-LEVEL CONCEPTUAL ABSTRACT that can be safely shared with a neutral synergy hub.

STRICT ANONYMIZATION RULES:
1. NEVER include the project name, internal project codes, company name, or personal/contact names.
2. NEVER include exact numbers, budgets, chemical ratios, temperatures, pressures, patent numbers, or dates.
3. Describe ONLY the general technical domain, what kind of collaboration/expertise is needed, and what high-level capabilities are offered.
4. Keep the language professional and neutral. Output ONLY the 2-3 sentence abstract without headings or bullet points.

[CONFIDENTIAL INPUT - STAYS LOCAL]
Technologies: {', '.join(project['technologies']) if project['technologies'] else 'Unspecified'}
Description: {project['description'][:1500]}
Needs: {', '.join(project['needs']) if project['needs'] else 'None'}
Offers: {', '.join(project['offers']) if project['offers'] else 'None'}
TRL: {project['trl']}
"""
    try:
        abstract = call_local_ollama(prompt, ollama_url=ollama_url)
        if abstract:
            return scrub_sensitive_leaks(abstract, project, company_name), f"Local Ollama ({LLM_MODEL}) + Leak Scrubber"
    except Exception:
        pass
    return rule_based_sanitize(project), "Zero-Raw-Text Fallback (Ollama offline)"


# ==========================================
# LOCAL VAULT STORAGE (NEVER LEAVES MACHINE)
# ==========================================
def get_vault_path(company_name: str) -> str:
    return os.path.join(VAULT_DIR, f"vault_{safe_slug(company_name)}.json")


def save_to_local_vault(company_name: str, records: list[dict]):
    path = get_vault_path(company_name)
    vault_data = {
        "company": company_name,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "nodes": {},
    }
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                vault_data = json.load(f)
        except Exception:
            pass

    vault_data["company"] = company_name
    vault_data["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for rec in records:
        vault_data["nodes"][rec["node_id"]] = {
            "node_id": rec["node_id"],
            "masked_label": rec["masked_label"],
            "real_name": rec["real_name"],
            "contact": rec["contact"],
            "source_file": rec["source_file"],
            "trl": rec["trl"],
            "ipr": rec["ipr"],
        }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(vault_data, f, ensure_ascii=False, indent=2)


def load_local_vault(company_name: str) -> dict:
    path = get_vault_path(company_name)
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"company": company_name, "nodes": {}}


# ==========================================
# PACKAGE BUILDER & AUTHENTICATED HTTP TRANSPORT
# ==========================================
def build_safe_vector_package(
    company_name: str,
    records: list[dict],
    dp_sigma: float,
    strict_vector_only: bool,
) -> dict:
    """
    Constructs the Zero-Raw-Text .vectors.json payload.
    Contacts and raw text are strictly omitted.
    When strict_vector_only=True, no free-text abstract field is exported at all.
    """
    vector_nodes = []
    for rec in records:
        if not rec.get("include_in_export", True):
            continue
        node_entry = {
            "node_id": rec["node_id"],
            "masked_label": rec["masked_label"],
            "trl": rec["trl"],
            "ipr_count": len(rec["ipr"]),
            "ipr_status": "Background IPR Declared" if rec["ipr"] else "None declared",
            "start": rec["start"],
            "end": rec["end"],
            "has_needs": rec["has_needs"],
            "has_offers": rec["has_offers"],
            "concept_vec": rec["concept_vec"],
            "needs_vec": rec["needs_vec"],
            "offers_vec": rec["offers_vec"],
        }
        if not strict_vector_only:
            node_entry["sanitized_abstract"] = rec.get("sanitized_abstract") or rule_based_sanitize(
                {"needs": [1] if rec["has_needs"] else [], "offers": [1] if rec["has_offers"] else [], "trl": rec["trl"], "ipr": rec["ipr"]}
            )
            node_entry["sanitizer_method"] = rec.get("sanitizer_method", "Unknown")
        vector_nodes.append(node_entry)

    return {
        "schema": "blackbox_edge_plugin_v2",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "company_name": company_name,
        "raw_text_included": False,
        "contacts_included": False,
        "strict_vector_only": strict_vector_only,
        "text_abstracts_included": not strict_vector_only,
        "embedding_model": "all-MiniLM-L6-v2",
        "sanitizer_model": "NONE (Strict Vector-Only)" if strict_vector_only else LLM_MODEL,
        "dp_noise_sigma": dp_sigma,
        "vector_nodes": vector_nodes,
    }


def _parse_http_error(err: urllib.error.HTTPError) -> str:
    try:
        body = json.loads(err.read().decode("utf-8"))
        return body.get("error", f"HTTP {err.code}: {err.reason}")
    except Exception:
        return f"HTTP {err.code}: {err.reason}"


def verify_blackbox_hub_credentials(
    hub_url: str,
    username: str,
    password: str,
    company_name: str,
    user_role: str,
) -> tuple[bool, str]:
    """Authenticates against the Black Box Hub's /api/verify_auth endpoint using the Hub sign-in password."""
    url = f"{hub_url.rstrip('/')}/api/verify_auth"
    payload = {
        "username": username.strip() or "Gateway User",
        "password": password,
        "company_name": company_name,
        "role": user_role,
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return True, body.get("message", "Black Box Hub authentication succeeded.")
    except urllib.error.HTTPError as e:
        return False, _parse_http_error(e)
    except urllib.error.URLError as e:
        return False, f"Cannot reach Black Box Hub ({e.reason}). Make sure Black Box Hub is running and signed in first."
    except Exception as e:
        return False, f"Authentication error: {e}"


def encode_header_b64(value: str) -> str:
    """Encodes arbitrary UTF-8 strings to pure ASCII Base64 for safe HTTP header transport."""
    return base64.b64encode(str(value).encode("utf-8")).decode("ascii")


def push_json_to_hub(
    hub_url: str,
    endpoint: str,
    payload: dict,
    hub_password: str,
    hub_username: str,
    user_role: str,
) -> tuple[bool, int, str]:
    """Sends an authenticated one-way push JSON payload to Black Box Hub using UTF-8-safe Base64 headers."""
    url = f"{hub_url.rstrip('/')}{endpoint}"
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "X-Hub-Password-B64": encode_header_b64(hub_password),
        "X-Hub-Username-B64": encode_header_b64(hub_username),
        "X-Hub-Role-B64": encode_header_b64(user_role),
    }
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return True, resp.status, body.get("message", "OK")
    except urllib.error.HTTPError as e:
        return False, e.code, _parse_http_error(e)
    except urllib.error.URLError as e:
        return False, 0, f"Connection to Black Box Hub failed ({e.reason}). You can still download the file for offline transfer."
    except Exception as e:
        return False, 0, f"Transfer error: {e}"


def check_hub_health(hub_url: str) -> tuple[bool, bool, str, str]:
    """Returns (is_reachable, auth_configured, configured_by, configured_company)."""
    try:
        with urllib.request.urlopen(f"{hub_url.rstrip('/')}/api/health", timeout=2.5) as resp:
            if resp.status == 200:
                body = json.loads(resp.read().decode("utf-8"))
                return (
                    True,
                    bool(body.get("auth_configured", False)),
                    str(body.get("configured_by", "")),
                    str(body.get("configured_company", "")),
                )
            return False, False, "", ""
    except Exception:
        return False, False, "", ""


def password_input_no_autofill(label: str, placeholder: str, key: str) -> str:
    """Renders a password text_input while discouraging browser password-manager autofill across localhost tabs."""
    try:
        return st.text_input(
            label,
            type="password",
            placeholder=placeholder,
            key=key,
            autocomplete="new-password",
        )
    except TypeError:
        return st.text_input(
            label,
            type="password",
            placeholder=placeholder,
            key=key,
        )


def render_hub_auth_gate(hub_url: str, company_name: str, user_role: str, form_key: str, purpose_text: str):
    """Renders the Black Box Hub password sign-in layer required before pushing data over HTTP."""
    scoped_key = f"{form_key}_{safe_slug(company_name)}_{safe_slug(st.session_state.plugin_username)}"
    with st.container(border=True):
        st.markdown("#### 🔐 Black Box Hub Sign-In (Transmission Security Layer)")
        if st.session_state.plugin_hub_auth_verified:
            col_status, col_lock = st.columns([3, 1], vertical_alignment="center")
            with col_status:
                st.success(
                    f"✅ **Authenticated to Black Box Hub** as **{st.session_state.plugin_hub_auth_username}** — authorized for {purpose_text}."
                )
            with col_lock:
                if st.button("🔒 Lock Hub Auth", key=f"lock_{scoped_key}", width="stretch"):
                    st.session_state.plugin_hub_auth_verified = False
                    st.session_state.plugin_hub_auth_password = ""
                    st.session_state.plugin_hub_auth_username = ""
                    st.rerun()
        else:
            reachable, auth_ready, cfg_by, cfg_comp = check_hub_health(hub_url)
            if not reachable:
                st.warning(
                    "⚠️ **Black Box Hub is currently unreachable.** Start `blackbox_hub.py`, sign in to it first, or use the offline `.vectors.json` download button below."
                )
            elif not auth_ready:
                st.warning(
                    "⚠️ **Black Box Hub is running, but nobody has signed in yet.** Sign in to Black Box Hub first to activate its session password."
                )
            else:
                session_hint = f" (active Hub session configured by **{cfg_by}** @ **{cfg_comp}**)" if cfg_comp else ""
                st.info(
                    f"Sign in to **Black Box Hub** before {purpose_text}{session_hint}. "
                    "**All Private Data Gateways authenticate using that single Black Box Hub session password** (not your local Gateway password)."
                )

            with st.form(scoped_key):
                col_u, col_p = st.columns(2)
                with col_u:
                    hub_user_input = st.text_input(
                        "Sender Name (recorded in audit log):",
                        value=st.session_state.plugin_username,
                        key=f"hub_u_{scoped_key}",
                    )
                with col_p:
                    hub_pw_input = password_input_no_autofill(
                        "Black Box Hub Session Password:",
                        placeholder="Enter the password set in Black Box Hub",
                        key=f"hub_p_{scoped_key}",
                    )
                verify_submitted = st.form_submit_button("🔑 Authenticate to Black Box Hub", type="primary", width="stretch")

                if verify_submitted:
                    if not hub_pw_input:
                        st.error("Please enter the Black Box Hub session password.")
                    else:
                        ok, msg = verify_blackbox_hub_credentials(
                            hub_url=hub_url,
                            username=hub_user_input,
                            password=hub_pw_input,
                            company_name=company_name,
                            user_role=user_role,
                        )
                        if ok:
                            st.session_state.plugin_hub_auth_verified = True
                            st.session_state.plugin_hub_auth_username = hub_user_input.strip() or st.session_state.plugin_username
                            st.session_state.plugin_hub_auth_password = hub_pw_input
                            st.rerun()
                        else:
                            st.error(f"🚨 {msg}")


# ==========================================
# SIDEBAR CONFIGURATION
# ==========================================
company_name = st.session_state.plugin_company_name
user_role = st.session_state.plugin_user_role
is_auditor = user_role == "Compliance Auditor"
is_approver = user_role == "Deal Approver"

st.sidebar.title("🔌 Private Data Gateway")
st.sidebar.caption("100% On-Premise — runs inside the company's own firewall.")
st.sidebar.markdown(
    f"<div class='sidebar-user-card'>"
    f"<div>👤 <strong>User:</strong> {html.escape(st.session_state.plugin_username)}</div>"
    f"<div>🏢 <strong>Company:</strong> {html.escape(company_name)}</div>"
    f"<div>🎭 <strong>Role:</strong> {html.escape(user_role)}</div>"
    f"</div>",
    unsafe_allow_html=True,
)

if user_role == "Scout / Analyst":
    st.sidebar.caption("🔍 Permissions: Analyze documents & push vectors (one-way outbound). Vault contact release requires Deal Approver.")
elif is_approver:
    st.sidebar.caption("🔑 Permissions: Full access including local vault contact release.")
else:
    st.sidebar.caption("📋 Permissions: Read-only audit inspection (no transmissions or contact releases).")

if st.sidebar.button("🚪 Sign Out / Switch User", width="stretch"):
    st.session_state.plugin_authenticated = False
    st.session_state.plugin_company_name = ""
    st.session_state.plugin_active_step = STEP_INGEST
    st.session_state.plugin_flash_message = None
    st.session_state.plugin_hub_auth_verified = False
    st.session_state.plugin_hub_auth_password = ""
    st.session_state.plugin_hub_auth_username = ""
    st.session_state.analyzed_records = []
    st.session_state.plugin_review_confirmed = False
    st.session_state.plugin_abstract_approved = {}
    st.session_state.plugin_pending_widget_values = {}
    st.rerun()

st.sidebar.divider()
st.sidebar.subheader("🔒 Export Privacy Mode")
strict_vector_only = st.sidebar.checkbox(
    "Strict Vector-Only (no text abstracts exported)",
    value=True,
    help="Strictest privacy mode: ONLY 384-dimensional mathematical vectors and structured metadata (TRL, timeline) are sent to the Black Box. Zero free text or AI summaries leave this machine.",
)

if st.session_state.plugin_prev_strict_mode and not strict_vector_only:
    for rec in st.session_state.analyzed_records:
        rec["include_in_export"] = False
        st.session_state[f"inc_{rec['node_id']}"] = False
    st.session_state.plugin_review_confirmed = False
    st.session_state.plugin_abstract_approved = {}
st.session_state.plugin_prev_strict_mode = strict_vector_only

if strict_vector_only:
    st.sidebar.success("🛡️ **Strict Vector-Only active:** 0 characters of free text leave this machine.")
    use_llm_sanitizer = False
    ollama_url = DEFAULT_OLLAMA_URL
else:
    st.sidebar.warning(
        "⚠️ **Reduced Privacy Warning:** Disabling *Strict Vector-Only* allows human-readable text abstracts to leave this machine. "
        "All node inclusion checkboxes have been unchecked by default — review and explicitly select each outgoing node."
    )
    st.sidebar.subheader("🤖 Local Pre-Sanitization (Option B)")
    st.sidebar.caption(f"Local LLM engine: `{LLM_MODEL}` via Ollama")
    use_llm_sanitizer = st.sidebar.checkbox(f"Use local Ollama ({LLM_MODEL}) for summarization", value=True)
    ollama_url = st.sidebar.text_input("Ollama API URL:", value=DEFAULT_OLLAMA_URL)

st.sidebar.divider()
st.sidebar.subheader("🛡️ Differential Privacy (DP)")
dp_sigma = st.sidebar.slider(
    "Differential Privacy Noise (σ):",
    min_value=0.000,
    max_value=0.050,
    value=0.010,
    step=0.005,
    format="%.3f",
    help="Injects mild Gaussian noise into 384-dimensional vectors to mitigate Vector Inversion attacks.",
)

st.sidebar.divider()
st.sidebar.subheader("🌐 Black Box Hub Connection (Hybrid)")
hub_url = st.sidebar.text_input("Black Box Hub API URL:", value=DEFAULT_HUB_URL)
if st.session_state.plugin_hub_auth_verified:
    st.sidebar.success(f"🔓 Hub Auth Active ({st.session_state.plugin_hub_auth_username})")
else:
    st.sidebar.warning("🔒 Hub Sign-In Required Before Push")

if st.sidebar.button("Test Hub Connection", width="stretch"):
    reachable, auth_ready, cfg_by, cfg_comp = check_hub_health(hub_url)
    if reachable and auth_ready:
        who_txt = f" (configured by {cfg_by} @ {cfg_comp})" if cfg_comp else ""
        st.sidebar.success(f"✅ Hub reachable (push-only) & Hub password active{who_txt}!")
    elif reachable:
        st.sidebar.warning("⚠️ Hub is running, but nobody has signed in to Black Box Hub yet. Please sign in to Black Box Hub first.")
    else:
        st.sidebar.warning("⚠️ Hub is unreachable. Offline export (.vectors.json) remains fully available.")


# ==========================================
# MAIN UI & PROGRAMMATIC STEP NAVIGATION BAR
# ==========================================
st.markdown(f"<div class='main-header'>🔌 Private Data Gateway — {html.escape(company_name)}</div>", unsafe_allow_html=True)
st.markdown(
    f"<div class='sub-header'>Local data analysis and vectorization prior to Black Box collaboration (signed in as <strong>{st.session_state.plugin_username}</strong> — <em>{user_role}</em>).</div>",
    unsafe_allow_html=True,
)

if strict_vector_only:
    st.markdown(
        "<div class='privacy-banner'>🔒 <strong>Strict Vector-Only Guarantee (Strictest Mode):</strong> Original files, raw descriptions, project names, contacts, <strong>and all text abstracts</strong> remain 100% on this machine. Only 384-dimensional mathematical vectors and structured metadata (TRL, timeline) are sent to the Black Box layer after Hub authentication.</div>",
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        "<div class='security-warning-banner'>⚠️ <strong>Reduced Privacy Mode (Option B — Text Abstracts Enabled):</strong> "
        "Disabling <em>Strict Vector-Only</em> lowers privacy because human-readable pre-sanitized abstracts will be included in the exported package. "
        "Original files, project names, and contacts remain local, but <strong>all nodes are unchecked by default</strong> and require your explicit review confirmation before transmission.</div>",
        unsafe_allow_html=True,
    )

# Interactive step bar (supports both automatic transitions and manual tab switching)
active_step = st.session_state.plugin_active_step
nav_col1, nav_col2, nav_col3 = st.columns(3)
with nav_col1:
    if st.button(
        "1️⃣ Data Ingestion & Analysis",
        key="nav_step_1",
        type="primary" if active_step == STEP_INGEST else "secondary",
        width="stretch",
    ):
        st.session_state.plugin_active_step = STEP_INGEST
        st.session_state.plugin_flash_message = None
        st.rerun()
with nav_col2:
    if st.button(
        "2️⃣ Review & Send to Black Box",
        key="nav_step_2",
        type="primary" if active_step == STEP_REVIEW else "secondary",
        width="stretch",
    ):
        st.session_state.plugin_active_step = STEP_REVIEW
        st.session_state.plugin_flash_message = None
        st.rerun()
with nav_col3:
    if st.button(
        "3️⃣ Local Vault & Contact Release",
        key="nav_step_3",
        type="primary" if active_step == STEP_VAULT else "secondary",
        width="stretch",
    ):
        st.session_state.plugin_active_step = STEP_VAULT
        st.session_state.plugin_flash_message = None
        st.rerun()

st.divider()

# Display one-time confirmation message when automatically transitioning between steps
if st.session_state.plugin_flash_message:
    st.success(st.session_state.plugin_flash_message)
    st.session_state.plugin_flash_message = None


# ==========================================
# STEP 1: LOCAL INGESTION & ANALYSIS
# ==========================================
if active_step == STEP_INGEST:
    st.subheader(f"Step 1 — Load {company_name}'s confidential documents")
    if is_auditor:
        st.warning("📋 **Compliance Auditor (Read-Only Mode):** Document ingestion is disabled for this role. Sign out and sign in as `Scout / Analyst` or `Deal Approver` to process documents.")
    else:
        uploaded_files = st.file_uploader(
            "Select PDF, TXT, or JSON files (processed strictly locally):",
            type=["pdf", "txt", "json"],
            accept_multiple_files=True,
            key=st.session_state.plugin_uploader_key,
        )

        col_run, col_clear = st.columns([3, 1], vertical_alignment="center")
        with col_run:
            run_btn_label = (
                "⚙️ Analyze & Vectorize Locally (Strict Vector-Only)"
                if strict_vector_only
                else "⚙️ Analyze, Pre-Sanitize & Vectorize Locally"
            )
            run_local_analysis = st.button(run_btn_label, type="primary", width="stretch")
        with col_clear:
            if st.button("🗑️ Clear", width="stretch"):
                st.session_state.analyzed_records = []
                st.session_state.plugin_uploader_key = str(uuid.uuid4())
                st.rerun()

        if run_local_analysis:
            if not uploaded_files:
                st.warning("Please upload at least one PDF, TXT, or JSON file first.")
            else:
                raw_projects, skipped_private = parse_local_files(uploaded_files)
                if not raw_projects:
                    st.warning("No shareable projects were found in the uploaded files.")
                else:
                    embedder = load_local_embedder()
                    progress = st.progress(0, text="Starting local vectorization...")
                    results = []
                    prefix = safe_slug(company_name).upper()[:8]

                    for idx, proj in enumerate(raw_projects):
                        progress.progress(
                            (idx + 1) / len(raw_projects),
                            text=f"Processing project {idx + 1}/{len(raw_projects)}: {proj['name']}...",
                        )
                        node_id = f"{prefix}_NODE_{idx + 1:03d}"
                        masked_label = f"{company_name} Protected Initiative #{idx + 1}"

                        concept_text = f"{proj['description']} {' '.join(proj['technologies'])}".strip()
                        needs_text = " ".join(proj["needs"]).strip()
                        offers_text = " ".join(proj["offers"]).strip()

                        has_needs = bool(needs_text)
                        has_offers = bool(offers_text)

                        raw_concept_vec = embedder.encode(concept_text if concept_text else proj["name"])
                        concept_vec = apply_dp_noise(raw_concept_vec, dp_sigma).tolist()

                        if has_needs:
                            needs_vec = apply_dp_noise(embedder.encode(needs_text), dp_sigma).tolist()
                        else:
                            needs_vec = [0.0] * len(concept_vec)

                        if has_offers:
                            offers_vec = apply_dp_noise(embedder.encode(offers_text), dp_sigma).tolist()
                        else:
                            offers_vec = [0.0] * len(concept_vec)

                        sanitized_abstract, sanitizer_method = sanitize_project_locally(
                            proj,
                            company_name=company_name,
                            strict_vector_only=strict_vector_only,
                            use_llm=use_llm_sanitizer,
                            ollama_url=ollama_url,
                        )

                        results.append({
                            "node_id": node_id,
                            "masked_label": masked_label,
                            "real_name": proj["name"],
                            "contact": proj["contact"],
                            "source_file": proj["source_file"],
                            "raw_description": proj["description"],
                            "technologies": proj["technologies"],
                            "needs": proj["needs"],
                            "offers": proj["offers"],
                            "trl": proj["trl"],
                            "ipr": proj["ipr"],
                            "start": proj["start"],
                            "end": proj["end"],
                            "has_needs": has_needs,
                            "has_offers": has_offers,
                            "sanitized_abstract": sanitized_abstract,
                            "sanitizer_method": sanitizer_method,
                            "concept_vec": concept_vec,
                            "needs_vec": needs_vec,
                            "offers_vec": offers_vec,
                            "include_in_export": bool(strict_vector_only),
                        })

                    progress.empty()
                    st.session_state.analyzed_records = results
                    st.session_state.plugin_review_confirmed = False
                    st.session_state.plugin_abstract_approved = {}
                    for r_item in results:
                        st.session_state[f"inc_{r_item['node_id']}"] = r_item["include_in_export"]
                        st.session_state.pop(f"abs_{r_item['node_id']}", None)
                        st.session_state.plugin_pending_widget_values.pop(f"abs_{r_item['node_id']}", None)
                    save_to_local_vault(company_name, results)
                    skipped_note = f" (Skipped {skipped_private} private project(s) with `share: false`.)" if skipped_private > 0 else ""
                    st.session_state.plugin_flash_message = (
                        f"✅ Analyzed and vectorized {len(results)} project(s) locally!{skipped_note} "
                        f"Confidential identifiers saved strictly to `{get_vault_path(company_name)}`. "
                        "Automatically moved to Step 2: Review & Send to Black Box."
                    )
                    st.session_state.plugin_active_step = STEP_REVIEW
                    st.rerun()


# ==========================================
# STEP 2: HUMAN-IN-THE-LOOP REVIEW, HUB AUTH & HYBRID EXPORT
# ==========================================
elif active_step == STEP_REVIEW:
    st.subheader("Step 2 — Review what stays local vs. what is sent to the Black Box")
    records = st.session_state.analyzed_records

    if not records:
        st.info("No analyzed documents in this session yet. Analyze your documents in Step 1 first.")
        if st.button("← Go to Step 1: Data Ingestion & Analysis", type="primary"):
            st.session_state.plugin_active_step = STEP_INGEST
            st.rerun()
    else:
        if strict_vector_only:
            st.markdown(
                "<div class='strict-banner'>🛡️ <strong>Strict Vector-Only Active:</strong> No <code>sanitized_abstract</code> text fields are included in the exported <code>.vectors.json</code> package — only mathematical vectors and structured metadata.</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<div class='security-warning-banner'>⚠️ <strong>Security Notice — Strict Vector-Only Disabled:</strong> "
                "Exporting text abstracts weakens zero-text privacy compared to Strict Vector-Only mode. "
                "Every node below starts <strong>unchecked</strong> by default — inspect each abstract carefully and select only the nodes you approve for export.</div>",
                unsafe_allow_html=True,
            )

        for i, rec in enumerate(records):
            with st.expander(f"{rec['node_id']} — {rec['real_name']} (TRL: {rec['trl']})", expanded=(i == 0)):
                rec["include_in_export"] = st.checkbox(
                    "Include this node in the Black Box vector package",
                    value=rec["include_in_export"],
                    disabled=is_auditor,
                    key=f"inc_{rec['node_id']}",
                )
                col_local, col_safe = st.columns(2)

                with col_local:
                    raw_snippet = (rec["raw_description"][:180] + "...") if len(rec["raw_description"]) > 180 else rec["raw_description"]
                    st.markdown(
                        f"<div class='vault-box'><strong>🔴 STAYS LOCAL (Never Leaves Machine)</strong><br>"
                        f"<strong>Real Name:</strong> {rec['real_name']}<br>"
                        f"<strong>Contact Person:</strong> {rec['contact']}<br>"
                        f"<strong>Source File:</strong> {rec['source_file']}<br>"
                        f"<strong>Raw Description (excerpt):</strong> {raw_snippet}</div>",
                        unsafe_allow_html=True,
                    )

                with col_safe:
                    mode_label = "Strict Vector-Only (0 characters of text)" if strict_vector_only else rec["sanitizer_method"]
                    st.markdown(
                        f"<div class='safe-box'><strong>🔵 SENT TO BLACK BOX (Safe Package)</strong><br>"
                        f"<strong>Node ID:</strong> <code>{rec['node_id']}</code><br>"
                        f"<strong>Masked Label:</strong> {rec['masked_label']}<br>"
                        f"<strong>TRL:</strong> {rec['trl']} | <strong>Timeline:</strong> {rec['start'] or '—'} – {rec['end'] or '—'}<br>"
                        f"<strong>Vectors:</strong> Concept ✅ | Needs {'✅' if rec['has_needs'] else '—'} | Offers {'✅' if rec['has_offers'] else '—'}<br>"
                        f"<strong>Privacy Mode:</strong> {mode_label}</div>",
                        unsafe_allow_html=True,
                    )

                if not strict_vector_only:
                    nid = rec["node_id"]
                    nid_slug = safe_slug(nid)
                    abs_widget_key = f"abs_{nid}"
                    default_abs = rec.get("sanitized_abstract") or rule_based_sanitize(
                        {"needs": [1] if rec["has_needs"] else [], "offers": [1] if rec["has_offers"] else [], "trl": rec["trl"], "ipr": rec["ipr"]}
                    )
                    # Apply any queued value BEFORE instantiating the text_area widget (avoids StreamlitWidgetAlreadyInstantiatedError)
                    if abs_widget_key in st.session_state.plugin_pending_widget_values:
                        st.session_state[abs_widget_key] = st.session_state.plugin_pending_widget_values.pop(abs_widget_key)
                    elif abs_widget_key not in st.session_state:
                        st.session_state[abs_widget_key] = default_abs

                    current_abstract = str(st.session_state[abs_widget_key])
                    approved_snapshot = st.session_state.plugin_abstract_approved.get(nid)
                    is_abs_verified = bool(approved_snapshot and approved_snapshot == current_abstract.strip())

                    frame_key = f"abs_frame_verified_{nid_slug}" if is_abs_verified else f"abs_frame_unverified_{nid_slug}"
                    with make_keyed_container(frame_key):
                        if is_abs_verified:
                            st.markdown(
                                "<div class='abs-status-green'>🟢 Abstract Confirmed — Read, Edited & Approved for Export</div>",
                                unsafe_allow_html=True,
                            )
                        else:
                            st.markdown(
                                "<div class='abs-status-red'>🔴 Unverified Abstract — Read, Edit & Confirm Before Sending</div>",
                                unsafe_allow_html=True,
                            )

                        col_abs_text, col_abs_btn = st.columns([2.7, 1.3], vertical_alignment="center")
                        with col_abs_text:
                            edited_abstract = st.text_area(
                                "Review or edit pre-sanitized abstract (Option B):",
                                height=110,
                                disabled=is_auditor,
                                key=abs_widget_key,
                            )
                            rec["sanitized_abstract"] = edited_abstract

                        # Auto-invalidate verification if user edited the text after confirming
                        if is_abs_verified and edited_abstract.strip() != approved_snapshot:
                            st.session_state.plugin_abstract_approved.pop(nid, None)
                            st.rerun()

                        with col_abs_btn:
                            if not is_abs_verified:
                                if st.button(
                                    "✅ Confirm Abstract Safe to Send",
                                    key=f"btn_confirm_abs_{nid_slug}",
                                    disabled=is_auditor or (not edited_abstract.strip()),
                                    width="stretch",
                                ):
                                    st.session_state.plugin_abstract_approved[nid] = edited_abstract.strip()
                                    rec["sanitized_abstract"] = edited_abstract
                                    st.rerun()
                                st.caption("Certify that you have read & edited this abstract and are certain it is safe to send.")
                            else:
                                if st.button(
                                    "🟢 Verified (Click to Unlock)",
                                    key=f"btn_revoke_abs_{nid_slug}",
                                    disabled=is_auditor,
                                    width="stretch",
                                ):
                                    st.session_state.plugin_abstract_approved.pop(nid, None)
                                    st.rerun()
                                st.caption("Abstract locked as verified. Editing the text will require re-confirmation.")

                            if not is_auditor and (not rec.get("sanitizer_method", "").startswith("Local Ollama")):
                                if st.button(
                                    f"🤖 Generate with {LLM_MODEL}",
                                    key=f"btn_regen_s2_{nid_slug}",
                                    width="stretch",
                                ):
                                    proj_tmp = {
                                        "name": rec["real_name"],
                                        "contact": rec["contact"],
                                        "source_file": rec["source_file"],
                                        "description": rec.get("raw_description", ""),
                                        "technologies": rec.get("technologies", []),
                                        "needs": rec.get("needs", []),
                                        "offers": rec.get("offers", []),
                                        "trl": rec["trl"],
                                        "ipr": rec["ipr"],
                                    }
                                    with st.spinner(f"Generating sanitized abstract locally for {nid}..."):
                                        new_abs, new_meth = sanitize_project_locally(
                                            proj_tmp,
                                            company_name=company_name,
                                            strict_vector_only=False,
                                            use_llm=True,
                                            ollama_url=ollama_url,
                                        )
                                    rec["sanitized_abstract"] = new_abs or ""
                                    rec["sanitizer_method"] = new_meth
                                    # Queue update for next run before text_area instantiation
                                    st.session_state.plugin_pending_widget_values[abs_widget_key] = new_abs or ""
                                    st.session_state.plugin_abstract_approved.pop(nid, None)
                                    st.rerun()

                st.markdown(
                    f"<div class='vector-preview'>Concept vector (σ={dp_sigma:.3f}): {format_vector_preview(rec['concept_vec'])}</div>",
                    unsafe_allow_html=True,
                )

        st.divider()
        package = build_safe_vector_package(company_name, records, dp_sigma, strict_vector_only)
        package_bytes = json.dumps(package, ensure_ascii=False, indent=2).encode("utf-8")
        export_filename = f"{safe_slug(company_name)}.vectors.json"

        st.markdown(
            f"**Ready-to-send package:** `{len(package['vector_nodes'])}` node(s) | "
            f"`raw_text_included: False` | `contacts_included: False` | `strict_vector_only: {strict_vector_only}`"
        )

        if is_auditor:
            st.warning("📋 **Compliance Auditor (Read-Only Mode):** Exporting or transmitting packages is disabled for this role.")
        else:
            # Extra Security Layer: Black Box Hub Sign-In before transmitting vectors
            render_hub_auth_gate(
                hub_url=hub_url,
                company_name=company_name,
                user_role=user_role,
                form_key="tab2_hub_auth",
                purpose_text="pushing vectors to Black Box Hub",
            )

            has_selected_nodes = len(package["vector_nodes"]) > 0
            unverified_included = []
            if not strict_vector_only:
                for rec in records:
                    if rec.get("include_in_export", False):
                        nid = rec["node_id"]
                        cur_txt = (rec.get("sanitized_abstract") or "").strip()
                        if not cur_txt or st.session_state.plugin_abstract_approved.get(nid) != cur_txt:
                            unverified_included.append(nid)

            all_abstracts_verified = len(unverified_included) == 0

            if not has_selected_nodes:
                st.warning("Select at least one node above (`Include this node in the Black Box vector package`) before sending or downloading.")
            elif not all_abstracts_verified:
                unv_list = ", ".join(f"`{nid}`" for nid in unverified_included)
                st.error(
                    f"🔴 **Abstract Confirmation Required:** Click **Confirm Abstract Safe to Send** (turning the red frame green) "
                    f"for every selected node before proceeding: {unv_list}"
                )

            review_confirmed = st.checkbox(
                "I confirm that I have reviewed all outgoing data above and verified that it is safe to send to Black Box Hub.",
                value=st.session_state.plugin_review_confirmed,
                key="chk_step2_review_confirm",
            )
            st.session_state.plugin_review_confirmed = review_confirmed
            if not review_confirmed:
                st.caption("🔒 Outbound transmission and offline download remain locked until you confirm that you have reviewed all outgoing data.")

            col_http, col_download = st.columns(2, vertical_alignment="center")
            with col_http:
                push_disabled = (
                    (not st.session_state.plugin_hub_auth_verified)
                    or (not review_confirmed)
                    or (not has_selected_nodes)
                    or (not all_abstracts_verified)
                )
                if st.button(
                    "🚀 Push Directly to Black Box Hub (HTTP)",
                    type="primary",
                    width="stretch",
                    disabled=push_disabled,
                ):
                    ok, status_code, msg = push_json_to_hub(
                        hub_url=hub_url,
                        endpoint="/api/ingest",
                        payload=package,
                        hub_password=st.session_state.plugin_hub_auth_password,
                        hub_username=st.session_state.plugin_hub_auth_username,
                        user_role=user_role,
                    )
                    if ok:
                        st.session_state.plugin_flash_message = (
                            f"✅ {msg} Automatically moved to Step 3: Local Vault & Double Opt-In Release."
                        )
                        st.session_state.plugin_active_step = STEP_VAULT
                        st.rerun()
                    else:
                        if status_code in (401, 403):
                            st.session_state.plugin_hub_auth_verified = False
                            st.session_state.plugin_hub_auth_password = ""
                            st.error(f"🚨 {msg} Please sign in to Black Box Hub again.")
                        else:
                            st.error(msg)

            with col_download:
                download_disabled = (not review_confirmed) or (not has_selected_nodes) or (not all_abstracts_verified)
                st.download_button(
                    label=f"💾 Download {export_filename} (Offline Transfer)",
                    data=package_bytes,
                    file_name=export_filename,
                    mime="application/json",
                    width="stretch",
                    disabled=download_disabled,
                    on_click=advance_to_vault_after_download,
                    args=(export_filename,),
                )


# ==========================================
# STEP 3: LOCAL VAULT & DOUBLE OPT-IN CONTACT RELEASE
# ==========================================
else:
    st.subheader(f"Step 3 — 🔐 {company_name} Local Vault & Contact Release")
    st.markdown(
        "Because the Black Box Hub never receives real project names or contact details in the vector package, "
        "the company's **Deal Approver** can release a specific match (`node_id`) from here only after Double Opt-In approval."
    )
    st.caption(
        "🛡️ **Strict Push-Only Security:** To minimize attack surface, this Private Data Gateway only sends outbound data. "
        "To permanently remove already-pushed vector packages or revoke released contacts, sign in to **Black Box Hub** as Deal Approver and open **3. Manage & Erase Own Company Data**."
    )

    vault = load_local_vault(company_name)
    vault_nodes = vault.get("nodes", {})

    if not vault_nodes:
        st.info(f"No local vault records saved for **{company_name}** yet. Analyze documents in Step 1 first.")
        if st.button("← Go to Step 1: Data Ingestion & Analysis", type="primary"):
            st.session_state.plugin_active_step = STEP_INGEST
            st.rerun()
    else:
        node_ids = list(vault_nodes.keys())
        selected_node_id = st.selectbox(
            "Select Node ID:",
            node_ids,
            format_func=lambda nid: f"{nid} — {vault_nodes[nid]['real_name']} ({vault_nodes[nid]['contact']})",
        )
        node_info = vault_nodes[selected_node_id]

        st.markdown(
            f"<div class='vault-box'><strong>Local Vault Record for <code>{html.escape(selected_node_id)}</code>:</strong><br>"
            f"<strong>Real Project Name:</strong> {html.escape(str(node_info['real_name']))}<br>"
            f"<strong>Contact Person:</strong> {html.escape(str(node_info['contact']))}<br>"
            f"<strong>IPR / Patents:</strong> {html.escape(', '.join(node_info.get('ipr', [])) or 'Not specified')}</div>",
            unsafe_allow_html=True,
        )

        if not is_approver:
            st.warning(
                f"🔒 **Role Restriction ({user_role}):** Releasing confidential contact identities from the local vault requires the **Deal Approver** role. "
                "Use **Sign Out / Switch User** in the sidebar to sign in as a Deal Approver."
            )
        else:
            render_hub_auth_gate(
                hub_url=hub_url,
                company_name=company_name,
                user_role=user_role,
                form_key="tab3_hub_auth",
                purpose_text="releasing vault contact details to Black Box Hub",
            )

            release_payload = {
                "schema": "blackbox_contact_release_v1",
                "released_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "company_name": company_name,
                "node_id": selected_node_id,
                "real_name": node_info["real_name"],
                "contact": node_info["contact"],
                "ipr": node_info.get("ipr", []),
            }

            col_release_http, col_release_dl = st.columns(2, vertical_alignment="center")
            with col_release_http:
                release_disabled = not st.session_state.plugin_hub_auth_verified
                if st.button(
                    "🔓 Release Contact to Black Box Hub (HTTP)",
                    type="primary",
                    width="stretch",
                    disabled=release_disabled,
                ):
                    ok, status_code, msg = push_json_to_hub(
                        hub_url=hub_url,
                        endpoint="/api/release_contact",
                        payload=release_payload,
                        hub_password=st.session_state.plugin_hub_auth_password,
                        hub_username=st.session_state.plugin_hub_auth_username,
                        user_role=user_role,
                    )
                    if ok:
                        st.success(f"✅ Contact released to Hub for `{selected_node_id}`! ({msg})")
                    else:
                        if status_code in (401, 403):
                            st.session_state.plugin_hub_auth_verified = False
                            st.session_state.plugin_hub_auth_password = ""
                            st.error(f"🚨 {msg} Please sign in to Black Box Hub again.")
                        else:
                            st.error(msg)
            with col_release_dl:
                st.download_button(
                    label=f"📥 Download Release Key (release_{selected_node_id}.json)",
                    data=json.dumps(release_payload, ensure_ascii=False, indent=2).encode("utf-8"),
                    file_name=f"release_{selected_node_id}.json",
                    mime="application/json",
                    width="stretch",
                )
