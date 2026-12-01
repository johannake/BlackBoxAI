# 🛡️ Black Box Collaboration Hub & Private Data Gateway

**A Zero-Raw-Data, 100% Local-AI Federated Platform for Confidential B2B R&D Synergy Discovery.**

Black Box Collaboration Hub & Private Data Gateway enables two organizations—or separate business units within the same enterprise—to discover complementary R&D needs, capabilities, and technological synergies **without disclosing raw source documents, trade secrets, project names, or personal contacts**. 
There is also a html-document that works as a demo and shows main functions of the system.

## 🔒 Zero-Raw-Data Operating Principle

* **On-Premise Boundary:** Original PDF, TXT, and JSON documents, raw descriptions, real project titles, and contact persons remain **100% on-premise** inside each company's own firewall within the strictly push-only **Private Data Gateway** (`edge_plugin.py`).
* **Strict Vector-Only by Default:** By default, **0 characters of free text** leave the company's machine—only Differential Privacy–noised 384-dimensional mathematical vectors and structured metadata (TRL, timeline, IPR status) are exported.
* **100% Local AI Stack (Zero Cloud):** All embedding, reranking, sanitization, and synthesis models run locally on CPU hardware without external cloud APIs.
* **Mutual Progressive Disclosure:** If both companies intentionally opt into pre-sanitized conceptual abstracts (Option B), all abstracts and AI-generated synergy explanations remain strictly hidden in the Hub until **both** organizations have exported abstracts and confirmed mutual **Executive Approval**.

## 🏗️ Two-Part Federated Architecture

| Component | File | Role & Trust Boundary |
| :--- | :--- | :--- |
| **Private Data Gateway** | `edge_plugin.py` | Runs on-premise inside each company's firewall (opens **zero** inbound listening ports). Parses PDF/TXT/JSON locally, computes 384-dim Concept/Needs/Offers vectors with Differential Privacy noise ($\sigma$), stores real identifiers in `local_vaults/`, enforces Red-to-Green human verification for optional Option B abstracts, and handles Double Opt-In contact release. |
| **Black Box Collaboration Hub** | `blackbox_hub.py` | Neutral synergy discovery and governance layer (UI on `:8501`, push-only HTTP intake on `:8765`). Enforces PBKDF2-HMAC-SHA256 authentication, 384-dim vector integrity validation, locked RBAC roles, Mode 1 (pure vectors), Mode 2 (Deep Discovery), Mode 3 (own-company data erasure), 90-day Action Plans, and an immutable WORM audit log. |
| **Hardened Container** | `Dockerfile` | Slim Python 3.12 container running as unprivileged `appuser` (UID `10001`) with read-only application files (`0444`) and CPU-only PyTorch. |

### System Topology & Data-Flow Boundaries

![Federated Zero-Raw-Data System Architecture](docs/images/architecture_diagram.png)

### End-to-End System Flow Chart

![End-to-End System Flow Chart](docs/images/flow_chart.png)

## 📸 Screenshots & Demo Walkthrough

The screenshots below illustrate a cross-industry R&D synergy discovery walkthrough between **Sandvik Mining** and **Remedy Entertainment**.

### 1. Private Data Gateway — Strict Vector-Only Mode (Default)
*Side-by-side transparency view showing what stays strictly local vs. what is sent to the Black Box, with `Strict Vector-Only` active (0 characters of free text exported) and Differential Privacy ($\sigma$) enabled.*

![Private Data Gateway — Strict Vector-Only Mode](docs/images/Figure1.png)

### 2. Private Data Gateway — Option B Reduced Privacy Warning & Verification Frame
*Disabling `Strict Vector-Only` triggers amber Reduced Privacy Warnings, unchecks all nodes by default, and requires explicit Red-to-Green human confirmation for every outgoing sanitized abstract.*

![Private Data Gateway — Option B Verification Frame](docs/images/Figure2.png)

### 3. Black Box Collaboration Hub — Partner Selection Window
*After signing in, the user selects Cross-Company Collaboration or Internal Synergy and locks a specific partner package into the workspace.*

![Black Box Hub — Collaboration Partner Selection](docs/images/Figure3.png)

### 4. Black Box Collaboration Hub — Explainable Match Results & Progressive Disclosure Lock
*Result cards display the Analysis Summary Strip, Match Type, Hybrid Confidence / Vector scores, Shared Neutral Themes, TRL compatibility, and a strict Mutual Disclosure Lock keeping abstracts hidden until mutual consent.*

![Black Box Hub — Match Results Card](docs/images/Figure4.png)

### 5. Black Box Collaboration Hub — Unlocked Consent Gatekeeper & 90-Day Action Plan
*Once mutual Executive Approval is confirmed, the Hub unlocks the AI-generated "Why This Match Works" summary, approved sanitized abstracts, Double Opt-In contact release, and a downloadable 90-day Collaboration Action Plan.*

![Black Box Hub — Unlocked Consent Gatekeeper and Action Plan](docs/images/Figure5.png)

### 6. Black Box Collaboration Hub — Compliance & Security Audit Log
*Dedicated read-only Flight Recorder dashboard for `Compliance Auditor` roles over the append-only JSONL audit ledger with CSV export.*

![Black Box Hub — Compliance and Security Audit Log](docs/images/Figure6.png)

## 🤖 Local AI & Matching Stack

* **Semantic Embeddings & Neutral Themes:** `all-MiniLM-L6-v2` (384-dimensional unit-normalized vectors for Concept, Needs, and Offers; also maps matched vectors against a public taxonomy of **25 neutral R&D themes**).
* **Deep-Discovery Reranking (Mode 2):** `cross-encoder/ms-marco-MiniLM-L-6-v2` (joint pairwise semantic verification; Hybrid Confidence = `0.5 × Vector Similarity + 0.5 × Cross-Encoder Probability`).
* **Local Sanitization, Synthesis & Roadmaps:** Lightweight local Ollama model `qwen2.5:3b` (with regex leak scrubbing and deterministic fallbacks if Ollama is offline).

## ✨ Key Features

### Private Data Gateway (`edge_plugin.py`)
* **3-Step Guided Workflow:** *(1) Data Ingestion & Analysis → (2) Review & Send to Black Box → (3) Local Vault & Contact Release*.
* **Strict Vector-Only Mode (Default):** Exports only 384-dim vectors and structured metadata (TRL, timeline, needs/offers flags, IPR status).
* **Option B — Local Pre-Sanitization with Human Verification:** Disabling *Strict Vector-Only* triggers amber **Reduced Privacy Warnings**, unchecks all nodes by default, wraps every editable abstract in an interactive **Red-to-Green confirmation frame** (*Confirm Abstract Safe to Send*), and requires a final outbound review sign-off.
* **Differential Privacy ($\sigma$):** Adjustable Gaussian noise (`0.000`–`0.050`, default `0.010`) with unit-length L2 re-normalization to mitigate Vector Inversion attacks.
* **Hybrid Outbound Transfer:** Push directly via authenticated one-way HTTP (`POST /api/ingest`) or download `<company>.vectors.json` for completely offline transfer.
* **On-Premise Identity Vault:** Real project names, contacts, and IPR lists stay strictly in `local_vaults/vault_<company>.json` behind anonymous `node_id`s until a **Deal Approver** releases a matched node.

### Black Box Collaboration Hub (`blackbox_hub.py`)
* **Partner Selection & File Visibility:** Lock a specific collaboration partner (Cross-Company or Internal Synergy) immediately after sign-in, and hide/restore older `.vectors.json` files non-destructively.
* **Mode 1 — Synergy Matcher (Pure 384-dim Vectors):** Cosine similarity across Concept, Needs, and Offers with a strict `AND` threshold rule, timeline overlap, 25 shared neutral R&D themes, TRL compatibility interpretation, and local resolution of your own document names while partner nodes remain masked.
* **Mode 2 — Deep Discovery (Sanitized Abstracts + AI):** Top-5 vector retrieval followed by Cross-Encoder reranking, protected by a 6-query anti-inference session cap.
* **Mutual Consent Gatekeeper & 90-Day Action Plan:** Unlocks the AI-generated *"Why This Match Works — Mutual Synergy Summary"*, approved sanitized abstracts, released vault contacts, and a downloadable **90-Day Collaboration Action Plan** (`.md`) with an automatically appended **Mutual Confidentiality & Fair-Dealing Commitment**.
* **Mode 3 — Own-Company Data Sovereignty:** Deal Approvers can permanently delete specific vector nodes, revoke released contacts, or erase all of their own company's data from the Hub without affecting partner datasets.
* **Compliance & Security Audit Log:** Read-only *Flight Recorder* dashboard for `Compliance Auditor` roles over the append-only `audit_logs/blackbox_audit.jsonl` ledger with CSV export.

## 🔐 Security & Governance Controls

* **Zero-Raw-Text Enforcement:** Hub rejects raw files and forbidden JSON keys (`raw_description`, `contact`, `email`, `real_name`, etc.).
* **384-Dim Mathematical Vector Validator:** Enforces exact dimension `384`, finite floats (rejects `NaN`/`Inf`/`bool`), L2 unit-norm bounds `[0.85, 1.15]`, and a `10 MB` HTTP payload cap.
* **PBKDF2 Auth & Scoped Brute-Force Lockout:** Hub session password stored with salted `PBKDF2-HMAC-SHA256` (200,000 iterations); locks out per `IP + sender + company` for 60s after 5 failed attempts; UTF-8 Base64 auth headers.
* **Anti-Inference & Locked RBAC:** Blocks `<6`-word manual queries, enforces 6-query caps on Mode 2 and Mode 1 manual searches, and locks sign-in roles (`Deal Approver`, `Scout / Analyst`, `Compliance Auditor`) per session.

## 🚀 Quick Start (Local Demo)

### Prerequisites
* Python 3.10+ (3.12 recommended)
* [Ollama](https://ollama.com/) installed locally (optional but recommended for Option B abstracts, post-approval summaries, and streaming 90-day Action Plans)

### 1. Install Dependencies
```bash
pip install streamlit sentence-transformers scikit-learn numpy pandas pymupdf
```

### 2. Pull the Local LLM Model (One-Time Setup)
```bash
ollama pull qwen2.5:3b
```

### 3. Start the Black Box Collaboration Hub (Terminal 1)
Start the Hub **first** and sign in to establish the active Hub session password (UI on port `8501`, push-only HTTP intake on port `8765`):
```bash
streamlit run blackbox_hub.py --server.port 8501
```
Open `http://localhost:8501`.

### 4. Start Private Data Gateways (Terminals 2 & 3)
Run one Gateway instance per participating company:
```bash
# Company A (e.g., Sandvik Mining)
streamlit run edge_plugin.py --server.port 8502

# Company B (e.g., Remedy Entertainment)
streamlit run edge_plugin.py --server.port 8503
```
Open `http://localhost:8502` and `http://localhost:8503`.

### Optional: Docker Build
```bash
docker build -t blackbox-edge-plugin:latest .
```

## 📁 Runtime Directory Structure

```text
.
├── blackbox_hub.py                # Neutral Black Box Collaboration Hub (UI :8501 + HTTP :8765)
├── edge_plugin.py                 # On-Premise Private Data Gateway (strictly push-only)
├── Dockerfile                     # Hardened non-root container image (UID 10001)
├── docs/
│   └── images/                    # Architecture diagram, flow chart, and Figure1–Figure6 screenshots
├── local_vaults/                  # On-premise confidential identity vaults (never leaves machine)
├── hub_data/
│   ├── inbox/                     # Validated .vectors.json packages received by the Hub
│   ├── releases/                  # Contact release records unlocked after Double Opt-In
│   ├── hub_auth.json              # Active Hub session's salted PBKDF2-HMAC-SHA256 hash
│   └── hidden_inbox_files.json    # Non-destructive UI visibility index
└── audit_logs/
    └── blackbox_audit.jsonl       # Immutable append-only security & governance audit log
```

## 🗺️ Production Roadmap

The current prototype uses Python's built-in `ThreadingHTTPServer` for zero-setup local demonstration. For multi-organization production deployments, the architecture is designed to extend cleanly to:

* **Production API & Transport Security:** Standalone `FastAPI + Uvicorn` intake service behind a reverse proxy (`Nginx`, `Caddy`, or `Traefik`) enforcing **TLS 1.3** and **mutual TLS (mTLS)** client certificates.
* **Enterprise Identity & Confidential Computing:** Corporate SSO (`OIDC`/`SAML`) for RBAC, hardware-attested Confidential Computing enclaves (e.g., AWS Nitro / Azure Confidential VMs), and Secure Multi-Party Computation (SMPC).
* **Dataspace Interoperability:** Eclipse Dataspace Components (**EDC**) / IDSA-compliant connectors for European industrial data ecosystems (Gaia-X).
