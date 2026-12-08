# Security and Deployment Posture

**Status: this application is NOT safe to expose to the public internet as-is.**

This document states exactly what protection exists today, what does not, and what
must be added before any public deployment. It is written so a reviewer can verify each
claim against the code.

---

## 1. Summary

| Area | Current state | Safe for public deployment? |
|---|---|---|
| Authentication | **None** | **No** |
| Authorisation / roles | **None** | **No** |
| CORS | `allow_origins=["*"]` | **No** |
| Rate limiting | **None** | **No** |
| TLS | Not configured (HTTP only) | **No** |
| Upload size limit | 25 MB enforced | Partial |
| Upload content validation | CSV parse + schema validation | Partial |
| Path traversal (plots) | Guarded | Yes |
| Path traversal (SPA) | Guarded | Yes |
| Raw-row exposure | Value-free previews; no raw rows in DB | Yes |
| Error message leakage | Structured detail messages, no stack traces | Partial |

---

## 2. What has NO protection (verify by reading the code)

### 2.1 No authentication on any endpoint

Every one of the 24 routes is anonymous. There is no `Depends(...)` auth dependency
anywhere in `backend/app/api/`. Anyone who can reach the port can:

- `POST /api/datasets/upload` — upload arbitrary CSVs, consuming disk
- `POST /api/training/run` — **start expensive training jobs** (CPU denial of service)
- `DELETE /api/datasets/{id}` — **destroy another user's dataset and its retained file**
- `POST /api/predictions` — score unlimited records
- `GET /api/models/{run}/report` — read every metric and hyperparameter

The destructive and expensive operations are the immediate concern.

### 2.2 CORS allows any origin

```python
app.add_middleware(CORSMiddleware, allow_origins=["*"], ...)
```

Any website can call this API from a visitor's browser. Combined with the absence of
authentication, a malicious page can drive the API on behalf of anyone who has it
open on localhost.

### 2.3 No rate limiting

No throttling on uploads, training, or predictions. Training is a background thread, so
repeated `POST /api/training/run` calls queue unbounded work and will exhaust CPU/memory.

### 2.4 No TLS

The server speaks plain HTTP. Any credentials or borrower data added later would travel
in clear text.

---

## 3. What IS protected (and how)

| Control | Implementation | Where |
|---|---|---|
| Upload size cap | 25 MB, checked before parsing | `api/datasets.py` `MAX_UPLOAD_BYTES` |
| PII never returned | Value-free previews; responses scrubbed of path-like keys | `services/privacy.py` |
| No raw rows in SQLite | Only aggregates; `sample_csv` column removed by migration | `services/store.py` |
| Plot path traversal | Resolved and confined to `artifacts/`, `.png` only | `api/models.py` |
| SPA path traversal | Resolved and confined to `frontend/dist` | `main.py` `serve_spa` |
| Secrets | `.env.example` holds placeholders only; `.env` git-ignored | `.gitignore`, `.env.example` |
| No external AI calls | No outbound AI service is contacted by this code | (nothing to find) |
| Sentinel-PII coverage | 12 tests assert no leak through any endpoint | `tests/test_privacy.py` |

The privacy controls are genuine and tested. The *access* controls are entirely absent.

---

## 4. Required before public deployment

Treat this as a minimum checklist, not a complete security programme.

### 4.1 Authentication (blocking)

Add an auth dependency to every non-health route. Any of:

- API keys for machine clients plus session/OIDC login for humans,
- an OAuth2/OIDC provider with short-lived tokens,
- mTLS if it is service-to-service only.

```python
# sketch — NOT implemented in this repository
from fastapi import Depends, HTTPException, Security
from fastapi.security import HTTPBearer

_bearer = HTTPBearer(auto_error=True)

def require_user(creds=Security(_bearer)):
    claims = verify_token(creds.credentials)   # your identity provider
    if not claims:
        raise HTTPException(status_code=401, detail="Invalid credentials")
    return claims
```

Then apply `dependencies=[Depends(require_user)]` on the routers — except `/health`,
which should stay open for liveness probes.

### 4.2 Authorisation (blocking)

Authentication alone is not enough. Distinguish at least:

- **viewer** — read metrics, SHAP, plots
- **analyst** — upload datasets, run training
- **admin** — delete datasets, change active model

`DELETE /api/datasets/{id}` and `POST /api/training/run` must not be reachable by a
viewer.

### 4.3 CORS restriction (blocking)

Replace `allow_origins=["*"]` with the exact dashboard origin:

```python
allow_origins=["https://fintrust.your-domain.example"]
```

### 4.4 Rate limiting (blocking)

Cap uploads, predictions and especially training runs per identity per unit time.
At minimum, serialise training so only one run executes at a time and bound the queue.

### 4.5 TLS and network controls (blocking)

Terminate TLS at a reverse proxy. Bind the app to a private interface and let the proxy
expose it. Never bind `0.0.0.0` directly to the internet.

### 4.6 Operational hardening (strongly recommended)

- Per-request audit logging (who ran training, who deleted what).
- Disk quota on `artifacts/` — uploads and models accumulate without bound.
- Automated dataset expiry, using the retention endpoint as the contract.
- Dependency scanning (`pip-audit`, `npm audit`) in CI.
- Backups and a tested restore path for the metadata DB.

---

## 5. Recommended architecture if you do deploy

```text
Internet
   │  HTTPS
   ▼
Reverse proxy (TLS, HSTS, request limits)
   │
   ▼
Identity-aware gateway (OIDC / API keys)
   │
   ▼
FastAPI (bound to private interface)
   │
   ├── artifacts/  (dataset-scoped, quota-controlled)
   └── SQLite      (metadata only; move to Postgres for multi-user)
```

Two further changes matter for correctness at scale, independent of security:

- **Training runs in an in-process thread.** With multiple workers, a run started on
  worker A is invisible to worker B. Move to a real job queue (Celery/RQ) before scaling.
- **SQLite is single-writer.** Fine for a demo; use Postgres for concurrent users.

---

## 6. Honest position statement

This project is an **educational prototype submitted as a portfolio task**. It has never
been deployed publicly, has no users, and is not claimed to be production-ready.

The privacy engineering (PII exclusion, value-free previews, no raw rows in the database,
retention manifest) is implemented and covered by tests. The access-control engineering
is **not implemented**. Any public deployment requires the work in section 4 first.

If this were to move toward real use, it would also need model validation, fair-lending
testing, human-review workflow, audit trails, and legal review — see
[`RESPONSIBLE_LENDING.md`](RESPONSIBLE_LENDING.md). None of that exists here.

---

## 7. Reporting

This is a portfolio project with no deployed instance and no user base, so there is no
live vulnerability reporting channel. If you review the code and find a problem, open an
issue on the repository.
