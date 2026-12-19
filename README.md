# Shelf Hand Classifier

[![CI](https://github.com/waleed23012/shelf-hand-classifier/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/waleed23012/shelf-hand-classifier/actions/workflows/ci.yml)

A small FastAPI service that looks at a cropped image of a shopper's hand at a
supermarket shelf and says whether the hand is **holding a product** or is
**empty**. It is one part of a shelf-monitoring system that compares what the
camera saw being taken with what staff recorded, and flags the differences for
a manager.

AI381 MLOps · Lab 2 (Container + CI)

## Run it (one command)

Requires Docker.

```bash
docker run --rm -p 8000:8000 ghcr.io/waleed23012/shelf-hand-classifier:latest
```

Then open <http://localhost:8000/docs>, or:

```bash
curl http://localhost:8000/health
curl -F "file=@hand.jpg;type=image/jpeg" http://localhost:8000/predict
```

```json
{"label": "holding", "confidence": 0.83, "prob_holding": 0.83, "decision": "HOLDING", "threshold": 0.7}
```

When the model is less sure than `threshold` the decision is `REVIEW`, so a
person checks it instead of the system guessing. Set it per request
(`/predict?threshold=0.6`, allowed 0.5 to 1.0) or for the container with
`-e REVIEW_THRESHOLD=0.6`.

## How it works

```
camera frame -> hand detector -> hand crop -> [ this service ]
                                               DINOv2-base (frozen, 768 features)
                                               -> logistic regression
                                               -> holding / empty + confidence
```

* **DINOv2-base** (Meta, pre-trained on 142M images) turns the crop into 768
  numbers. It is not trained here; it is used as a fixed feature extractor.
* **Logistic regression** on top of those features is the only part trained on
  our data (linear probing): 1,003 hand crops from 29 videos of the MERL
  Shopping dataset.
* Accuracy is **74.9% ± 6.5%** with 5-fold `GroupKFold`, split **by video** so
  frames of the same person never appear in both train and test.

Finding the hand in the frame and the shelf logic that turns "hand left the
shelf holding something" into a *take* event live outside this container.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | `{"status": "ok", "model_loaded": true}` once the model is ready |
| POST | `/predict` | Multipart upload `file` (JPEG, PNG or WebP, 16 px to 5 MB) |

Invalid input (not an image, empty, too small, wrong type, threshold out of
range) returns `422` instead of crashing the server.

## Project layout

```
src/features.py       image -> DINOv2 features (shared by training and serving)
src/train/train.py    extract features, cross-validate, save the classifier
src/app/model.py      load classifier + backbone, predict one image
src/app/main.py       FastAPI app: /health, /predict, input validation
models/               hand_clf.joblib (classifier) + hand_clf.json (metadata)
tests/                pytest suite
Dockerfile            multi-stage, non-root, pinned base, HEALTHCHECK
.github/workflows/    CI
```

## Develop locally

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
ruff check .
pytest                               # fast tests, fake backbone
RUN_SLOW=1 pytest                    # also runs the real DINOv2 (downloads ~350 MB)
python -m uvicorn src.app.main:app --reload
```

Retrain (expects `<root>/holding/*.jpg` and `<root>/empty/*.jpg`):

```bash
python -m src.train.train --data dataset dataset_v2 --out models/hand_clf.joblib
```

Build the image yourself:

```bash
docker build -t shelf-hand-classifier .
docker run --rm -p 8000:8000 shelf-hand-classifier
```

## CI

`.github/workflows/ci.yml`

* **Every pull request:** `ruff` lint and `pytest`.
* **Every push to `main`:** the same, then build the image, scan it with
  **Trivy** (full HIGH/CRITICAL report; the job fails on any CRITICAL issue
  that has a fix), and only then push it to **GHCR** tagged with the full
  commit SHA (plus `latest`). The digest is written to the run summary.
* Every third-party action is pinned to a full commit SHA.
* `main` is protected: changes go through a pull request and CI must pass.

## Design decisions

* **Same feature code for training and serving** (`src/features.py`), so the
  API cannot silently prepare images differently from training
  (training-serving skew).
* **Pinned versions everywhere.** `scikit-learn==1.6.1` matches the version the
  classifier was saved with; a test fails if it drifts. The base image is
  pinned by digest, actions by SHA.
* **DINOv2 is baked into the image at build time** and the container runs
  offline, so it starts without internet and the health check is not waiting
  on a 350 MB download.
* **CPU-only PyTorch** keeps the image around 0.8 GB compressed instead of
  several GB with CUDA, at the cost of slower inference.
* **Fast tests use a stand-in backbone** so CI does not download DINOv2 on
  every pull request; the real backbone is covered by the optional slow test.

## Limitations

* Trained on lab footage from a top-down camera; about half of the crops were
  too ambiguous to label, which caps accuracy. Footage from the real store
  camera (angled 30 to 40 degrees) is the next step.
* Confidences cluster near 50%, so the `REVIEW` threshold should be tuned on
  held-out data rather than fixed at 0.7.
* MERL Shopping is licensed for non-commercial research only.

## Lab 4: infrastructure as code (Terraform)

The deployment is described in [`infra/`](infra/) and runs locally on Docker
(the instructor allowed a local setup instead of Azure).

| File | What it holds |
|---|---|
| `infra/providers.tf` | Docker provider and the remote state backend (Postgres, with locking) |
| `infra/variables.tf` | Names, image tag, port, memory, and the `owner`/`course`/`lab` tags |
| `infra/main.tf` | Network, image (by commit SHA) and the API container with a `/health` check |
| `infra/outputs.tf` | URL, health URL, image, container ID |
| `infra/state/` | One-time setup of the state server (not managed by Terraform) |
| `.github/workflows/infra.yml` | PR: fmt, validate, Trivy scan, plan posted on the PR. Merge: apply + `/health` |

```powershell
# one time: start the state server and save PG_CONN_STR for your user
powershell -ExecutionPolicy Bypass -File infra\state\setup.ps1
cd infra
terraform init
terraform plan
terraform apply
```

## Lab 5: Kubernetes, GitOps, observability, drift and cost

The same model from Labs 2–4, now deployed to Kubernetes with probes, resource
limits, autoscaling, automated GitOps rollouts and Prometheus/Grafana
observability. Everything here was run on a local `minikube` cluster; `COST.md`
estimates the equivalent Azure bill.

### How a release flows

```
git push main ──► CI (.github/workflows/ci.yml)
                   lint + pytest ─► build image (GIT_SHA baked in)
                   ─► Trivy gate ─► push ghcr.io/...:<full SHA>
                                      │
                                      ▼
                   gitops-bump.yml (workflow_run after CI succeeds)
                   opens a PR rewriting deploy/base/kustomization.yaml newTag
                   ─► waits for CI checks ─► squash-merges
                                      │
                                      ▼
                   Argo CD sees the commit, applies deploy/base
                   (Deployment, Service, HPA, Gateway API, ServiceMonitor)
```

1. **CI** (`.github/workflows/ci.yml`) builds the image with
   `--build-arg GIT_SHA=${{ github.sha }}`. `/health` returns it as
   `model_version`, `/metrics` exposes it as the
   `shelf_model_info{version="<sha>"}` gauge, so a running pod can be tied back
   to the exact commit.
2. **GitOps bump** (`.github/workflows/gitops-bump.yml`) runs after CI succeeds
   on `main`, writes the full commit SHA into `deploy/base/kustomization.yaml`
   on a `deploy/bump-*` branch, opens a PR with the `GITOPS_TOKEN` secret
   (a PAT with `repo` scope — PRs opened with `GITHUB_TOKEN` do not trigger
   workflows), waits for the required checks and squash-merges it. The PR is
   needed because `main` is protected and requires both CI checks. The commit
   title starts with `deploy: `, and `gitops-bump.yml` ignores such commits, so
   a bump never triggers another bump.
3. **Argo CD** (`deploy/argocd/application.yaml`) has two Applications:
   `shelf-api` (`deploy/base`) and `shelf-slo` (`monitoring`, the PrometheusRule).
   Both auto-sync with `selfHeal` and `prune`.
4. **Rollback** is just `git revert` of the merged bump commit followed by a PR
   (or `git revert` + push through the normal PR flow) — Argo CD rolls the
   Deployment back to the previous SHA. Nothing is ever `kubectl apply`-ed by hand.

One-time GitHub setting: add an Actions secret named `GITOPS_TOKEN` with a
classic PAT that has `repo` scope (Settings → Secrets and variables → Actions).
It is used only by `gitops-bump.yml` to push the bump branch, open the PR and
merge it; it is never printed or committed.

### Files

| Path | Purpose |
|---|---|
| `src/app/main.py` | Prometheus metrics + `/metrics` endpoint |
| `deploy/base/namespace.yaml` | `shelf` namespace, Pod Security Admission `restricted` |
| `deploy/base/deployment.yaml` | non-root, read-only rootfs, no caps, probes, requests/limits (HPA owns replicas) |
| `deploy/base/service.yaml` | ClusterIP 80 → container port 8000 |
| `deploy/base/hpa.yaml` | HPA v2, 2–4 replicas on 60% CPU; minikube `metrics-server` |
| `deploy/base/gateway.yaml` | Envoy Gateway `Gateway` + `HTTPRoute` for `shelf-api` |
| `deploy/base/servicemonitor.yaml` | Prometheus scrapes `/metrics` every 15 s |
| `deploy/base/kustomization.yaml` | Image name + tag (CI rewrites `newTag` only) |
| `deploy/platform/gatewayclass.yaml` | Envoy Gateway `GatewayClass` `eg` |
| `deploy/argocd/application.yaml` | Argo CD Applications `shelf-api` and `shelf-slo` |
| `deploy/argocd/minikube-gateway-health.yaml` | Optional `argocd-cm` patch so Argo shows the minikube Gateway Healthy |
| `.github/workflows/gitops-bump.yml` | Post-CI commit that bumps the image tag |
| `monitoring/values.yaml` | Slim kube-prometheus-stack values for a 6 GB node |
| `monitoring/slo-rules.yaml` | SLO recording rules + availability and latency alerts |
| `monitoring/dashboard.json` | Grafana dashboard (importable JSON) |
| `loadtest/k6.js` + `sample_hand.jpg` | k6 load test against `POST /predict` |
| `drift/drift_report.py` | Evidently drift report generator |
| `drift/reference_features.csv` | Committed reference features (raw data is git-ignored) |
| `reports/drift_report.html` | Generated drift report |
| `reports/drift_findings.md` | Summary of the drift result and what to do |
| `COST.md` | Azure cost estimate vs. local cluster |
| `requirements-mlops.txt` | Extra packages for the drift script (not in the image) |

### Probes, resources and security

* **Probes** all hit `GET /health`. `startupProbe` allows up to 5 minutes
  (`periodSeconds: 5`, `failureThreshold: 60`) because loading DINOv2 on CPU
  takes tens of seconds; readiness and liveness only start after it passes.
  Readiness controls Service endpoints; liveness restarts a hung process. All
  probes use `timeoutSeconds: 3`: with the 1 s default, probes timed out while
  another pod was loading its model on the same CPU-starved node.
* **Non-blocking inference**: `POST /predict` awaits
  `run_in_threadpool(model.predict, ...)` behind a per-pod `asyncio.Lock`
  instead of calling the CPU-bound model inline in the `async def` handler.
  The second load test showed why: inline inference blocked the event loop,
  `/health` took longer than the 1 s probe timeout, readiness failed on every
  busy pod at once, the Service had no ready endpoints and 41% of requests
  failed. With the worker thread the event loop keeps answering probes while
  one image at a time is classified.
* **Resources**: requests `250m` / `512Mi`, limits `1` CPU / `1Gi`. Measured
  resident memory is ~390 MiB per warm pod, so 512Mi requests let all four HPA
  pods plus a rollout surge pod fit on the 8 GiB node next to monitoring and
  Argo CD; the 1Gi limit leaves headroom for inference activations.
* **CPU threads**: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`,
  `OPENBLAS_NUM_THREADS=1`. Without this PyTorch sees the host's 16 cores and
  starts 8 threads inside a 1-CPU cgroup — measured **~14 s per image** from
  thread thrashing versus **~0.9 s** with one thread.
* **Security**: non-root uid/gid `10001`, `allowPrivilegeEscalation: false`,
  `readOnlyRootFilesystem: true`, all capabilities dropped, `seccompProfile:
  RuntimeDefault`, namespace enforces the `restricted` Pod Security Standard.
  Writable `/tmp` is an `emptyDir` (for Hugging Face / XDG caches).
* **HPA**: min 2, max 4, target 60% CPU utilization. Capped at 4 because each
  pod holds its own DINOv2 weights and the lab cluster is one 6 GB node.
  `spec.replicas` is **omitted** from the Deployment: the HPA owns the replica
  count. The first load test kept `replicas: 2` in Git, and Argo CD's
  `selfHeal` reverted every HPA scale-up back to 2 (new pods killed within 2 s,
  ~1% of requests failed). After removing the field the HPA scales 2 → 4 and
  Argo leaves the replica count alone (see
  [`reports/loadtest_results.md`](reports/loadtest_results.md)).
* **Rollout**: `maxUnavailable: 0`, `maxSurge: 1`, so a bad version never
  takes a healthy pod away before its replacement is ready.

### Bring it up (from scratch)

```bash
minikube start --driver=docker --cpus=4 --memory=6g --addons=metrics-server

# Envoy Gateway (Gateway API controller + CRDs)
helm upgrade --install eg oci://docker.io/envoyproxy/gateway-helm \
  --version v1.9.2 -n envoy-gateway-system --create-namespace --wait
kubectl apply -f deploy/platform/gatewayclass.yaml

# Prometheus + Grafana (ServiceMonitor/PrometheusRule CRDs included)
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm upgrade --install monitoring prometheus-community/kube-prometheus-stack \
  -n monitoring --create-namespace -f monitoring/values.yaml --wait

# Argo CD
kubectl create namespace argocd
kubectl apply -n argocd -f https://raw.githubusercontent.com/argoproj/argo-cd/v3.5.4/manifests/install.yaml
kubectl apply -f deploy/argocd/application.yaml

# Optional (minikube only): Envoy Gateway has no LoadBalancer address here, so
# Argo CD's built-in Gateway health check would keep the app "Progressing".
# This patch marks the Gateway Healthy once its listener is programmed.
kubectl -n argocd patch cm argocd-cm --type merge \
  --patch-file deploy/argocd/minikube-gateway-health.yaml
```

### Demo access

```bash
# API through the Envoy Gateway. Envoy Gateway creates the proxy Service in
# its own namespace (name suffix is a hash), so look it up: on a cloud cluster
# its LoadBalancer IP is the Gateway address; on minikube use port-forward:
kubectl -n envoy-gateway-system port-forward \
  svc/$(kubectl -n envoy-gateway-system get svc -l gateway.envoyproxy.io/owning-gateway-name=shelf-gateway -o jsonpath='{.items[0].metadata.name}') 8080:80
curl http://localhost:8080/health
curl -F "file=@loadtest/sample_hand.jpg;type=image/jpeg" http://localhost:8080/predict
curl http://localhost:8080/metrics | grep -E 'http_requests_total|hand_decisions_total'

# Grafana (dashboard: Dashboards -> Shelf Hand Classifier)
kubectl -n monitoring port-forward svc/monitoring-grafana 3000:80
# admin / change-me-in-class  (lab-only password from monitoring/values.yaml)

# Prometheus (Status -> Targets: shelf/shelf-api; Alerts: shelf-api-slo)
kubectl -n monitoring port-forward svc/monitoring-kube-prometheus-prometheus 9090:9090

# Argo CD UI: https://localhost:8443 (port 8080 is already the Envoy forward)
kubectl -n argocd port-forward svc/argocd-server 8443:443
# user admin; password:
kubectl -n argocd get secret argocd-initial-admin-secret \
  -o jsonpath="{.data.password}" | base64 -d
```

> On minikube the Gateway shows `Programmed=False (AddressNotAssigned)` and
> its Envoy proxy Service stays `LoadBalancer <pending>` because there is no
> cloud load balancer — `minikube tunnel` would assign an external IP. The
> port-forward above reaches the same Envoy proxy on port 80, so Gateway API
> routing (`Gateway` → `HTTPRoute` → `shelf-api`) is exercised exactly the same.

### SLO

* **Availability**: ≥ 99% of `POST /predict` requests are non-5xx, over 5 min.
  Alert `ShelfApiAvailabilitySLOBreach` fires after 2 min below 99%.
* **Latency**: p95 of `POST /predict` ≤ 2 s over 5 min. Alert
  `ShelfApiLatencySLOBreach` fires after 2 min above 2 s.
* Why 2 s: CPU-only DINOv2 inference measures ~0.2–0.4 s per 200×200 crop on
  the dev machine; under CPU throttling on the cluster we allow 2 s at p95.
  (The 300 ms example from the lab starter is for a tabular churn model and
  would be unrealistic for a vision transformer without a GPU.)

### Load test

```bash
# Option A: k6 binary, with the Envoy port-forward from "Demo access" running
cd loadtest && URL=http://localhost:8080 k6 run k6.js

# Option B: k6 in Docker (Docker Desktop resolves host.docker.internal)
docker run --rm -v "$PWD/loadtest:/loadtest" -e URL=http://host.docker.internal:8080 \
  grafana/k6 run /loadtest/k6.js
```

30 s ramp to 2 VUs, 2 min at 4 VUs, 30 s ramp down. Thresholds:
`http_req_failed < 1%`, `http_req_duration p(95) < 2000 ms`. Watch the HPA with
`kubectl -n shelf get hpa -w` and the dashboard at
`http://localhost:3000/d/shelf-hand-api`. Results and the HPA/Argo CD lesson
from the first run are in [`reports/loadtest_results.md`](reports/loadtest_results.md).

### GitOps bad-rollout exercise

The point is to show that a bad change is caught by Kubernetes and fixed in
Git, not by hand:

1. On a branch, break the `readinessProbe` path in `deploy/base/deployment.yaml`
   (`/health` → `/healthz`, which returns 404) and open a PR titled
   `deploy: bad rollout demo - wrong readiness probe path`. The `deploy: `
   prefix makes `gitops-bump.yml` skip the merge commit, so no image is built
   for the bad change — only the manifest changes.
2. Merge and let Argo CD sync (hard refresh or wait one poll). The new pod
   starts and `/healthz` returns 404, so it stays `0/1 Running`:
   `kubectl -n shelf get pods` shows the old pods `1/1` and the new one
   unready; `kubectl -n shelf describe pod <new-pod>` shows
   `Readiness probe failed: HTTP probe failed with statuscode: 404`. Because
   `maxUnavailable: 0`, the rollout does not proceed and the Service keeps
   routing only to the healthy old pods — `/health` and `/predict` through the
   Gateway still return 200.
3. Roll back in Git: `git revert <bad-commit>` on a new branch, open a PR,
   merge. Argo CD syncs the previous pod template, the unready pod goes away
   and the Deployment is back to 2/2 Ready. (The revert commit is a normal
   code commit, so CI builds it and `gitops-bump` later bumps to it; the code
   is identical to the previous good version.)

### Drift

```bash
pip install -r requirements-mlops.txt   # evidently + pandas 2.x (dev only)
python drift/drift_report.py --rebuild-reference   # needs data/raw/dataset
python drift/drift_report.py                         # reuses committed reference
```

The report compares 8 features (image brightness/contrast/saturation/
sharpness/size and model `prob_holding`/`confidence`) between 150 training
crops and 150 crops from a simulated new store (dark, washed out, blurry).
Result: dataset drift detected, 8/8 features drifted; details and actions in
[`reports/drift_findings.md`](reports/drift_findings.md).

### Cost

See [`COST.md`](COST.md): Azure Retail Prices (eastus, Dec 2026) give
≈ $198/month for AKS (2 × D2as_v5, always on) vs ≈ $5–49/month for Container
Apps scaled to zero, plus the trade-offs.
