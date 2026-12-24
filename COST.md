# Cost: running the shelf hand classifier in Azure

This lab runs on a local minikube cluster, so the cloud bill is **$0**. The tables
below estimate what the *same* deployment would cost per month on Azure, using
list prices from the **Azure Retail Prices API** (region `eastus`, Linux,
pay-as-you-go, retrieved 19 Dec 2026) and 730 hours per month. Prices are
estimates, not quotes: currency, taxes and reserved/spot discounts are excluded.

## Option A — AKS, two small nodes, always on

Two `Standard_D2as_v5` nodes (2 vCPU, 8 GiB each) are the smallest size that
comfortably runs two model pods (DINOv2 + PyTorch) plus Prometheus, Grafana,
Argo CD and Envoy Gateway. AKS control plane is the **Free** tier; the
**Standard** tier adds a financially backed uptime SLA.

| Item | Unit price | Per month |
|---|---|---:|
| AKS control plane (Free tier) | $0 | $0.00 |
| 2 × `Standard_D2as_v5` Linux nodes (2 vCPU, 8 GiB) | $0.086 / hour each | $125.56 |
| 2 × 64 GiB Standard SSD OS disks (E6) | $4.80 / month each | $9.60 |
| Standard Load Balancer + static public IP + 50 GB data | $0.025/h + $0.005/h + $0.005/GB | $22.15 |
| Azure Monitor managed Prometheus (~1,500 series, 15 s scrape) | $0.16 / 10M samples | $4.50 |
| Azure Managed Grafana (Standard node + 1 user) | $0.0342/h + $6.00 | $30.97 |
| Azure Container Registry Basic (pulls the commit-SHA images) | $0.1666 / day | $5.08 |
| **Total, AKS Free tier** | | **≈ $198 / month** |
| Optional: AKS **Standard** tier uptime SLA | +$0.10 / hour | +$73.00 → ≈ $271 / month |

Notes:

* A cheaper variant uses two `Standard_B2s` nodes (2 vCPU, 4 GiB, $0.0416/h):
  nodes drop to ≈ $60.74/month (total ≈ $133/month), but 4 GiB is tight for two
  DINOv2 pods and the monitoring stack, and burstable CPU credits can throttle
  inference under load.
* Self-hosting Prometheus and Grafana on the nodes (the kube-prometheus-stack
  from this lab) removes the ≈ $35.50 managed-monitoring lines but takes RAM and
  CPU away from the model pods and needs disk/backup operations.
* The same design supports HPA, Argo CD, ServiceMonitors and Gateway API
  natively — that is exactly what was built in this lab.

## Option B — Azure Container Apps, scaled to zero

Consumption-plan rates: active vCPU **$0.000024/s**, active memory
**$0.000003/GiB-s**, requests **$0.40 per million**. The monthly free grant
covers 180,000 vCPU-s, 360,000 GiB-s and 2 million requests. Scale-to-zero means
no compute charge while there is no traffic (billing starts when a request or
scaler wakes the app). Assumption per `/predict` request: 0.6 vCPU-s and
0.6 GiB-s (about 0.6 s of CPU-only inference at 1 vCPU and 1 GiB).

| Traffic profile | vCPU charge | Memory charge | Requests | ACR Basic | Total / month |
|---|---:|---:|---:|---:|---:|
| Low: 10,000 requests/day (300k/month) — inside free grant | $0.00 | $0.00 | $0.00 | $5.08 | **≈ $5** |
| Busy: 100,000 requests/day (3M/month) | $38.88 | $4.32 | $0.40 | $5.08 | **≈ $49** |
| Always warm: 1 vCPU + 2 GiB kept running 24/7 | $57.89 | $14.47 | — | $5.08 | **≈ $77** |

Note: Container Apps has no HPA/Argo CD/ServiceMonitor; it scales on HTTP
concurrency/RPS/KEDA rules, and a cold start has to pull the image (≈ 0.8 GB
compressed) and load DINOv2 on CPU, which adds seconds to the first request.
Pinning `minReplicas: 1` avoids cold starts but turns it into an always-on bill.

## Side-by-side

| | AKS (2 × D2as_v5, always on) | Container Apps (scale to zero) |
|---|---:|---:|
| Idle / low traffic (~300k req/month) | ≈ $198 | ≈ $5 |
| Busy (~3M req/month) | ≈ $198 | ≈ $49 |
| Full Kubernetes control (HPA, Argo CD, operators, Gateway API) | Yes | No (platform-managed) |
| Cold starts | None (pods stay up) | Seconds after scaling from zero |
| Ops burden | You run nodes, upgrades, add-ons | Azure manages the cluster |

**When each wins.** AKS wins when traffic is steady enough that the nodes are
kept busy, or when the team needs Kubernetes APIs and ecosystem pieces
(Argo CD, HPA, operators, GPU node pools, fine-grained networking and
security), because the fixed node cost then buys control, no cold starts and a
proven operating model. Container Apps wins when traffic is low or spiky and
idle time dominates: scaling to zero removes the cost of two mostly idle nodes
and Azure runs the cluster, at the price of cold starts and losing the
Kubernetes control plane. For this lab's workload — bursts of a few requests
and long quiet periods — Container Apps is an order of magnitude cheaper
(≈ $5–50 vs ≈ $162–271 per month on AKS); AKS only pays off once sustained
requests keep both nodes meaningfully used, or the non-functional requirements
demand Kubernetes itself.

## Sources

- Azure Retail Prices API (https://prices.azure.com/api/retail/prices), region
  `eastus`, `priceType eq 'Consumption'`, retrieved 19 Dec 2026:
  - Virtual Machines: `Standard_D2as_v5` $0.086/h; `Standard_B2s` $0.0416/h
  - Azure Kubernetes Service: Standard uptime SLA $0.10/h; Free tier $0
  - Storage: Standard SSD managed disk E6 $4.80/month, E4 $2.40/month
  - Load Balancer: Standard $0.025/h, data $0.005/GB; Public IP Standard static
    $0.005/h
  - Azure Monitor: metrics ingestion $0.16/10M samples, Prometheus queries
    $0.001/10M samples
  - Azure Managed Grafana: Standard node $0.0342/h, user $6.00/month
  - Container Registry Basic: $0.1666/day
  - Azure Container Apps: active vCPU $0.000024/s, active memory
    $0.000003/GiB-s, requests $0.40/1M

---

# Lab 6: cost of serving our own LLM

## Benchmark

`python -m llm.benchmark`: 8 streaming requests per level, up to 128 tokens each, temperature 0.
TTFT is the time to first token. Measured on 25 Dec 2026.

| Run | Concurrency | TTFT median (s) | TTFT worst (s) | Tokens/s (all requests) | $ per 1M tokens |
|---|---:|---:|---:|---:|---:|
| Laptop GPU, 2 parallel slots (100% on GPU) | 1 | 0.05 | 0.07 | 50.7 | n/a |
| Laptop GPU, 2 parallel slots (100% on GPU) | 4 | 1.81 | 1.86 | 93.1 | n/a |
| Cloud size, 2 vCPU and 4 GiB, CPU only | 1 | 0.64 | 0.90 | 2.0 | **29.47** |
| Cloud size, 2 vCPU and 4 GiB, CPU only | 4 | 68.08 | 71.20 | 2.9 | **20.41** |

* **Laptop:** `qwen3:4b-instruct` with Ollama on an NVIDIA RTX 4050 Laptop GPU (6 GB).
* **Cloud size:** `qwen2.5:3b` in the image built by GitHub Actions
  (`ghcr.io/waleed23012/shelf-hand-classifier-llm:4ad4988`), run on the same laptop with
  `--cpus 2 --memory 4g` (Option B). The CPU is an Intel i7-13620H, so a real cloud vCPU may be slower.
* The two runs use different models, so this compares two setups, not only two machines.

### Why 2 parallel slots on the laptop

The default for a GPU is 4 slots. Each slot reserves memory for its own context, so the model no
longer fitted in 6 GB and Ollama put 23% of it on the CPU:

| Parallel slots | Placement | Tokens/s at 1 | Tokens/s at 4 | TTFT worst at 4 (s) |
|---:|---|---:|---:|---:|
| 4 (default) | 77% GPU, 23% CPU | 24.8 | 19.0 | 25.33 |
| 2 (used) | 100% GPU | 50.7 | 93.1 | 1.86 |

## Cost per million tokens

`price per hour / (tokens per second x 3600) x 1,000,000`

The price is **$0.216 per hour** for 2 vCPU and 4 GiB on Azure Container Apps while running, from the
rates listed above: 2 x $0.000024 x 3600 + 4 x $0.000003 x 3600.

That gives **$29.47** per million tokens with one user and **$20.41** with four, if the server is busy
the whole hour. Idle time makes each token more expensive.

* Two CPU cores produce only 2 to 3 tokens per second, and the hourly price does not change, so slow
  serving is what makes the tokens expensive.
* With four users the server produces slightly more tokens in total, so each one is cheaper. But it
  serves two requests at a time and the others wait in the queue: the first word took 68 s (median).
  That is too slow for a chat, so this size only suits a demo or offline work.

## Cold start

Scale to zero costs nothing while idle, but the first request waits: the server answered
`/v1/models` after 4.7 s, and the first chat answer took 16.0 s more because the model still had to
load into memory, about 21 s in total. The image was already on the laptop; in the cloud, pulling it
(several GB) comes on top.

## When a hosted API is cheaper

A hosted API is cheaper when traffic is low or irregular, because it charges only for the tokens used,
while our server costs $0.216 for every running hour however few tokens it produces; our own server
makes sense when it stays busy, or when the data must not leave our infrastructure.
