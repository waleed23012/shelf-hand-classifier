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
