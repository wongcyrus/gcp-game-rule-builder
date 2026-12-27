---
name: gcp-game-vpc
description: >-
  Pure VPC control-plane blueprints and google-cloud-compute assertions for
  GCP Game Rule Builder VPC networks, custom subnetworks, firewall rules, and
  custom routes. Activate whenever designing, generating, or fixing a GCP VPC task.
metadata:
  version: "1"
---

# GCP Game Pure VPC Control-Plane Playbook

## 1. Hard Architecture Bans (Single-Project 5-VPC Quota + Fast Cleanup)

1. **NEVER mutate or delete the `default` VPC**: Always create a custom-mode VPC (`auto_create_subnetworks = false`).
2. **NEVER provision slow networking add-ons in `BEGINNER` tasks**: Avoid `google_vpc_access_connector`, `google_compute_router_nat` (Cloud NAT), and Cloud VPN in beginner tasks (slow provision/teardown).
3. Build **pure VPC control-plane** labs (`google_compute_network`, `google_compute_subnetwork`, `google_compute_firewall`, `google_compute_route`). Deploy + cleanup takes **~20–35s**.
4. **Respect the 5-VPC default project quota**: In `create` tasks, `test_06_cleanup.py` MUST idempotently delete student-created firewalls, routes, subnetworks, and the custom VPC network via `google-cloud-compute` (waiting for `Operation` completion in dependency order: firewalls/routes -> subnetworks -> network).

## 2. Randomized `session.json` Lowercase Naming

GCP Compute Engine names MUST match `[a-z]([-a-z0-9]*[a-z0-9])?` (lowercase, max 63 chars):

```json
{
  "answer_mode": "update_setup",
  "task_type": "debug",
  "vpc_name": "gcp-game-{{random_name()}}-vpc-{{random_number(100,999)}}",
  "subnet_name": "gcp-game-{{random_name()}}-sub-{{random_number(100,999)}}",
  "firewall_name": "gcp-game-{{random_name()}}-fw-{{random_number(100,999)}}"
}
```

## 3. Clean Terraform Snippets (`answer.tf` Patterns)

### Custom-Mode VPC, Subnetwork & Firewall Rule

```hcl
variable "project_id" {}
variable "gcp_region" {}

provider "google" {
  project = var.project_id
  region  = var.gcp_region
}

resource "google_compute_network" "main" {
  name                    = "{{vpc_name}}"
  auto_create_subnetworks = false
}

resource "google_compute_subnetwork" "main" {
  name                     = "{{subnet_name}}"
  ip_cidr_range            = "10.20.1.0/24"
  region                   = var.gcp_region
  network                  = google_compute_network.main.id
  private_ip_google_access = true
}

resource "google_compute_firewall" "allow_internal" {
  name      = "{{firewall_name}}"
  network   = google_compute_network.main.name
  direction = "INGRESS"
  priority  = 1000

  allow {
    protocol = "tcp"
    ports    = ["8443"]
  }

  source_ranges = ["10.20.0.0/16"]
  target_tags   = ["app-server"]
}
```

## 4. `google-cloud-compute` SDK Lookup & Assertion Gotchas (`test_05_check.py`)

- GCP VPCs (`NetworksClient`) and Firewalls (`FirewallsClient`) are **global**; Subnetworks (`SubnetworksClient`) are **regional** (`region=json_input["gcp_region"]`).
- Always pass `credentials=creds` and `project=json_input["project_id"]`:

```python
from google.cloud import compute_v1

def test_check(json_input):
    project_id = json_input["project_id"]
    region = json_input["gcp_region"]
    creds = json_input.get("credentials")

    networks_client = compute_v1.NetworksClient(credentials=creds)
    net = networks_client.get(project=project_id, network=json_input["vpc_name"])
    assert net.auto_create_subnetworks is False

    subnets_client = compute_v1.SubnetworksClient(credentials=creds)
    subnet = subnets_client.get(
        project=project_id, region=region, subnetwork=json_input["subnet_name"]
    )
    assert subnet.ip_cidr_range == "10.20.1.0/24"
    assert subnet.private_ip_google_access is True

    fw_client = compute_v1.FirewallsClient(credentials=creds)
    fw = fw_client.get(project=project_id, firewall=json_input["firewall_name"])
    assert "0.0.0.0/0" not in list(fw.source_ranges)
    assert "10.20.0.0/16" in list(fw.source_ranges)
```
