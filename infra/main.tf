locals {
  # Docker's version of cloud tags: every resource gets the same labels,
  # so `docker ps --filter label=lab=lab4` finds everything this lab made.
  tags = {
    owner  = var.owner
    course = var.course
    lab    = var.lab
  }
}

# Isolated network for the app (the local stand-in for a resource group /
# Container Apps environment).
resource "docker_network" "main" {
  name   = var.network_name
  driver = "bridge"

  dynamic "labels" {
    for_each = local.tags
    content {
      label = labels.key
      value = labels.value
    }
  }
}

# Pull the exact image CI built and scanned, by its commit-SHA tag.
resource "docker_image" "api" {
  name         = "${var.image_repository}:${var.image_tag}"
  keep_locally = true # destroy removes the container, not the 1.5 GB image cache
}

resource "docker_container" "api" {
  name    = var.app_name
  image   = docker_image.api.image_id
  restart = "unless-stopped" # self-healing: Docker restarts it if it crashes
  memory  = var.memory_mb
  # Docker's own default (memory x 2), written out so plan shows no false drift.
  memory_swap = var.memory_mb * 2

  env = [
    "REVIEW_THRESHOLD=${var.review_threshold}",
  ]

  ports {
    internal = 8000
    external = var.host_port
    ip       = "127.0.0.1"
  }

  networks_advanced {
    name = docker_network.main.name
  }

  # Same check as the Dockerfile: DINOv2 needs time to load before failures count.
  healthcheck {
    test         = ["CMD", "python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"]
    interval     = "30s"
    timeout      = "5s"
    start_period = "1m0s" # Docker reports durations as Go strings, so "60s" would always show a diff
    retries      = 3
  }

  # Apply only finishes once /health is healthy.
  wait         = true
  wait_timeout = 300

  dynamic "labels" {
    for_each = local.tags
    content {
      label = labels.key
      value = labels.value
    }
  }
}
