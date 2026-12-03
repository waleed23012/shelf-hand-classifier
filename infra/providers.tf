terraform {
  required_version = ">= 1.9"

  required_providers {
    docker = {
      source  = "kreuzwerker/docker"
      version = "~> 3.0"
    }
  }

  # Remote state, never in Git: a Postgres server (infra/state/) with locking.
  # The connection string is NOT in the code. It comes from the PG_CONN_STR
  # environment variable, set on this machine only.
  backend "pg" {
    schema_name = "lab4"
  }
}

provider "docker" {
  host = var.docker_host
}
