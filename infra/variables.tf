# ---------- Where it runs ----------

variable "docker_host" {
  description = "Docker engine to deploy to (Docker Desktop on Windows by default)."
  type        = string
  default     = "npipe:////./pipe/docker_engine"
}

# ---------- Names ----------

variable "network_name" {
  description = "Docker network for the app (plays the role of the resource group / environment)."
  type        = string
  default     = "net-shelf-hand-lab4"
}

variable "app_name" {
  description = "Container name."
  type        = string
  default     = "shelf-hand-api"
}

# ---------- Image ----------

variable "image_repository" {
  description = "Container image without the tag (pushed by the CI workflow)."
  type        = string
  default     = "ghcr.io/waleed23012/shelf-hand-classifier"
}

variable "image_tag" {
  description = "Image tag to deploy. CI tags every image with the full commit SHA."
  type        = string
}

# ---------- Size and behaviour ----------

variable "host_port" {
  description = "Port on this machine that serves the API."
  type        = number
  default     = 8000
}

variable "memory_mb" {
  description = "Memory limit for the container in MB. DINOv2-base needs about 1.5 GB."
  type        = number
  default     = 2048

  validation {
    condition     = var.memory_mb >= 1024 && var.memory_mb <= 4096
    error_message = "memory_mb must be between 1024 and 4096."
  }
}

variable "review_threshold" {
  description = "Confidence below which the API answers REVIEW instead of guessing."
  type        = string
  default     = "0.7"
}

# ---------- Tags (Docker labels) ----------

variable "owner" {
  description = "Value of the owner tag on every resource."
  type        = string
}

variable "course" {
  description = "Value of the course tag."
  type        = string
  default     = "AI381"
}

variable "lab" {
  description = "Value of the lab tag."
  type        = string
  default     = "lab4"
}
