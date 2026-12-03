output "app_url" {
  description = "URL of the API on this machine."
  value       = "http://localhost:${var.host_port}"
}

output "health_url" {
  description = "Open this to check the deployment."
  value       = "http://localhost:${var.host_port}/health"
}

output "image" {
  description = "Image the app is running."
  value       = docker_image.api.name
}

output "container_id" {
  description = "Docker container ID."
  value       = docker_container.api.id
}

output "network" {
  description = "Docker network the app runs in."
  value       = docker_network.main.name
}
