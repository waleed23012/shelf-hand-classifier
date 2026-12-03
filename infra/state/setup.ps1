<#
One-time setup of the remote Terraform state server (Postgres in Docker).
Run from the repo root, with Docker Desktop running:

  powershell -ExecutionPolicy Bypass -File infra\state\setup.ps1

1. Creates infra\state\.env with a random password (gitignored, never committed).
2. Starts the Postgres container.
3. Saves PG_CONN_STR as a user environment variable, so terraform init finds
   the backend in any new terminal. Nothing is printed or stored in Git.
#>
$ErrorActionPreference = "Stop"
$envFile = Join-Path $PSScriptRoot ".env"
$compose = Join-Path $PSScriptRoot "docker-compose.yml"

if (-not (Test-Path $envFile)) {
    $bytes = New-Object byte[] 24
    [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    $password = ([Convert]::ToBase64String($bytes)) -replace '[+/=]', ''
    [System.IO.File]::WriteAllText($envFile, "TFSTATE_PG_PASSWORD=$password`n")
    Write-Host "Created $envFile"
}

$password = ((Get-Content $envFile | Where-Object { $_ -like "TFSTATE_PG_PASSWORD=*" }) -split "=", 2)[1]

docker compose -f $compose --env-file $envFile up -d
if ($LASTEXITCODE -ne 0) { throw "docker compose failed. Is Docker Desktop running?" }

$conn = "postgres://terraform:$password@127.0.0.1:5432/terraform_state?sslmode=disable"
[Environment]::SetEnvironmentVariable("PG_CONN_STR", $conn, "User")
$env:PG_CONN_STR = $conn
Write-Host "PG_CONN_STR saved for your user. Open a new terminal, then: cd infra; terraform init"
