# bitStockz PostgreSQL / TimescaleDB + Model Artifacts Backup Script (Windows PowerShell)
param(
    [string]$BackupDir = "d:\bitStockz\backups",
    [string]$PostgresDb = $env:POSTGRES_DB,
    [string]$PostgresUser = $env:POSTGRES_USER,
    [string]$ContainerName = "bitstockz-timescaledb"
)

if (-not $PostgresDb) { $PostgresDb = "bitstockz" }
if (-not $PostgresUser) { $PostgresUser = "bitstockz_app" }

$ts = Get-Date -Format "yyyyMMdd_HHmmss"
New-Item -ItemType Directory -Force -Path $BackupDir | Out-Null

$sqlOut = Join-Path $BackupDir "bitstockz_db_$ts.sql"
Write-Host "[bitStockz] Dumping PostgreSQL database '$PostgresDb' -> $sqlOut"
docker exec $ContainerName pg_dump -U $PostgresUser -d $PostgresDb > $sqlOut

$stateBackup = Join-Path $BackupDir "state_$ts"
New-Item -ItemType Directory -Force -Path $stateBackup | Out-Null
if (Test-Path "d:\bitStockz\backend\data") {
    Copy-Item -Path "d:\bitStockz\backend\data\*" -Destination $stateBackup -Recurse -Force -ErrorAction SilentlyContinue
}
if (Test-Path "d:\bitStockz\backend\artifacts\models") {
    Copy-Item -Path "d:\bitStockz\backend\artifacts\models" -Destination (Join-Path $stateBackup "models") -Recurse -Force -ErrorAction SilentlyContinue
}
Write-Host "[bitStockz] Backup completed at $BackupDir ($ts)"
