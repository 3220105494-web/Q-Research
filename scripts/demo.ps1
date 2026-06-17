# Q-Research Demo Script (PowerShell)
param([string]$Scenario = "healthy")

Write-Host "Q-Research Demo: $Scenario"
Write-Host "==========================="

uv run qresearch demo init
uv run qresearch demo run --scenario $Scenario

Write-Host ""
Write-Host "Demo complete. Scenario: $Scenario"
