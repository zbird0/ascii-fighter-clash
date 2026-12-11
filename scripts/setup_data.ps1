# Windows: fetch third-party data into .\data (MakeHuman CC0 assets)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
New-Item -ItemType Directory -Force data | Out-Null
Set-Location data
if (-not (Test-Path makehuman)) {
  git clone --depth 1 --filter=blob:none --sparse https://github.com/makehumancommunity/makehuman.git
  Push-Location makehuman
  git sparse-checkout set makehuman/data/3dobjs makehuman/data/rigs makehuman/data/targets/macrodetails `
    makehuman/data/targets/armslegs makehuman/data/targets/torso makehuman/data/targets/head `
    makehuman/data/targets/eyes makehuman/data/targets/chin
  Pop-Location
}
Write-Host "data ready in $(Get-Location)"
