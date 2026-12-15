# Pushes this project to https://github.com/nabihaifti/FloodAnalyzer
# Run from the project folder:
#   powershell -ExecutionPolicy Bypass -File .\push_to_github.ps1
Set-Location $PSScriptRoot
$url = "https://github.com/nabihaifti/FloodAnalyzer.git"

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Host "Git is not installed. Install it from https://git-scm.com/download/win, then run this script again."
    exit 1
}
if (-not (git config user.name)) {
    $n = Read-Host "Your name for commits"
    git config user.name "$n"
}
if (-not (git config user.email)) {
    $e = Read-Host "Your GitHub email for commits"
    git config user.email "$e"
}

if (-not (Test-Path ".git")) { git init -b main }
git add .
git commit -m "Flood Analyzer: globe region picker, live flood detection, risk zones, A* routing, training notebooks"
git branch -M main
git remote remove origin 2>$null
git remote add origin $url
Write-Host "Pushing about 300 MB (model files). This can take a few minutes. A browser window may ask you to sign in to GitHub."
git push -u origin main
Write-Host "Done. Open $($url -replace '\.git$','')"
