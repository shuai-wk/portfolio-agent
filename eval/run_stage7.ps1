# Run from a checkout with a built backend image. Live requests are opt-in.
param([switch]$Live)
$ErrorActionPreference = 'Stop'
$compose = @('compose', '-f', 'docker-compose.yml', '-f', 'eval/compose.yaml')

function Invoke-BenchmarkCompose {
    & docker @compose @args
    if ($LASTEXITCODE -ne 0) { throw "Docker Compose failed ($LASTEXITCODE)" }
}

Push-Location (Join-Path $PSScriptRoot '..')
try {
    $existing = & docker @compose ps --all --quiet benchmark eval-db embedding
    if ($LASTEXITCODE -ne 0) { throw 'Cannot inspect benchmark services' }
    if ($existing) { throw 'Stop the local stack before using the isolated evaluation.' }
    try {
        Invoke-BenchmarkCompose up --no-build -d --wait benchmark
        Invoke-BenchmarkCompose exec -T benchmark python -m scale_corpus
        Invoke-BenchmarkCompose exec -T benchmark python -m benchmark
        Invoke-BenchmarkCompose exec -T benchmark python -m check_state
        if ($Live) {
            Invoke-BenchmarkCompose exec -T benchmark python -m benchmark --live
            Invoke-BenchmarkCompose exec -T benchmark python -m scripts.verify_live
        }
    } finally {
        Invoke-BenchmarkCompose rm -sf benchmark eval-db embedding
    }
} finally {
    Pop-Location
}
