param(
    [Parameter(Mandatory = $true)]
    [string]$PlanRunRoot,

    [Parameter(Mandatory = $true)]
    [int]$PlanProcessId,

    [Parameter(Mandatory = $true)]
    [int]$ExternalRequestsToday,

    [int]$MaxBatches = 17,

    [int]$DailyRequestCap = 90000
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location -LiteralPath $repoRoot

$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
$planRoot = if ([IO.Path]::IsPathRooted($PlanRunRoot)) {
    [IO.Path]::GetFullPath($PlanRunRoot)
}
else {
    [IO.Path]::GetFullPath((Join-Path $repoRoot $PlanRunRoot))
}
$planSummary = Join-Path $planRoot "summary.json"
$planManifest = Join-Path $planRoot "manifest.parquet"

while (-not (Test-Path -LiteralPath $planSummary)) {
    $planner = Get-Process -Id $PlanProcessId -ErrorAction SilentlyContinue
    if ($null -eq $planner) {
        throw "Planner exited without a final summary: $planSummary"
    }
    Start-Sleep -Seconds 30
}

$summary = Get-Content -Raw -LiteralPath $planSummary | ConvertFrom-Json
$planChecks = [ordered]@{
    status = $summary.status -eq "plan_only"
    plan_only = $summary.plan_only -eq $true
    full_history_scope_verified = (
        $summary.full_history_scope_verified -eq $true
    )
    historical_endpoint_only = $summary.historical_endpoint_only -eq $true
    no_live_or_orders = $summary.orders_or_live_quotes_used -eq $false
    exact_setup_events = [int]$summary.setup_events_requested -eq 79380
    exact_label_rows = [int]$summary.label_variants_processed -eq 158760
    all_rows_emitted = (
        [int]$summary.label_variants_processed -eq
        [int]$summary.label_variants_requested
    )
    manifest_exists = Test-Path -LiteralPath $planManifest
}
if ($planChecks.Values -contains $false) {
    throw "Completed option plan failed frozen launch checks: $($planChecks | ConvertTo-Json -Compress)"
}

$freezeJson = & $python "experiments\freeze_mover_option_plan.py" `
    "--plan-manifest" $planManifest
if ($LASTEXITCODE -ne 0) {
    throw "Frozen-plan provenance command failed with exit $LASTEXITCODE"
}
$freeze = ($freezeJson -join [Environment]::NewLine) | ConvertFrom-Json
$freezeAudit = [string]$freeze.audit_path
if (-not (Test-Path -LiteralPath $freezeAudit)) {
    throw "Frozen-plan audit was not created: $freezeAudit"
}

$selectionPath = Join-Path $planRoot "selected_reviewed_smoke_cases.json"
& $python "experiments\select_mover_option_smoke_cases.py" `
    "--plan-manifest" $planManifest `
    "--output" $selectionPath `
    "--preferred-setup-candidate-id" `
    "2024-10-04|INFY|11:45|setup=higher_low|direction=call|6fbc9e627812369e" `
    "--preferred-setup-candidate-id" `
    "2024-09-03|INFY|09:45|setup=lower_high|direction=put|1ce931d753938792" `
    "--preferred-setup-candidate-id" `
    "2024-11-28|INFY|09:45|setup=vwap_continuation|direction=put|c7a5ff2b62bb5ab0"
if ($LASTEXITCODE -ne 0) {
    throw "Reviewed-smoke selection failed with exit $LASTEXITCODE"
}

$runRoot = Join-Path $repoRoot `
    "data_cache\option_mover\historical_option_labels\runs"
$callSummary = Join-Path $runRoot `
    "run_17a1a5cdbad9fc984e41\summary.json"
$putSummary = Join-Path $runRoot `
    "run_9569c512393a7e92c4d9\summary.json"
$rollSummary = Join-Path $runRoot `
    "run_89ee9bcf4ab9c1ee6304\summary.json"
foreach ($path in @($callSummary, $putSummary, $rollSummary)) {
    if (-not (Test-Path -LiteralPath $path)) {
        throw "Reviewed smoke summary is missing: $path"
    }
}

& $python -u "experiments\supervise_frozen_mover_option_history.py" `
    "--frozen-plan-audit" $freezeAudit `
    "--selected-smoke-cases" $selectionPath `
    "--reviewed-smoke-summary" $callSummary `
    "--reviewed-smoke-summary" $putSummary `
    "--reviewed-smoke-summary" $rollSummary `
    "--smokes-reviewed" `
    "--max-batches" $MaxBatches `
    "--external-requests-today" $ExternalRequestsToday `
    "--daily-request-cap" $DailyRequestCap
if ($LASTEXITCODE -ne 0) {
    throw "Frozen historical acquisition failed with exit $LASTEXITCODE"
}
