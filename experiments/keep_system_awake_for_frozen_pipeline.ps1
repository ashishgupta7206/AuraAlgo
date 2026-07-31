param(
    [int]$PollSeconds = 60,
    [string]$CompletionStatePath = ''
)

$ErrorActionPreference = 'Stop'

if ($PollSeconds -lt 10) {
    throw 'PollSeconds must be at least 10.'
}

Add-Type @'
using System;
using System.Runtime.InteropServices;

public static class FrozenPipelinePowerRequest
{
    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern uint SetThreadExecutionState(uint executionState);
}
'@

$esContinuous = [uint32]2147483648
$esSystemRequired = [uint32]0x00000001
$terminalStatuses = @(
    'complete',
    'failed_completion_audit',
    'stopped_upstream_error'
)

if ([string]::IsNullOrWhiteSpace($CompletionStatePath)) {
    $workspaceRoot = Split-Path -Parent $PSScriptRoot
    $CompletionStatePath = Join-Path $workspaceRoot `
        'data_cache\option_mover\historical_portfolio_replays\frozen_pipeline_finalizer_state.json'
}

try {
    while ($true) {
        if (Test-Path -LiteralPath $CompletionStatePath) {
            try {
                $state = Get-Content -Raw -LiteralPath $CompletionStatePath |
                    ConvertFrom-Json
                if ($terminalStatuses -contains [string]$state.status) {
                    break
                }
            }
            catch {
                # A concurrent atomic state-file replacement can make one read
                # transiently fail. The next poll retries without dropping the
                # active system power request.
            }
        }

        $result = [FrozenPipelinePowerRequest]::SetThreadExecutionState(
            [uint32]($esContinuous -bor $esSystemRequired)
        )
        if ($result -eq 0) {
            throw "SetThreadExecutionState failed with Win32 error $([Runtime.InteropServices.Marshal]::GetLastWin32Error())."
        }
        Start-Sleep -Seconds $PollSeconds
    }
}
finally {
    [void][FrozenPipelinePowerRequest]::SetThreadExecutionState($esContinuous)
}
