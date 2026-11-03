[CmdletBinding()]
param(
    [string]$Doses = '1.5,2,3,4,6,8,12,16,24,32',
    [string]$Layers,
    [ValidateRange(1, 10)][int]$Trials = 2,
    [ValidateRange(32, 256)][int]$MaxNewTokens = 128,
    [ValidateSet('auto', 'cpu', 'cuda', 'mps')][string]$Device = 'auto',
    [switch]$Recorded
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $taskPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $taskPython)) {
        throw 'Project environment is missing. Run start.ps1 to install it first.'
    }
    $taskSweepArgs = @('-u', '-m', 'ai_happiness', 'joy-sweep', '--device', $Device,
                      '--doses', $Doses, '--trials', [string]$Trials,
                      '--max-new-tokens', [string]$MaxNewTokens)
    if ($Layers) { $taskSweepArgs += @('--layers', $Layers) }
    if ($Recorded) { $taskSweepArgs += '--recorded' }
    & $taskPython @taskSweepArgs
    exit $LASTEXITCODE
} catch {
    [Console]::Error.WriteLine("Stopped: $($_.Exception.Message)")
    exit 1
} finally {
    Pop-Location
}
