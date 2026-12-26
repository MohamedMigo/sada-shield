[CmdletBinding(SupportsShouldProcess)]
param([ValidateRange(1, 300)][int]$TimeoutSeconds = 90)
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "Demo-Control.ps1")
$Name = Get-SadaDemoEventName
$Signal = $null
if (![Threading.EventWaitHandle]::TryOpenExisting($Name, [ref]$Signal)) {
    Write-Host "No managed SADA Shield demo for this checkout. Other processes were left alone."
    return
}
try {
    if (!$PSCmdlet.ShouldProcess($PSScriptRoot, "Stop this managed SADA Shield demo")) { return }
    if (!$Signal.Set()) { throw "Could not signal the demo." }
} finally {
    $Signal.Dispose()
}
$Timer = [Diagnostics.Stopwatch]::StartNew()
while ($true) {
    $Probe = $null
    if (![Threading.EventWaitHandle]::TryOpenExisting($Name, [ref]$Probe)) { break }
    $Probe.Dispose()
    if ($Timer.Elapsed.TotalSeconds -gt $TimeoutSeconds) {
        throw "SADA is still closing. Wait for current inference or build to finish. No processes were force-stopped."
    }
    Start-Sleep -Milliseconds 250
}
Write-Host "SADA Shield stopped."
