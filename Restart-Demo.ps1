[CmdletBinding(SupportsShouldProcess)]
param([switch]$Rebuild)
$ErrorActionPreference = "Stop"
if ($PSCmdlet.ShouldProcess($PSScriptRoot, "Restart this managed SADA Shield demo")) {
    & (Join-Path $PSScriptRoot "Stop-Demo.ps1") -Confirm:$false
    & (Join-Path $PSScriptRoot "Start-Demo.ps1") -Rebuild:$Rebuild
}
