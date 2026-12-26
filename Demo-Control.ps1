# The API opens a manual-reset stop event owned by Start-Demo in this logon
# session. Neither port numbers nor process names are used to select a victim.
function Get-SadaDemoEventName {
    $Owner = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
    $Folder = [IO.Path]::GetFullPath($PSScriptRoot).ToUpperInvariant()
    $Sha = [Security.Cryptography.SHA256]::Create()
    try {
        $Digest = $Sha.ComputeHash([Text.Encoding]::UTF8.GetBytes("$Owner|$Folder"))
        return "Local\SadaShieldDemo-" + [BitConverter]::ToString($Digest).Replace("-", "")
    } finally {
        $Sha.Dispose()
    }
}
