[CmdletBinding()]
param([switch]$Rebuild, [switch]$CheckOnly, [switch]$NoWarmup, [switch]$Open)
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$Web = Join-Path $Root "apps\web"
$Api = Join-Path $Root "apps\api"
$Next = Join-Path $Root "node_modules\next\dist\bin\next"
. (Join-Path $Root "Demo-Control.ps1")
$Signal = $null
$PreviousEvent = $env:SADA_DEMO_STOP_EVENT
$Server = $null
$PreviousOrigin = $env:SADA_API_ORIGIN
$PreviousDatabase = $env:SADA_DATABASE_PATH
Push-Location -LiteralPath $Root
try {
    if (!(Test-Path -LiteralPath $Python) -or !(Test-Path -LiteralPath $Next)) {
        throw "Install the API and Node dependencies from README.md first."
    }
    $env:SADA_API_ORIGIN = "http://127.0.0.1:8000"
    $env:SADA_DATABASE_PATH = "data/phase4-demo.sqlite3"
    if ($CheckOnly) {
        Set-Location -LiteralPath $Api
        & $Python -m scripts.demo --check
        if ($LASTEXITCODE -ne 0) { throw "Verify the demo files against the handoff guide." }
        return
    }
    $Created = $false
    $Name = Get-SadaDemoEventName
    $Signal = [Threading.EventWaitHandle]::new($false, [Threading.EventResetMode]::ManualReset, $Name, [ref]$Created)
    if (!$Created) { throw "This SADA demo is already running. Use Restart-Demo.ps1." }
    foreach ($Port in 8000,3000) {
        if ([Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners().Port -contains $Port) {
            throw "Port $Port is already in use. Stop its owner first. For an older SADA launcher use Ctrl+C in its original terminal."
        }
    }
    $BuildFile = Join-Path $Web ".next\BUILD_ID"
    $NeedsBuild = $Rebuild -or !(Test-Path -LiteralPath $BuildFile)
    if (!$NeedsBuild) {
        $BuiltAt = (Get-Item -LiteralPath $BuildFile).LastWriteTimeUtc
        $Inputs = @("app","components","lib","public","next.config.ts","package.json") |
            ForEach-Object { Join-Path $Web $_ }
        $Inputs += Join-Path $Root "package-lock.json"
        $NeedsBuild = [bool](Get-ChildItem -LiteralPath $Inputs -Recurse -File |
            Where-Object { $_.LastWriteTimeUtc -gt $BuiltAt } | Select-Object -First 1)
    }
    if ($NeedsBuild) {
        & npm.cmd run build
        if ($LASTEXITCODE -ne 0) { throw "Web build failed." }
    }
    if ($Signal.WaitOne(0)) { return }
    $Node = (Get-Command node.exe).Source
    $Server = Start-Process -FilePath $Node -WorkingDirectory $Web -WindowStyle Hidden -PassThru -ArgumentList @(
        ('"{0}"' -f $Next), "start", "--hostname", "127.0.0.1", "--port", "3000"
    )
    $Ready = $false
    for ($Attempt = 0; $Attempt -lt 45; $Attempt++) {
        if ($Server.HasExited) { throw "Next.js did not start." }
        if ($Signal.WaitOne(250)) { return }
        try {
            $Page = Invoke-WebRequest -Uri "http://127.0.0.1:3000/nlp" -UseBasicParsing -TimeoutSec 2
            if ($Page.StatusCode -eq 200 -and $Page.Content -match 'NLP Explorer') { $Ready = $true; break }
        } catch { continue }
    }
    if (!$Ready) { throw "NLP Explorer did not start. Run Start-Demo.ps1 -Rebuild." }
    Set-Location -LiteralPath $Api
    Write-Host "SADA Shield | Live at /live | Uploads at /audio | Press Ctrl+C to stop both processes."
    $env:SADA_DEMO_STOP_EVENT = $Name
    $DemoArgs = @("-u", "-m", "scripts.demo")
    if (!$NoWarmup) { $DemoArgs += "--warm" }
    if ($Open) { $DemoArgs += "--open" }
    Write-Host "Open http://127.0.0.1:3000/nlp once the API is ready."
    & $Python @DemoArgs
    if ($LASTEXITCODE -ne 0) { throw "The API exited. Check the demo asset paths." }
} finally {
    try {
        if ($null -ne $Server) {
            if (!$Server.HasExited) {
                $Server.Kill()
                [void]$Server.WaitForExit(5000)
            }
            $Server.Dispose()
        }
    } finally {
        if ($null -ne $Signal) { $Signal.Dispose() }
        $env:SADA_DEMO_STOP_EVENT = $PreviousEvent
    }
    $env:SADA_API_ORIGIN = $PreviousOrigin
    $env:SADA_DATABASE_PATH = $PreviousDatabase
    Pop-Location
}
