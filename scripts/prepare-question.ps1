# Generate one explicitly synthetic test question with a built-in offline Windows voice.
# No microphone, cloning, remote service or personal data.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$Type = [Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType=WindowsRuntime]
$StreamType = [Windows.Media.SpeechSynthesis.SpeechSynthesisStream, Windows.Media.SpeechSynthesis, ContentType=WindowsRuntime]
$Voice = $Type::AllVoices | Where-Object { $_.Language -eq 'ar-EG' } | Select-Object -First 1
if (!$Voice) { throw 'No local Egyptian Arabic voice.' }
$Synth = [Activator]::CreateInstance($Type)
$Synth.Voice = $Voice
$Output = Join-Path $PSScriptRoot '..\kaggle\dist\browser-test\synthetic-question.wav'
$Question = 'هل أشارك رمز التحقق مع المتصل؟'
$ToTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
    $_.IsGenericMethod -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
} | Select-Object -First 1
try {
    $Op = $Synth.SynthesizeTextToStreamAsync($Question)
    $Task = $ToTask.MakeGenericMethod($StreamType).Invoke($null, @($Op))
    $Stream = $Task.GetAwaiter().GetResult()
    $InputStream = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($Stream)
    $File = [IO.File]::Open($Output,[IO.FileMode]::CreateNew)
    try { $InputStream.CopyTo($File) } finally { $File.Dispose(); $InputStream.Dispose() }
    Write-Output $Voice.DisplayName
} finally { $Synth.Dispose() }
