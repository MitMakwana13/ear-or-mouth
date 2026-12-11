param([string]$JobsJson)
# JobsJson: path to a JSON array of {text, voice, out, rate?}
[void][Windows.Media.SpeechSynthesis.SpeechSynthesizer,Windows.Media.SpeechSynthesis,ContentType=WindowsRuntime]
[void][Windows.Storage.Streams.DataReader,Windows.Storage.Streams,ContentType=WindowsRuntime]
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | ? { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Await($op, [Type]$t) { $task = $asTask.MakeGenericMethod($t).Invoke($null, @($op)); $task.Wait(-1) | Out-Null; $task.Result }
$voices = @{}
foreach ($v in [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices) { $voices[$v.DisplayName] = $v }
$s = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer
$jobs = Get-Content -Raw -Encoding UTF8 $JobsJson | ConvertFrom-Json
$n = 0
foreach ($j in $jobs) {
  $s.Voice = ($voices.Values | ? { $_.DisplayName -like "*$($j.voice)*" } | Select-Object -First 1)
  if ($j.rate) { $s.Options.SpeakingRate = [double]$j.rate } else { $s.Options.SpeakingRate = 1.0 }
  $stream = Await ($s.SynthesizeTextToStreamAsync($j.text)) ([Windows.Media.SpeechSynthesis.SpeechSynthesisStream])
  $reader = New-Object Windows.Storage.Streams.DataReader($stream.GetInputStreamAt(0))
  $size = [uint32]$stream.Size
  Await ($reader.LoadAsync($size)) ([uint32]) | Out-Null
  $bytes = New-Object byte[] $size
  $reader.ReadBytes($bytes)
  [IO.File]::WriteAllBytes($j.out, $bytes)
  $n++
}
"done $n"
