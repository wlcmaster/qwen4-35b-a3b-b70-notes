param(
  [int]$Port = 8082,
  [int]$Ctx = 1048576,
  [int]$UB = 512,
  [string]$Kv = 'q4_0',
  [string]$MD = 'D:\aimodels\gguf\qwen4-35b-a3b\mtp-Qwen4-35B-A3B-Q8_0.gguf',
  [int]$NMax = 2,
  [int]$NPredict = 200
)
$ErrorActionPreference = 'Stop'
$exe = 'D:\aimodels\llama-sycl-b12977\llama-server.exe'
$s1  = 'D:\aimodels\gguf\qwen4-35b-a3b\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf'
$log = "D:\aimodels\test\qwen4-mtp-$Port.log"
Remove-Item $log, "$log.err" -ErrorAction SilentlyContinue

$args = @(
  '-m', $s1, '--alias', 'qwen4-35b-a3b', '-ngl', '99',
  '-c', "$Ctx", '-np', '1', '-fa', 'on', '-ctk', $Kv, '-ctv', $Kv,
  '-b', '4096', '-ub', "$UB",
  '--load-mode', 'mmap', '--lazy-mode', 'on', '-ot', 'per_layer_token_embd=CPU',
  '--jinja', '--cont-batching', '--host', '127.0.0.1', '--port', "$Port"
)
if ($MD -and (Test-Path $MD)) {
  $args += @('--spec-type', 'draft-mtp', '--spec-draft-model', $MD, '--spec-draft-n-max', "$NMax")
  Write-Output "mtp=on md=$MD n-max=$NMax"
} else {
  Write-Output 'mtp=off'
}
Write-Output ("args: " + ($args -join ' '))

$sw = [Diagnostics.Stopwatch]::StartNew()
$p = Start-Process -FilePath $exe -ArgumentList $args -RedirectStandardOutput $log -RedirectStandardError "$log.err" -PassThru -WindowStyle Hidden
Write-Output "pid=$($p.Id) started"

$ok = $false
for ($i = 0; $i -lt 200; $i++) {
  Start-Sleep -Seconds 2
  if ($p.HasExited) { Write-Output "DIED exit=$($p.ExitCode)"; break }
  try {
    $r = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/health" -UseBasicParsing -TimeoutSec 3
    if ($r.StatusCode -eq 200) { $ok = $true; break }
  } catch {}
}
Write-Output ("healthy=" + $ok + " load=" + [math]::Round($sw.Elapsed.TotalSeconds,1) + "s")
if (-not $ok) {
  Write-Output '--- stderr tail ---'; if (Test-Path "$log.err") { Get-Content "$log.err" -Tail 20 }
  if (-not $p.HasExited) { & taskkill /PID $p.Id /T /F | Out-Null }
  exit 1
}

try {
  $props = (Invoke-WebRequest -Uri "http://127.0.0.1:$Port/props" -UseBasicParsing -TimeoutSec 10).Content | ConvertFrom-Json
  Write-Output ("props n_ctx=" + $props.default_generation_settings.n_ctx + " model=" + $props.model_path)
} catch { Write-Output ("props ERR: " + $_.Exception.Message) }

$vram = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | Where-Object CookedValue -gt 0 | Measure-Object -Property CookedValue -Maximum
if ($vram) { Write-Output ("vram_dedicated=" + [math]::Round($vram.Maximum/1MB) + " MiB") }

$body = @{
  prompt = 'Explain in plain language why a mixture-of-experts model can be faster than a dense model of the same total size.'
  n_predict = $NPredict
  temperature = 0.7
  cache_prompt = $false
} | ConvertTo-Json -Compress
$bodyFile = "D:\aimodels\test\mtp-body-$Port.json"
[IO.File]::WriteAllText($bodyFile, $body, [Text.UTF8Encoding]::new($false))

$sw2 = [Diagnostics.Stopwatch]::StartNew()
$resp = & curl.exe -s --max-time 600 -H 'Content-Type: application/json' --data-binary "@$bodyFile" "http://127.0.0.1:$Port/completion"
Write-Output ("wall=" + [math]::Round($sw2.Elapsed.TotalSeconds,1) + "s")
try {
  $j = $resp | ConvertFrom-Json
  $t = $j.timings
  Write-Output ("prefill_n=" + $t.prompt_n + " prefill_tps=" + [math]::Round($t.prompt_per_second,1))
  Write-Output ("decode_n=" + $t.predicted_n + " decode_tps=" + [math]::Round($t.predicted_per_second,2))
  Write-Output ("draft_n=" + $t.draft_n + " draft_accepted=" + $t.draft_n_accepted)
} catch { Write-Output ('resp parse ERR: ' + $resp.Substring(0, [Math]::Min(400, $resp.Length))) }

$vram2 = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | Where-Object CookedValue -gt 0 | Measure-Object -Property CookedValue -Maximum
if ($vram2) { Write-Output ("vram_after=" + [math]::Round($vram2.Maximum/1MB) + " MiB") }

if (-not $p.HasExited) { & taskkill /PID $p.Id /T /F | Out-Null }
Start-Sleep -Seconds 2
Write-Output 'done'
