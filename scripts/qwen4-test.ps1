param(
  [int]$Port = 8082,
  [int]$Ctx = 524288,
  [string]$KvType = 'q8_0',
  [int]$UB = 2048,
  [int]$Batch = 4096,
  [string]$Exe = 'D:\aimodels\llama-sycl-b12977\llama-server.exe',
  [switch]$NoMtp
)
$ErrorActionPreference = 'Stop'
$exe = $Exe
$mdl = 'D:\aimodels\gguf\qwen4-35b-a3b\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf'
$log = "D:\aimodels\test\qwen4-server-$Port.log"
$err = "D:\aimodels\test\qwen4-server-$Port.err.log"

$launch = @(
  '-m', $mdl, '--alias', 'qwen4-35b-a3b',
  '-ngl', '99', '-c', "$Ctx", '-np', '1', '-fa', 'on',
  '-ctk', $KvType, '-ctv', $KvType,
  '-b', "$Batch", '-ub', "$UB",
  '--load-mode', 'mmap', '--lazy-mode', 'on',
  '-ot', 'per_layer_token_embd=CPU',
  '--jinja', '--cont-batching',
  '--host', '127.0.0.1', '--port', "$Port"
)
if (-not $NoMtp) { $launch += @('--spec-type', 'draft-mtp', '--spec-draft-n-max', '2') }

$t0 = Get-Date
$p = Start-Process -FilePath $exe -ArgumentList $launch -PassThru -RedirectStandardOutput $log -RedirectStandardError $err -WindowStyle Hidden
Write-Output "[$((Get-Date).ToString('HH:mm:ss'))] started pid=$($p.Id)"
Write-Output "args: $($launch -join ' ')"

$ok = $false
for ($i = 0; $i -lt 180; $i++) {
  Start-Sleep -Seconds 5
  if ($p.HasExited) { Write-Output "PROCESS EXITED code=$($p.ExitCode)"; break }
  try {
    $h = Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 3
    if ($h.status -eq 'ok') { $ok = $true; break }
  } catch { }
}
$loadSec = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
Write-Output "[$((Get-Date).ToString('HH:mm:ss'))] healthy=$ok load_s=$loadSec"

if ($ok) {
  $pr = Invoke-RestMethod "http://127.0.0.1:$Port/props" -TimeoutSec 10
  Write-Output "n_ctx = $($pr.default_generation_settings.n_ctx)"
  $ded = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | Measure-Object -Property CookedValue -Sum
  $shr = (Get-Counter '\GPU Adapter Memory(*)\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples | Measure-Object -Property CookedValue -Sum
  Write-Output ("vram after load: dedicated={0:N0} MiB shared={1:N0} MiB" -f ($ded.Sum/1MB), ($shr.Sum/1MB))

  $filler = ('Background filler text about memory bandwidth and caches. ' * 90)
  $prompt = $filler + "`nExplain in two sentences what memory bandwidth means."
  $body = @{ prompt = $prompt; n_predict = 128; temperature = 0 } | ConvertTo-Json -Compress
  try {
    $r = Invoke-RestMethod "http://127.0.0.1:$Port/completion" -Method Post -Body $body -ContentType 'application/json' -TimeoutSec 600
    Write-Output ("bench: prompt_n={0} prefill={1:N1} t/s decode={2:N1} t/s" -f $r.timings.prompt_n, $r.timings.prompt_per_second, $r.timings.predicted_per_second)
    Write-Output "answer_head: $($r.content.Substring(0, [math]::Min(160, $r.content.Length)))"
  } catch { Write-Output "bench ERR: $($_.Exception.Message)" }
}
