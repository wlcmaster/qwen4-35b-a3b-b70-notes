param(
  [int]$Port = 8082,
  [int]$Ctx = 524288,
  [int]$UB = 512,
  [int]$Np = 1,
  [string]$ExtraArgs = '',
  [int]$NPredict = 200,
  [int]$Concurrent = 1,
  [string]$Model = 'D:\aimodels\gguf\qwen4-35b-a3b\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf'
)
$ErrorActionPreference = 'Continue'
$exe   = 'D:\aimodels\llama-sycl-b12977\llama-server.exe'
$model = $Model
$dir   = 'D:\aimodels\test'
$log   = Join-Path $dir "tput-$Port.log"

Get-Process -Name llama-server -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Seconds 3

$argList = @('-m',$model,'--alias','qwen4','-ngl','99','-c',"$Ctx",'-np',"$Np",'-fa','on',
             '-ctk','q4_0','-ctv','q4_0','-b','2048','-ub',"$UB",
             '--load-mode','mmap','--lazy-mode','on','-ot','per_layer_token_embd=CPU',
             '--jinja','--cont-batching','--host','127.0.0.1','--port',"$Port")
if ($ExtraArgs -ne '') { $argList += $ExtraArgs.Split(' ') }

$sw = [Diagnostics.Stopwatch]::StartNew()
$p = Start-Process -FilePath $exe -ArgumentList $argList -RedirectStandardOutput $log -RedirectStandardError "$log.err" -PassThru -WindowStyle Hidden
$healthy = $false
while ($sw.Elapsed.TotalSeconds -lt 300) {
  Start-Sleep -Milliseconds 1500
  if ($p.HasExited) { break }
  try { $null = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 3; $healthy = $true; break } catch { }
}
$loadS = [math]::Round($sw.Elapsed.TotalSeconds,1)
if (-not $healthy) { "LOAD FAILED after ${loadS}s"; Get-Content "$log.err" -Tail 8; exit 1 }

$props = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/props" -TimeoutSec 10
"healthy=True load_s=$loadS n_ctx=" + $props.default_generation_settings.n_ctx + " slots=" + $props.total_slots + " args=[" + $ExtraArgs + "]"

$filler = ('The quick brown fox jumps over the lazy dog. ' * 40)
$body = @{
  prompt     = $filler + "`n`nWrite a Python module that implements a small HTTP client with retries, timeouts, backoff, logging and type hints. Include docstrings:"
  n_predict  = $NPredict
  temperature = 0.7
  top_k      = 20
  top_p      = 0.95
} | ConvertTo-Json -Compress
$bodyPath = Join-Path $dir "tput-body.json"
[IO.File]::WriteAllText($bodyPath, $body, (New-Object Text.UTF8Encoding($false)))

$sw2 = [Diagnostics.Stopwatch]::StartNew()
$jobs = @()
for ($i = 1; $i -le $Concurrent; $i++) {
  $out = Join-Path $dir "tput-out-$i.json"
  $jobs += Start-Process -FilePath 'curl.exe' -ArgumentList @('-s','-X','POST',"http://127.0.0.1:$Port/completion",'--data-binary',"@$bodyPath",'-o',$out) -PassThru -WindowStyle Hidden
}
foreach ($j in $jobs) { $j.WaitForExit() }
$wall = [math]::Round($sw2.Elapsed.TotalSeconds,1)
$total = 0
foreach ($i in 1..$Concurrent) {
  $out = Join-Path $dir "tput-out-$i.json"
  $r = Get-Content $out -Raw | ConvertFrom-Json
  $tps = [math]::Round($r.timings.predicted_per_second,1)
  $n = $r.timings.predicted_n
  $total += $n
  "  stream$i decode=$tps t/s tokens=$n"
}
"wall=$wall total_tokens=$total aggregate=" + [math]::Round($total/$wall,1) + " t/s"

$ded = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | Where-Object { $_.CookedValue -gt 100MB }
foreach ($s in $ded) { "  vram dedicated=" + [math]::Round($s.CookedValue/1MB) + " MiB (" + $s.InstanceName + ")" }

Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 2
