param(
  [Parameter(Mandatory=$true)][string]$Model,
  [int]$Port = 8085,
  [int]$Ctx = 8192,
  [int]$UB = 512,
  [int]$Ngl = 99,
  [switch]$PleOffload,
  [int]$NPredict = 160,
  [string]$Tag = 'run'
)
$ErrorActionPreference = 'Continue'
$exe = 'D:\aimodels\llama-sycl-b12977\llama-server.exe'
$log = "D:\aimodels\test\qb-$Tag.log"

Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Seconds 2

$argv = @('-m', $Model, '--alias', 'bench', '-ngl', "$Ngl", '-c', "$Ctx", '-np', '1',
  '-fa', 'on', '-ctk', 'q4_0', '-ctv', 'q4_0', '-b', '2048', '-ub', "$UB",
  '--load-mode', 'mmap', '--lazy-mode', 'on')
if ($PleOffload) { $argv += @('-ot', 'per_layer_token_embd=CPU') }
$argv += @('--jinja', '--cont-batching', '--host', '127.0.0.1', '--port', "$Port")

$p = Start-Process -FilePath $exe -ArgumentList $argv -RedirectStandardOutput "$log.out" -RedirectStandardError $log -PassThru -WindowStyle Hidden
$sw = [Diagnostics.Stopwatch]::StartNew(); $ok = $false
while ($sw.Elapsed.TotalSeconds -lt 300) {
  Start-Sleep -Milliseconds 1200
  if ($p.HasExited) { break }
  try { $null = Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 3; $ok = $true; break } catch {}
}
if (-not $ok) { "TAG=$Tag HEALTHY=false"; Get-Content $log -Tail 15 | ForEach-Object { $_.Trim() }; exit 1 }
"TAG=$Tag healthy=True load_s=$([math]::Round($sw.Elapsed.TotalSeconds,1))"

$body = @{ prompt = (('Explain how a hash table works with separate chaining. ' * 8)) + ' Give a code example and then a short summary of tradeoffs.'; n_predict = $NPredict; temperature = 0.7; top_k = 20; top_p = 0.95 } | ConvertTo-Json -Compress
$bp = "D:\aimodels\test\qb-$Tag-body.json"
[IO.File]::WriteAllText($bp, $body, (New-Object Text.UTF8Encoding($false)))
$outp = "D:\aimodels\test\qb-$Tag-out.json"
& curl.exe -sS -X POST "http://127.0.0.1:$Port/completion" --data-binary "@$bp" -o $outp 2>&1 | Out-Null
$r = Get-Content $outp -Raw | ConvertFrom-Json
"TAG=$Tag decode={0:N2} prefill={1:N1} n={2}" -f $r.timings.predicted_per_second, $r.timings.prompt_per_second, $r.timings.predicted_n
try { $np = Invoke-RestMethod "http://127.0.0.1:$Port/props" -TimeoutSec 5; "TAG=$Tag ftype=$($np.default_generation_settings.model); ctx=$($np.default_generation_settings.n_ctx)" } catch {}
$gpu = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | Where-Object { $_.CookedValue -gt 100MB } | Sort-Object CookedValue -Descending | Select-Object -First 1
if ($gpu) { "TAG=$Tag vram={0:N0} MiB" -f ($gpu.CookedValue / 1MB) }

Select-String -Path $log -Pattern 'assigned to device|offloading|CPU_Mapped|layer' | Select-Object -First 6 | ForEach-Object { "TAG=$Tag LOG " + $_.Line.Trim() }
Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 2
