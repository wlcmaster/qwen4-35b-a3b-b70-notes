#requires -Version 5.1
<#
Publish this folder to a GitHub repository using the REST API (no git needed).

Why not git: on this machine a local accelerator (Watt Toolkit / Steam++) rewrites
hosts entries for GitHub domains to 127.0.0.1 and runs a local reverse proxy that
does not forward upstream traffic; git over HTTPS/SSH therefore hangs, while a
direct curl with --resolve still works.

Usage:
  $env:GITHUB_TOKEN = 'github_pat_xxx'      # never hard-code the token in a file
  powershell -NoProfile -ExecutionPolicy Bypass -File .\publish.ps1 -RepoName qwen4-b70-notes

Options:
  -Owner <name>      default: the authenticated user
  -RepoName <name>   default: qwen4-b70-notes
  -Private           create a private repository
  -Dir <path>        default: the folder this script sits in

The token is read from the environment only; it is never printed and never written.
#>
[CmdletBinding()]
param(
  [string]$Owner,
  [string]$RepoName = 'qwen4-b70-notes',
  [switch]$Private,
  [string]$Dir = $PSScriptRoot,
  [string]$ApiIp = '20.205.243.168'
)

$ErrorActionPreference = 'Stop'
$token = $env:GITHUB_TOKEN
if ([string]::IsNullOrWhiteSpace($token)) { throw 'GITHUB_TOKEN is not set. Export it first: $env:GITHUB_TOKEN = ''ghp_...''' }

$apiVersion = '2022-11-28'

function Invoke-Gh {
  param([string]$Method, [string]$Path, [object]$Body)
  $uri = 'https://api.github.com' + $Path
  $json = $null
  if ($null -ne $Body) { $json = $Body | ConvertTo-Json -Depth 6 -Compress }
  $headers = @{
    Authorization          = "Bearer $token"
    Accept                 = 'application/vnd.github+json'
    'X-GitHub-Api-Version' = $apiVersion
    'User-Agent'           = 'qwen4-b70-notes-publisher'
  }
  try {
    if ($null -eq $json) { return Invoke-RestMethod -Method $Method -Uri $uri -Headers $headers -TimeoutSec 60 }
    return Invoke-RestMethod -Method $Method -Uri $uri -Headers $headers -Body ([Text.Encoding]::UTF8.GetBytes($json)) -ContentType 'application/json' -TimeoutSec 60
  } catch {
    $detail = $_.Exception.Message
    $resp = $_.Exception.Response
    if ($resp) {
      try {
        $reader = New-Object IO.StreamReader($resp.GetResponseStream())
        $detail = $reader.ReadToEnd()
      } catch { }
    }
    Write-Verbose ("REST via Invoke-RestMethod failed: " + $detail)
    # Fallback: curl with an explicit IP (bypasses the hosts-file redirect).
    $tmp = [IO.Path]::GetTempFileName()
    try {
      if ($null -ne $json) { [IO.File]::WriteAllText($tmp, $json, (New-Object Text.UTF8Encoding($false))) }
      $args = @('-sS', '--ssl-no-revoke', '--resolve', "api.github.com:443:$ApiIp",
        '-X', $Method, '-H', "Authorization: Bearer $token", '-H', 'Accept: application/vnd.github+json',
        '-H', "X-GitHub-Api-Version: $apiVersion", '-H', 'User-Agent: qwen4-b70-notes-publisher')
      if ($null -ne $json) { $args += @('-H', 'Content-Type: application/json', '--data-binary', "@$tmp") }
      $out = & curl.exe @args $uri 2>&1 | Out-String
      if ($LASTEXITCODE -ne 0) { throw "curl failed ($LASTEXITCODE): $out" }
      return $out | ConvertFrom-Json
    } finally { Remove-Item $tmp -ErrorAction SilentlyContinue }
  }
}

# 1. Who am I (also a cheap auth check).
$me = Invoke-Gh -Method GET -Path '/user'
if (-not $Owner) { $Owner = $me.login }
Write-Host "authenticated as $($me.login); target repo = $Owner/$RepoName"

# 2. Create the repository (idempotent: 422 means it already exists).
try {
  $created = Invoke-Gh -Method POST -Path '/user/repos' -Body ([ordered]@{
      name        = $RepoName
      private     = [bool]$Private
      description = 'Qwen4-35B-A3B on Intel Arc Pro B70 32 GB: llama.cpp benchmarks and a XeStrata port report'
      has_issues  = $false
      has_wiki    = $false
    })
  Write-Host "created $($created.full_name)"
} catch {
  Write-Host "repo create skipped: $($_.Exception.Message)"
}

# 3. Upload every file (contents API, one PUT per file).
$files = Get-ChildItem -Path $Dir -Recurse -File |
  Where-Object { $_.FullName -notmatch '\\\.git\\' -and $_.Name -ne 'publish.ps1' }
$ok = 0; $failed = @()
foreach ($f in $files) {
  $rel = $f.FullName.Substring($Dir.TrimEnd('\').Length + 1).Replace('\', '/')
  $b64 = [Convert]::ToBase64String([IO.File]::ReadAllBytes($f.FullName))
  $body = [ordered]@{ message = "add $rel"; content = $b64; branch = 'main' }
  # Updating an existing file requires its blob sha.
  try {
    $prev = Invoke-Gh -Method GET -Path "/repos/$Owner/$RepoName/contents/$rel"
    if ($prev -and $prev.sha) { $body['sha'] = $prev.sha }
  } catch { }
  try {
    Invoke-Gh -Method PUT -Path "/repos/$Owner/$RepoName/contents/$rel" -Body $body | Out-Null
    Write-Host "  ok   $rel"
    $ok++
  } catch {
    Write-Host "  FAIL $rel -> $($_.Exception.Message)"
    $failed += $rel
  }
}

Write-Host ''
Write-Host "uploaded $ok/$($files.Count) files"
Write-Host "repo: https://github.com/$Owner/$RepoName"
if ($failed.Count -gt 0) {
  Write-Host 'failed:'
  $failed | ForEach-Object { Write-Host "  $_" }
  exit 1
}
