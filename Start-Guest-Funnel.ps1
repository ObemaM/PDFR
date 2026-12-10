param(
    [switch]$ShowPasswords,
    [switch]$Stop,
    [int]$Port = 8001
)

$ErrorActionPreference = 'Stop'
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$RagDir = Join-Path $env:LOCALAPPDATA 'RAG'
$AuthFile = Join-Path $RagDir 'guest-auth.json'
$IndexFile = Join-Path $RagDir 'guest-index.sqlite3'
$TailscaleExe = 'C:\Program Files\Tailscale\tailscale.exe'
$PythonExe = Join-Path $RepoRoot '.venv\Scripts\python.exe'

function New-StrongPassword {
    $alphabet = 'ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz23456789'
    $bytes = New-Object byte[] 24
    [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    return -join ($bytes | ForEach-Object { $alphabet[$_ % $alphabet.Length] })
}

function Protect-Secret([string]$Plain) {
    $sec = ConvertTo-SecureString $Plain -AsPlainText -Force
    return ConvertFrom-SecureString $sec
}

function Unprotect-Secret([string]$Cipher) {
    $sec = ConvertTo-SecureString $Cipher
    return [System.Net.NetworkCredential]::new('', $sec).Password
}

function Initialize-GuestAuth([string]$PublicHost) {
    New-Item -ItemType Directory -Force -Path $RagDir | Out-Null
    if (Test-Path $AuthFile) {
        $cfg = Get-Content $AuthFile -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($PublicHost -and $cfg.public_host -ne $PublicHost) {
            $cfg.public_host = $PublicHost
            $cfg | ConvertTo-Json | Set-Content -Path $AuthFile -Encoding UTF8
        }
        return $cfg
    }
    $userPass = New-StrongPassword
    $adminPass = New-StrongPassword
    $cfg = [pscustomobject]@{
        public_host = $PublicHost
        port = $Port
        index_file = $IndexFile
        user_dpapi = (Protect-Secret $userPass)
        admin_dpapi = (Protect-Secret $adminPass)
    }
    $cfg | ConvertTo-Json | Set-Content -Path $AuthFile -Encoding UTF8
    return $cfg
}

if ($Stop) {
    if (Test-Path -LiteralPath $TailscaleExe) {
        $funnelStatus = & $TailscaleExe funnel status --json
        if ($LASTEXITCODE -ne 0) {
            throw 'Could not read Tailscale Funnel status.'
        }
        if (($funnelStatus -join "`n").TrimStart().StartsWith('{')) {
            $funnelConfig = $funnelStatus | ConvertFrom-Json
            $guestRoute = $funnelConfig.Web.PSObject.Properties | Where-Object {
                $_.Name.EndsWith(':443') -and $_.Value.Handlers.'/'.Proxy -eq "http://127.0.0.1:$Port"
            }
            if ($guestRoute) {
                & $TailscaleExe funnel --https=443 off
                if ($LASTEXITCODE -ne 0) {
                    throw 'Could not turn off RAG Funnel. Run this command in an Administrator PowerShell.'
                }
            }
        }
    }
    Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'" |
        Where-Object { $_.CommandLine -match "rag1\s+web\s+--host\s+127\.0\.0\.1\s+--port\s+$Port\b" } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
    Write-Output "Guest RAG on port $Port and Tailscale Funnel stopped."
    exit 0
}

$publicHost = ''
if (Test-Path $TailscaleExe) {
    try {
        $tsStatus = & $TailscaleExe status --json | ConvertFrom-Json
        if ($tsStatus.Self -and $tsStatus.Self.DNSName) {
            $publicHost = $tsStatus.Self.DNSName.TrimEnd('.')
        }
    } catch { }
}

if ($ShowPasswords) {
    if (-not (Test-Path -LiteralPath $AuthFile)) {
        throw 'Guest credentials do not exist. Start guest RAG first.'
    }
    $cfg = Get-Content -LiteralPath $AuthFile -Raw -Encoding UTF8 | ConvertFrom-Json
    Write-Output "Public URL: https://$($cfg.public_host)/"
    Write-Output "Guest user:  user"
    Write-Output "Guest pass:  $(Unprotect-Secret $cfg.user_dpapi)"
    Write-Output "Admin user:  admin"
    Write-Output "Admin pass:  $(Unprotect-Secret $cfg.admin_dpapi)"
    exit 0
}

if (-not (Test-Path -LiteralPath $PythonExe)) {
    throw "Virtual environment not found: $PythonExe"
}
if (-not $publicHost) {
    throw 'Tailscale has no DNS name for this PC. Sign in and enable MagicDNS before starting guest RAG.'
}
if (Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue) {
    throw "Port $Port is already in use. Stop the existing guest instance before restarting."
}

$cfg = Initialize-GuestAuth $publicHost
$env:RAG1_INDEX_FILE = $IndexFile
$env:RAG1_PUBLIC_HOST = $cfg.public_host
$env:RAG1_USER_PASSWORD = Unprotect-Secret $cfg.user_dpapi
$env:RAG1_ADMIN_PASSWORD = Unprotect-Secret $cfg.admin_dpapi
$env:HF_HUB_OFFLINE = '1'

& $TailscaleExe funnel --bg --https=443 $Port
if ($LASTEXITCODE -ne 0) {
    throw 'Could not start Tailscale Funnel. Run this command in an Administrator PowerShell.'
}

Set-Location $RepoRoot
& $PythonExe -X utf8 -m rag1 web --host 127.0.0.1 --port $Port
