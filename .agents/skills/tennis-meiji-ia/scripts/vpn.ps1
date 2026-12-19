# Called from WSL by scripts/meiji_ia.py. Only fixed status codes leave this process.
param([Parameter(Mandatory)][ValidateSet('connect','disconnect')][string]$Action)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Add-Type -AssemblyName UIAutomationClient,UIAutomationTypes,System.Drawing
Add-Type -ReferencedAssemblies System.Drawing -TypeDefinition @'
using System;
using System.Drawing;
using System.Runtime.InteropServices;
public static class MeijiWindow {
    [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr window, IntPtr dc, uint flags);
    [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")] public static extern IntPtr GetAncestor(IntPtr window, uint flags);
    [DllImport("user32.dll")] public static extern bool ScreenToClient(IntPtr window, ref Point point);
    [DllImport("user32.dll")] public static extern bool PostMessage(IntPtr window, int message, IntPtr w, IntPtr l);
}
'@

function Send-WindowClick([IntPtr]$Handle, [Drawing.Point]$Point) {
    if (![MeijiWindow]::ScreenToClient($Handle, [ref]$Point) -or $Point.X -lt 0 -or $Point.Y -lt 0) {
        throw 'window_changed'
    }
    $pos = [IntPtr]($Point.X + ($Point.Y -shl 16))
    foreach ($message in 0x200, 0x201, 0x202) {
        $button = [int]($message -eq 0x201)
        if (![MeijiWindow]::PostMessage($Handle, $message, [IntPtr]$button, $pos)) {
            throw 'click_failed'
        }
    }
}

function Get-FortiWindow {
    $app = "$env:ProgramFiles\Fortinet\FortiClient\FortiClient.exe"
    $windows = @(Get-Process -Name FortiClient -ErrorAction SilentlyContinue | Where-Object MainWindowHandle -ne 0)
    if (!$windows.Count) {
        # Launch in the Windows shell. FortiClient can fail to initialize from a WSL working directory.
        (New-Object -ComObject Shell.Application).ShellExecute($app, '', (Split-Path $app), 'open', 1)
        Start-Sleep -Seconds 5
        $windows = @(Get-Process -Name FortiClient -ErrorAction SilentlyContinue | Where-Object MainWindowHandle -ne 0)
    }
    if ($windows.Count -ne 1 -or $windows[0].Path -ne $app) { throw 'window_changed' }
    return [Windows.Automation.AutomationElement]::FromHandle($windows[0].MainWindowHandle)
}

function Get-PanelHash($Window) {
    # FortiClient 7.4.3 Japanese UI exposes the renderer but no UIA buttons.
    # Fingerprint only the Meiji VPN label and action, excluding session details.
    $bounds = $Window.Current.BoundingRectangle
    if ($Window.Current.IsOffscreen -or $bounds.Width -ne 883 -or $bounds.Height -ne 704) {
        throw 'window_changed'
    }
    $image = [Drawing.Bitmap]::new(883, 704)
    $graphics = [Drawing.Graphics]::FromImage($image)
    $dc = $graphics.GetHdc()
    try {
        if (![MeijiWindow]::PrintWindow($Window.Current.NativeWindowHandle, $dc, 2)) { throw 'window_changed' }
    } finally {
        $graphics.ReleaseHdc($dc)
        $graphics.Dispose()
    }
    $regions = if ($Action -eq 'connect') {
        [Drawing.Rectangle]::new(223,390,410,108)
    } else {
        [Drawing.Rectangle]::new(280,409,330,31)
        [Drawing.Rectangle]::new(380,566,123,44)
    }
    $stream = [IO.MemoryStream]::new()
    foreach ($region in $regions) {
        $part = $image.Clone($region, $image.PixelFormat)
        $part.Save($stream, [Drawing.Imaging.ImageFormat]::Png)
        $part.Dispose()
    }
    $image.Dispose()
    $hash = [Security.Cryptography.SHA256]::Create().ComputeHash($stream.ToArray())
    $stream.Dispose()
    return [Convert]::ToBase64String($hash)
}

function Invoke-FortiButton {
    $window = Get-FortiWindow
    $renderer = @($window.FindAll([Windows.Automation.TreeScope]::Descendants,
        [Windows.Automation.PropertyCondition]::new([Windows.Automation.AutomationElement]::ClassNameProperty,
            'Chrome_RenderWidgetHostHWND')))
    if ($renderer.Count -ne 1) { throw 'window_changed' }
    $handle = [IntPtr]$renderer[0].Current.NativeWindowHandle
    $bounds = $window.Current.BoundingRectangle
    if ($Action -eq 'connect') {
        $expected = 'kyHOvZSAoYkvL8QTzM/qhKdE8cvXEWKWFJugQU558BE='
        $point = [Drawing.Point]::new($bounds.X + 433, $bounds.Y + 472)
    } else {
        $expected = '1zUl2vM6ETY9REtxUMVQ910ImDA6PNwQq850yBjPB7Y='
        $point = [Drawing.Point]::new($bounds.X + 439, $bounds.Y + 586)
    }
    if ((Get-PanelHash $window) -cne $expected -or $window.Current.BoundingRectangle -ne $bounds -or
        [MeijiWindow]::GetAncestor($handle, 2) -ne $window.Current.NativeWindowHandle) {
        throw 'window_changed'
    }
    Send-WindowClick $handle $point
}

function Select-MeijiId([switch]$CheckOnly) {
    # Only the university's method selector. Do not inspect or fill authentication forms.
    $handle = [MeijiWindow]::GetForegroundWindow()
    $chrome = @(Get-Process -Name chrome -ErrorAction SilentlyContinue | Where-Object {
        $_.MainWindowHandle -eq $handle -and $_.Path -eq "$env:ProgramFiles\Google\Chrome\Application\chrome.exe"
    })
    if ($handle -eq [IntPtr]::Zero -or $chrome.Count -ne 1) { return $false }
    $window = [Windows.Automation.AutomationElement]::FromHandle($handle)
    $doc = $window.FindFirst([Windows.Automation.TreeScope]::Descendants,
        [Windows.Automation.PropertyCondition]::new([Windows.Automation.AutomationElement]::ControlTypeProperty,
            [Windows.Automation.ControlType]::Document))
    $url = [Windows.Automation.ValuePattern]::ValueProperty
    if (!$doc -or $doc.GetCurrentPropertyValue($url) -notmatch '^https://sso\.meiji\.ac\.jp/') { return $false }
    if ($CheckOnly) { return $true }
    $choices = @($doc.FindAll([Windows.Automation.TreeScope]::Descendants,
        [Windows.Automation.PropertyCondition]::new([Windows.Automation.AutomationElement]::ControlTypeProperty,
            [Windows.Automation.ControlType]::Text)) | Where-Object {
        $_.Current.Name -match '^Meiji ID認証\s+Meiji ID authentication$'
    })
    if ($choices.Count -eq 0) { return $false }
    if ($choices.Count -ne 1 -or $choices[0].Current.IsOffscreen) { throw 'window_changed' }
    $rect = $choices[0].Current.BoundingRectangle
    $point = [Drawing.Point]::new($rect.X + $rect.Width/2, $rect.Y + $rect.Height/2)
    $hit = [Windows.Automation.AutomationElement]::FromPoint([Windows.Point]::new($point.X, $point.Y))
    if (!$choices[0].Equals($hit) -or [MeijiWindow]::GetForegroundWindow() -ne $handle -or
        $doc.GetCurrentPropertyValue($url) -notmatch '^https://sso\.meiji\.ac\.jp/') { throw 'window_changed' }
    Send-WindowClick $handle $point
    return $true
}

function Test-TunnelUp {
    $adapter = @(Get-NetAdapter -IncludeHidden | Where-Object InterfaceDescription -eq 'Fortinet SSL VPN Virtual Ethernet Adapter')
    if ($adapter.Count -ne 1 -or $adapter[0].Status -notin 'Up','Disabled','Disconnected') {
        throw 'adapter_unknown'
    }
    return $adapter[0].Status -eq 'Up'
}

$lock = [Threading.Mutex]::new($false, 'Local\TennisLabMeijiVpn')
if (!$lock.WaitOne(0)) { exit 10 }
try {
    $profile = Get-ItemProperty -LiteralPath 'HKLM:\Software\Fortinet\FortiClient\Sslvpn\Tunnels\Meiji VPN'
    if ($profile.Server -notmatch '^(https://)?sslvpn2\.mind\.meiji\.ac\.jp(:443)?/?$' -or
        $profile.sso_enabled -ne 1 -or $profile.use_external_browser -ne 1) { exit 11 }
    $connect = $Action -eq 'connect'
    if ((Test-TunnelUp) -eq $connect) { exit 12 }
    if ($connect -and (Select-MeijiId -CheckOnly)) { exit 13 }
    Invoke-FortiButton
    $selected = $false
    $limit = [DateTime]::UtcNow.AddSeconds(35)
    do {
        Start-Sleep -Seconds 1
        if ((Test-TunnelUp) -eq $connect) { exit 0 }
        if ($connect -and !$selected) { $selected = Select-MeijiId }
    } while ([DateTime]::UtcNow -lt $limit)
    if ($connect) { exit 14 }
    exit 15
} catch {
    if ($_.Exception.Message -eq 'window_changed') { exit 13 }
    exit 16
} finally {
    $lock.ReleaseMutex()
    $lock.Dispose()
}
