# Called from WSL by scripts/meiji_ia.py. Only fixed status codes leave this process.
param([Parameter(Mandatory)][ValidateSet('connect','disconnect')][string]$Action)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
# Both windows are drawn by Chromium, which names their elements for screen readers. It only does
# so for what can be seen: not in a window that others cover, and not while the screen is dark.
Add-Type -ReferencedAssemblies Accessibility -TypeDefinition @'
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using Accessibility;

public class Element {
    [DllImport("oleacc.dll")]
    static extern int AccessibleChildren(IAccessible parent, int start, int count, [Out] object[] children, out int found);

    readonly IAccessible item;
    public Element(IAccessible item) { this.item = item; }
    // An element that disappears while it is read has no name, so nothing matches it.
    static T Read<T>(Func<T> read) { try { return read(); } catch (Exception) { return default(T); } }
    public string Name { get { return Read(() => item.get_accName(0)) ?? ""; } }
    public string Value { get { return Read(() => item.get_accValue(0)) ?? ""; } }
    public bool IsButton { get { return Read(() => Convert.ToInt32(item.get_accRole(0))) == 43; } }
    // Neither unavailable nor invisible.
    public bool IsUsable { get { return (Read(() => Convert.ToInt32(item.get_accState(0))) & 0x8001) == 0; } }
    // Chromium rebuilds its elements when it is first asked what a press does, and loses a press meanwhile.
    public void Press() {
        var action = item.get_accDefaultAction(0);
        Thread.Sleep(1000);
        item.accDoDefaultAction(0);
    }

    public IEnumerable<Element> Descendants() {
        var children = new object[Read(() => item.accChildCount)];
        int found = 0;
        if (children.Length > 0) AccessibleChildren(item, 0, children.Length, children, out found);
        for (int i = 0; i < found; i++) {
            var child = children[i] as IAccessible;
            if (child == null) continue;
            var element = new Element(child);
            yield return element;
            foreach (var inner in element.Descendants()) yield return inner;
        }
    }
}

public class Page : Element {
    delegate bool Callback(IntPtr window, IntPtr unused);
    [DllImport("user32.dll")] static extern bool EnumWindows(Callback callback, IntPtr unused);
    [DllImport("user32.dll")] static extern bool EnumChildWindows(IntPtr parent, Callback callback, IntPtr unused);
    [DllImport("user32.dll")] static extern uint GetWindowThreadProcessId(IntPtr window, out uint process);
    [DllImport("user32.dll")] static extern bool IsWindowVisible(IntPtr window);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    static extern int GetClassName(IntPtr window, StringBuilder name, int size);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    static extern IntPtr SendMessageTimeout(IntPtr window, uint message, IntPtr w, IntPtr l, uint flags, uint milliseconds, out IntPtr result);
    [DllImport("oleacc.dll")]
    static extern int AccessibleObjectFromWindow(IntPtr window, uint id, ref Guid type, [MarshalAs(UnmanagedType.Interface)] out object item);
    [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")] static extern bool SetForegroundWindow(IntPtr window);
    [DllImport("user32.dll")] static extern void keybd_event(byte key, byte scan, uint flags, UIntPtr extra);
    [DllImport("user32.dll")] static extern void NotifyWinEvent(uint what, IntPtr window, int item, int child);

    // Letting go of Alt does nothing in any program, but it lights the screen, and Windows
    // then lets a program in the background bring a window to the front.
    public static void ToFront(IntPtr window) {
        keybd_event(0x12, 0, 2, UIntPtr.Zero);
        if (GetForegroundWindow() != window) SetForegroundWindow(window);
        // Chromium hears of this before the window has moved up, and takes it for a covered one until it hears again.
        Thread.Sleep(300);
        NotifyWinEvent(3, window, 0, 0);
    }

    public readonly IntPtr Handle;
    Page(IntPtr handle, IAccessible root) : base(root) { Handle = handle; }

    // The document in the visible tab of each window of a process. Its value is the address.
    public static List<Page> Of(int process) {
        var pages = new List<Page>();
        Callback collect = (window, unused) => {
            var name = new StringBuilder(64);
            GetClassName(window, name, name.Capacity);
            if (name.ToString() != "Chrome_RenderWidgetHostHWND" || !IsWindowVisible(window)) return true;
            // Chromium names its elements after two signs of a screen reader: a request for object 1 and one for a name.
            IntPtr result;
            SendMessageTimeout(window, 0x3D, IntPtr.Zero, (IntPtr)1, 2, 2000, out result);
            var type = new Guid("618736e0-3c3d-11cf-810c-00aa00389b71");
            object root;
            AccessibleObjectFromWindow(window, 0xFFFFFFFC, ref type, out root);
            if (root is IAccessible) {
                pages.Add(new Page(window, (IAccessible)root));
                var asked = pages[pages.Count - 1].Name;
            }
            return true;
        };
        EnumWindows((window, unused) => {
            uint owner;
            GetWindowThreadProcessId(window, out owner);
            if (owner == process && IsWindowVisible(window)) EnumChildWindows(window, collect, IntPtr.Zero);
            return true;
        }, IntPtr.Zero);
        return pages;
    }
}
'@

$browser = "$env:ProgramFiles\Google\Chrome\Application\chrome.exe"

function Get-Windows([string]$Program) {
    Get-Process -Name ([IO.Path]::GetFileNameWithoutExtension($Program)) -ErrorAction SilentlyContinue |
        Where-Object { $_.MainWindowHandle -ne 0 -and $_.Path -eq $Program }
}

function Get-SignInPages {
    Get-Windows $browser | ForEach-Object { [Page]::Of($_.Id) } |
        Where-Object { $_.Value -match '^https://(sso\.meiji\.ac\.jp|login\.microsoftonline\.com)/' }
}

function Invoke-FortiButton([string]$Name) {
    $app = "$env:ProgramFiles\Fortinet\FortiClient\FortiClient.exe"
    # This also shows a hidden or minimized window. From a WSL directory FortiClient can fail to start.
    (New-Object -ComObject Shell.Application).ShellExecute($app, '', (Split-Path $app), 'open', 1)
    $limit = [DateTime]::UtcNow.AddSeconds(20)
    do {
        Start-Sleep -Milliseconds 500
        $elements = @(Get-Windows $app | ForEach-Object {
            [Page]::ToFront($_.MainWindowHandle)
            [Page]::Of($_.Id) | ForEach-Object { $_.Descendants() }
        })
        $buttons = @($elements | Where-Object { $_.IsButton -and $_.IsUsable -and $_.Name -eq $Name })
        # The profile is a text while connected, and otherwise the chosen item of a list, which names its group first.
        $profiles = @($elements | Where-Object { $_.Name -eq 'Meiji VPN' -or $_.Value -eq 'パーソナルVPN Meiji VPN' })
    } until (($buttons.Count -and $profiles.Count) -or [DateTime]::UtcNow -ge $limit)
    if ($buttons.Count -ne 1 -or !$profiles.Count) { throw 'button_not_found' }
    $buttons[0].Press()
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
    $front = [Page]::GetForegroundWindow()
    if (!$connect) {
        Invoke-FortiButton '切断'
        $limit = [DateTime]::UtcNow.AddSeconds(35)
        do {
            Start-Sleep -Seconds 1
            if (!(Test-TunnelUp)) { [Page]::ToFront($front); exit 0 }
        } while ([DateTime]::UtcNow -lt $limit)
        exit 15
    }
    $earlier = @(Get-SignInPages | ForEach-Object Handle)
    Invoke-FortiButton '接続'
    $shown = ''
    $since = [DateTime]::UtcNow
    $pressed = [DateTime]::MinValue
    $started = [DateTime]::UtcNow
    $raised = 0
    do {
        Start-Sleep -Seconds 1
        if (Test-TunnelUp) { [Page]::ToFront($front); exit 0 }
        $pages = @(Get-SignInPages | Where-Object Handle -notin $earlier)
        # Only the university's method selector. Never read or fill the forms that follow it.
        $choices = @($pages | Where-Object Value -like 'https://sso.meiji.ac.jp/*' | ForEach-Object { $_.Descendants() } |
            Where-Object Name -match '^Meiji ID認証\s+Meiji ID authentication$')
        $now = [DateTime]::UtcNow
        if ($choices.Count -and $now -gt $pressed.AddSeconds(5)) {
            $choices[0].Press()
            $pressed = $now
        }
        # A sign-in that needs nobody leaves each of its pages within seconds.
        $address = "$($pages.Value)"
        if ($address -ne $shown) { $shown = $address; $since = $now }
        elseif ($address -and $now -gt $since.AddSeconds(15)) { exit 17 }
        # A remembered sign-in takes about seven seconds. After that, a page may wait in a covered window.
        if (!$pages.Count -and $raised -lt 3 -and $now -gt $started.AddSeconds(10)) {
            Get-Windows $browser | ForEach-Object { [Page]::ToFront($_.MainWindowHandle) }
            $raised++
        }
    } while ([DateTime]::UtcNow -lt $started.AddSeconds(60))
    exit 14
} catch {
    if ($_.Exception.Message -eq 'button_not_found') { exit 13 }
    exit 16
} finally {
    $lock.ReleaseMutex()
    $lock.Dispose()
}
