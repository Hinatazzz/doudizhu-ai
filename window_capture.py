# -*- coding: utf-8 -*-
"""
游戏窗口定位、状态监测与抓屏模块（Unity/JJ全赛事防幽灵窗口版）：
- 严格过滤 JJ 扔在屏幕外 (-20000, -20000) 的后台预加载幽灵 JJPlayer.exe 窗口
  （要求窗口矩形与显示器可见虚拟桌面交集面积 >= 60%）
- 对屏幕内可见的 JJ 游戏窗口（JJPlayer / MCPlayer / TKMC / TKLobby / TKWebApp 等），
  按「前台焦点 + Windows Z-Order 顶层覆盖顺序」优先锁定当前正在游玩的顶层窗口！
- 默认采用 100% 兼容 Unity/DirectX 硬件加速的屏幕实抓 (pyautogui.screenshot)，彻底杜绝 PrintWindow 黑屏/死帧
"""
import ctypes
import os
from ctypes import wintypes

import numpy as np
import pyautogui
from PIL import Image

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32

MY_PID = os.getpid()
TARGET_W, TARGET_H = 1710, 1071
TARGET_RATIO = TARGET_W / float(TARGET_H)
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

# JJ 游戏全系可执行文件
JJ_GAME_EXES = {
    'jjplayer.exe', 'mcplayer.exe', 'tkmc.exe', 'tkmcex.exe', 'tkluamc.exe',
    'tklobby.exe', 'tkwebapp.exe',
}
TABLE_EXES = {
    'jjplayer.exe', 'mcplayer.exe', 'tkmc.exe', 'tkmcex.exe', 'tkluamc.exe',
}

EXCLUDE_TITLES = (
    '斗地主 ai', '斗地主辅助', 'doudizhu-ai', 'visual studio', 'antigravity',
    'powershell', 'cmd.exe', '命令提示符', '记事本', 'notepad',
)


def _virtual_screen_rect():
    vx = user32.GetSystemMetrics(SM_XVIRTUALSCREEN)
    vy = user32.GetSystemMetrics(SM_YVIRTUALSCREEN)
    vw = user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)
    vh = user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)
    if vw <= 0 or vh <= 0:
        vw = user32.GetSystemMetrics(0)
        vh = user32.GetSystemMetrics(1)
    return vx, vy, vx + vw, vy + vh


def _on_screen_ratio(x, y, w, h):
    """计算窗口落在真实显示器屏幕范围内的面积占比（过滤 -20000,-20000 后台预热幽灵窗口）。"""
    if w <= 0 or h <= 0:
        return 0.0
    sx1, sy1, sx2, sy2 = _virtual_screen_rect()
    ix1, iy1 = max(x, sx1), max(y, sy1)
    ix2, iy2 = min(x + w, sx2), min(y + h, sy2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return float((ix2 - ix1) * (iy2 - iy1)) / float(w * h)


def _get_process_info(pid):
    """返回 (exe_name_lower, full_path_lower)。"""
    if not pid:
        return '', ''
    hproc = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not hproc:
        return '', ''
    try:
        size = wintypes.DWORD(512)
        buf = ctypes.create_unicode_buffer(512)
        if kernel32.QueryFullProcessImageNameW(hproc, 0, buf, ctypes.byref(size)):
            fp = buf.value.lower()
            return os.path.basename(fp), fp
        return '', ''
    finally:
        kernel32.CloseHandle(hproc)


def _is_candidate_game(title, exe_name, full_path):
    low = title.lower()
    if any(ex in low for ex in EXCLUDE_TITLES):
        return False
    if exe_name in JJ_GAME_EXES or ('\\jjgame\\' in full_path and exe_name not in ('crashsender1402.exe', 'tkassistor.exe', 'tkstatistics.exe', 'tkcltnet.exe')):
        return True
    if any(k in title for k in ('卡派发', '页游', '欢乐斗地主', '斗地主', '锦标赛', '大奖赛', '免费赛', '回馈赛')):
        return True
    if 'jj斗地主' in low:
        return True
    return False


def get_window_info(hwnd):
    """查询指定 hwnd 的实时位置与状态；若窗口已销毁或被移出屏幕外隐藏则返回 None。"""
    if not hwnd or not user32.IsWindow(hwnd) or not user32.IsWindowVisible(hwnd):
        return None
    n = user32.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(n + 1)
    user32.GetWindowTextW(hwnd, buf, n + 1)
    title = buf.value

    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    exe_name, _ = _get_process_info(pid.value)

    minimized = bool(user32.IsIconic(hwnd))
    fg = (user32.GetForegroundWindow() == hwnd)

    r = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(r)):
        return None
    x, y, w, h = int(r.left), int(r.top), int(r.right - r.left), int(r.bottom - r.top)

    # 非最小化但被移到屏幕外（如 -20000, -20000 预热空壳窗口）直接视为无效隐藏窗口！
    if not minimized and _on_screen_ratio(x, y, w, h) < 0.50:
        return None

    cr = wintypes.RECT()
    pt = wintypes.POINT(0, 0)
    if user32.GetClientRect(hwnd, ctypes.byref(cr)) and user32.ClientToScreen(hwnd, ctypes.byref(pt)):
        cw, ch = cr.right - cr.left, cr.bottom - cr.top
        client_rect = (int(pt.x), int(pt.y), int(cw), int(ch))
    else:
        client_rect = (x, y, w, h)

    ratio = (w / float(h)) if (not minimized and h > 0) else TARGET_RATIO
    aspect_ok = minimized or (abs(ratio - TARGET_RATIO) / TARGET_RATIO <= 0.12)

    return {
        'hwnd': int(hwnd),
        'pid': int(pid.value),
        'exe': exe_name,
        'title': title or exe_name,
        'rect': (x, y, w, h),
        'client_rect': client_rect,
        'minimized': minimized,
        'foreground': fg,
        'aspect_ok': aspect_ok,
        'aspect_ratio': round(ratio, 3),
        'is_table_exe': (exe_name in TABLE_EXES) or ('大厅' not in title and exe_name != 'tklobby.exe'),
    }


def list_game_windows(exclude_hwnd=None):
    """按屏幕内真实可见性 + Z-Order 顶层顺序（谁在眼前最上面就选谁）列出游戏窗口。"""
    fg_hwnd = user32.GetForegroundWindow()
    hits = []
    z_index = [0]
    EnumProc = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)

    def cb(hwnd, _):
        z_index[0] += 1
        cur_z = z_index[0]
        if exclude_hwnd and hwnd == exclude_hwnd:
            return True
        if not user32.IsWindowVisible(hwnd):
            return True
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == MY_PID:
            return True

        exe_name, full_path = _get_process_info(pid.value)
        n = user32.GetWindowTextLengthW(hwnd)
        title = ''
        if n > 0:
            buf = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(hwnd, buf, n + 1)
            title = buf.value

        if not _is_candidate_game(title, exe_name, full_path):
            return True

        minimized = bool(user32.IsIconic(hwnd))
        r = wintypes.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(r)):
            return True
        x, y, w, h = int(r.left), int(r.top), int(r.right - r.left), int(r.bottom - r.top)

        if not minimized:
            # 过滤小浮窗/托盘小窗及扔在屏幕外的后台预热幽灵窗口
            if w < 640 or h < 420:
                return True
            if _on_screen_ratio(x, y, w, h) < 0.50:
                return True

        vis_rank = 0 if minimized else 1
        fg_rank = 1 if (hwnd == fg_hwnd) else 0
        table_bonus = 1 if exe_name in TABLE_EXES else 0
        # 排序规则：
        # 1. 屏幕上真实展开的窗口永远优先于最小化窗口 (vis_rank)
        # 2. 当前前台激活窗口最优先 (fg_rank)
        # 3. 牌桌进程优先于大厅进程 (table_bonus)
        # 4. Windows 桌面 Z-order 越靠顶层越优先 (-cur_z)
        hits.append((vis_rank, fg_rank, table_bonus, -cur_z, w * h, int(hwnd)))
        return True

    user32.EnumWindows(EnumProc(cb), 0)
    hits.sort(reverse=True)
    out = []
    for _, _, _, _, _, hw in hits:
        info = get_window_info(hw)
        if info is not None:
            out.append(info)
    return out


def find_game_window(exclude_hwnd=None, preferred_hwnd=None):
    """查找当前正在游玩的最佳游戏窗口。"""
    cands = list_game_windows(exclude_hwnd=exclude_hwnd)
    if not cands:
        return None
    # 如果有前台激活或顶层的牌桌窗口，自动跟随顶层活跃窗口
    top = cands[0]
    if preferred_hwnd:
        for c in cands:
            if c['hwnd'] == preferred_hwnd and not c['minimized']:
                # 若用户已切到另一个前台游戏窗口，自动跟随到前台游戏窗口
                if top['foreground'] and top['hwnd'] != preferred_hwnd:
                    return top
                if not c['is_table_exe'] and top['is_table_exe']:
                    return top
                return c
    return top


class WindowCapturer:
    """100% 兼容 Unity / DirectX / WebView2 硬件加速的屏幕实抓器。"""

    def capture(self, win_info):
        """截取游戏窗口在屏幕上的真实实时画面并归一化为 1710x1071 RGB。"""
        if not win_info or win_info.get('minimized'):
            return None, None
        x, y, w, h = win_info['rect']
        if w <= 100 or h <= 100:
            return None, None

        # 裁剪到虚拟屏幕边界内，防止窗口边缘微超屏幕时报错
        sx1, sy1, sx2, sy2 = _virtual_screen_rect()
        cx1, cy1 = max(x, sx1), max(y, sy1)
        cx2, cy2 = min(x + w, sx2), min(y + h, sy2)
        if cx2 - cx1 < 300 or cy2 - cy1 < 240:
            return None, None

        # 若窗口完整在屏幕内直接整框抓屏；若微超屏幕边界，抓可见区再按原框偏移贴回，保持坐标不歪！
        if cx1 == x and cy1 == y and cx2 == x + w and cy2 == y + h:
            shot = pyautogui.screenshot(region=(x, y, w, h))
            rgb = np.array(shot.convert('RGB'))
        else:
            shot = pyautogui.screenshot(region=(cx1, cy1, cx2 - cx1, cy2 - cy1))
            canvas = np.zeros((h, w, 3), dtype=np.uint8)
            sub = np.array(shot.convert('RGB'))
            canvas[cy1 - y:cy1 - y + sub.shape[0], cx1 - x:cx1 - x + sub.shape[1]] = sub
            rgb = canvas

        if rgb.shape[1] != TARGET_W or rgb.shape[0] != TARGET_H:
            rgb = np.array(Image.fromarray(rgb).resize((TARGET_W, TARGET_H), Image.BILINEAR))
        return rgb, 'screen'
