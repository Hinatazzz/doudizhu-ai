# -*- coding: utf-8 -*-
"""
实时采集：每 5 秒截图一张，持续 10 分钟。
用纯 ctypes 找游戏窗口（无阻塞），失败则全屏。
"""
import ctypes
import os
import sys
import time
from ctypes import wintypes

sys.stdout.reconfigure(encoding='utf-8')

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

import pyautogui

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'shots_live')
os.makedirs(OUT, exist_ok=True)

INTERVAL = 5
TOTAL = 120

user32 = ctypes.windll.user32
hits = []
EnumProc = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)


def _cb(hwnd, _):
    if not user32.IsWindowVisible(hwnd):
        return True
    n = user32.GetWindowTextLengthW(hwnd)
    if n == 0:
        return True
    buf = ctypes.create_unicode_buffer(n + 1)
    user32.GetWindowTextW(hwnd, buf, n + 1)
    title = buf.value
    if any(k in title for k in ('页游', '斗地主', '卡派发', 'jj')):
        r = wintypes.RECT()
        if user32.GetWindowRect(hwnd, ctypes.byref(r)):
            w, h = r.right - r.left, r.bottom - r.top
            if w > 400 and h > 300:
                hits.append((title, r.left, r.top, w, h))
    return True


user32.EnumWindows(EnumProc(_cb), 0)

if hits:
    title, x, y, w, h = hits[0]
    box = (x, y, w, h)
    print('采集窗口: %s  %s' % (title, box), flush=True)
else:
    box = None
    print('未找到游戏窗口，全屏采集。屏幕: %s' % (pyautogui.size(),), flush=True)

stop_file = os.path.join(OUT, 'STOP')
if os.path.exists(stop_file):
    os.remove(stop_file)

t_start = time.time()
i = -1
for i in range(TOTAL):
    if os.path.exists(stop_file):
        print('收到停止信号', flush=True)
        break
    t0 = time.time()
    try:
        img = pyautogui.screenshot(region=box) if box else pyautogui.screenshot()
        fn = 'shot_%03d_%s.jpg' % (i, time.strftime('%H%M%S'))
        img.convert('RGB').save(os.path.join(OUT, fn), quality=92)
        if i % 10 == 0:
            print('[%3d] %s %s' % (i, fn, img.size), flush=True)
    except Exception as e:
        print('第 %d 张失败: %s' % (i, e), flush=True)
    time.sleep(max(0.0, INTERVAL - (time.time() - t0)))

print('结束，共 %d 张，%ds' % (i + 1, int(time.time() - t_start)), flush=True)
