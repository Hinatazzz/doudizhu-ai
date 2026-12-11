# -*- coding: utf-8 -*-
"""学习采集：每 4 秒截图，持续 30 分钟；识别不到手牌的无效图直接跳过不保存。"""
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

import numpy as np
import pyautogui

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from vision import detect_hand

OUT = os.path.join(HERE, 'shots_learn')
os.makedirs(OUT, exist_ok=True)

INTERVAL = 4
TOTAL = 450  # 30 分钟 / 4 秒

user32 = ctypes.windll.user32


def find_game_window():
    hits = []
    EnumProc = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)

    def cb(hwnd, _):
        if not user32.IsWindowVisible(hwnd):
            return True
        n = user32.GetWindowTextLengthW(hwnd)
        if n == 0:
            return True
        buf = ctypes.create_unicode_buffer(n + 1)
        user32.GetWindowTextW(hwnd, buf, n + 1)
        if any(k in buf.value for k in ('页游', '斗地主', '卡派发', 'jj')):
            r = wintypes.RECT()
            if user32.GetWindowRect(hwnd, ctypes.byref(r)):
                w, h = r.right - r.left, r.bottom - r.top
                if w > 400 and h > 300:
                    hits.append((buf.value, r.left, r.top, w, h))
        return True

    user32.EnumWindows(EnumProc(cb), 0)
    return hits[0] if hits else None


stop_file = os.path.join(OUT, 'STOP')
if os.path.exists(stop_file):
    os.remove(stop_file)

box = None
t0 = time.time()
saved = 0
skipped = 0
for i in range(TOTAL):
    if os.path.exists(stop_file):
        print('收到停止信号', flush=True)
        break
    win = find_game_window()
    if win:
        box = (win[1], win[2], win[3], win[4])
    if box is None:
        time.sleep(INTERVAL)
        continue
    try:
        img = pyautogui.screenshot(region=box)
        # resize 到标准尺寸做识别判断
        check = img.resize((1710, 1071))
        found = detect_hand(np.array(check.convert('RGB')))
        if not found:
            skipped += 1
            time.sleep(max(0.0, INTERVAL - (time.time() - t0 - i * INTERVAL)))
            continue
        fn = 's_%03d_%s.jpg' % (i, time.strftime('%H%M%S'))
        img.convert('RGB').save(os.path.join(OUT, fn), quality=92)
        saved += 1
        if saved % 20 == 0:
            print('[存 %d 跳 %d] %s %s' % (saved, skipped, fn, img.size), flush=True)
    except Exception as e:
        print('第 %d 张失败: %s' % (i, e), flush=True)
    time.sleep(max(0.0, INTERVAL - (time.time() - t0 - i * INTERVAL)))

print('采集结束：保存 %d 张，跳过 %d 张，用时 %ds -> %s' % (saved, skipped, int(time.time() - t0), OUT), flush=True)
