# -*- coding: utf-8 -*-
"""
斗地主 AI 实时悬浮窗（等高竖状侧边栏 · 大字置顶记牌旗舰版）：
- 修长竖状侧边栏（宽 350px），高度自动与游戏窗口高度保持齐平，严丝合缝贴靠左/右侧
- 记牌器置顶自动显示：双排大字号（8+7）全 15 种牌（大王 ~ 3）外剩记牌器 + 3 张底牌亮暗展示
- 全局大字号设计：核心建议 25px、记牌与剩牌数字 18~19px、手牌 18px、竖排 Top3 候选 14~15px
- 支持 JJPlayer.exe 全赛事进程自动锁定（200PK锦标赛/自由桌/回馈赛通吃，大厅进桌自动切换）+「换窗」按钮
- 后台 QThread 零卡顿推理、WP/均衡/ADP 三档策略、残局必胜求解、F8 穿透、8s 超时闪烁、配置记忆
"""
import ctypes
import json
import os
import sys
import threading
import time
from ctypes import wintypes

os.environ.setdefault('GIT_PYTHON_REFRESH', 'quiet')

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

import numpy as np
from PIL import Image


def _setup_qt_plugins():
    if getattr(sys, 'frozen', False) or os.environ.get('QT_QPA_PLATFORM_PLUGIN_PATH'):
        return
    cands = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     'venv', 'Lib', 'site-packages', 'PyQt5', 'Qt5', 'plugins'),
        os.path.join(sys.prefix, 'Lib', 'site-packages', 'PyQt5', 'Qt5', 'plugins'),
    ]
    for p in cands:
        if os.path.isdir(os.path.join(p, 'platforms')):
            os.environ.setdefault('QT_PLUGIN_PATH', p)
            os.environ.setdefault('QT_QPA_PLATFORM_PLUGIN_PATH', os.path.join(p, 'platforms'))
            break


_setup_qt_plugins()

from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QVBoxLayout, QHBoxLayout,
    QPushButton, QFrame, QProgressBar, QGridLayout,
)
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal

HERE = os.path.dirname(sys.executable) if getattr(sys, 'frozen', False) else os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, 'config.json')
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from game_tracker import GameTracker, side_to_douzero_pos
from bid_assist import suggest_bid_action
from live_assist import suggest_detail
from assist_agent import cards_to_str, rank_str_to_display, DISPLAY_CARD
from window_capture import (
    find_game_window, list_game_windows, get_window_info, WindowCapturer,
)

user32 = ctypes.windll.user32
WM_HOTKEY = 0x0312
HOTKEY_ID_F8 = 0x445A
VK_F8 = 0x77
GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020

PANEL_WIDTH = 352
DEFAULT_HEIGHT = 960

SIDE_CN = {'left': '左家', 'right': '右家', 'self': '我', 'bottom': '我'}
SIDE_SHORT = {'left': '左', 'right': '右', 'self': '我'}
SEAT_CN = {'landlord': '地主', 'landlord_down': '地主下家', 'landlord_up': '地主上家'}
BID_CN = {0: '不叫', 1: '叫 1 分', 2: '叫 2 分', 3: '叫 3 分'}
STRATEGY_CYCLE = ['wp', 'blend', 'adp']
STRATEGY_CN = {'wp': '胜率优先', 'blend': '策略:均衡', 'adp': '策略:冲分'}

# 双排大字号记牌布局：上排 8 种大牌，下排 7 种中小牌
REC_ROW_TOP = [
    (30, '大王'), (20, '小王'), (17, '2'), (14, 'A'),
    (13, 'K'), (12, 'Q'), (11, 'J'), (10, '10'),
]
REC_ROW_BOT = [
    (9, '9'), (8, '8'), (7, '7'), (6, '6'),
    (5, '5'), (4, '4'), (3, '3'),
]


def load_config():
    try:
        if os.path.exists(CONFIG_PATH):
            with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
                d = json.load(f)
                if isinstance(d, dict):
                    return d
    except Exception:
        pass
    return {}


def save_config(cfg):
    try:
        with open(CONFIG_PATH, 'w', encoding='utf-8') as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def format_hand_html(cards):
    if not cards:
        return '<span style="color:#64748b;">等待识别手牌...</span>'
    parts = []
    for c in sorted(cards, reverse=True):
        txt = DISPLAY_CARD.get(c, str(c))
        if c == 30:
            parts.append('<span style="color:#ff5c77;font-weight:800;">大王</span>')
        elif c == 20:
            parts.append('<span style="color:#60a5fa;font-weight:800;">小王</span>')
        elif c == 17:
            parts.append('<span style="color:#fbbf24;font-weight:800;">2</span>')
        elif c == 14:
            parts.append('<span style="color:#fde68a;font-weight:800;">A</span>')
        else:
            parts.append('<span style="color:#f1f5f9;font-weight:700;">%s</span>' % txt)
    return ' &nbsp;'.join(parts)


def format_bottom3_html(ll_cards):
    if not ll_cards:
        return '<span style="color:#64748b;font-size:14px;">底牌: 等待翻开</span>'
    chips = ['<span style="color:#94a3b8;font-weight:700;font-size:14px;">底牌:</span>']
    for d in ll_cards:
        c = d.get('card')
        txt = DISPLAY_CARD.get(c, '?') if c is not None else '?'
        if d.get('played'):
            chips.append(
                '<span style="color:#64748b;text-decoration:line-through;font-size:15px;'
                'background:rgba(51,65,85,140);padding:2px 8px;border-radius:5px;">%s</span>' % txt
            )
        else:
            col = '#ff5c77' if c == 30 else ('#60a5fa' if c == 20 else '#fde68a')
            chips.append(
                '<span style="color:%s;font-weight:800;font-size:15px;'
                'background:rgba(51,65,85,230);padding:2px 8px;border-radius:5px;">%s</span>' % (col, txt)
            )
    return ' &nbsp;'.join(chips)


def format_recent_moves(recent):
    if not recent:
        return '流水: 暂无出牌记录'
    items = []
    for ev in recent[-4:]:
        s = SIDE_SHORT.get(ev['side'], ev['side'])
        cs = ev['cards']
        if not cs:
            items.append('%s:不出' % s)
        else:
            txt = ''.join(DISPLAY_CARD.get(c, str(c)) for c in sorted(cs, reverse=True))
            items.append('%s:%s' % (s, txt))
    return '流水: ' + ' → '.join(items)


def compute_advice_for_state(st, manual_phase, strategy, prev_cache_key, prev_cached):
    phase = manual_phase or st['phase']
    turn = st['turn']
    hand = st['hand']
    if phase == 'idle' or not hand:
        return None, None

    if phase == 'bid':
        ck = ('bid', st['game_id'], tuple(hand), st['max_bid'], turn == 'self')
        if ck == prev_cache_key and prev_cached is not None:
            return ck, prev_cached
        sc, _, verdict = suggest_bid_action(hand, max_bid=st['max_bid'])
        strength = float(np.clip((sc + 0.15) / 0.85, 0.05, 0.99))
        turn_cn = SIDE_CN.get(turn, '')
        if turn == 'self':
            adv = '建议: %s' % verdict
        elif turn:
            adv = '参考: %s (等%s)' % (verdict, turn_cn)
        else:
            adv = '参考: %s' % verdict
        cands = '叫牌分 %.3f\n阈值: ≥0.15叫1 / ≥0.28叫2 / ≥0.45叫3' % sc
        return ck, {'adv': adv, 'wr': strength, 'cands': cands, 'endgame_win': False}

    if turn != 'self' and manual_phase != 'play':
        return prev_cache_key, prev_cached

    my_pos = st['my_pos'] or 'landlord'
    ll = st['landlord_side']
    played_dz = None
    rem_dz = None
    if ll:
        played_dz = {'landlord': [], 'landlord_up': [], 'landlord_down': []}
        rem_dz = {}
        for s in ('left', 'right', 'self'):
            p = side_to_douzero_pos(s, ll)
            if p:
                played_dz[p] = list(st['played_by'].get(s, []))
                rem_dz[p] = st['rem'].get(s)

    last_move = st['last_move']
    last_pos = st['last_pos']
    seq = [ev['cards'] for ev in st['history']]
    ll_unplayed = list(st.get('landlord_cards_unplayed') or [])
    unseen_played = list(st.get('unseen_played') or [])
    cant_beat = bool(st['self_buttons'].get('cant_beat'))

    ck = (
        'play', st['game_id'], strategy, cant_beat, tuple(hand), my_pos,
        tuple(last_move) if last_move else (), last_pos,
        len(seq), st['rem']['left'], st['rem']['right'],
        tuple(ll_unplayed), len(unseen_played),
    )
    if ck == prev_cache_key and prev_cached is not None:
        return ck, prev_cached

    det = suggest_detail(
        hand,
        seat=my_pos,
        last_move=last_move,
        last_pos=last_pos,
        played_cards=played_dz,
        unseen_played=unseen_played,
        history_seq=seq,
        num_cards_left=rem_dz,
        three_landlord_cards=ll_unplayed,
        strategy=strategy,
    )
    best, wr, top3 = det['best'], det['win_rate'], det['top3']
    eg_win = det['endgame_win']
    if cant_beat:
        return ck, {'adv': '要不起（直接过）', 'wr': wr, 'cands': '当前无合法压牌', 'endgame_win': False}

    adv = '出: %s' % cards_to_str(best)
    medals = ('①', '②', '③')
    lines = [
        '%s  %s   (%.0f%%)' % (medals[i], cards_to_str(a), w * 100)
        for i, (a, w) in enumerate(top3[:3])
    ]
    return ck, {'adv': adv, 'wr': wr, 'cands': '\n'.join(lines), 'endgame_win': eg_win}


class AdvisorWorker(QThread):
    result_ready = pyqtSignal(dict)
    error_occurred = pyqtSignal(str)

    def __init__(self, initial_win_info, strategy='wp', exclude_hwnd=None):
        super().__init__()
        self._lock = threading.Lock()
        self._running = True
        self._exclude_hwnd = exclude_hwnd
        self._preferred_hwnd = initial_win_info['hwnd'] if initial_win_info else None
        self._win_info = initial_win_info
        self._manual_phase = None
        self._strategy = strategy
        self._need_reset = False
        self._need_snap = False
        self._last_img = None

        self.capturer = WindowCapturer()
        self.tracker = GameTracker()
        self._cache_key = None
        self._cached_advice = None
        self._last_game_id = None
        self._last_target_hwnd = initial_win_info['hwnd'] if initial_win_info else None

    def set_preferred_hwnd(self, hwnd):
        with self._lock:
            self._preferred_hwnd = hwnd
            self._need_reset = True

    def set_manual_phase(self, p):
        with self._lock:
            self._manual_phase = p
            self._cache_key = None

    def set_strategy(self, strat):
        with self._lock:
            self._strategy = strat
            self._cache_key = None

    def request_reset(self):
        with self._lock:
            self._need_reset = True

    def request_snapshot(self):
        with self._lock:
            self._need_snap = True

    def stop(self):
        self._running = False
        self.wait(1500)

    def run(self):
        while self._running:
            t0 = time.time()
            try:
                with self._lock:
                    ex_hwnd = self._exclude_hwnd
                    pref_hwnd = self._preferred_hwnd
                    manual_phase = self._manual_phase
                    strategy = self._strategy
                    do_reset = self._need_reset
                    do_snap = self._need_snap
                    self._need_reset = False
                    self._need_snap = False

                win = find_game_window(exclude_hwnd=ex_hwnd, preferred_hwnd=pref_hwnd)
                if win:
                    # 如果从大厅窗口自动切进了新弹出的比赛牌桌窗口，自动重置状态机迎接新局
                    if self._last_target_hwnd and win['hwnd'] != self._last_target_hwnd:
                        do_reset = True
                        with self._lock:
                            self._preferred_hwnd = win['hwnd']
                    self._last_target_hwnd = win['hwnd']
                    self._win_info = win

                if do_reset:
                    self.tracker.reset()
                    self._cache_key = None
                    self._cached_advice = None

                if do_snap and self._last_img is not None:
                    d = os.path.join(HERE, 'debug_shots')
                    os.makedirs(d, exist_ok=True)
                    fn = 'snap_%s.jpg' % time.strftime('%Y%m%d_%H%M%S')
                    Image.fromarray(self._last_img).save(os.path.join(d, fn), quality=92)
                    self.error_occurred.emit('SNAP:已存快照 debug_shots/%s' % fn)

                if not win or win.get('minimized'):
                    self.result_ready.emit({
                        'win_info': win, 'cap_mode': None,
                        'state': None, 'advice': None,
                    })
                else:
                    img, cap_mode = self.capturer.capture(win)
                    if img is not None:
                        self._last_img = img
                        st = self.tracker.update(img)
                        if st['game_id'] != self._last_game_id:
                            self._last_game_id = st['game_id']
                            self._cache_key = None
                            self._cached_advice = None
                        self._cache_key, self._cached_advice = compute_advice_for_state(
                            st, manual_phase, strategy, self._cache_key, self._cached_advice
                        )
                        self.result_ready.emit({
                            'win_info': win,
                            'cap_mode': cap_mode,
                            'state': st,
                            'advice': self._cached_advice,
                        })
            except Exception as e:
                import traceback
                self.error_occurred.emit(str(e))
                try:
                    with open(os.path.join(HERE, 'gui_error.log'), 'a', encoding='utf-8') as f:
                        f.write('[%s] %s\n' % (time.strftime('%H:%M:%S'), traceback.format_exc()))
                except Exception:
                    pass

            elapsed = time.time() - t0
            end_t = time.time() + max(0.05, 0.45 - elapsed)
            while self._running and time.time() < end_t:
                time.sleep(0.05)


STYLE_SHEET = """
QWidget {
    font-family: "Microsoft YaHei UI", "Microsoft YaHei", sans-serif;
}
QFrame#card {
    background-color: rgba(15, 23, 42, 242);
    border: 1px solid rgba(148, 163, 184, 75);
    border-radius: 14px;
}
QFrame#recCard {
    background-color: rgba(23, 33, 54, 235);
    border: 1px solid rgba(96, 165, 250, 75);
    border-radius: 11px;
}
QFrame#sideCard {
    background-color: rgba(30, 41, 59, 215);
    border: 1px solid rgba(148, 163, 184, 42);
    border-radius: 10px;
}
QFrame#heroIdle {
    background-color: rgba(30, 41, 59, 228);
    border: 1px solid rgba(148, 163, 184, 52);
    border-left: 5px solid #64748b;
    border-radius: 11px;
}
QFrame#heroPlay {
    background-color: rgba(16, 48, 39, 238);
    border: 1px solid rgba(52, 211, 153, 135);
    border-left: 5px solid #10b981;
    border-radius: 11px;
}
QFrame#heroBid {
    background-color: rgba(56, 39, 12, 238);
    border: 1px solid rgba(251, 191, 36, 145);
    border-left: 5px solid #f59e0b;
    border-radius: 11px;
}
QFrame#heroAlert {
    background-color: rgba(74, 20, 34, 242);
    border: 2px solid #fb7185;
    border-left: 6px solid #f43f5e;
    border-radius: 11px;
}
QFrame#handBox {
    background-color: rgba(30, 41, 59, 205);
    border: 1px solid rgba(148, 163, 184, 40);
    border-radius: 10px;
}
QPushButton {
    background-color: rgba(51, 65, 85, 215);
    color: #e2e8f0;
    border: 1px solid rgba(148, 163, 184, 50);
    border-radius: 8px;
    padding: 7px 4px;
    font-size: 13px;
    font-weight: 700;
}
QPushButton:hover {
    background-color: rgba(71, 85, 105, 235);
    color: #ffffff;
}
QPushButton:pressed {
    background-color: rgba(30, 41, 59, 245);
}
QPushButton[active="true"] {
    background-color: #2563eb;
    color: #ffffff;
    border: 1px solid #60a5fa;
}
QPushButton#stratBtn {
    background-color: rgba(124, 58, 237, 185);
    color: #f3e8ff;
    border: 1px solid rgba(167, 139, 250, 120);
}
QPushButton#stratBtn:hover {
    background-color: rgba(139, 92, 246, 225);
}
QPushButton#iconBtn {
    background-color: rgba(51, 65, 85, 180);
    color: #cbd5e1;
    border: none;
    border-radius: 13px;
    font-size: 13px;
    font-weight: bold;
    padding: 0px;
}
QPushButton#iconBtn[active="true"] {
    background-color: #2563eb;
    color: #ffffff;
}
QPushButton#closeBtn {
    background-color: rgba(239, 68, 68, 55);
    color: #fca5a5;
    border: none;
    border-radius: 13px;
    font-size: 16px;
    font-weight: bold;
    padding: 0px;
}
QPushButton#closeBtn:hover {
    background-color: #ef4444;
    color: #ffffff;
}
QProgressBar {
    background-color: rgba(15, 23, 42, 210);
    border: none;
    border-radius: 5px;
    height: 11px;
}
"""


class Advisor(QWidget):
    def __init__(self, win_info=None, demo_mode=False):
        super().__init__()
        self.win_info = win_info
        self.demo_mode = demo_mode
        cfg = load_config() if not demo_mode else {}

        self.manual_phase = None
        self.low_alpha = bool(cfg.get('low_alpha', False))
        self.dock_enabled = bool(cfg.get('dock_enabled', True))
        self.dock_mode = cfg.get('dock_mode', 'right')
        if self.dock_mode not in ('right', 'left', 'free'):
            self.dock_mode = 'right'
        fo = cfg.get('free_offset', [10, 0])
        if (isinstance(fo, list) and len(fo) == 2 and
                abs(int(fo[0])) <= 3000 and abs(int(fo[1])) <= 3000):
            self.free_offset = (int(fo[0]), int(fo[1]))
        else:
            self.free_offset = (10, 0)
        self.strategy = cfg.get('strategy', 'wp')
        if self.strategy not in STRATEGY_CYCLE:
            self.strategy = 'wp'
        self._saved_pos = cfg.get('last_pos')

        self.click_through = False
        self._auto_hidden = False
        self._last_game_rect = None
        self.drag_pos = None
        self._snap_notice = ''

        self._my_turn_since = None
        self._blink_toggle = False
        self._base_hero_mode = 'idle'

        self._demo_tracker = GameTracker() if demo_mode else None
        self._demo_cache_key = None
        self._demo_cached = None
        self._demo_game_id = None

        self.setWindowTitle('斗地主 AI 辅助')
        self.setWindowFlags(Qt.WindowStaysOnTopHint | Qt.FramelessWindowHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setStyleSheet(STYLE_SHEET)

        root = QVBoxLayout(self)
        root.setContentsMargins(4, 2, 4, 2)

        self.card = QFrame()
        self.card.setObjectName('card')
        lay = QVBoxLayout(self.card)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)
        root.addWidget(self.card)

        # ── 1. 顶部标题栏 + 全宽大号阶段横幅 ──────────────────────
        top = QHBoxLayout()
        top.setSpacing(6)
        self.lbl_title = QLabel('♠ 斗地主 AI')
        self.lbl_title.setStyleSheet('color:#f8fafc;font-size:17px;font-weight:800;')
        self.lbl_game = QLabel('第1局')
        self.lbl_game.setStyleSheet(
            'color:#cbd5e1;background:rgba(51,65,85,190);border-radius:6px;'
            'padding:2px 8px;font-size:12px;font-weight:700;'
        )
        self.lbl_ct = QLabel('穿透F8')
        self.lbl_ct.setStyleSheet(
            'color:#f5d0fe;background:rgba(126,34,206,220);border-radius:6px;'
            'padding:2px 7px;font-size:11px;font-weight:800;'
        )
        self.lbl_ct.hide()

        self.btn_alpha = QPushButton('透')
        self.btn_alpha.setObjectName('iconBtn')
        self.btn_alpha.setFixedSize(26, 26)
        self.btn_alpha.setToolTip('切换半透明')
        self.btn_alpha.clicked.connect(self.toggle_alpha)

        self.btn_close = QPushButton('×')
        self.btn_close.setObjectName('closeBtn')
        self.btn_close.setFixedSize(26, 26)
        self.btn_close.clicked.connect(self.close_all)

        top.addWidget(self.lbl_title)
        top.addWidget(self.lbl_game)
        top.addWidget(self.lbl_ct)
        top.addStretch()
        top.addWidget(self.btn_alpha)
        top.addWidget(self.btn_close)
        lay.addLayout(top)

        self.lbl_badge = QLabel('○ 等待进入牌桌...')
        self.lbl_badge.setAlignment(Qt.AlignCenter)
        self.lbl_badge.setFixedHeight(36)
        self.lbl_badge.setStyleSheet(
            'color:#e2e8f0;background:rgba(51,65,85,210);border-radius:9px;'
            'font-size:15px;font-weight:800;'
        )
        lay.addWidget(self.lbl_badge)

        # ── 2. 【置顶】大字号全 15 牌实时记牌器 + 3 张底牌 ────────
        rec_card = QFrame()
        rec_card.setObjectName('recCard')
        rc_lay = QVBoxLayout(rec_card)
        rc_lay.setContentsMargins(11, 10, 11, 10)
        rc_lay.setSpacing(7)

        rc_head = QHBoxLayout()
        lbl_rec_title = QLabel('实时记牌器 · 场外剩余')
        lbl_rec_title.setStyleSheet('color:#93c5fd;font-size:13px;font-weight:800;')
        self.lbl_alerts = QLabel('')
        self.lbl_alerts.setStyleSheet('color:#fb7185;font-size:13px;font-weight:800;')
        self.lbl_alerts.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        rc_head.addWidget(lbl_rec_title)
        rc_head.addStretch()
        rc_head.addWidget(self.lbl_alerts)
        rc_lay.addLayout(rc_head)

        self.rec_val_labels = {}
        # 上排 8 种大牌 (大王 ~ 10)
        g_top = QGridLayout()
        g_top.setContentsMargins(0, 0, 0, 0)
        g_top.setHorizontalSpacing(3)
        g_top.setVerticalSpacing(2)
        for idx, (cv, name) in enumerate(REC_ROW_TOP):
            t_lbl = QLabel(name)
            t_lbl.setAlignment(Qt.AlignCenter)
            tc = '#ff5c77' if cv == 30 else ('#60a5fa' if cv == 20 else '#cbd5e1')
            t_lbl.setStyleSheet('color:%s;font-size:13px;font-weight:800;' % tc)
            v_lbl = QLabel('-')
            v_lbl.setAlignment(Qt.AlignCenter)
            v_lbl.setStyleSheet(
                'color:#475569;background:rgba(15,23,42,165);border-radius:5px;'
                'padding:3px 0px;font-size:18px;font-weight:900;'
            )
            g_top.addWidget(t_lbl, 0, idx)
            g_top.addWidget(v_lbl, 1, idx)
            self.rec_val_labels[cv] = v_lbl
        rc_lay.addLayout(g_top)

        # 下排 7 种中小牌 (9 ~ 3)
        g_bot = QGridLayout()
        g_bot.setContentsMargins(0, 2, 0, 0)
        g_bot.setHorizontalSpacing(4)
        g_bot.setVerticalSpacing(2)
        for idx, (cv, name) in enumerate(REC_ROW_BOT):
            t_lbl = QLabel(name)
            t_lbl.setAlignment(Qt.AlignCenter)
            t_lbl.setStyleSheet('color:#94a3b8;font-size:13px;font-weight:800;')
            v_lbl = QLabel('-')
            v_lbl.setAlignment(Qt.AlignCenter)
            v_lbl.setStyleSheet(
                'color:#475569;background:rgba(15,23,42,165);border-radius:5px;'
                'padding:3px 0px;font-size:18px;font-weight:900;'
            )
            g_bot.addWidget(t_lbl, 0, idx)
            g_bot.addWidget(v_lbl, 1, idx)
            self.rec_val_labels[cv] = v_lbl
        rc_lay.addLayout(g_bot)

        self.lbl_bottom3 = QLabel()
        self.lbl_bottom3.setTextFormat(Qt.RichText)
        self.lbl_bottom3.setText(format_bottom3_html([]))
        rc_lay.addWidget(self.lbl_bottom3)
        lay.addWidget(rec_card)

        # ── 3. 核心 AI 建议大卡片（超大字体）────────────────────
        self.hero = QFrame()
        self.hero.setObjectName('heroIdle')
        hlay = QVBoxLayout(self.hero)
        hlay.setContentsMargins(13, 12, 13, 12)
        hlay.setSpacing(8)

        h_top = QHBoxLayout()
        self.lbl_my_seat = QLabel('我方: --')
        self.lbl_my_seat.setFixedHeight(26)
        self.lbl_my_seat.setStyleSheet(
            'color:#f8fafc;background:rgba(51,65,85,220);border-radius:6px;'
            'padding:2px 9px;font-size:13px;font-weight:800;'
        )
        self.lbl_eg = QLabel('★ 残局必胜')
        self.lbl_eg.setFixedHeight(26)
        self.lbl_eg.setStyleSheet(
            'color:#111827;background:#fde047;border-radius:6px;'
            'padding:2px 9px;font-size:13px;font-weight:900;'
        )
        self.lbl_eg.hide()
        h_top.addWidget(self.lbl_my_seat)
        h_top.addStretch()
        h_top.addWidget(self.lbl_eg)
        hlay.addLayout(h_top)

        self.lbl_press = QLabel('等待发牌...')
        self.lbl_press.setStyleSheet('color:#fbbf24;font-size:15px;font-weight:800;')
        self.lbl_press.setWordWrap(True)
        hlay.addWidget(self.lbl_press)

        self.lbl_advice = QLabel('建议: --')
        self.lbl_advice.setStyleSheet('color:#ffffff;font-size:25px;font-weight:900;')
        self.lbl_advice.setWordWrap(True)
        hlay.addWidget(self.lbl_advice)

        wr_row = QHBoxLayout()
        wr_row.setSpacing(8)
        self.lbl_wr_tag = QLabel('校准胜率')
        self.lbl_wr_tag.setStyleSheet('color:#cbd5e1;font-size:13px;font-weight:700;')
        self.wr_bar = QProgressBar()
        self.wr_bar.setRange(0, 100)
        self.wr_bar.setValue(0)
        self.wr_bar.setTextVisible(False)
        self.wr_bar.setFixedHeight(11)
        self.lbl_wr_val = QLabel('--')
        self.lbl_wr_val.setStyleSheet('color:#e2e8f0;font-size:16px;font-weight:900;')
        self.lbl_wr_val.setFixedWidth(58)
        self.lbl_wr_val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        wr_row.addWidget(self.lbl_wr_tag)
        wr_row.addWidget(self.wr_bar, 1)
        wr_row.addWidget(self.lbl_wr_val)
        hlay.addLayout(wr_row)

        self.lbl_cands = QLabel('')
        self.lbl_cands.setStyleSheet('color:#e2e8f0;font-size:14px;font-weight:600;line-height:1.4;')
        self.lbl_cands.setWordWrap(True)
        hlay.addWidget(self.lbl_cands)
        hlay.addStretch()
        lay.addWidget(self.hero, 1)

        # ── 4. 左右对手大字态势卡（竖排双行，长顺子完整展开）────
        self.left_card, self.lbl_l_role, self.lbl_l_rem, self.lbl_l_act = self._make_side_card('左家(上家)')
        self.right_card, self.lbl_r_role, self.lbl_r_rem, self.lbl_r_act = self._make_side_card('右家(下家)')
        lay.addWidget(self.left_card)
        lay.addWidget(self.right_card)

        self.lbl_flow = QLabel('流水: 暂无出牌记录')
        self.lbl_flow.setStyleSheet(
            'color:#cbd5e1;background:rgba(30,41,59,180);border-radius:7px;'
            'padding:5px 9px;font-size:13px;font-weight:600;'
        )
        self.lbl_flow.setWordWrap(True)
        lay.addWidget(self.lbl_flow)

        # ── 5. 我的手牌大字核对区 ────────────────────────────────
        hand_box = QFrame()
        hand_box.setObjectName('handBox')
        hb_lay = QVBoxLayout(hand_box)
        hb_lay.setContentsMargins(11, 8, 11, 9)
        hb_lay.setSpacing(4)
        self.lbl_hand_title = QLabel('我的手牌 (0张)')
        self.lbl_hand_title.setStyleSheet('color:#94a3b8;font-size:13px;font-weight:800;')
        self.lbl_hand = QLabel()
        self.lbl_hand.setTextFormat(Qt.RichText)
        self.lbl_hand.setStyleSheet('font-size:18px;')
        self.lbl_hand.setWordWrap(True)
        self.lbl_hand.setText(format_hand_html([]))
        hb_lay.addWidget(self.lbl_hand_title)
        hb_lay.addWidget(self.lbl_hand)
        lay.addWidget(hand_box)

        # ── 6. 底部 4x2 大按钮工具栏 + 锁定窗口状态栏 ────────────
        btn_grid = QGridLayout()
        btn_grid.setSpacing(6)
        self.btn_auto = QPushButton('自动')
        self.btn_bid = QPushButton('叫分')
        self.btn_play = QPushButton('出牌')
        self.btn_strat = QPushButton(STRATEGY_CN[self.strategy])
        self.btn_strat.setObjectName('stratBtn')
        self.btn_dock = QPushButton('等高吸附')
        self.btn_switch = QPushButton('换窗口')
        self.btn_reset = QPushButton('重置局')
        self.btn_snap = QPushButton('存快照')

        self.btn_auto.clicked.connect(lambda: self.set_phase(None))
        self.btn_bid.clicked.connect(lambda: self.set_phase('bid'))
        self.btn_play.clicked.connect(lambda: self.set_phase('play'))
        self.btn_strat.clicked.connect(self.cycle_strategy)
        self.btn_dock.clicked.connect(self.toggle_dock)
        self.btn_switch.clicked.connect(self.switch_target_window)
        self.btn_reset.clicked.connect(self.reset_game)
        self.btn_snap.clicked.connect(self.save_snapshot)

        for ci, b in enumerate((self.btn_auto, self.btn_bid, self.btn_play, self.btn_strat)):
            btn_grid.addWidget(b, 0, ci)
        for ci, b in enumerate((self.btn_dock, self.btn_switch, self.btn_reset, self.btn_snap)):
            btn_grid.addWidget(b, 1, ci)
        lay.addLayout(btn_grid)

        self.lbl_status = QLabel('正在搜索斗地主窗口... | F8穿透')
        self.lbl_status.setStyleSheet('color:#94a3b8;font-size:12px;')
        self.lbl_status.setWordWrap(True)
        lay.addWidget(self.lbl_status)

        init_h = win_info['rect'][3] if (win_info and not win_info.get('minimized')) else DEFAULT_HEIGHT
        self.setFixedWidth(PANEL_WIDTH)
        self.setFixedHeight(max(760, min(1200, int(init_h))))

        self._apply_opacity()
        self._refresh_buttons()

        self.worker = None
        self.follow_timer = None
        self.blink_timer = None
        self._hotkey_registered = False

        if not demo_mode:
            self._init_runtime()

    def _persist_config(self):
        if self.demo_mode:
            return
        save_config({
            'dock_enabled': self.dock_enabled,
            'dock_mode': self.dock_mode,
            'free_offset': list(self.free_offset),
            'low_alpha': self.low_alpha,
            'strategy': self.strategy,
            'last_pos': [int(self.x()), int(self.y())],
        })

    def _init_runtime(self):
        try:
            self._hotkey_registered = bool(user32.RegisterHotKey(int(self.winId()), HOTKEY_ID_F8, 0, VK_F8))
        except Exception:
            self._hotkey_registered = False

        self.worker = AdvisorWorker(self.win_info, strategy=self.strategy, exclude_hwnd=int(self.winId()))
        self.worker.result_ready.connect(self._on_worker_result)
        self.worker.error_occurred.connect(self._on_worker_error)
        self.worker.start()

        self.follow_timer = QTimer(self)
        self.follow_timer.timeout.connect(self._sync_window_follow)
        self.follow_timer.start(120)

        self.blink_timer = QTimer(self)
        self.blink_timer.timeout.connect(self._tick_timeout_alert)
        self.blink_timer.start(500)

    def _tick_timeout_alert(self):
        if self._my_turn_since is not None and (time.time() - self._my_turn_since) >= 8.0:
            self._blink_toggle = not self._blink_toggle
            self._apply_hero_object('heroAlert' if self._blink_toggle else self._base_hero_mode)
        elif self._blink_toggle:
            self._blink_toggle = False
            self._apply_hero_object(self._base_hero_mode)

    def _make_side_card(self, name):
        f = QFrame()
        f.setObjectName('sideCard')
        v = QVBoxLayout(f)
        v.setContentsMargins(11, 7, 11, 7)
        v.setSpacing(3)
        r1 = QHBoxLayout()
        lbl_role = QLabel(name)
        lbl_role.setStyleSheet('color:#cbd5e1;font-size:14px;font-weight:800;')
        lbl_rem = QLabel('--')
        lbl_rem.setStyleSheet('color:#f8fafc;font-size:18px;font-weight:900;')
        r1.addWidget(lbl_role)
        r1.addStretch()
        r1.addWidget(lbl_rem)
        lbl_act = QLabel('等待中')
        lbl_act.setStyleSheet('color:#cbd5e1;font-size:14px;font-weight:700;')
        lbl_act.setWordWrap(True)
        v.addLayout(r1)
        v.addWidget(lbl_act)
        return f, lbl_role, lbl_rem, lbl_act

    def _set_btn_active(self, btn, active):
        btn.setProperty('active', 'true' if active else 'false')
        btn.style().unpolish(btn)
        btn.style().polish(btn)

    def _refresh_buttons(self):
        self._set_btn_active(self.btn_auto, self.manual_phase is None)
        self._set_btn_active(self.btn_bid, self.manual_phase == 'bid')
        self._set_btn_active(self.btn_play, self.manual_phase == 'play')
        self._set_btn_active(self.btn_dock, self.dock_enabled)
        self._set_btn_active(self.btn_alpha, self.low_alpha)
        self.btn_strat.setText(STRATEGY_CN.get(self.strategy, '胜率优先'))

    def set_phase(self, p):
        self.manual_phase = p
        self._refresh_buttons()
        if self.worker:
            self.worker.set_manual_phase(p)

    def cycle_strategy(self):
        idx = (STRATEGY_CYCLE.index(self.strategy) + 1) % len(STRATEGY_CYCLE)
        self.strategy = STRATEGY_CYCLE[idx]
        self._refresh_buttons()
        if self.worker:
            self.worker.set_strategy(self.strategy)
        self._demo_cache_key = None
        self._persist_config()

    def switch_target_window(self):
        """在多个候选游戏窗口（如多桌比赛 / 大厅与牌桌）之间循环切换。"""
        cands = list_game_windows(exclude_hwnd=int(self.winId()))
        if not cands:
            self.lbl_status.setText('未检测到任何游戏窗口')
            return
        cur_hwnd = self.win_info['hwnd'] if self.win_info else None
        idx = 0
        for i, c in enumerate(cands):
            if c['hwnd'] == cur_hwnd:
                idx = (i + 1) % len(cands)
                break
        nxt = cands[idx]
        self.win_info = nxt
        if self.worker:
            self.worker.set_preferred_hwnd(nxt['hwnd'])
        if self.dock_enabled and not nxt.get('minimized'):
            self.apply_dock_position(nxt['rect'])
        self.lbl_status.setText('已切换目标窗口: [%s] %dx%d' % (
            nxt['title'][:16], nxt['rect'][2], nxt['rect'][3]))

    def toggle_dock(self):
        self.dock_enabled = not self.dock_enabled
        if self.dock_enabled and self.dock_mode == 'free':
            self.dock_mode = 'right'
        self._refresh_buttons()
        if self.dock_enabled and self.win_info and not self.win_info.get('minimized'):
            self.apply_dock_position(self.win_info['rect'])
        self._persist_config()

    def reset_game(self):
        if self.worker:
            self.worker.request_reset()
        if self._demo_tracker:
            self._demo_tracker.reset()
        self._set_wr_bar(None)
        self.lbl_cands.setText('')
        self.lbl_eg.hide()
        self.lbl_status.setText('已重置本局状态 [%s]' % time.strftime('%H:%M:%S'))

    def toggle_alpha(self):
        self.low_alpha = not self.low_alpha
        self._apply_opacity()
        self._refresh_buttons()
        self._persist_config()

    def _apply_opacity(self):
        if self.click_through:
            self.setWindowOpacity(0.76)
        else:
            self.setWindowOpacity(0.74 if self.low_alpha else 1.0)

    def toggle_click_through(self):
        self.click_through = not self.click_through
        hwnd = int(self.winId())
        ex = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        if self.click_through:
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, ex | WS_EX_LAYERED | WS_EX_TRANSPARENT)
            self.lbl_ct.show()
        else:
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, (ex | WS_EX_LAYERED) & ~WS_EX_TRANSPARENT)
            self.lbl_ct.hide()
        self._apply_opacity()

    def save_snapshot(self):
        if self.worker:
            self.worker.request_snapshot()
        else:
            self.lbl_status.setText('离线预览模式无实时快照')

    def nativeEvent(self, eventType, message):
        if eventType == b'windows_generic_MSG':
            msg = wintypes.MSG.from_address(int(message))
            if msg.message == WM_HOTKEY and msg.wParam == HOTKEY_ID_F8:
                self.toggle_click_through()
                return True, 0
        return super().nativeEvent(eventType, message)

    def close_all(self):
        self._persist_config()
        if self.follow_timer:
            self.follow_timer.stop()
        if self.blink_timer:
            self.blink_timer.stop()
        if self.worker:
            self.worker.stop()
        if self._hotkey_registered:
            try:
                user32.UnregisterHotKey(int(self.winId()), HOTKEY_ID_F8)
            except Exception:
                pass
        QApplication.quit()

    def closeEvent(self, e):
        self._persist_config()
        if self.worker and self.worker.isRunning():
            self.worker.stop()
        if self._hotkey_registered:
            try:
                user32.UnregisterHotKey(int(self.winId()), HOTKEY_ID_F8)
            except Exception:
                pass
        super().closeEvent(e)

    # ── 与游戏窗口等高对齐 + 自动磁吸跟随 ───────────────────────

    def _match_game_height(self, gh, screen):
        """动态将悬浮窗高度调整为与游戏窗口高度一致（受屏幕可用区上限保护）。"""
        target_h = max(720, min(int(gh), int(screen.height())))
        if abs(self.height() - target_h) >= 2:
            self.setFixedHeight(target_h)
        return target_h

    def apply_initial_placement(self, game_rect):
        screen = QApplication.primaryScreen().availableGeometry()
        self._match_game_height(game_rect[3], screen)
        if not self.dock_enabled and isinstance(self._saved_pos, list) and len(self._saved_pos) == 2:
            tx = max(screen.left(), min(int(self._saved_pos[0]), screen.right() - self.width()))
            ty = max(screen.top(), min(int(self._saved_pos[1]), screen.bottom() - self.height()))
            self.move(tx, ty)
        else:
            self.apply_dock_position(game_rect)

    def apply_dock_position(self, game_rect):
        gx, gy, gw, gh = game_rect
        screen = QApplication.primaryScreen().availableGeometry()
        h = self._match_game_height(gh, screen)
        w = self.width()

        # 顶底与游戏窗口严格齐平
        ty = max(screen.top(), min(int(gy), screen.bottom() - h))
        mode = self.dock_mode
        if mode == 'right':
            if gx + gw + 2 + w <= screen.right():
                tx = gx + gw + 2
            elif gx - 2 - w >= screen.left():
                tx = gx - 2 - w
            else:
                tx = screen.right() - w - 4
        elif mode == 'left':
            if gx - 2 - w >= screen.left():
                tx = gx - 2 - w
            elif gx + gw + 2 + w <= screen.right():
                tx = gx + gw + 2
            else:
                tx = screen.left() + 4
        else:
            tx = gx + self.free_offset[0]
            ty = max(screen.top(), min(gy + self.free_offset[1], screen.bottom() - h))

        tx = max(screen.left(), min(int(tx), screen.right() - w))
        self.move(tx, ty)

    def _sync_window_follow(self):
        if self.drag_pos is not None:
            return
        # 始终用 find_game_window 检查是否有更高优先级的牌桌进程(JJPlayer.exe)新弹出
        pref = self.win_info['hwnd'] if self.win_info else None
        info = find_game_window(exclude_hwnd=int(self.winId()), preferred_hwnd=pref)
        if info is None:
            return
        self.win_info = info

        if info['minimized']:
            if self.isVisible():
                self._auto_hidden = True
                self.hide()
            return
        if self._auto_hidden and not self.isVisible():
            self._auto_hidden = False
            self.show()

        if self.dock_enabled and info['rect'] != self._last_game_rect:
            self._last_game_rect = info['rect']
            self.apply_dock_position(info['rect'])

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.drag_pos = e.globalPos() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, e):
        if self.drag_pos is not None and e.buttons() & Qt.LeftButton:
            self.move(e.globalPos() - self.drag_pos)

    def mouseReleaseEvent(self, e):
        if self.drag_pos is not None and self.win_info and not self.win_info.get('minimized'):
            gx, gy, gw, gh = self.win_info['rect']
            px, py = self.x(), self.y()
            w = self.width()
            if abs(px - (gx + gw)) <= 32:
                self.dock_mode = 'right'
                self.dock_enabled = True
                self.apply_dock_position((gx, gy, gw, gh))
            elif abs((px + w) - gx) <= 32:
                self.dock_mode = 'left'
                self.dock_enabled = True
                self.apply_dock_position((gx, gy, gw, gh))
            else:
                self.dock_mode = 'free'
                self.free_offset = (px - gx, py - gy)
            self._refresh_buttons()
            self._persist_config()
        self.drag_pos = None

    # ── UI 渲染更新 ──────────────────────────────────────────────

    def _apply_hero_object(self, obj_name):
        if self.hero.objectName() != obj_name:
            self.hero.setObjectName(obj_name)
            self.hero.style().unpolish(self.hero)
            self.hero.style().polish(self.hero)

    def _set_hero_style(self, mode):
        obj = {'play': 'heroPlay', 'bid': 'heroBid'}.get(mode, 'heroIdle')
        self._base_hero_mode = obj
        if not self._blink_toggle:
            self._apply_hero_object(obj)

    def _set_wr_bar(self, wr):
        if wr is None:
            self.wr_bar.setValue(0)
            self.lbl_wr_val.setText('--')
            self.lbl_wr_val.setStyleSheet('color:#94a3b8;font-size:16px;font-weight:900;')
            return
        pct = int(round(wr * 100))
        self.wr_bar.setValue(pct)
        col = '#10b981' if pct >= 60 else ('#f59e0b' if pct >= 38 else '#ef4444')
        self.wr_bar.setStyleSheet(
            'QProgressBar{background-color:rgba(15,23,42,210);border:none;border-radius:5px;}'
            'QProgressBar::chunk{background-color:%s;border-radius:5px;}' % col
        )
        self.lbl_wr_val.setText('%.1f%%' % (wr * 100))
        self.lbl_wr_val.setStyleSheet('color:%s;font-size:16px;font-weight:900;' % col)

    def _update_side_cards(self, st, phase):
        ll = st['landlord_side']
        for side, tag, lbl_role, lbl_rem, lbl_act in (
            ('left', '左家(上家)', self.lbl_l_role, self.lbl_l_rem, self.lbl_l_act),
            ('right', '右家(下家)', self.lbl_r_role, self.lbl_r_rem, self.lbl_r_act),
        ):
            if phase == 'play' and ll:
                is_ll = (ll == side)
                role_txt = '%s · 地主' % tag if is_ll else '%s · 农民' % tag
                role_col = '#f87171' if is_ll else '#60a5fa'
            else:
                role_txt = tag
                role_col = '#cbd5e1'
            if st['turn'] == side:
                role_txt = '⏱ ' + role_txt
            lbl_role.setText(role_txt)
            lbl_role.setStyleSheet('color:%s;font-size:14px;font-weight:800;' % role_col)

            if phase == 'play':
                rem_v = st['rem'].get(side)
                if rem_v is None:
                    lbl_rem.setText('--')
                    lbl_rem.setStyleSheet('color:#94a3b8;font-size:16px;font-weight:800;')
                else:
                    lbl_rem.setText('%d 张' % rem_v)
                    c = '#ff5c77' if rem_v <= 2 else '#f8fafc'
                    lbl_rem.setStyleSheet('color:%s;font-size:18px;font-weight:900;' % c)
                pd = st['play_detail'][side]
                if pd['ranks']:
                    disp = rank_str_to_display(pd['ranks'])
                    pt = pd['play_type']
                    lbl_act.setText('出: %s%s' % (disp, (' (%s)' % pt) if pt else ''))
                    lbl_act.setStyleSheet('color:#fde68a;font-size:14px;font-weight:700;')
                elif side in st['pass_sides']:
                    lbl_act.setText('不出')
                    lbl_act.setStyleSheet('color:#94a3b8;font-size:14px;font-weight:600;')
                else:
                    lbl_act.setText('正在思考...' if st['turn'] == side else '等待中')
                    lbl_act.setStyleSheet('color:#64748b;font-size:13px;')
            elif phase == 'bid':
                lbl_rem.setText('叫分')
                lbl_rem.setStyleSheet('color:#fbbf24;font-size:14px;font-weight:800;')
                if side in st['bids']:
                    bval = st['bids'][side]
                    lbl_act.setText(BID_CN.get(bval, str(bval)))
                    lbl_act.setStyleSheet(
                        'color:%s;font-size:15px;font-weight:800;' % ('#fbbf24' if bval > 0 else '#94a3b8')
                    )
                else:
                    lbl_act.setText('思考叫分...' if st['turn'] == side else '未叫分')
                    lbl_act.setStyleSheet('color:#64748b;font-size:13px;')
            else:
                lbl_rem.setText('--')
                lbl_act.setText('等待开局')
                lbl_act.setStyleSheet('color:#64748b;font-size:13px;')

    def _update_recorder(self, outside, bomb_zero=False):
        if not outside:
            for v_lbl in self.rec_val_labels.values():
                v_lbl.setText('-')
                v_lbl.setStyleSheet(
                    'color:#475569;background:rgba(15,23,42,165);border-radius:5px;'
                    'padding:3px 0px;font-size:18px;font-weight:900;'
                )
            return
        both_jokers = (not bomb_zero) and outside.get(30, 0) >= 1 and outside.get(20, 0) >= 1
        for card_val, v_lbl in self.rec_val_labels.items():
            cnt = int(outside.get(card_val, 0))
            v_lbl.setText(str(cnt))
            if cnt == 0:
                col = '#475569'
                bg = 'rgba(15,23,42,120)'
            elif (card_val in (30, 20) and both_jokers) or (not bomb_zero and card_val <= 17 and cnt == 4):
                col = '#ffffff'
                bg = 'rgba(225,29,72,210)'
            elif card_val >= 17:
                col = '#fbbf24'
                bg = 'rgba(15,23,42,190)'
            else:
                col = '#f8fafc'
                bg = 'rgba(15,23,42,190)'
            v_lbl.setStyleSheet(
                'color:%s;background:%s;border-radius:5px;'
                'padding:3px 0px;font-size:18px;font-weight:900;' % (col, bg)
            )

    def _on_worker_error(self, msg):
        if msg.startswith('SNAP:'):
            self._snap_notice = msg[5:]
            self.lbl_status.setText(self._snap_notice)
        else:
            self.lbl_status.setText('出错: %s' % msg)

    def _on_worker_result(self, payload):
        win = payload.get('win_info')
        if win:
            self.win_info = win
        st = payload.get('state')
        if st is None:
            if not win:
                self.lbl_status.setText('未检测到斗地主窗口，打开游戏后自动连接...')
            return
        self._render_state(st, payload.get('advice'), payload.get('cap_mode'))

    def update_from_image(self, img):
        st = self._demo_tracker.update(img)
        if st['game_id'] != self._demo_game_id:
            self._demo_game_id = st['game_id']
            self._demo_cache_key = None
            self._demo_cached = None
        self._demo_cache_key, self._demo_cached = compute_advice_for_state(
            st, self.manual_phase, self.strategy, self._demo_cache_key, self._demo_cached
        )
        self._render_state(st, self._demo_cached, 'preview')

    def _render_state(self, st, advice, cap_mode):
        phase = self.manual_phase or st['phase']
        turn = st['turn']
        turn_cn = SIDE_CN.get(turn, '')
        now_str = time.strftime('%H:%M:%S')

        if phase in ('bid', 'play') and turn == 'self':
            if self._my_turn_since is None:
                self._my_turn_since = time.time()
        else:
            self._my_turn_since = None
            if self._blink_toggle:
                self._blink_toggle = False

        self.lbl_game.setText('第%d局' % st['game_id'])
        self._update_side_cards(st, phase)
        self.lbl_bottom3.setText(format_bottom3_html(st.get('landlord_cards') if phase == 'play' else []))
        self.lbl_flow.setText(format_recent_moves(st.get('recent_moves') if phase == 'play' else []))

        alerts = st.get('alerts') or []
        if phase == 'play' and alerts:
            only_safe = (alerts == ['场外无炸'])
            prefix = '✓ ' if only_safe else '⚠ '
            col = '#34d399' if only_safe else '#fb7185'
            self.lbl_alerts.setStyleSheet('color:%s;font-size:13px;font-weight:800;' % col)
            self.lbl_alerts.setText(prefix + ' · '.join(alerts[:2]))
        else:
            self.lbl_alerts.setText('')

        self._update_recorder(
            st.get('outside_counts') if phase in ('bid', 'play') else {},
            bomb_zero=bool(st.get('bomb_zero')),
        )

        if phase == 'idle' or not st['hand']:
            is_lobby = bool(self.win_info and not self.win_info.get('is_table_exe', True))
            badge_txt = '○ 大厅待命 · 进比赛自动连接' if is_lobby else '○ 等待发牌开局...'
            self.lbl_badge.setText(badge_txt)
            self.lbl_badge.setStyleSheet(
                'color:#e2e8f0;background:rgba(51,65,85,210);border-radius:9px;'
                'font-size:15px;font-weight:800;'
            )
            self._set_hero_style('idle')
            self.lbl_my_seat.setText('我方: --')
            self.lbl_press.setText('进入牌桌对局后自动识别')
            self.lbl_eg.hide()
            self.lbl_advice.setText('等待对局开始')
            self._set_wr_bar(None)
            self.lbl_cands.setText('')
            self.lbl_hand_title.setText('我的手牌 (0张)')
            self.lbl_hand.setText(format_hand_html([]))
        else:
            hand = st['hand']
            stab_tag = '' if st['hand_stable'] else ' · 动画沿用'
            self.lbl_hand_title.setText('我的手牌 (%d张%s)' % (len(hand), stab_tag))
            self.lbl_hand.setText(format_hand_html(hand))

            if phase == 'bid':
                self.lbl_eg.hide()
                if turn == 'self':
                    self.lbl_badge.setText('● 轮到我 · 请叫分')
                    self.lbl_badge.setStyleSheet(
                        'color:#111827;background:#fbbf24;border-radius:9px;'
                        'font-size:16px;font-weight:900;'
                    )
                    self._set_hero_style('bid')
                else:
                    self.lbl_badge.setText(('● 叫分阶段 · %s思考' % turn_cn) if turn else '● 叫分阶段 · 发牌过渡')
                    self.lbl_badge.setStyleSheet(
                        'color:#fef08a;background:rgba(161,98,7,190);border-radius:9px;'
                        'font-size:15px;font-weight:800;'
                    )
                    self._set_hero_style('idle')

                self.lbl_my_seat.setText('叫分阶段')
                self.lbl_press.setText('当前场上最高: %d 分' % st['max_bid'])
                self.lbl_wr_tag.setText('牌力强度')
                if advice:
                    self.lbl_advice.setText(advice['adv'])
                    self._set_wr_bar(advice['wr'])
                    self.lbl_cands.setText(advice['cands'])
            else:
                my_pos = st['my_pos'] or 'landlord'
                self.lbl_my_seat.setText('我: %s' % SEAT_CN.get(my_pos, my_pos))
                self.lbl_wr_tag.setText('校准胜率')
                last_move = st['last_move']
                if last_move:
                    self.lbl_press.setText('需压 %s: %s' % (
                        SIDE_CN.get(st['last_side'], ''), cards_to_str(last_move)))
                else:
                    self.lbl_press.setText('当前自由出牌（我首出）')

                if turn == 'self' or self.manual_phase == 'play':
                    self.lbl_badge.setText('● 轮到我 · 请出牌')
                    self.lbl_badge.setStyleSheet(
                        'color:#052e16;background:#34d399;border-radius:9px;'
                        'font-size:16px;font-weight:900;'
                    )
                    self._set_hero_style('play')
                    if advice:
                        self.lbl_advice.setText(advice['adv'])
                        self._set_wr_bar(advice['wr'])
                        self.lbl_cands.setText(advice['cands'])
                        if advice.get('endgame_win'):
                            self.lbl_eg.show()
                        else:
                            self.lbl_eg.hide()
                else:
                    self.lbl_eg.hide()
                    self.lbl_badge.setText(('● 出牌阶段 · %s思考' % turn_cn) if turn else '● 出牌阶段 · 动画过渡')
                    self.lbl_badge.setStyleSheet(
                        'color:#bfdbfe;background:rgba(30,64,175,200);border-radius:9px;'
                        'font-size:15px;font-weight:800;'
                    )
                    self._set_hero_style('idle')
                    self.lbl_advice.setText(('等待 %s 出牌...' % turn_cn) if turn else '等待下一位行动...')
                    if advice is None:
                        self._set_wr_bar(None)
                        self.lbl_cands.setText('轮到我时自动计算最优出牌')

        cap_cn = {'printwindow': '底层', 'screen': '屏幕', 'preview': '预览'}.get(cap_mode, '')
        warns = list(st['warnings'])
        if self.win_info and not self.win_info.get('aspect_ok', True):
            warns.append('比例偏离')
        dy = st.get('y_shift', 0)
        dy_tag = (' y%+d' % dy) if dy else ''
        if self._snap_notice:
            head = self._snap_notice
            self._snap_notice = ''
        elif warns:
            head = '⚠ ' + ' | '.join(warns)
        else:
            head = ('%s%s' % (cap_cn, dy_tag)) if cap_cn else '正常'

        w_title = (self.win_info['title'][:12] if self.win_info else '未连接')
        w_rect = self.win_info['rect'] if self.win_info else (0, 0, 0, 0)
        self.lbl_status.setText('[%s] %dx%d | %s | F8穿透 %s' % (
            w_title, w_rect[2], w_rect[3], head, now_str))


def _ensure_single_instance():
    """启动新悬浮窗时自动关闭上一个旧悬浮窗实例，避免双击快捷方式时新旧重叠。"""
    pid_file = os.path.join(HERE, '.advisor_gui.pid')
    my_pid = os.getpid()
    if os.path.exists(pid_file):
        try:
            old_pid = int(open(pid_file, 'r', encoding='utf-8').read().strip())
            if old_pid > 0 and old_pid != my_pid:
                # 仅当目标进程确实是 python/pythonw 或本程序 exe 时才终止
                from window_capture import _get_process_info
                exe, _ = _get_process_info(old_pid)
                if exe in ('python.exe', 'pythonw.exe', 'doudizhuai.exe'):
                    PROCESS_TERMINATE = 0x0001
                    h = ctypes.windll.kernel32.OpenProcess(PROCESS_TERMINATE, False, old_pid)
                    if h:
                        ctypes.windll.kernel32.TerminateProcess(h, 0)
                        ctypes.windll.kernel32.CloseHandle(h)
                        time.sleep(0.15)
        except Exception:
            pass
    try:
        with open(pid_file, 'w', encoding='utf-8') as f:
            f.write(str(my_pid))
    except Exception:
        pass


def _install_excepthook():
    """在无控制台打包模式下将未捕获异常写入 gui_error.log，便于排查启动故障。"""
    import traceback
    orig_hook = sys.excepthook

    def _hook(exc_type, exc_value, exc_tb):
        try:
            with open(os.path.join(HERE, 'gui_error.log'), 'a', encoding='utf-8') as f:
                f.write('\n[%s] UNCAUGHT EXCEPTION:\n' % time.strftime('%Y-%m-%d %H:%M:%S'))
                traceback.print_exception(exc_type, exc_value, exc_tb, file=f)
        except Exception:
            pass
        orig_hook(exc_type, exc_value, exc_tb)

    sys.excepthook = _hook


def main():
    _install_excepthook()
    _ensure_single_instance()
    if getattr(sys, 'frozen', False):
        meipass = getattr(sys, '_MEIPASS', HERE)
        qt_plug = os.path.join(meipass, 'PyQt5', 'Qt5', 'plugins')
        if os.path.isdir(qt_plug):
            from PyQt5.QtCore import QCoreApplication
            QCoreApplication.addLibraryPath(qt_plug)
    app = QApplication(sys.argv)
    win_info = find_game_window()
    # 即使先开辅助、后开游戏也允许直接启动并自动连接，不再强退弹窗报错！
    win = Advisor(win_info)
    win.show()
    if win_info and not win_info.get('minimized'):
        win.apply_initial_placement(win_info['rect'])
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
