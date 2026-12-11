# -*- coding: utf-8 -*-
"""
桌面信号检测模块：
- 阶段判定：idle（大厅/结算）/ bid（叫分）/ play（出牌）
- 当前行动方：基于空心闹钟外环模板 + 按钮行检测（left / right / self / None）
- 按钮状态：叫分 1/2/3 亮灰反推最高叫分；出牌「不出」灰/黄区分首出与压牌；「要不起」检测
- 气泡检测：叫分气泡（不叫/1/2/3）与出牌「不出」气泡
- 对手剩余张数：左右棕色翻页牌数字识别（B 通道去报警红圈 + 0~9 单字模板匹配，0~20）
"""
import os
import sys

import cv2
import numpy as np
from PIL import Image

from vision import detect_landlord_side

HERE = os.path.dirname(sys.executable) if getattr(sys, 'frozen', False) else os.path.dirname(os.path.abspath(__file__))
UI_DIR = os.path.join(HERE, 'ui_game_templates')

# 闹钟搜索框 (y1, y2, x1, x2)
CLOCK_BOXES = {
    'play': {
        'left':  (500, 610, 470, 565),
        'right': (500, 610, 1155, 1250),
        'self':  (618, 728, 662, 762),
    },
    'bid': {
        'left':  (520, 630, 635, 728),
        'right': (520, 630, 995, 1088),
        'self':  (618, 728, 622, 718),
    },
}

# 气泡搜索框 (y1, y2, x1, x2)
BUBBLE_BOXES = {
    'bid': {
        'left':  (280, 410, 585, 785),
        'right': (280, 410, 915, 1130),
        'self':  (610, 745, 255, 455),
    },
    'play': {
        'left':  (310, 435, 360, 575),
        'right': (310, 435, 1100, 1360),
        'self':  (605, 770, 270, 620),
    },
}

# 翻页牌搜索框（留足水平余量以兼容邮轮/海滩不同场景）
FLIP_BOXES = {
    'left':  (512, 604, 128, 236),
    'right': (512, 604, 1492, 1606),
}

REC_ORDER = ['W', '2', 'A', 'K', 'Q', 'J', 'T', '9', '8', '7', '6', '5', '4', '3']
REC_RANK_IDX = {k: i for i, k in enumerate(REC_ORDER)}
REC_COLS_X = (820, 864, 909, 954, 999, 1043, 1088)

_CACHE = {}


def _load_ui():
    if _CACHE:
        return _CACHE
    # 闹钟 (RGB 模板 + 掩码，同时缓存出牌底部稍大尺寸的 1.12x 版本)
    clk_bgr = cv2.imdecode(np.fromfile(os.path.join(UI_DIR, 'clock_tpl.png'), np.uint8), cv2.IMREAD_COLOR)
    clk_rgb = cv2.cvtColor(clk_bgr, cv2.COLOR_BGR2RGB)
    clk_msk = cv2.imdecode(np.fromfile(os.path.join(UI_DIR, 'clock_mask.png'), np.uint8), cv2.IMREAD_GRAYSCALE)
    _CACHE['clock'] = (clk_rgb, clk_msk)
    ch, cw = clk_rgb.shape[:2]
    _CACHE['clock_big'] = (
        cv2.resize(clk_rgb, (int(round(cw * 1.15)), int(round(ch * 1.15))), interpolation=cv2.INTER_AREA),
        cv2.resize(clk_msk, (int(round(cw * 1.15)), int(round(ch * 1.15))), interpolation=cv2.INTER_NEAREST),
    )

    # 气泡文字模板（绿通道灰度）
    bubs = {}
    for k, fn in [
        ('pass', 'bub_pass.png'),
        ('nobid', 'bub_nobid.png'),
        ('1', 'bub_bid1.png'),
        ('2', 'bub_bid2.png'),
        ('3', 'bub_bid3.png'),
    ]:
        bubs[k] = cv2.imdecode(np.fromfile(os.path.join(UI_DIR, fn), np.uint8), cv2.IMREAD_GRAYSCALE)
    _CACHE['bubbles'] = bubs

    # 左右翻页数字 0~9 模板（B 通道灰度）
    digs = {'left': {}, 'right': {}}
    for side, tag in (('left', 'L'), ('right', 'R')):
        for d in range(10):
            p = os.path.join(UI_DIR, f'dig_{tag}_{d}.png')
            digs[side][d] = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_GRAYSCALE)
    _CACHE['digits'] = digs

    # 顶栏自带记牌器模板（绿通道灰度）
    rec_top, rec_bot = {}, {}
    for k in REC_ORDER:
        fp = os.path.join(UI_DIR, f'rec_top_{k}.png')
        if os.path.exists(fp):
            rec_top[k] = cv2.imdecode(np.fromfile(fp, np.uint8), cv2.IMREAD_GRAYSCALE)
    for k in ('0', '1', '2', '3', '4', 'U'):
        fp = os.path.join(UI_DIR, f'rec_bot_{k}.png')
        if os.path.exists(fp):
            rec_bot[k] = cv2.imdecode(np.fromfile(fp, np.uint8), cv2.IMREAD_GRAYSCALE)
    _CACHE['rec_top'] = rec_top
    _CACHE['rec_bot'] = rec_bot
    return _CACHE


# ── 1. 阶段判定（多证据联合，不依赖单点记牌器）──────────────────

def has_top_three_cards(img):
    """检测顶部中央是否出现 3 张底牌（即使未开启记牌器也能稳定检测）。"""
    # 排除明亮大厅/天空背景：底牌框左侧背景在牌桌夜景中偏暗
    bg_l = float(img[62:120, 535:595].mean())
    if bg_l > 135.0:
        return False
    # 3 张底牌区域 (y=62..120, x=615..775)
    cards_patch = img[62:120, 615:775]
    br = float((cards_patch.mean(axis=2) > 115).mean())
    if not (0.36 <= br <= 0.80):
        return False
    # 3 张底牌之间存在两条暗色缝隙
    gap1 = float(img[70:115, 667:673].mean())
    gap2 = float(img[70:115, 722:728].mean())
    if gap1 > 140.0 and gap2 > 140.0:
        return False
    # 3 张底牌区域内应有明显像素对比度（牌面文字+花色）
    if float(cards_patch[:, :, 1].astype(np.float32).std()) < 22.0:
        return False
    return True


def has_top_play_bar(img):
    """兼容旧函数名：检测顶部底牌栏（不再强制要求右侧开启记牌器）。"""
    return has_top_three_cards(img)


def _has_flip_boards(img):
    """快速检查左右两侧是否出现出牌阶段特有的棕色翻页牌。"""
    hits = 0
    for side in ('left', 'right'):
        y1, y2, x1, x2 = FLIP_BOXES[side]
        rgb = img[y1:y2, x1:x2]
        r = rgb[:, :, 0].astype(np.int16)
        b = rgb[:, :, 2].astype(np.int16)
        brown = (r > 65) & (r < 200) & ((r - b) > 12)
        if int(brown.sum()) >= 700:
            hits += 1
    return hits == 2


def detect_phase(img, has_hand=None):
    """多证据联合判定当前画面阶段：'play' / 'bid' / 'idle'。
    优先级：底部操作按钮（铁证）> 顶部3底牌 > 出牌气泡/翻页牌+红衣地主 > 叫分气泡/手牌兜底。
    """
    # 1) 铁证：底部操作按钮行直接决定阶段（先判叫分按钮，避免亮黄"1分"按钮误触"要不起"）
    bid_btns = detect_self_buttons(img, 'bid')
    if bid_btns['visible']:
        return 'bid'
    play_btns = detect_self_buttons(img, 'play')
    if play_btns['visible']:
        return 'play'

    # 2) 顶部 3 张底牌（无需记牌器）
    if has_top_three_cards(img):
        return 'play'

    # 3) 判定是否有手牌
    if has_hand is None:
        a = img[900:944, 240:1670].astype(np.int16)
        sat = np.maximum(np.maximum(a[:, :, 0], a[:, :, 1]), a[:, :, 2]) - np.minimum(np.minimum(a[:, :, 0], a[:, :, 1]), a[:, :, 2])
        w = (a[:, :, 0] > 168) & (a[:, :, 1] > 168) & (a[:, :, 2] > 160) & (sat < 40)
        has_hand = int((w.mean(axis=0) > 0.72).sum()) >= 75

    # 4) 次级出牌证据（针对未显示顶栏的极少数过渡/场次）
    if has_hand:
        # 出牌「不出」气泡
        if detect_bubbles(img, 'play')['pass_sides']:
            return 'play'
        # 左右棕色翻页牌 + 红衣地主同时存在（叫牌阶段积分牌是灰黑底，非棕色翻页牌）
        if _has_flip_boards(img) and detect_landlord_side(img) is not None:
            return 'play'
        # 出牌阶段闹钟（位于左 x=492 / 右 x=1177，与叫牌闹钟位置明显不同）
        if (_clock_score(img, CLOCK_BOXES['play']['left']) >= 0.65 or
                _clock_score(img, CLOCK_BOXES['play']['right']) >= 0.65):
            return 'play'
        return 'bid'

    return 'idle'


# ── 2. 按钮行状态检测（轮到我操作）─────────────────────────────

def _color_ratios(patch):
    a = patch.astype(np.int16)
    r, g, b = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    yel = float(((r > 180) & (g > 130) & (b < 110)).mean())
    red = float(((r > 175) & (g < 110) & (b < 110)).mean())
    grn = float(((g > 155) & (r < 120) & (b < 120)).mean())
    gry = float(((r > 130) & (g > 130) & (b > 130) & (np.abs(r - b) < 25)).mean())
    return yel, red, grn, gry


def detect_self_buttons(img, phase):
    """检测底部操作按钮状态，返回字典。"""
    info = {
        'visible': False,
        'cant_beat': False,
        'can_pass': False,
        'is_lead': False,
        'btn_max_bid': None,  # 叫分阶段按钮反推的当前最高叫分 (0/1/2)
    }
    if phase == 'bid':
        # 红色「不叫」按钮 x=345..580, y=645..705，且右侧至少有一个 1/2/3 分按钮（黄或灰）
        _, red, _, _ = _color_ratios(img[645:705, 345:580])
        if red > 0.28:
            y1, _, _, g1 = _color_ratios(img[645:705, 745:975])
            y2, _, _, g2 = _color_ratios(img[645:705, 1045:1275])
            y3, _, _, g3 = _color_ratios(img[645:705, 1345:1575])
            has_score_btns = ((y1 > 0.30 or g1 > 0.30) and (y2 > 0.30 or g2 > 0.30) and (y3 > 0.30 or g3 > 0.30))
            if has_score_btns:
                info['visible'] = True
                avail = []
                if y1 > 0.32:
                    avail.append(1)
                if y2 > 0.32:
                    avail.append(2)
                if y3 > 0.32:
                    avail.append(3)
                info['bid_available'] = avail
                if 1 in avail:
                    info['btn_max_bid'] = 0
                elif 2 in avail:
                    info['btn_max_bid'] = 1
                elif 3 in avail:
                    info['btn_max_bid'] = 2
        return info

    if phase == 'play':
        # 情况 A：正常出牌按钮行（不出 x=390..620，提示 x=790..1020，出牌 x=1090..1320）
        yl, _, _, gl = _color_ratios(img[645:705, 390:620])
        ym, _, _, gm = _color_ratios(img[645:705, 790:1020])
        _, _, gr_r, gr_g = _color_ratios(img[645:705, 1090:1320])
        has_left_btn = (yl > 0.30) or (gl > 0.35)
        has_mid_btn = (ym > 0.30) or (gm > 0.35)
        has_right_btn = (gr_r > 0.25) or (gr_g > 0.35)
        if has_left_btn and has_mid_btn and has_right_btn:
            info['visible'] = True
            info['can_pass'] = yl > 0.30
            info['is_lead'] = not info['can_pass']
            return info
        # 情况 B：「要不起」单黄按钮（x=795..1030 亮黄，左右均无红/黄/灰按钮）
        _, red_l, _, _ = _color_ratios(img[645:705, 345:580])
        yr_r, _, _, _ = _color_ratios(img[645:705, 1045:1275])
        if ym > 0.35 and not has_left_btn and not has_right_btn and red_l < 0.15 and yr_r < 0.20:
            info['visible'] = True
            info['cant_beat'] = True
            info['can_pass'] = True
        return info

    return info


# ── 3. 闹钟检测（当前轮到谁）────────────────────────────────────

def _clock_score(img, box, big=False):
    cache = _load_ui()
    tpl, msk = cache['clock_big'] if big else cache['clock']
    y1, y2, x1, x2 = box
    reg = img[y1:y2, x1:x2]
    # 先快速检查区域内是否有足够的闹钟金黄色像素（过滤空白背景，避免 TM_CCOEFF_NORMED 在低方差区虚高）
    a = reg.astype(np.int16)
    ym = (a[:, :, 0] > 190) & (a[:, :, 1] > 140) & (a[:, :, 2] < 120)
    y_cnt = int(ym.sum())
    if y_cnt < 900:
        return 0.0
    th, tw = tpl.shape[:2]
    if reg.shape[0] < th or reg.shape[1] < tw:
        return 0.0
    r = cv2.matchTemplate(reg, tpl, cv2.TM_CCOEFF_NORMED, mask=msk)
    mx = float(np.nan_to_num(r, nan=-1.0, posinf=-1.0, neginf=-1.0).max())
    return mx


def detect_turn(img, phase, self_btns=None):
    """检测当前轮到谁：'left' / 'right' / 'self' / None，返回 (turn, score)。"""
    if phase not in CLOCK_BOXES:
        return None, 0.0
    if self_btns is None:
        self_btns = detect_self_buttons(img, phase)

    scores = {}
    for side, box in CLOCK_BOXES[phase].items():
        scores[side] = _clock_score(img, box, big=(side == 'self'))

    best_side = max(scores, key=scores.get)
    best_sc = scores[best_side]

    # 操作按钮行出现是「轮到我」的最高优先铁证
    if self_btns.get('visible'):
        return 'self', round(max(scores['self'], 0.85), 3)
    if best_sc >= 0.56:
        return best_side, round(best_sc, 3)
    return None, round(best_sc, 3)


# ── 4. 气泡检测（叫分 & 不出）──────────────────────────────────

def _match_bubble(img, box, keys, min_score=0.78):
    cache = _load_ui()
    bubs = cache['bubbles']
    y1, y2, x1, x2 = box
    reg_rgb = img[y1:y2, x1:x2]
    reg_g = reg_rgb[:, :, 1]

    # 快速检查是否存在足够多纯白气泡文字像素（排除天空/背景误匹配）
    white_px = int(((reg_rgb[:, :, 0] > 205) & (reg_rgb[:, :, 1] > 205) & (reg_rgb[:, :, 2] > 205)).sum())
    if white_px < 160:
        return None, 0.0

    best_k, best_s = None, 0.0
    for k in keys:
        t = bubs[k]
        th, tw = t.shape[:2]
        if reg_g.shape[0] < th or reg_g.shape[1] < tw:
            continue
        r = cv2.matchTemplate(reg_g, t, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(r)
        if mx <= best_s:
            continue
        # 校验匹配位置确实是白字+紫灰气泡底（防止匹配到亮白卡通帽子边缘）
        px, py = loc
        patch = reg_rgb[py:py + th, px:px + tw]
        # 亮像素占比需处于合理文字区间 [0.15, 0.72]，且背景不能太亮（人物白帽子全白>200）
        bright = ((patch[:, :, 0] > 205) & (patch[:, :, 1] > 205) & (patch[:, :, 2] > 205)).mean()
        dark_bg = (patch[:, :, 1] < 165).mean()
        if not (0.14 <= bright <= 0.72 and dark_bg >= 0.25):
            continue
        best_k, best_s = k, float(mx)

    if best_s >= min_score:
        return best_k, round(best_s, 3)
    return None, round(best_s, 3)


def detect_bubbles(img, phase):
    """检测气泡：
    - bid 阶段返回 {'bids': {'left':0/1/2/3, ...}, 'pass_sides': []}
    - play 阶段返回 {'bids': {}, 'pass_sides': ['left', ...]}
    """
    if phase == 'bid':
        bids = {}
        key_map = {'nobid': 0, '1': 1, '2': 2, '3': 3}
        for side, box in BUBBLE_BOXES['bid'].items():
            # 先查两字“不叫”，再查单数字 1/2/3（避免“不叫”局部误匹配单字）
            k, sc = _match_bubble(img, box, ['nobid'], min_score=0.78)
            if k is None:
                k, sc = _match_bubble(img, box, ['3', '2', '1'], min_score=0.80)
            if k is not None:
                bids[side] = key_map[k]
        return {'bids': bids, 'pass_sides': []}

    if phase == 'play':
        passed = []
        for side, box in BUBBLE_BOXES['play'].items():
            k, sc = _match_bubble(img, box, ['pass'], min_score=0.78)
            if k == 'pass':
                passed.append(side)
        return {'bids': {}, 'pass_sides': passed}

    return {'bids': {}, 'pass_sides': []}


# ── 5. 翻页牌剩余张数识别（0~20）──────────────────────────────

def _detect_flip_count(img, side):
    cache = _load_ui()
    digs = cache['digits'][side]
    y1, y2, x1, x2 = FLIP_BOXES[side]
    rgb = img[y1:y2, x1:x2]

    # 定位棕色翻页牌本体（排除外部背景干扰）
    r = rgb[:, :, 0].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    brown = (r > 65) & (r < 200) & ((r - b) > 12)
    brown = cv2.morphologyEx(brown.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n_cc, _, st, _ = cv2.connectedComponentsWithStats(brown, 8)
    if n_cc <= 1:
        return None
    best_i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    bx, by, bw, bh, ba = [int(v) for v in st[best_i]]
    if ba < 600 or bw < 28 or bh < 28:
        return None

    # 翻页牌数字区使用 B 通道（彻底削弱报警红圈干扰）
    b_ch = rgb[:, :, 2]
    # 在牌面内部找所有 0~9 模板的局部峰值
    ry1, ry2 = max(0, by + 4), min(b_ch.shape[0], by + bh + 4)
    rx1, rx2 = max(0, bx - 4), min(b_ch.shape[1], bx + bw + 4)
    roi = b_ch[ry1:ry2, rx1:rx2]

    peaks = []
    for d, tpl in digs.items():
        th, tw = tpl.shape[:2]
        if roi.shape[0] < th or roi.shape[1] < tw:
            continue
        res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
        mx_map = cv2.dilate(res, np.ones((7, 7), np.uint8))
        ys, xs = np.where((res >= mx_map - 1e-6) & (res >= 0.72))
        for yy, xx in zip(ys, xs):
            cx = rx1 + int(xx) + tw // 2
            cy = ry1 + int(yy) + th // 2
            # 确认落于棕色翻页牌面内
            if not (bx + 2 <= cx <= bx + bw - 2 and by + 10 <= cy <= by + bh - 2):
                continue
            # 确认数字中心确实比牌底亮（防止空白区误峰）
            patch = b_ch[ry1 + int(yy):ry1 + int(yy) + th, rx1 + int(xx):rx1 + int(xx) + tw]
            if float(patch.max()) - float(patch.min()) < 22.0:
                continue
            peaks.append((float(res[yy, xx]), d, cx, cy))

    if not peaks:
        return None

    # NMS：同一数字位置（|dx| < 11）只留最高分
    peaks.sort(reverse=True)
    kept = []
    for sc, d, cx, cy in peaks:
        if any(abs(cx - k[2]) < 11 and abs(cy - k[3]) < 12 for k in kept):
            continue
        kept.append((sc, d, cx, cy))
        if len(kept) >= 2:
            break

    kept.sort(key=lambda k: k[2])
    if len(kept) == 1:
        return kept[0][1]

    # 两位数校验：间距应在 [12, 26] 且 y 齐平，且值在 [10, 20]
    (s1, d1, x1c, y1c), (s2, d2, x2c, y2c) = kept[0], kept[1]
    if 11 <= (x2c - x1c) <= 27 and abs(y2c - y1c) <= 7:
        val = d1 * 10 + d2
        if 10 <= val <= 20:
            return val
        # 若十位误判但整体像两位数，取得分更高的单字或无效
    # 回退为最高分单字
    top = max(kept, key=lambda k: k[0])
    return top[1] if top[0] >= 0.80 else None


def detect_remaining_counts(img):
    """返回 {'left': int|None, 'right': int|None}。"""
    return {
        'left': _detect_flip_count(img, 'left'),
        'right': _detect_flip_count(img, 'right'),
    }


# ── 5b. 顶栏游戏自带记牌器 OCR（用于半局启动瞬间自愈校准）────────

def detect_top_recorder(img):
    """读取顶部游戏自带 7 列记牌器。
    成功时返回:
        {
            'cols': [(rank_key, count_int), ...],  # 6 列严格降序，如 [('W',2), ('2',2), ...]
            'bomb_zero': bool,                     # 第 7 列"炸"下方是否为 0（确定无炸弹）
        }
    若未开启记牌器或被遮挡校验未过，返回 None。
    """
    cache = _load_ui()
    rec_top = cache.get('rec_top') or {}
    rec_bot = cache.get('rec_bot') or {}
    if len(rec_top) < 14 or len(rec_bot) < 6:
        return None

    # 记牌器区需有基本文字对比度
    g = img[:, :, 1]
    if float(g[64:118, 790:1105].astype(np.float32).std()) < 26.0:
        return None

    cols = []
    for ci in range(6):
        cx = REC_COLS_X[ci]
        # 上排牌名 (y=62..89, x=cx-18..cx+18)
        t_roi = g[62:89, cx - 18:cx + 18]
        best_tk, best_ts = None, -1.0
        for k, tpl in rec_top.items():
            mx = float(cv2.matchTemplate(t_roi, tpl, cv2.TM_CCOEFF_NORMED).max())
            if mx > best_ts:
                best_tk, best_ts = k, mx
        if best_ts < 0.75:
            return None

        # 下排剩余张数 0..4 (y=95..121, x=cx-15..cx+15)
        b_roi = g[95:121, cx - 15:cx + 15]
        best_bk, best_bs = None, -1.0
        for k in ('0', '1', '2', '3', '4'):
            mx = float(cv2.matchTemplate(b_roi, rec_bot[k], cv2.TM_CCOEFF_NORMED).max())
            if mx > best_bs:
                best_bk, best_bs = k, mx
        if best_bs < 0.75:
            return None
        cols.append((best_tk, int(best_bk)))

    # 严格单调降序校验：前 6 列在 REC_ORDER 中的下标必须严格递增！
    idxs = [REC_RANK_IDX[k] for k, _ in cols]
    if any(idxs[i] >= idxs[i + 1] for i in range(5)):
        return None
    # 王最多剩 2 张
    if cols[0][0] == 'W' and cols[0][1] > 2:
        return None

    # 第 7 列：炸弹指示 ('0' 或 '?')
    cx6 = REC_COLS_X[6]
    b6_roi = g[95:121, cx6 - 15:cx6 + 15]
    s_zero = float(cv2.matchTemplate(b6_roi, rec_bot['0'], cv2.TM_CCOEFF_NORMED).max())
    s_unk = float(cv2.matchTemplate(b6_roi, rec_bot['U'], cv2.TM_CCOEFF_NORMED).max())
    if max(s_zero, s_unk) < 0.70:
        return None
    bomb_zero = (s_zero > s_unk)

    return {'cols': cols, 'bomb_zero': bomb_zero}


# ── 6. 整帧汇总 ────────────────────────────────────────────────

def analyze_table(img, has_hand=None):
    """对单帧 1710x1071 RGB 图像执行完整桌面状态识别。"""
    phase = detect_phase(img, has_hand=has_hand)
    self_btns = detect_self_buttons(img, phase)
    turn, turn_score = detect_turn(img, phase, self_btns=self_btns)
    bub = detect_bubbles(img, phase)
    landlord = detect_landlord_side(img) if phase == 'play' else None
    rem = detect_remaining_counts(img) if phase == 'play' else {'left': None, 'right': None}
    top_rec = detect_top_recorder(img) if phase == 'play' else None
    return {
        'phase': phase,
        'turn': turn,
        'turn_score': turn_score,
        'landlord': landlord,
        'pass_sides': bub['pass_sides'],
        'bids': bub['bids'],
        'rem_left': rem['left'],
        'rem_right': rem['right'],
        'self_buttons': self_btns,
        'top_recorder': top_rec,
    }
