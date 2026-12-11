# -*- coding: utf-8 -*-
"""
牌面视觉识别模块（重写优化版）：
- 手牌：按牌面纸底 + 竖向牌边分割槽位，2D 滑窗在绿通道分类（自动兼容抬起选牌/20张/单张/双王）
- 出牌区：左家 / 右家 / 我方三区严格分离（消除串区），支持 8+ 张双行长顺子/连对/飞机
- 置信度保护：top1 得分 + top1/top2 分差双重校验，动画/遮挡帧标记为 '?' 而非误猜
- 完整斗地主合法牌型判定：单张、对子、三张、三带一/二、顺子、连对、飞机、四带二、炸弹、王炸
"""
import glob
import os
import sys
from collections import Counter

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(sys.executable) if getattr(sys, 'frozen', False) else os.path.dirname(os.path.abspath(__file__))
TPL_DIR = os.path.join(HERE, 'templates')

POINT = {
    '3': 3, '4': 4, '5': 5, '6': 6, '7': 7, '8': 8, '9': 9, 'T': 10,
    'J': 11, 'Q': 12, 'K': 13, 'A': 14, '2': 17, 'X': 20, 'D': 30,
}
INV_POINT = {v: k for k, v in POINT.items()}
DISPLAY_RANK = {
    '3': '3', '4': '4', '5': '5', '6': '6', '7': '7', '8': '8', '9': '9',
    'T': '10', 'J': 'J', 'Q': 'Q', 'K': 'K', 'A': 'A', '2': '2',
    'X': '小王', 'D': '大王', '?': '?',
}

# 向后兼容常量
TOP = 768
Y_NORMAL, Y_RAISED = 768, 745
X_MIN, X_MAX = 255, 1660
TH, TW = 70, 70
PLAY_BOXES = {
    'left': (396, 588, 442, 865),
    'right': (396, 588, 850, 1274),
    'self': (560, 738, 440, 1270),
}

# 模块级缓存
_norm = None
_joker = None
_tpl_g = {}       # 完整 70x70 绿通道
_tpl_crop_g = {}  # 裁去左右邻居边缘的绿通道 (66x54)
_joker_g = {}     # 大小王核心区绿通道 (150x40)
_bot_joker_g = {} # 顶部底牌区大小王原生模板 (52x24)
_scaled = {}      # (scale, joker_scale) -> (tpl_dict, joker_dict)


def load():
    """加载所有手牌模板并构建绿通道缓存。"""
    global _norm, _joker
    if _norm is None:
        _norm, _joker = {}, {}
        for p in sorted(glob.glob(os.path.join(TPL_DIR, 'tpl_*.png'))):
            n = os.path.basename(p)[4:-4]
            rgb = np.array(Image.open(p).convert('RGB'))
            g = rgb[:, :, 1]
            if rgb.shape == (TH, TW, 3):
                _norm[n] = rgb
                _tpl_g[n] = g
                # 裁去左右边线，消除相邻牌遮挡与 20 张压缩干扰
                _tpl_crop_g[n] = g[2:68, 7:61]
            elif rgb.shape[0] > 150:
                _joker[n] = rgb
                # 只留 JOK大 / JOK小 竖排文字主体
                _joker_g[n] = g[6:156, 5:45]
        # 加载底牌区专属大小王小模板（若存在）
        ui_dir = os.path.join(HERE, 'ui_game_templates')
        for k, fn in (('rD', 'bot_rD.png'), ('bX', 'bot_bX.png')):
            fp = os.path.join(ui_dir, fn)
            if os.path.exists(fp):
                _bot_joker_g[k] = cv2.imdecode(np.fromfile(fp, np.uint8), cv2.IMREAD_GRAYSCALE)
    return _norm, _joker


def _get_scaled(scale, joker_scale=None):
    key = (scale, joker_scale)
    if key not in _scaled:
        load()
        d = {}
        for n, t in _tpl_crop_g.items():
            w = max(14, int(round(t.shape[1] * scale)))
            h = max(14, int(round(t.shape[0] * scale)))
            d[n] = cv2.resize(t, (w, h), interpolation=cv2.INTER_AREA)
        jd = {}
        if joker_scale:
            for n, t in _joker_g.items():
                w = max(12, int(round(t.shape[1] * joker_scale)))
                h = max(30, int(round(t.shape[0] * joker_scale)))
                jd[n] = cv2.resize(t, (w, h), interpolation=cv2.INTER_AREA)
        _scaled[key] = (d, jd)
    return _scaled[key]


def scaled(scale):
    """向后兼容：返回缩放后的点数模板字典。"""
    return _get_scaled(scale, None)[0]


def _is_red_ink(rgb_patch):
    """通过红/绿通道差区分红色大王(D)与黑色小王(X)。"""
    g = rgb_patch[:, :, 1].astype(np.int16)
    r = rgb_patch[:, :, 0].astype(np.int16)
    ink = g < 145
    if int(ink.sum()) < 20:
        return False
    return float((r[ink] - g[ink]).mean()) > 35.0


def _white_mask(img):
    """低饱和高亮白牌面掩码（排除彩色特效与金黄色文字）。"""
    a = img.astype(np.int16)
    mx = np.maximum(np.maximum(a[:, :, 0], a[:, :, 1]), a[:, :, 2])
    mn = np.minimum(np.minimum(a[:, :, 0], a[:, :, 1]), a[:, :, 2])
    sat = mx - mn
    return (a[:, :, 0] > 175) & (a[:, :, 1] > 175) & (a[:, :, 2] > 168) & (sat < 35)


# ── 纵轴锚点自适应（抗标题栏高度 / DPI 缩放微偏移）────────────

def estimate_y_shift(img):
    """检测未抬起手牌顶边相对标准 y=767 的垂直偏移量 dy ∈ [-20, 20]；无手牌或正常时返回 0。"""
    # 在 y=730..920, x=320..1450 找白牌列
    a = img[730:920, 320:1450].astype(np.int16)
    mx = np.maximum(np.maximum(a[:, :, 0], a[:, :, 1]), a[:, :, 2])
    mn = np.minimum(np.minimum(a[:, :, 0], a[:, :, 1]), a[:, :, 2])
    white = (a[:, :, 0] > 172) & (a[:, :, 1] > 172) & (a[:, :, 2] > 165) & ((mx - mn) < 35)
    # 要求下半段 y=890..920 (局部索引 160..190) 确实是手牌纸底
    valid_cols = np.where(white[160:188, :].mean(axis=0) > 0.75)[0]
    if len(valid_cols) < 120:
        return 0
    sub = white[:, valid_cols]
    # 每列第一个连续白点（顶边）
    has_w = sub.any(axis=0)
    if int(has_w.sum()) < 100:
        return 0
    first_y = np.argmax(sub[:, has_w], axis=0) + 730
    # 选中抬起的牌约在 744，正常未抬起牌在 767；取 75% 分位数锚定未抬起基准线
    base_y = float(np.percentile(first_y, 75))
    dy = int(round(base_y - 767.0))
    if abs(dy) <= 2 or abs(dy) > 20:
        return 0
    return dy


def align_image_y(img):
    """若检测到手牌基准线存在 ±3~20px 垂直偏移，自动平移对齐到标准坐标系，返回 (aligned_img, dy)。"""
    dy = estimate_y_shift(img)
    if dy == 0:
        return img, 0
    out = np.empty_like(img)
    if dy > 0:
        # 画面整体偏下 dy 像素 -> 向上平移 dy
        out[:-dy] = img[dy:]
        out[-dy:] = img[-1:]
    else:
        s = -dy
        out[s:] = img[:-s]
        out[:s] = img[:1]
    return out, dy


# ── 手牌识别 ───────────────────────────────────────────────────

def _find_hand_slots(img):
    """按纸底连续区间 + 竖向牌边投影定位每张手牌的左缘 x 坐标列表。"""
    # y=900..944 位于花色图标(y=840..895)之下、"自动出牌中"(y=948..1000)之上
    a = img[900:944, 240:1670].astype(np.int16)
    mx = np.maximum(np.maximum(a[:, :, 0], a[:, :, 1]), a[:, :, 2])
    mn = np.minimum(np.minimum(a[:, :, 0], a[:, :, 1]), a[:, :, 2])
    sat = mx - mn
    white = (a[:, :, 0] > 168) & (a[:, :, 1] > 168) & (a[:, :, 2] > 160) & (sat < 40)
    col_ratio = white.mean(axis=0)
    xs = np.where(col_ratio > 0.72)[0]
    if len(xs) < 75:
        return []

    segs = np.split(xs, np.where(np.diff(xs) > 18)[0] + 1)
    seg = max(segs, key=len)
    if len(seg) < 75:
        return []
    x0, x1 = int(seg[0]) + 240, int(seg[-1]) + 240

    # 二次校验牌顶白底比例，排除非牌局白色背景（如大厅白云/人物白衣服）
    top_a = img[775:845, x0:x1].astype(np.int16)
    top_w = (top_a[:, :, 0] > 165) & (top_a[:, :, 1] > 165) & (top_a[:, :, 2] > 158)
    if float(top_w.mean()) < 0.42:
        return []

    # 单张手牌直接返回
    if x1 - x0 < 160:
        return [x0]

    # 竖向牌边投影（y=895..945）
    g = img[895:945, :, 1].astype(np.float32)
    d = np.abs(g[:, 1:] - g[:, :-1])
    frac = (d > 9.0).mean(axis=0)
    frac = np.maximum(np.maximum(frac, np.roll(frac, 1)), np.roll(frac, -1))

    # 仅在内部区域找牌边（最右牌的右半部有竹子/梅花装饰，留 75px 边距）
    cand = [
        x for x in range(x0 + 40, x1 - 75)
        if frac[x] >= 0.55 and frac[x] >= frac[x - 1] and frac[x] >= frac[x + 1]
    ]
    clusters = []
    for x in cand:
        if clusters and x - clusters[-1][-1] <= 8:
            clusters[-1].append(x)
        else:
            clusters.append([x])
    edges = [max(c, key=lambda xx: frac[xx]) for c in clusters]

    lefts = [x0]
    for e in edges:
        if e - lefts[-1] < 45:
            if len(lefts) > 1 and frac[e] > frac[lefts[-1]]:
                lefts[-1] = e
        else:
            lefts.append(e)

    # 步长规整：补漏边、检查最右牌是否超宽
    if len(lefts) >= 2:
        diffs = np.diff(lefts)
        valid_diffs = [float(dd) for dd in diffs if 55 <= dd <= 80]
        step = float(np.median(valid_diffs)) if valid_diffs else 70.0
        fixed = [lefts[0]]
        for nxt in lefts[1:]:
            gap = nxt - fixed[-1]
            if gap > step * 1.65:
                k = int(round(gap / step))
                for j in range(1, k):
                    fixed.append(int(round(fixed[-1] + gap / k)))
            fixed.append(nxt)
        while x1 - fixed[-1] > 185:
            fixed.append(int(round(fixed[-1] + step)))
        lefts = fixed
    elif x1 - x0 >= 165:
        n = int(round((x1 - x0 - 135) / 70.0)) + 1
        lefts = [int(round(x0 + i * 70.0)) for i in range(max(1, n))]

    return lefts


def detect_hand_detail(img, min_score=0.78, min_margin=0.05):
    """结构化手牌识别，返回 ranks/cards/slots/stable/uncertain。"""
    load()
    lefts = _find_hand_slots(img)
    if not lefts:
        return {'ranks': [], 'cards': [], 'slots': [], 'stable': True, 'uncertain': 0}

    G = img[:, :, 1]
    H, W = G.shape
    slots = []

    for idx, lx in enumerate(lefts):
        best = {}
        # 一次 2D 滑窗覆盖正常(768)、微抬起与选中抬起(745)
        y1, y2 = 732, 848
        x1, x2 = max(0, lx - 6), min(W, lx + 74)
        reg = G[y1:y2, x1:x2]
        for n, t in _tpl_crop_g.items():
            th, tw = t.shape
            if reg.shape[0] < th or reg.shape[1] < tw:
                continue
            mx = float(cv2.matchTemplate(reg, t, cv2.TM_CCOEFF_NORMED).max())
            k = n[1:]
            if mx > best.get(k, -1.0):
                best[k] = mx

        # 仅在最左 2 张或普通模板得分偏低时检查大小王
        if idx < 2 or max(best.values(), default=0.0) < 0.85:
            jy1, jy2 = 732, 955
            jx1, jx2 = max(0, lx - 4), min(W, lx + 64)
            jreg = G[jy1:jy2, jx1:jx2]
            for n, t in _joker_g.items():
                th, tw = t.shape
                if jreg.shape[0] < th or jreg.shape[1] < tw:
                    continue
                r = cv2.matchTemplate(jreg, t, cv2.TM_CCOEFF_NORMED)
                _, mx, _, loc = cv2.minMaxLoc(r)
                if mx > 0.72:
                    py, px = jy1 + loc[1], jx1 + loc[0]
                    jk = 'D' if _is_red_ink(img[py:py + th, px:px + tw]) else 'X'
                    if mx > best.get(jk, -1.0):
                        best[jk] = float(mx)

        if not best:
            slots.append({'x': lx, 'rank': '?', 'raw': '?', 'score': 0.0, 'margin': 0.0, 'ok': False})
            continue

        rk = sorted(best.items(), key=lambda kv: -kv[1])
        k1, s1 = rk[0]
        s2 = rk[1][1] if len(rk) > 1 else 0.0
        margin = s1 - s2
        ok = (s1 >= min_score) and (margin >= min_margin)
        slots.append({
            'x': lx, 'rank': k1 if ok else '?', 'raw': k1,
            'score': round(s1, 3), 'margin': round(margin, 3), 'ok': ok,
        })

    # 单槽位且未识别（如大厅白衣角色误触）视为无手牌
    if len(slots) == 1 and not slots[0]['ok']:
        return {'ranks': [], 'cards': [], 'slots': [], 'stable': True, 'uncertain': 0}

    uncertain = sum(1 for s in slots if not s['ok'])
    ranks = [s['rank'] for s in slots]
    cards = sorted(POINT[r] for r in ranks if r in POINT)
    return {
        'ranks': ranks,
        'cards': cards,
        'slots': slots,
        'stable': uncertain == 0,
        'uncertain': uncertain,
    }


def detect_hand(img, thr=0.78):
    """兼容旧接口：返回 [(x, name, score)]，从左到右。"""
    det = detect_hand_detail(img, min_score=thr)
    out = []
    for s in det['slots']:
        rk = s['rank']
        if rk == '?':
            out.append((s['x'], '??', s['score']))
        else:
            prefix = 'r' if rk == 'D' else 'b'
            out.append((s['x'], prefix + rk, s['score']))
    return out


# ── 出牌区识别（左 / 右 / 我三区独立）──────────────────────────

def _classify_play_slot(img, G, lx, ry, scale, joker_scale, min_score=0.74):
    tpls, jtpls = _get_scaled(scale, joker_scale)
    H, W = G.shape
    best = {}

    y1, y2 = max(0, ry - 4), min(H, ry + int(round(70 * scale)) + 10)
    x1, x2 = max(0, lx - 3), min(W, lx + int(round(62 * scale)) + 10)
    reg = G[y1:y2, x1:x2]
    for n, t in tpls.items():
        th, tw = t.shape
        if reg.shape[0] < th or reg.shape[1] < tw:
            continue
        mx = float(cv2.matchTemplate(reg, t, cv2.TM_CCOEFF_NORMED).max())
        k = n[1:]
        if mx > best.get(k, -1.0):
            best[k] = mx

    if jtpls and max(best.values(), default=0.0) < 0.86:
        jy1, jy2 = max(0, ry - 4), min(H, ry + int(round(165 * joker_scale)) + 14)
        jx1, jx2 = max(0, lx - 3), min(W, lx + int(round(56 * joker_scale)) + 12)
        jreg = G[jy1:jy2, jx1:jx2]
        for n, t in jtpls.items():
            th, tw = t.shape
            if jreg.shape[0] < th or jreg.shape[1] < tw:
                continue
            r = cv2.matchTemplate(jreg, t, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(r)
            if mx > 0.72:
                py, px = jy1 + loc[1], jx1 + loc[0]
                jk = 'D' if _is_red_ink(img[py:py + th, px:px + tw]) else 'X'
                if mx > best.get(jk, -1.0):
                    best[jk] = float(mx)

    if not best:
        return '?', 0.0, 0.0
    rk = sorted(best.items(), key=lambda kv: -kv[1])
    k1, s1 = rk[0]
    s2 = rk[1][1] if len(rk) > 1 else 0.0
    margin = s1 - s2
    ok = (s1 >= min_score) and (margin >= 0.04)
    return (k1 if ok else '?'), round(s1, 3), round(margin, 3)


def _detect_opp_side(img, G, white, side):
    """检测左家或右家出牌区（支持第 1 行 ≤8 张 + 第 2 行续牌）。"""
    bx1, bx2 = (442, 865) if side == 'left' else (850, 1274)
    sub = white[396:534, bx1:bx2].astype(np.uint8) * 255
    sub = cv2.morphologyEx(sub, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    sub = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n_cc, _, st, _ = cv2.connectedComponentsWithStats(sub, 8)

    box = None
    best_area = 0
    for i in range(1, n_cc):
        x, y, w, h, area = st[i]
        # 顺子特效可能遮挡下半截，上半截牌头高度仍 >= 52
        if area < 4000 or h < 52 or w < 75:
            continue
        ax, ay = bx1 + int(x), 396 + int(y)
        if abs(ay - 399) > 14:
            continue
        if side == 'left' and abs(ax - 452) > 22:
            continue
        if side == 'right' and abs((ax + int(w)) - 1264) > 22:
            continue
        if area > best_area:
            best_area = area
            box = (ax, ay, int(w), int(h))

    if box is None:
        return {'ranks': [], 'cards': [], 'slots': [], 'stable': True,
                'uncertain': 0, 'play_type': ''}

    ax, ay, w1, _ = box
    step = 42.5
    n1 = max(1, min(8, int(round((w1 - 91.0) / step)) + 1))

    slots = []
    for i in range(n1):
        lx = int(round(ax + i * step))
        rank, sc, mg = _classify_play_slot(img, G, lx, ay, scale=0.68, joker_scale=0.58)
        slots.append({'x': lx, 'y': ay, 'rank': rank, 'score': sc, 'margin': mg})

    # 第 1 行满 8 张时检查第 2 行（y=538..576 牌底无遮挡）
    if n1 == 8:
        rx_end = min(img.shape[1], ax + 395)
        sub2 = white[538:576, max(0, ax - 4):rx_end].astype(np.uint8) * 255
        sub2 = cv2.morphologyEx(sub2, cv2.MORPH_CLOSE, np.ones((11, 7), np.uint8))
        col_r = (sub2 > 0).mean(axis=0)
        xs2 = np.where(col_r > 0.55)[0]
        if len(xs2) >= 55:
            ax2 = max(0, ax - 4) + int(xs2[0])
            w2 = int(xs2[-1] - xs2[0]) + 1
            if abs(ax2 - ax) < 18:
                n2 = max(1, min(8, int(round((w2 - 91.0) / step)) + 1))
                ay2 = ay + 52  # 实测第 2 行顶缘 451
                for i in range(n2):
                    lx = int(round(ax2 + i * step))
                    rank, sc, mg = _classify_play_slot(img, G, lx, ay2, scale=0.68, joker_scale=0.58)
                    slots.append({'x': lx, 'y': ay2, 'rank': rank, 'score': sc, 'margin': mg})

    unc = sum(1 for s in slots if s['rank'] == '?')
    ranks = [s['rank'] for s in slots]
    cards = sorted(POINT[r] for r in ranks if r in POINT)
    ptype = classify_play_type(cards) if unc == 0 else '未确认'
    return {
        'ranks': ranks, 'cards': cards, 'slots': slots,
        'stable': unc == 0, 'uncertain': unc, 'play_type': ptype,
    }


def _detect_self_play(img, G):
    """检测我方打出的牌（位于中间偏下 y≈567..732，不与左右出牌区重叠）。"""
    bx1, bx2 = 440, 1270
    a = img[560:738, bx1:bx2].astype(np.int16)
    # 放宽饱和度以兼容王牌金色光效
    sub = ((a[:, :, 0] > 175) & (a[:, :, 1] > 170) & (a[:, :, 2] > 150)).astype(np.uint8) * 255
    sub = cv2.morphologyEx(sub, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    sub = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n_cc, _, st, _ = cv2.connectedComponentsWithStats(sub, 8)

    box = None
    best_area = 0
    for i in range(1, n_cc):
        x, y, w, h, area = st[i]
        if area < 6000 or h < 135 or w < 85:
            continue
        ax, ay = bx1 + int(x), 560 + int(y)
        if abs(ay - 571) > 15:
            continue
        if area > best_area:
            best_area = area
            box = (ax, ay, int(w), int(h))

    if box is None:
        return {'ranks': [], 'cards': [], 'slots': [], 'stable': True,
                'uncertain': 0, 'play_type': ''}

    ax, ay, w1, _ = box
    step = 48.0
    n1 = max(1, min(12, int(round((w1 - 107.0) / step)) + 1))
    slots = []
    for i in range(n1):
        lx = int(round(ax + i * step))
        rank, sc, mg = _classify_play_slot(img, G, lx, ay, scale=0.78, joker_scale=0.66)
        slots.append({'x': lx, 'y': ay, 'rank': rank, 'score': sc, 'margin': mg})

    unc = sum(1 for s in slots if s['rank'] == '?')
    ranks = [s['rank'] for s in slots]
    cards = sorted(POINT[r] for r in ranks if r in POINT)
    ptype = classify_play_type(cards) if unc == 0 else '未确认'
    return {
        'ranks': ranks, 'cards': cards, 'slots': slots,
        'stable': unc == 0, 'uncertain': unc, 'play_type': ptype,
    }


def detect_play_detail(img):
    """返回 {'left': {...}, 'right': {...}, 'self': {...}} 结构化出牌识别结果。"""
    load()
    G = img[:, :, 1]
    white = _white_mask(img)
    return {
        'left': _detect_opp_side(img, G, white, 'left'),
        'right': _detect_opp_side(img, G, white, 'right'),
        'self': _detect_self_play(img, G),
    }


def detect_play_area(img, thr=0.74):
    """兼容旧接口：返回 {'left': [(score, name, x, y)], 'right': [...]}。"""
    det = detect_play_detail(img)
    out = {}
    for side in ('left', 'right'):
        kept = []
        for s in det[side]['slots']:
            rk = s['rank']
            if rk != '?':
                prefix = 'r' if rk == 'D' else 'b'
                kept.append((s['score'], prefix + rk, s['x'], s['y']))
        out[side] = kept
    return out


# ── 完整斗地主合法牌型校验 ──────────────────────────────────────

def classify_play_type(cards):
    """判定 env 牌值列表是否为合法斗地主牌型，返回中文牌型名或 '非法'。"""
    if not cards:
        return ''
    n = len(cards)
    c = Counter(cards)
    vals = sorted(c.values(), reverse=True)
    uniq = sorted(c.keys())

    if n == 1:
        return '单张'
    if n == 2:
        if uniq == [20, 30]:
            return '王炸'
        if vals == [2]:
            return '对子'
        return '非法'
    if n == 3:
        return '三张' if vals == [3] else '非法'
    if n == 4:
        if vals == [4]:
            return '炸弹'
        if vals == [3, 1]:
            return '三带一'
        return '非法'
    if n == 5:
        if vals == [3, 2]:
            return '三带二'
    # 顺子 (>=5 张连续单牌，不能含 2/王)
    if n >= 5 and all(v == 1 for v in vals) and uniq[-1] <= 14:
        if uniq[-1] - uniq[0] == n - 1:
            return '顺子'
    # 连对 (>=3 对连续对子，不能含 2/王)
    if n >= 6 and n % 2 == 0 and all(v == 2 for v in vals) and uniq[-1] <= 14:
        if uniq[-1] - uniq[0] == n // 2 - 1:
            return '连对'
    # 四带二（带两单=6张，带两对=8张）
    if n == 6 and 4 in vals:
        return '四带二'
    if n == 8 and (vals == [4, 2, 2] or vals == [4, 4]):
        return '四带两对'
    # 飞机（>=2 组连续三张，不能含 2/王，可不带/带单/带对）
    triples = sorted(k for k, v in c.items() if v >= 3 and k <= 14)
    if len(triples) >= 2:
        # 枚举所有连续三张段
        for i in range(len(triples)):
            for j in range(i + 2, len(triples) + 1):
                seg = triples[i:j]
                if seg[-1] - seg[0] != len(seg) - 1:
                    continue
                k = len(seg)
                if n == 3 * k:
                    return '飞机'
                if n == 4 * k:
                    return '飞机带单'
                if n == 5 * k:
                    rem = Counter(cards)
                    for s in seg:
                        rem[s] -= 3
                    rem_counts = [v for v in rem.values() if v > 0]
                    if all(v % 2 == 0 for v in rem_counts) and sum(rem_counts) == 2 * k:
                        return '飞机带对'
    return '非法'


def is_valid_play(cards):
    """返回牌组是否为合法斗地主牌型。"""
    t = classify_play_type(cards)
    return bool(t) and t != '非法'


def infer_play_type(cards, width=0):
    """兼容旧接口：返回 (牌型名, 排序后的牌值列表)。"""
    s = sorted(cards)
    return (classify_play_type(s) or '未知', s)


# ── 工具函数与地主定位 ─────────────────────────────────────────

def to_env(found):
    """将 detect_hand 返回列表转为 (排序牌值list, 未识别list)。"""
    cards, unk = [], []
    for _, n, _ in found:
        k = n[1:]
        if k in POINT:
            cards.append(POINT[k])
        else:
            unk.append(n)
    cards.sort()
    return cards, unk


def detect_landlord_side(img):
    """检测红衣地主在哪一侧：'left'/'right'/'bottom'/None。
    注意：仅应在出牌阶段调用（叫牌阶段有普通角色可能穿红色衣服）。
    """
    a = img.astype(np.int16)
    r, g, b = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    red = (r > 150) & (g < 85) & (b < 85) & ((r - g) > 75)
    h, w = img.shape[:2]

    def region(y1, y2, x1, x2):
        return int(red[y1:y2, x1:min(x2, w)].sum())

    # 精确收紧到三个角色的站位区域，避开桌面特效
    left = region(360, 620, 270, 455)
    right = region(360, 620, 1265, 1450)
    bottom = region(660, h - 40, 130, 385)
    mx = max(left, right, bottom)
    if mx < 1200:
        return None
    if left == mx:
        return 'left'
    if right == mx:
        return 'right'
    return 'bottom'


def my_seat(img):
    side = detect_landlord_side(img)
    return {
        'left': 'landlord_down',
        'right': 'landlord_up',
        'bottom': 'landlord',
    }.get(side)


# ── 顶部 3 张底牌识别 ──────────────────────────────────────────

def detect_landlord_cards(img, min_score=0.72):
    """识别顶部中央 3 张地主底牌的点数与打出状态。
    返回 list[{'rank': str, 'card': int|None, 'played': bool, 'score': float}]，
    若当前画面无底牌栏则返回 []。
    """
    load()
    # 先快速确认存在 3 张底牌栏
    if float(img[62:120, 535:595].mean()) > 135.0:
        return []
    cp = img[62:120, 615:775]
    br = float((cp.mean(axis=2) > 115).mean())
    if not (0.36 <= br <= 0.80):
        return []

    tpls, _ = _get_scaled(0.40, None)
    G = img[:, :, 1]
    out = []
    for cx in (622, 678, 734):
        best = {}
        # 1) 普通点数匹配 (y=62..102)
        reg = G[62:102, cx - 4:cx + 40]
        for n, t in tpls.items():
            th, tw = t.shape
            if reg.shape[0] < th or reg.shape[1] < tw:
                continue
            mx = float(cv2.matchTemplate(reg, t, cv2.TM_CCOEFF_NORMED).max())
            k = n[1:]
            if mx > best.get(k, -1.0):
                best[k] = mx

        # 2) 底牌大小王匹配 (y=62..120) + 红色通道校验
        jreg = G[62:120, cx - 2:cx + 34]
        for n, t in _bot_joker_g.items():
            th, tw = t.shape
            if jreg.shape[0] < th or jreg.shape[1] < tw:
                continue
            r = cv2.matchTemplate(jreg, t, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(r)
            if mx > 0.72:
                py, px = 62 + loc[1], (cx - 2) + loc[0]
                jk = 'D' if _is_red_ink(img[py:py + th, px:px + tw]) else 'X'
                if mx > best.get(jk, -1.0):
                    best[jk] = float(mx)

        # 通过底牌右下角纸底亮度判断是否已被地主打出（亮牌~215，已出暗牌~148）
        paper_br = float(img[86:114, cx + 16:cx + 36].mean())
        played = paper_br < 180.0

        if not best:
            out.append({'rank': '?', 'card': None, 'played': played, 'score': 0.0})
            continue
        rk = sorted(best.items(), key=lambda kv: -kv[1])
        k1, s1 = rk[0]
        if s1 >= min_score:
            out.append({'rank': k1, 'card': POINT[k1], 'played': played, 'score': round(s1, 3)})
        else:
            out.append({'rank': '?', 'card': None, 'played': played, 'score': round(s1, 3)})
    return out
