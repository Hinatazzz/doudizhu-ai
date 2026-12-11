# -*- coding: utf-8 -*-
"""
整局斗地主状态机（GameTracker）：
- 整合 vision.py（手牌/三区出牌）与 table_state.py（阶段/闹钟轮次/按钮/气泡/翻页张数）
- 叫分阶段：记录各家叫分与当前最高叫分（气泡 + 按钮亮灰双重校验）
- 出牌阶段：
  * 开局锁定地主座位（免疫顺子/炸弹骑摩托特效导致人物离屏）
  * 跟踪整局出牌历史、各家已出牌与剩余张数
  * 交叉校验：出牌张数 vs 翻页牌剩余张数差 + 合法斗地主牌型校验
  * 手牌防抖与自动新局分割
  * 精确映射 DouZero 座位与当前需压牌（last_move / last_pos）
"""
from collections import Counter

from vision import (
    detect_hand_detail, detect_play_detail, detect_landlord_cards,
    align_image_y, is_valid_play, classify_play_type,
    POINT, DISPLAY_RANK, INV_POINT,
)
from table_state import analyze_table, REC_ORDER, REC_RANK_IDX

ALL_DECK = Counter({c: 4 for c in range(3, 15)} | {17: 4, 20: 1, 30: 1})

# 桌面逆时针出牌顺序：我(self) -> 右家(right) -> 左家(left) -> 我(self)
TURN_ORDER = ('self', 'right', 'left')


def side_to_douzero_pos(side, landlord_side):
    """把桌面视角 ('self'/'left'/'right') 精确映射为 DouZero 位置名。
    DouZero 顺序: landlord -> landlord_down -> landlord_up -> landlord
    桌面逆时针:   self -> right -> left -> self
    """
    if landlord_side == 'bottom':
        mapping = {'self': 'landlord', 'right': 'landlord_down', 'left': 'landlord_up'}
    elif landlord_side == 'left':
        mapping = {'left': 'landlord', 'self': 'landlord_down', 'right': 'landlord_up'}
    elif landlord_side == 'right':
        mapping = {'right': 'landlord', 'left': 'landlord_down', 'self': 'landlord_up'}
    else:
        return None
    return mapping.get(side)


class GameTracker:
    """跨帧状态机：每次传入一帧 1710x1071 RGB 图像，输出完整、去抖后的局面快照。"""

    def __init__(self):
        self.game_id = 0
        self._idle_streak = 0
        self.reset()

    def reset(self):
        self.game_id += 1
        self.phase = 'idle'
        self.landlord_side = None        # 锁定后的地主位置: 'left'/'right'/'bottom'
        self._ll_votes = Counter()       # 开局地主投票防抖

        # 叫分状态
        self.bids = {}                   # {'left':0/1/2/3, 'right':..., 'self':...}
        self.max_bid = 0

        # 手牌与各家状态
        self.hand = []                   # 我方最新稳定手牌 (env int list)
        self.hand_ranks = []             # 我方最新稳定手牌字符列表
        self.rem = {'left': None, 'right': None, 'self': 0}

        # 出牌历史: [{'side': 'left'/'right'/'self', 'cards': [...], 'type': str, 'verified': bool}]
        self.history = []
        self.played_by = {'left': [], 'right': [], 'self': []}
        # 顶部 3 张底牌: [{'rank': str, 'card': int, 'played': bool}]
        self.landlord_cards = []
        # 顶栏自带记牌器校准上限: card_int -> exact_outside_max, 以及确定无炸标志
        self._rec_caps = {}
        self._joker_total_cap = None
        self.bomb_zero = False
        self.y_shift = 0

        # 上一帧观察到的桌面出牌（用于避免同一手牌被重复记录）
        self._visible_play = {'left': None, 'right': None, 'self': None}
        self._visible_pass = set()
        self._pending_warn = {}          # side -> 警告文案
        self._last_turn = None

    def _check_new_game(self, phase, hand_detail, table):
        """判断是否进入新的一局。"""
        if phase == 'idle':
            self._idle_streak += 1
            if self._idle_streak >= 2 and (
                self.hand or self.landlord_side is not None or self.history or self.bids
            ):
                self.reset()
            return
        self._idle_streak = 0

        # 从出牌回到叫牌 -> 新局
        if self.phase == 'play' and phase == 'bid':
            self.reset()
            return

        # 叫牌阶段内若牌面完全换了一副（例如流局重发）-> 新局
        if self.phase == 'bid' and phase == 'bid' and hand_detail['stable'] and self.hand:
            if len(hand_detail['cards']) >= 15 and len(self.hand) >= 15:
                overlap = sum((Counter(hand_detail['cards']) & Counter(self.hand)).values())
                if overlap < 10:
                    self.reset()
                    return

        # 出牌阶段手牌张数突然暴增，或对手剩余张数从低位大幅反弹 -> 新局
        if self.phase == 'play' and phase == 'play':
            if hand_detail['stable'] and self.hand and len(hand_detail['cards']) >= len(self.hand) + 4:
                self.reset()
                return
            for side, rk in (('left', 'rem_left'), ('right', 'rem_right')):
                if self.rem[side] is not None and table[rk] is not None and table[rk] >= self.rem[side] + 6:
                    self.reset()
                    return

    def _update_landlord(self, table, hand_detail):
        """开局锁定地主，免疫后续出牌特效人物位移。"""
        if self.landlord_side is not None:
            return
        cand = table['landlord']
        if cand is not None:
            self._ll_votes[cand] += 1
            # 结合剩余张数做快速确认（开局地主 20 张、农民 17 张）
            fast_ok = False
            if cand == 'bottom' and hand_detail['stable'] and len(hand_detail['cards']) > 17:
                fast_ok = True
            elif cand == 'left' and table['rem_left'] is not None and table['rem_left'] > 17:
                fast_ok = True
            elif cand == 'right' and table['rem_right'] is not None and table['rem_right'] > 17:
                fast_ok = True
            if fast_ok or self._ll_votes[cand] >= 2:
                self.landlord_side = cand
        # 如果还没锁但只有 1 票且已有明确候选，也允许返回临时值（在快照里提供）

    def _effective_landlord(self, table):
        if self.landlord_side is not None:
            return self.landlord_side
        if self._ll_votes:
            return self._ll_votes.most_common(1)[0][0]
        return table['landlord']

    def _record_play(self, side, cards, verified=True):
        """将确认的一手牌写入历史（防连续重复）。"""
        sc = sorted(cards)
        ptype = classify_play_type(sc)
        self.history.append({
            'side': side,
            'cards': sc,
            'type': ptype,
            'verified': verified,
        })
        self.played_by[side].extend(sc)
        self._pending_warn.pop(side, None)

    def _record_pass(self, side):
        if self.history and self.history[-1]['side'] == side and self.history[-1]['cards'] == []:
            return
        self.history.append({'side': side, 'cards': [], 'type': '不出', 'verified': True})

    def _update_play_phase(self, hand_detail, play_detail, table):
        """处理出牌阶段的增量事件与交叉校验。"""
        self._update_landlord(table, hand_detail)

        # 1) 更新我方手牌（利用手牌减少量精确捕获我方出牌）
        prev_hand = list(self.hand)
        hand_warning = ''
        if hand_detail['stable'] and hand_detail['cards']:
            curr_hand = list(hand_detail['cards'])
            if prev_hand:
                ca, cb = Counter(prev_hand), Counter(curr_hand)
                # 正常出牌时 curr_hand 应是 prev_hand 的真子集
                if not (cb - ca) and len(curr_hand) < len(prev_hand):
                    diff = ca - cb
                    played = sorted(c for c, cnt in diff.items() for _ in range(cnt))
                    if is_valid_play(played):
                        # 避免与桌面 self_play 重复记账
                        if self._visible_play['self'] != played:
                            self._record_play('self', played, verified=True)
                            self._visible_play['self'] = played
                # 更新稳定手牌
                self.hand = curr_hand
                self.hand_ranks = list(hand_detail['ranks'])
            else:
                self.hand = curr_hand
                self.hand_ranks = list(hand_detail['ranks'])
            self.rem['self'] = len(self.hand)
        elif not hand_detail['stable']:
            hand_warning = f"手牌含 {hand_detail['uncertain']} 张未确认(动画/遮挡)"

        # 我方出牌区消失时清空防重缓存
        if not play_detail['self']['ranks'] and not prev_hand:
            self._visible_play['self'] = None
        elif not play_detail['self']['ranks']:
            self._visible_play['self'] = None

        # 2) 处理左/右对手出牌 + 翻页剩余张数交叉校验
        for side, rem_key in (('left', 'rem_left'), ('right', 'rem_right')):
            pd = play_detail[side]
            rem_now = table[rem_key]
            prev_rem = self.rem[side]

            if not pd['ranks']:
                # 该侧桌面无牌 -> 清除可见缓存，准备接收下一手
                self._visible_play[side] = None
                self._pending_warn.pop(side, None)
            else:
                cards = pd['cards']
                if not pd['stable']:
                    self._pending_warn[side] = f"{side}出牌动画/遮挡未确认"
                elif not is_valid_play(cards):
                    self._pending_warn[side] = f"{side}识别牌型异常({pd['ranks']})"
                else:
                    # 稳定且合法牌型：判断是否是一手新牌
                    is_new = (self._visible_play[side] != cards)
                    if is_new:
                        accept = True
                        verified = True
                        if prev_rem is not None and rem_now is not None:
                            delta = prev_rem - rem_now
                            if 0 < delta < len(cards):
                                # 识别出的张数 > 对手实际减少的张数：不可能，拒绝并等待下帧
                                accept = False
                                verified = False
                                self._pending_warn[side] = (
                                    f"{side}出牌张数({len(cards)})大于剩余差({delta})，待下帧核对"
                                )
                            elif delta > len(cards):
                                # 剩余差大于当前牌数（两帧间隔跳过了前一手），保留当前合法牌并标注未完全核对
                                verified = False
                        if accept:
                            self._record_play(side, cards, verified=verified)
                            self._visible_play[side] = list(cards)

            # 更新对手剩余张数（防单帧跳变：只在合理范围内更新）
            if rem_now is not None:
                if prev_rem is None or rem_now <= prev_rem:
                    self.rem[side] = rem_now

        # 3) 处理「不出」气泡
        curr_pass = set(table['pass_sides'])
        for side in curr_pass - self._visible_pass:
            self._record_pass(side)
        self._visible_pass = curr_pass
        self._last_turn = table['turn']
        return hand_warning

    def _update_landlord_cards(self, img):
        """追踪顶部 3 张底牌点数与已打出状态（开局锁定点数，持续更新亮/暗状态）。"""
        det = detect_landlord_cards(img)
        if len(det) != 3:
            return
        if not self.landlord_cards:
            # 仅当 3 张全部清晰识别时锁定点数
            if all(d['card'] is not None for d in det):
                self.landlord_cards = [dict(d) for d in det]
        else:
            # 保留已锁定的点数，实时刷新 played（亮/暗）状态
            for i in range(3):
                self.landlord_cards[i]['played'] = det[i]['played']
                # 如果此前某槽位未识别而现在识别出了，补全
                if self.landlord_cards[i]['card'] is None and det[i]['card'] is not None:
                    self.landlord_cards[i]['rank'] = det[i]['rank']
                    self.landlord_cards[i]['card'] = det[i]['card']

    def _apply_top_recorder(self, top_rec):
        """利用游戏顶栏自带 7 列记牌器实时校准外部剩余牌数（半局打开一帧自愈）。"""
        if not top_rec:
            return
        cols = top_rec['cols']
        self.bomb_zero = bool(top_rec['bomb_zero'])
        col_map = dict(cols)
        last_key = cols[-1][0]
        last_idx = REC_RANK_IDX[last_key]

        for rk in REC_ORDER[:last_idx + 1]:
            cnt = col_map.get(rk, 0)  # 被挤出前 6 列的更大点数外剩必为 0
            if rk == 'W':
                self._joker_total_cap = cnt
                if cnt == 0:
                    self._rec_caps[30] = 0
                    self._rec_caps[20] = 0
                elif cnt == 2:
                    self._rec_caps[30] = 1
                    self._rec_caps[20] = 1
            else:
                c_val = POINT[rk]
                # 外剩只会单调减少，取更紧的上界防单帧抖动
                prev = self._rec_caps.get(c_val, 4)
                self._rec_caps[c_val] = min(prev, cnt)

    def _compute_outside_and_alerts(self):
        """基于 54 张牌 - 我手牌 - 各家已出牌，叠加顶栏记牌器校准，计算全 15 牌外剩与预警。"""
        raw_out = Counter(ALL_DECK)
        for c in self.hand:
            if raw_out[c] > 0:
                raw_out[c] -= 1
        for side in ('left', 'right', 'self'):
            for c in self.played_by[side]:
                if raw_out[c] > 0:
                    raw_out[c] -= 1

        out = Counter(raw_out)
        # 叠加顶栏记牌器精确上限校准
        for c_val, cap in self._rec_caps.items():
            if out[c_val] > cap:
                out[c_val] = cap
        # 若顶栏显示王总剩 1 张，而 raw_out 里双王都在（半局刚开未知出了哪张王）
        if self._joker_total_cap == 1 and (out[30] + out[20]) > 1:
            # 暂将小王置 0、保留 1 张王计数（至少准确消除假王炸预警）
            out[20] = 0
            out[30] = 1

        # 反推半局启动前已打掉但状态机未亲眼看到的牌，供 AI 推理扣减未知牌池
        unseen_played = []
        for c_val, raw_cnt in raw_out.items():
            diff = raw_cnt - out[c_val]
            if diff > 0:
                unseen_played.extend([c_val] * diff)

        alerts = []
        # 对手报单 / 报双
        for side, cn in (('left', '左家'), ('right', '右家')):
            rv = self.rem.get(side)
            if rv == 1:
                alerts.append(f'{cn}报单!')
            elif rv == 2:
                alerts.append(f'{cn}报双!')

        # 顶栏第 7 列"炸=0"表示官方记牌器已确认外面零炸弹（含零王炸）！
        if self.bomb_zero:
            alerts.append('场外无炸')
        else:
            if out[30] >= 1 and out[20] >= 1 and self._joker_total_cap != 1:
                alerts.append('防王炸')
            bombs = [c for c in (17, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3) if out[c] == 4]
            if bombs:
                lbls = [DISPLAY_RANK.get(INV_POINT[c], str(c)) for c in bombs[:4]]
                tail = '…' if len(bombs) > 4 else ''
                alerts.append('防炸:' + '/'.join(lbls) + tail)
        return dict(out), unseen_played, alerts

    def _resolve_active_last_play(self, play_detail, table):
        """推断当前轮到我时需要压的牌 (last_move, last_side)。
        返回 (None, None) 表示我首出。
        """
        btns = table['self_buttons']
        # 铁证 1：轮到我时「不出」按钮是灰色的 -> 100% 是我首出！
        if btns.get('visible') and btns.get('is_lead'):
            return None, None

        pass_set = set(table['pass_sides'])
        # 铁证 2：直接看当前画面上对手留着的牌（按逆时针顺序：先看上家 left，若 left 不出则看下家 right）
        left_pd = play_detail['left']
        right_pd = play_detail['right']

        if left_pd['cards'] and left_pd['stable'] and is_valid_play(left_pd['cards']) and 'left' not in pass_set:
            return list(left_pd['cards']), 'left'
        if right_pd['cards'] and right_pd['stable'] and is_valid_play(right_pd['cards']) and 'right' not in pass_set:
            # 只有当左家没压住（不出或还没出）时，右家的牌才是当前场上最大牌
            if 'left' in pass_set or not left_pd['cards']:
                return list(right_pd['cards']), 'right'

        # 铁证 3：回退到状态机历史（最近连续两家都是「不出」则首出，否则取最近一手有效非空出牌）
        passes = 0
        for ev in reversed(self.history):
            if ev['cards']:
                if ev['side'] == 'self' or passes >= 2:
                    return None, None
                return list(ev['cards']), ev['side']
            passes += 1
        return None, None

    def update(self, img):
        """处理一帧 1710x1071 RGB 图像（含自动纵轴微对齐），返回完整局面字典。"""
        img, dy = align_image_y(img)
        self.y_shift = dy
        hd = detect_hand_detail(img)
        table = analyze_table(img, has_hand=bool(hd['ranks']))
        phase = table['phase']

        self._check_new_game(phase, hd, table)
        self.phase = phase

        hand_warning = ''
        play_detail = {'left': {'ranks': [], 'cards': [], 'stable': True, 'play_type': ''},
                       'right': {'ranks': [], 'cards': [], 'stable': True, 'play_type': ''},
                       'self': {'ranks': [], 'cards': [], 'stable': True, 'play_type': ''}}

        if phase == 'bid':
            if hd['stable'] and hd['cards']:
                self.hand = list(hd['cards'])
                self.hand_ranks = list(hd['ranks'])
                self.rem['self'] = len(self.hand)
            elif not hd['stable']:
                hand_warning = f"发牌/识别中({hd['uncertain']}张未确认)"
            # 合并各家叫分气泡
            for s, v in table['bids'].items():
                self.bids[s] = v
                if v > self.max_bid:
                    self.max_bid = v
            # 用按钮亮灰反推兜底最高叫分
            btn_mb = table['self_buttons'].get('btn_max_bid')
            if btn_mb is not None and btn_mb > self.max_bid:
                self.max_bid = btn_mb

        elif phase == 'play':
            play_detail = detect_play_detail(img)
            self._update_landlord_cards(img)
            self._apply_top_recorder(table.get('top_recorder'))
            hand_warning = self._update_play_phase(hd, play_detail, table)

        ll = self._effective_landlord(table) if phase == 'play' else None
        my_pos = side_to_douzero_pos('self', ll) if ll else None
        last_move, last_side = (
            self._resolve_active_last_play(play_detail, table) if phase == 'play' else (None, None)
        )
        last_pos = side_to_douzero_pos(last_side, ll) if (last_side and ll) else None
        outside_counts, unseen_played, alerts = (
            self._compute_outside_and_alerts() if phase in ('bid', 'play') else ({}, [], [])
        )
        unplayed_ll_cards = [
            d['card'] for d in self.landlord_cards if d.get('card') is not None and not d.get('played')
        ]

        warnings = [w for w in ([hand_warning] + list(self._pending_warn.values())) if w]

        return {
            'game_id': self.game_id,
            'phase': phase,
            'turn': table['turn'],
            'landlord_side': ll,
            'my_pos': my_pos,
            'hand': list(self.hand),
            'hand_ranks': list(self.hand_ranks),
            'hand_stable': hd['stable'],
            'play_detail': play_detail,
            'pass_sides': list(table['pass_sides']),
            'bids': dict(self.bids),
            'max_bid': self.max_bid,
            'rem': dict(self.rem),
            'self_buttons': table['self_buttons'],
            'last_move': last_move,
            'last_side': last_side,
            'last_pos': last_pos,
            'history': list(self.history),
            'recent_moves': list(self.history[-4:]),
            'played_by': {k: list(v) for k, v in self.played_by.items()},
            'unseen_played': unseen_played,
            'landlord_cards': [dict(d) for d in self.landlord_cards],
            'landlord_cards_unplayed': unplayed_ll_cards,
            'outside_counts': outside_counts,
            'bomb_zero': self.bomb_zero,
            'alerts': alerts,
            'y_shift': self.y_shift,
            'warnings': warnings,
        }
