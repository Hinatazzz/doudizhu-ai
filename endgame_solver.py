# -*- coding: utf-8 -*-
"""
轻量级斗地主残局 Alpha-Beta 精确求解器：
- 100% 复用 DouZero 原生 MovesGener / move_detector / move_selector 生成合法着法
- 农民双人同盟博弈（任一农民走完即农民阵营胜，地主走完即地主胜）
- 置换表缓存 + 启发式着法排序（一手走完 > 多张牌型 > 大点 > 不出）+ 节点预算保护
"""
import os
import sys

HERE = os.path.dirname(sys.executable) if getattr(sys, 'frozen', False) else os.path.dirname(os.path.abspath(__file__))
if os.path.join(HERE, 'DouZero-main') not in sys.path:
    sys.path.insert(0, os.path.join(HERE, 'DouZero-main'))

from douzero.env import move_detector as md, move_selector as ms
from douzero.env.move_generator import MovesGener

NEXT_POS = {
    'landlord': 'landlord_down',
    'landlord_down': 'landlord_up',
    'landlord_up': 'landlord',
}


def _same_team(p1, p2):
    if p1 == p2:
        return True
    return (p1 != 'landlord') and (p2 != 'landlord')


def gen_legal_actions(hand_list, rival_move):
    """与 DouZero GameEnv.get_legal_card_play_actions 完全一致的合法动作生成。"""
    mg = MovesGener(hand_list)
    if not rival_move:
        moves = mg.gen_moves()
        for m in moves:
            m.sort()
        return moves

    rm = list(rival_move)
    rtype = md.get_move_type(rm)
    rmt = rtype['type']
    rml = rtype.get('len', 1)
    moves = []

    if rmt == md.TYPE_1_SINGLE:
        moves = ms.filter_type_1_single(mg.gen_type_1_single(), rm)
    elif rmt == md.TYPE_2_PAIR:
        moves = ms.filter_type_2_pair(mg.gen_type_2_pair(), rm)
    elif rmt == md.TYPE_3_TRIPLE:
        moves = ms.filter_type_3_triple(mg.gen_type_3_triple(), rm)
    elif rmt == md.TYPE_4_BOMB:
        moves = ms.filter_type_4_bomb(mg.gen_type_4_bomb() + mg.gen_type_5_king_bomb(), rm)
    elif rmt == md.TYPE_5_KING_BOMB:
        moves = []
    elif rmt == md.TYPE_6_3_1:
        moves = ms.filter_type_6_3_1(mg.gen_type_6_3_1(), rm)
    elif rmt == md.TYPE_7_3_2:
        moves = ms.filter_type_7_3_2(mg.gen_type_7_3_2(), rm)
    elif rmt == md.TYPE_8_SERIAL_SINGLE:
        moves = ms.filter_type_8_serial_single(mg.gen_type_8_serial_single(repeat_num=rml), rm)
    elif rmt == md.TYPE_9_SERIAL_PAIR:
        moves = ms.filter_type_9_serial_pair(mg.gen_type_9_serial_pair(repeat_num=rml), rm)
    elif rmt == md.TYPE_10_SERIAL_TRIPLE:
        moves = ms.filter_type_10_serial_triple(mg.gen_type_10_serial_triple(repeat_num=rml), rm)
    elif rmt == md.TYPE_11_SERIAL_3_1:
        moves = ms.filter_type_11_serial_3_1(mg.gen_type_11_serial_3_1(repeat_num=rml), rm)
    elif rmt == md.TYPE_12_SERIAL_3_2:
        moves = ms.filter_type_12_serial_3_2(mg.gen_type_12_serial_3_2(repeat_num=rml), rm)
    elif rmt == md.TYPE_13_4_2:
        moves = ms.filter_type_13_4_2(mg.gen_type_13_4_2(), rm)
    elif rmt == md.TYPE_14_4_22:
        moves = ms.filter_type_14_4_22(mg.gen_type_14_4_22(), rm)

    if rmt not in (md.TYPE_0_PASS, md.TYPE_4_BOMB, md.TYPE_5_KING_BOMB):
        moves = moves + mg.gen_type_4_bomb() + mg.gen_type_5_king_bomb()

    moves = moves + [[]]
    for m in moves:
        m.sort()
    return moves


def _remove_cards(hand_tuple, action):
    if not action:
        return hand_tuple
    rem = list(hand_tuple)
    for c in action:
        rem.remove(c)
    return tuple(rem)


class _BudgetExceeded(Exception):
    pass


def solve_endgame_root(hands_dict, root_pos, rival_move=None, last_pid=None, max_nodes=3200):
    """在确定牌面下求解 root_pos 的所有合法着法是否必胜。

    参数:
        hands_dict: {'landlord': [...], 'landlord_down': [...], 'landlord_up': [...]}
        root_pos: 当前行动方位置名
        rival_move: 当前需压牌 list 或 None/[]（首出）
        last_pid: 打出 rival_move 的位置名
        max_nodes: 最大节点预算，超时安全退出返回 None

    返回:
        dict {tuple(action): +1(必胜) / -1(必败)}，若超出预算未完成则返回 None。
    """
    init_hands = {
        p: tuple(sorted(hands_dict[p]))
        for p in ('landlord', 'landlord_down', 'landlord_up')
    }
    rm_init = tuple(sorted(rival_move)) if rival_move else ()
    lp_init = last_pid if (rm_init and last_pid) else root_pos

    tt = {}
    nodes = [0]

    def search(h_ll, h_dn, h_up, turn, rm, lp):
        nodes[0] += 1
        if nodes[0] > max_nodes:
            raise _BudgetExceeded()

        if turn == lp:
            rm = ()

        key = (h_ll, h_dn, h_up, turn, rm, lp)
        cached = tt.get(key)
        if cached is not None:
            return cached

        cur_hand = h_ll if turn == 'landlord' else (h_dn if turn == 'landlord_down' else h_up)
        actions = gen_legal_actions(list(cur_hand), rm)

        # 启发式排序：能一手走完直接赢！否则多牌优先、大牌优先、pass 最后
        cur_len = len(cur_hand)
        for a in actions:
            if len(a) == cur_len and cur_len > 0:
                tt[key] = 1
                return 1

        actions.sort(key=lambda a: (0 if not a else 1, len(a), max(a) if a else 0), reverse=True)

        nxt = NEXT_POS[turn]
        same_next = _same_team(turn, nxt)

        best_val = -1
        for a in actions:
            if a:
                nh = _remove_cards(cur_hand, a)
                if not nh:
                    tt[key] = 1
                    return 1
                n_rm = tuple(a)
                n_lp = turn
            else:
                nh = cur_hand
                n_rm = rm
                n_lp = lp

            if turn == 'landlord':
                child = search(nh, h_dn, h_up, nxt, n_rm, n_lp)
            elif turn == 'landlord_down':
                child = search(h_ll, nh, h_up, nxt, n_rm, n_lp)
            else:
                child = search(h_ll, h_dn, nh, nxt, n_rm, n_lp)

            # 从当前行动方视角评估子状态结果
            val = child if same_next else -child
            if val == 1:
                tt[key] = 1
                return 1
            if val > best_val:
                best_val = val

        tt[key] = best_val
        return best_val

    cur_hand = init_hands[root_pos]
    root_actions = gen_legal_actions(list(cur_hand), rm_init)
    if len(root_actions) <= 1:
        return None

    # 优先测看起来最强的动作
    ordered_root = sorted(
        root_actions,
        key=lambda a: (1 if len(a) == len(cur_hand) else 0, len(a), max(a) if a else 0),
        reverse=True,
    )
    nxt = NEXT_POS[root_pos]
    same_next = _same_team(root_pos, nxt)
    outcomes = {}

    try:
        for a in ordered_root:
            at = tuple(a)
            if a:
                nh = _remove_cards(cur_hand, a)
                if not nh:
                    outcomes[at] = 1
                    continue
                n_rm, n_lp = at, root_pos
            else:
                nh = cur_hand
                n_rm, n_lp = rm_init, lp_init

            h_ll, h_dn, h_up = init_hands['landlord'], init_hands['landlord_down'], init_hands['landlord_up']
            if root_pos == 'landlord':
                child = search(nh, h_dn, h_up, nxt, n_rm, n_lp)
            elif root_pos == 'landlord_down':
                child = search(h_ll, nh, h_up, nxt, n_rm, n_lp)
            else:
                child = search(h_ll, h_dn, nh, nxt, n_rm, n_lp)

            outcomes[at] = child if same_next else -child
    except _BudgetExceeded:
        # 若预算耗尽但已找到至少一个确定必胜解，仍可保留该必胜发现！
        if any(v == 1 for v in outcomes.values()):
            return outcomes
        return None

    return outcomes
