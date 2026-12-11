# -*- coding: utf-8 -*-
"""
实战出牌建议模块（WP/ADP 双模型融合 + 蒙特卡洛采样 + 残局 Alpha-Beta 求解版）：
- 支持 strategy='wp'(稳健保胜) / 'adp'(激进冲分) / 'blend'(胜率接近时按ADP冲分优选)
- 支持注入顶栏记牌器反推的半局未知已出牌 (unseen_played) 与未打出明牌底牌 (three_landlord_cards)
- 三家均剩少量牌时自动启动 Alpha-Beta 精确残局搜索，标出必胜着法
"""
import os
import random
import sys
from collections import Counter

os.environ.setdefault('GIT_PYTHON_REFRESH', 'quiet')

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass
import numpy as np
from PIL import Image

HERE = os.path.dirname(sys.executable) if getattr(sys, 'frozen', False) else os.path.dirname(os.path.abspath(__file__))
if os.path.join(HERE, 'DouZero-main') not in sys.path:
    sys.path.insert(0, os.path.join(HERE, 'DouZero-main'))

from vision import detect_hand, to_env
from assist_agent import ExternalAgent, WinRateAgent, cards_to_str
from endgame_solver import solve_endgame_root
from douzero.env.game import GameEnv, bombs as DOUZERO_BOMBS

ALL = []
for _i in range(3, 15):
    ALL += [_i] * 4
ALL += [17] * 4 + [20, 30]

WP_DIR = os.path.join(HERE, 'DouZero-main', 'baselines', 'douzero_WP')
ADP_DIR = os.path.join(HERE, 'DouZero-main', 'baselines', 'douzero_ADP')
POS = {'landlord': 'landlord', 'up': 'landlord_up', 'down': 'landlord_down'}
MAX_CARDS = {'landlord': 20, 'landlord_up': 17, 'landlord_down': 17}

RELATIVE_TO_POS = {
    'landlord':      {'up': 'landlord_up',   'down': 'landlord_down'},
    'landlord_down': {'up': 'landlord',      'down': 'landlord_up'},
    'landlord_up':   {'up': 'landlord_down', 'down': 'landlord'},
}

_AGENT_CACHE = {}


def _get_agent(pos, mode='wp'):
    key = (pos, mode)
    if key not in _AGENT_CACHE:
        base = WP_DIR if mode == 'wp' else ADP_DIR
        _AGENT_CACHE[key] = WinRateAgent(pos, os.path.join(base, pos + '.ckpt'), mode)
    return _AGENT_CACHE[key]


def _resolve_last_pid(me, last_pos=None, last_from='up'):
    if last_pos in ('landlord', 'landlord_up', 'landlord_down'):
        return last_pos
    rel = 'up' if last_from in ('up', 'left') else 'down'
    return RELATIVE_TO_POS[me][rel]


def _build_infoset(me, my_clean, others, p0_cards, p1_cards, played_map,
                   seq, bomb_num, last_move, last_pid, three_landlord_cards=None):
    data = {
        me: list(my_clean),
        others[0]: sorted(p0_cards),
        others[1]: sorted(p1_cards),
        'three_landlord_cards': list(three_landlord_cards) if three_landlord_cards else [],
    }
    players = {p: ExternalAgent() for p in ('landlord', 'landlord_up', 'landlord_down')}
    env = GameEnv(players)
    env.card_play_init(data)
    env.acting_player_position = me
    env.played_cards = {p: list(played_map[p]) for p in ('landlord', 'landlord_up', 'landlord_down')}
    env.bomb_num = bomb_num
    env.card_play_action_seq = [list(m) for m in seq]
    env.last_pid = last_pid
    if last_move:
        env.last_move_dict[last_pid] = list(last_move)
    return env.get_infoset()


def suggest_detail(my_cards, seat='landlord', last_move=None, last_from='up',
                   last_pos=None, played_cards=None, unseen_played=None,
                   history_seq=None, num_cards_left=None,
                   three_landlord_cards=None, strategy='wp', mc_samples=6):
    """增强版出牌建议，额外返回 endgame_solved / strategy 等元数据字典。"""
    me = seat if seat in ('landlord', 'landlord_up', 'landlord_down') else POS.get(seat, 'landlord')
    my_clean = sorted(my_cards)[:MAX_CARDS[me]]

    rem = Counter(ALL)
    for c in my_clean:
        if rem[c] > 0:
            rem[c] -= 1

    played_map = {'landlord': [], 'landlord_up': [], 'landlord_down': []}
    if played_cards:
        for p in ('landlord', 'landlord_up', 'landlord_down'):
            for c in played_cards.get(p, []):
                played_map[p].append(c)
                if rem[c] > 0:
                    rem[c] -= 1

    # 扣减顶栏记牌器反推的半局未知已出牌（避免半局打开时残牌池混入已打掉的大牌）
    if unseen_played:
        for c in unseen_played:
            if rem[c] > 0:
                rem[c] -= 1

    rem_list = [c for c, n in rem.items() for _ in range(n)]
    others = [p for p in ('landlord', 'landlord_up', 'landlord_down') if p != me]

    counts = {}
    for p in others:
        if num_cards_left and num_cards_left.get(p) is not None:
            counts[p] = max(1, min(MAX_CARDS[p], int(num_cards_left[p])))
        else:
            counts[p] = MAX_CARDS[p]

    need = sum(counts.values())
    if need > len(rem_list) and need > 0:
        avail = len(rem_list)
        c0 = max(0, min(counts[others[0]], int(round(avail * counts[others[0]] / need))))
        c1 = max(0, min(counts[others[1]], avail - c0))
        counts[others[0]], counts[others[1]] = c0, c1
        need = c0 + c1

    seq = []
    bomb_num = 0
    if history_seq:
        for mv in history_seq:
            smv = sorted(mv) if mv else []
            seq.append(smv)
            if smv in DOUZERO_BOMBS:
                bomb_num += 1

    lm = sorted(last_move) if last_move else None
    if lm:
        if not seq or seq[-1] != lm:
            seq.append(lm)
        last_pid = _resolve_last_pid(me, last_pos=last_pos, last_from=last_from)
    else:
        if seq and (len(seq) < 2 or seq[-1] != [] or seq[-2] != []):
            seq.extend([[], []])
        last_pid = me

    wp_agent = _get_agent(me, 'wp')
    adp_agent = _get_agent(me, 'adp') if strategy in ('adp', 'blend') else None

    ll_known = []
    if me != 'landlord' and three_landlord_cards:
        tmp_rem = Counter(rem_list)
        for c in three_landlord_cards:
            if tmp_rem[c] > 0:
                ll_known.append(c)
                tmp_rem[c] -= 1
        pool_base = [c for c, n in tmp_rem.items() for _ in range(n)]
    else:
        pool_base = list(rem_list)

    ll_known_for_env = list(three_landlord_cards[:3]) if three_landlord_cards else []

    k_runs = mc_samples if len(rem_list) > need else 1
    rng = random.Random(hash((
        tuple(my_clean), me, tuple(lm or ()),
        counts[others[0]], counts[others[1]], len(rem_list), tuple(ll_known),
    )))

    wp_sum = None
    adp_sum = None
    legal = None
    sampled_hands = []

    for _ in range(k_runs):
        pool = list(pool_base)
        rng.shuffle(pool)
        alloc = {}
        cursor = 0
        for p in others:
            fixed = list(ll_known) if p == 'landlord' else []
            take = max(0, counts[p] - len(fixed))
            alloc[p] = fixed[:counts[p]] + pool[cursor:cursor + take]
            cursor += take
        sampled_hands.append({me: list(my_clean), others[0]: alloc[others[0]], others[1]: alloc[others[1]]})

        iso = _build_infoset(
            me, my_clean, others, alloc[others[0]], alloc[others[1]],
            played_map, seq, bomb_num, lm, last_pid,
            three_landlord_cards=ll_known_for_env,
        )
        legal = iso.legal_actions
        w_vals = wp_agent.raw_values(iso)
        wp_sum = w_vals if wp_sum is None else (wp_sum + w_vals)
        if adp_agent is not None:
            a_vals = adp_agent.raw_values(iso)
            adp_sum = a_vals if adp_sum is None else (adp_sum + a_vals)

    wp_mean = wp_sum / float(k_runs)
    wp_wrs = np.array([wp_agent.to_win_rate(v) for v in wp_mean])
    adp_mean = (adp_sum / float(k_runs)) if adp_sum is not None else None

    # ── 残局精确求解器（三家均 <=6 张且外部总牌 <=10 张）──────────
    endgame_win = False
    eg_win_rates = None
    if (len(legal) >= 2 and len(my_clean) <= 6 and
            counts[others[0]] <= 6 and counts[others[1]] <= 6 and
            (counts[others[0]] + counts[others[1]]) <= 10):
        eg_runs = min(len(sampled_hands), 4)
        win_cnt = Counter()
        solved_runs = 0
        bud = 3200 if eg_runs == 1 else 1400
        for sh in sampled_hands[:eg_runs]:
            if not sh[others[0]] or not sh[others[1]]:
                continue
            res = solve_endgame_root(sh, me, rival_move=lm, last_pid=last_pid, max_nodes=bud)
            if res:
                solved_runs += 1
                for at, val in res.items():
                    if val == 1:
                        win_cnt[at] += 1
        if solved_runs > 0:
            eg_win_rates = np.array([win_cnt[tuple(a)] / float(solved_runs) for a in legal])
            if eg_win_rates.max() >= 1.0 - 1e-6:
                endgame_win = True

    # ── 综合排序选优 ──────────────────────────────────────────────
    if endgame_win and eg_win_rates is not None:
        # 仅当残局求解出 100% 必胜着法时置顶；其余动作仍按当前策略排序
        is_sure_win = (eg_win_rates >= 1.0 - 1e-6).astype(float)
        sec = adp_mean if (strategy == 'adp' and adp_mean is not None) else wp_mean
        score_key = is_sure_win * 1000.0 + sec
        order = np.argsort(-score_key)
    elif strategy == 'adp' and adp_mean is not None:
        order = np.argsort(-adp_mean)
    elif strategy == 'blend' and adp_mean is not None:
        max_wr = float(wp_wrs.max())
        # 在胜率差距 <= 3.5% 的第一梯队中用 ADP 挑净得分最高的动作
        near = (max_wr - wp_wrs) <= 0.035
        score_key = np.where(near, 100.0 + adp_mean, wp_wrs)
        order = np.argsort(-score_key)
    else:
        # 默认 wp 模式：严格按实时胜率(wp_mean)从高到低排序，保证弹出胜率最高着法
        order = np.argsort(-wp_mean)

    best = legal[order[0]]
    wr = float(0.99 if (endgame_win and eg_win_rates is not None and eg_win_rates[order[0]] >= 1.0 - 1e-6) else wp_wrs[order[0]])
    top3 = []
    for i in order[:3]:
        w_i = 0.99 if (endgame_win and eg_win_rates is not None and eg_win_rates[i] >= 1.0 - 1e-6) else float(wp_wrs[i])
        top3.append((legal[i], w_i))

    return {
        'seat': me,
        'best': best,
        'win_rate': wr,
        'top3': top3,
        'legal_actions': legal,
        'endgame_win': endgame_win,
        'strategy': strategy,
    }


def suggest(my_cards, seat='landlord', last_move=None, last_from='up',
            last_pos=None, played_cards=None, history_seq=None,
            num_cards_left=None, three_landlord_cards=None,
            unseen_played=None, strategy='wp', mc_samples=6):
    """兼容原有 5 元组返回签名: (me, best, wr, top3, legal_actions)。"""
    d = suggest_detail(
        my_cards, seat=seat, last_move=last_move, last_from=last_from,
        last_pos=last_pos, played_cards=played_cards, unseen_played=unseen_played,
        history_seq=history_seq, num_cards_left=num_cards_left,
        three_landlord_cards=three_landlord_cards, strategy=strategy,
        mc_samples=mc_samples,
    )
    return d['seat'], d['best'], d['win_rate'], d['top3'], d['legal_actions']


if __name__ == '__main__':
    SHOTS = os.path.join(HERE, 'shots_live')
    img = np.array(Image.open(os.path.join(SHOTS, 'shot_082_024504.jpg')).convert('RGB'))
    found = detect_hand(img)
    my, _ = to_env(found)
    print('手牌 %d 张: %s' % (len(my), cards_to_str(my)))
    for strat in ('wp', 'blend', 'adp'):
        me, best, wr, top3, _ = suggest(my, seat='landlord', strategy=strat)
        print(f'[{strat.upper()}] 推荐: {cards_to_str(best)}  胜率 {wr*100:.1f}%')
