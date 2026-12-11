# -*- coding: utf-8 -*-
"""
端到端：单帧截图 -> 手牌识别 -> 对手推算 -> DouZero 出建议。
限制：出牌历史未接入时按「轮到我首出」处理，建议偏保守。
"""
import glob
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'DouZero-main'))

from vision import detect_hand, to_env, POINT
from assist_agent import ExternalAgent, WinRateAgent, cards_to_str
from douzero.env.game import GameEnv

ALL_CARDS = []
for _i in range(3, 15):
    ALL_CARDS += [_i] * 4
ALL_CARDS += [17] * 4 + [20, 30]
assert len(ALL_CARDS) == 54

WP = os.path.join(HERE, 'DouZero-main', 'baselines', 'douzero_WP')


def full_deck():
    return list(ALL_CARDS)


def run_frame(img_path, seat_hint=None):
    img = np.array(Image.open(img_path).convert('RGB'))
    found = detect_hand(img)
    my, _unk = to_env(found)
    print('=' * 60)
    print('截图:', os.path.basename(img_path))
    print('识别手牌 %d 张:' % len(found))
    print('  ', ' '.join('%s' % n for _, n, _ in found))
    print('  env:', my)

    if not my:
        print('未识别到手牌，中止')
        return

    # 身份：>=18 张按地主，否则按上家农民（简化）
    me = seat_hint or ('landlord' if len(my) >= 18 else 'landlord_up')
    print('推断座位:', me, '(手牌 %d 张)' % len(my))

    rem = full_deck()
    for c in my:
        if c in rem:
            rem.remove(c)
    print('剩余未明牌 %d 张' % len(rem))

    # DouZero 硬约束：农民手牌不能超过 17 张（one-hot 数组长度固定 17）
    # 多出来的牌视为「已经打出」，丢弃不影响 AI 判断（它只用手牌并集）
    if me == 'landlord':
        up, down = rem[0:17], rem[17:34]
        data = {'landlord': my, 'landlord_up': up,
                'landlord_down': down, 'three_landlord_cards': []}
        dropped = max(0, len(rem) - 34)
    else:
        ll = rem[0:20]
        partner = rem[20:37]
        dropped = max(0, len(rem) - 37)
        if me == 'landlord_up':
            data = {'landlord': ll, 'landlord_up': my,
                    'landlord_down': partner, 'three_landlord_cards': []}
        else:
            data = {'landlord': ll, 'landlord_up': partner,
                    'landlord_down': my, 'three_landlord_cards': []}
    print('上家 %d 张 / 下家 %d 张 / 视为已出 %d 张' % (
        len(data['landlord_up']), len(data['landlord_down']), dropped))

    players = {p: ExternalAgent() for p in ('landlord', 'landlord_up', 'landlord_down')}
    env = GameEnv(players)
    env.card_play_init(data)
    env.acting_player_position = me
    env.game_infoset = env.get_infoset()

    agent = WinRateAgent(me, os.path.join(WP, me + '.ckpt'), 'wp')
    best, wr, top3, _ = agent.evaluate(env.game_infoset)

    print('-' * 60)
    print('轮到【%s】出牌，合法着法 %d 种' % (me, len(env.game_infoset.legal_actions)))
    print('推荐: %s    预估胜率 %.1f%%' % (cards_to_str(best), wr * 100))
    print('候选:')
    for k, (a, w) in enumerate(top3):
        print('   %d) %-24s %.1f%%' % (k + 1, cards_to_str(a), w * 100))
    print('=' * 60)


if __name__ == '__main__':
    SHOTS = os.path.join(HERE, 'shots_live')
    for fn in ['shot_079_024449.jpg', 'shot_059_024309.jpg', 'shot_078_024444.jpg']:
        p = os.path.join(SHOTS, fn)
        if os.path.exists(p):
            run_frame(p)
            print()
