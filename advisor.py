# -*- coding: utf-8 -*-
"""
统一入口（CLI，优化版）：自动判断空闲/叫牌/出牌阶段、轮次、叫分与对手出牌，输出对应建议。

用法: venv/Scripts/python.exe advisor.py 截图.jpg
"""
import argparse
import os
import sys

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from game_tracker import GameTracker, side_to_douzero_pos
from bid_assist import suggest_bid_action
from live_assist import suggest, cards_to_str

SIDE_CN = {'left': '左家', 'right': '右家', 'self': '我', 'bottom': '我'}
SEAT_CN = {'landlord': '地主', 'landlord_down': '地主下家', 'landlord_up': '地主上家'}
BID_CN = {0: '不叫', 1: '1分', 2: '2分', 3: '3分'}


def advise(img):
    if img.shape[1] != 1710 or img.shape[0] != 1071:
        img = np.array(Image.fromarray(img).resize((1710, 1071)))
    tr = GameTracker()
    st = tr.update(img)
    phase = st['phase']
    hand = st['hand']
    hs = ' '.join(cards_to_str([c]) for c in hand)
    out = {
        'phase': phase,
        'turn': st['turn'],
        'landlord_side': st['landlord_side'],
        'my_pos': st['my_pos'],
        'hand': hand,
        'hand_str': hs,
        'bids': st['bids'],
        'max_bid': st['max_bid'],
        'rem': st['rem'],
        'warnings': st['warnings'],
    }

    if phase == 'idle' or not hand:
        out['advice'] = '--'
        out['detail'] = '当前非对局画面或未识别到手牌'
        return out

    if phase == 'bid':
        sc, _, verdict = suggest_bid_action(hand, max_bid=st['max_bid'])
        out['advice'] = verdict
        out['detail'] = '叫牌分数 %.3f（当前最高 %d 分）' % (sc, st['max_bid'])
        return out

    my_pos = st['my_pos'] or 'landlord'
    rem_dz = None
    if st['landlord_side']:
        rem_dz = {
            side_to_douzero_pos(s, st['landlord_side']): st['rem'][s]
            for s in ('left', 'right', 'self')
        }
    if st['self_buttons'].get('cant_beat'):
        out['advice'] = '要不起（过）'
        out['detail'] = '当前无可压牌型'
        return out

    last = st['last_move']
    me, best, wr, top3, _ = suggest(
        hand,
        seat=my_pos,
        last_move=last,
        last_pos=st['last_pos'],
        num_cards_left=rem_dz,
        three_landlord_cards=st.get('landlord_cards_unplayed'),
        unseen_played=st.get('unseen_played'),
    )
    out['advice'] = cards_to_str(best)
    out['detail'] = '座位 %s  胜率 %.1f%%' % (SEAT_CN.get(me, me), wr * 100)
    if last:
        out['detail'] += '（压%s %s）' % (SIDE_CN.get(st['last_side'], ''), cards_to_str(last))
    else:
        out['detail'] += '（我首出）'
    out['top3'] = ['%s %.1f%%' % (cards_to_str(a), w * 100) for a, w in top3]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('img')
    args = ap.parse_args()
    if not os.path.exists(args.img):
        sys.exit('文件不存在: %s' % args.img)

    img = np.array(Image.open(args.img).convert('RGB'))
    r = advise(img)
    ph_cn = {'idle': '非牌局', 'bid': '叫分', 'play': '出牌'}.get(r['phase'], r['phase'])
    print('阶段: %s | 轮到: %s' % (ph_cn, SIDE_CN.get(r['turn'], '过渡/无')))
    if r['phase'] == 'bid':
        btxt = ' '.join('%s:%s' % (SIDE_CN[k], BID_CN.get(v, v)) for k, v in r['bids'].items()) or '暂无'
        print('叫分: %s (最高 %d 分)' % (btxt, r['max_bid']))
    elif r['phase'] == 'play':
        print('我方座位: %s | 剩余张数: 左%s 右%s 我%d' % (
            SEAT_CN.get(r['my_pos'], '未知'), r['rem']['left'], r['rem']['right'], len(r['hand'])))
    print('手牌 %d 张: %s' % (len(r['hand']), r['hand_str']))
    if r['warnings']:
        print('提示: %s' % ' | '.join(r['warnings']))
    print('建议: %s' % r['advice'])
    print(r['detail'])
    if 'top3' in r:
        print('候选: ' + ' | '.join(r['top3']))


if __name__ == '__main__':
    main()
