# -*- coding: utf-8 -*-
r"""
人机斗地主：你 vs 两个 DouZero-ADP AI。

用法:
    venv/Scripts/python.exe play.py            # 你当地主
    venv/Scripts/python.exe play.py --seat landlord_up  # 你当上家农民
    venv/Scripts/python.exe play.py --model douzero_WP  # 换权重

出牌输入: 空格分隔的牌，如  3 3 4   10 J Q K A   2   X(小王) D(大王)
不出:     p 或直接回车
退出:     q
"""
import os
import sys
import random
import argparse

if os.name == 'nt':
    os.system('chcp 65001 >nul')
sys.stdout.reconfigure(encoding='utf-8')
ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
sys.path.insert(0, os.path.join(ROOT, 'DouZero-main'))

from douzero.env.game import GameEnv, EnvCard2RealCard, RealCard2EnvCard
from douzero.evaluation.deep_agent import DeepAgent

POS_CN = {'landlord': '地主', 'landlord_up': '上家农民', 'landlord_down': '下家农民'}


def build_deck():
    deck = []
    for i in range(3, 15):
        deck.extend([i] * 4)
    deck.extend([17] * 4)
    deck.extend([20, 30])
    return deck


def deal():
    deck = build_deck()
    random.shuffle(deck)
    data = {
        'landlord': deck[:20],
        'landlord_up': deck[20:37],
        'landlord_down': deck[37:54],
        'three_landlord_cards': deck[17:20],
    }
    for k in data:
        data[k].sort()
    return data


def fmt(cards):
    return ' '.join(EnvCard2RealCard[c] for c in cards) if cards else '(不出)'


def parse_cards(text):
    """把 '3 3 10 J' 解析成 env 牌值列表；无法识别返回 None"""
    out = []
    for tok in text.replace(',', ' ').split():
        t = tok.upper()
        if t in RealCard2EnvCard:
            out.append(RealCard2EnvCard[t])
        else:
            return None
    out.sort()
    return out


class HumanAgent:
    def __init__(self, position):
        self.position = position

    def act(self, infoset):
        print('\n' + '=' * 58)
        print('你是【%s】  手牌(%d张): %s' % (
            POS_CN[self.position],
            len(infoset.player_hand_cards),
            fmt(infoset.player_hand_cards)))
        left = infoset.num_cards_left_dict
        print('剩余张数 -> 地主:%d  上家:%d  下家:%d' % (
            left['landlord'], left['landlord_up'], left['landlord_down']))
        if infoset.last_move:
            print('需要压: %s  (由 %s 打出)' % (fmt(infoset.last_move), POS_CN[infoset.last_pid]))
        else:
            print('你是本轮先手，可任意出牌')
        print('合法着法共 %d 种' % len(infoset.legal_actions))

        while True:
            try:
                raw = input('请出牌 > ').strip()
            except EOFError:
                sys.exit(0)
            low = raw.lower()
            if low == 'q':
                sys.exit(0)
            if low in ('p', ''):
                if [] in infoset.legal_actions:
                    return []
                print('  现在不能不出，必须出牌。')
                continue
            cards = parse_cards(raw)
            if cards is None:
                print('  有牌名没认出来。可用: 3-10 J Q K A 2 X(小王) D(大王)')
                continue
            if cards not in infoset.legal_actions:
                print('  这个牌型不合法（大小/牌型对不上）。')
                continue
            return cards


class LoggedAgent:
    """包一层 AI，出牌后打印出来，方便看 AI 做了什么"""
    def __init__(self, agent, position):
        self.agent = agent
        self.position = position

    def act(self, infoset):
        action = self.agent.act(infoset)
        print('  %s 出: %s' % (POS_CN[self.position], fmt(action)))
        return action


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seat', default='landlord',
                    choices=['landlord', 'landlord_up', 'landlord_down'])
    ap.add_argument('--model', default='douzero_ADP',
                    choices=['douzero_ADP', 'douzero_WP', 'sl'])
    args = ap.parse_args()

    bdir = os.path.join(ROOT, 'DouZero-main', 'baselines', args.model)
    players = {}
    for pos in ['landlord', 'landlord_up', 'landlord_down']:
        ckpt = os.path.join(bdir, pos + '.ckpt')
        if not os.path.exists(ckpt):
            sys.exit('缺权重文件: ' + ckpt)
        ai = DeepAgent(pos, ckpt)
        players[pos] = HumanAgent(pos) if pos == args.seat else LoggedAgent(ai, pos)

    data = deal()
    env = GameEnv(players)
    env.card_play_init(data)

    print('\n新的一局开始  权重=%s  你的座位=%s' % (args.model, POS_CN[args.seat]))
    print('地主手牌 %d 张，两个农民各 17 张，底牌: %s' % (
        len(data['landlord']), fmt(data['three_landlord_cards'])))

    while not env.game_over:
        env.step()

    winner = env.get_winner()
    you_win = (winner == 'landlord') == (args.seat == 'landlord')
    print('\n' + '=' * 58)
    print('本局结束。赢家: %s（%s）' % (
        '地主' if winner == 'landlord' else '农民', POS_CN[winner] if winner in POS_CN else ''))
    print('你%s了。炸弹数: %d' % ('赢' if you_win else '输', env.get_bomb_num()))


if __name__ == '__main__':
    main()
