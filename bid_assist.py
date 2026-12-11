# -*- coding: utf-8 -*-
"""
叫地主判断：DouZero FullAuto 的 bid 模型（Net2 + bid_weights.pkl）。
输入 60 维 one-hot（15 点数 x 4 张），输出叫牌分数。
阈值：>= 0.2 建议叫地主；>= 0.4 建议抢地主。
"""
import os
import sys

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

HERE = os.path.dirname(sys.executable) if getattr(sys, 'frozen', False) else os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, 'weights', 'bid_weights.pkl')

# env 牌值 -> 索引 (3..10,J,Q,K,A,2,X,D) = 0..14
ENV2IDX = {3: 0, 4: 1, 5: 2, 6: 3, 7: 4, 8: 5, 9: 6, 10: 7,
           11: 8, 12: 9, 13: 10, 14: 11, 17: 12, 20: 13, 30: 14}


class Net2(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 16, kernel_size=(3,), padding=1)
        self.dense1 = nn.Linear(1020, 1024)
        self.dense2 = nn.Linear(1024, 512)
        self.dense3 = nn.Linear(512, 256)
        self.dense4 = nn.Linear(256, 128)
        self.dense5 = nn.Linear(128, 1)

    def forward(self, xi):
        x = xi.unsqueeze(1)
        x = F.leaky_relu(self.conv1(x))
        x = x.flatten(1, 2)
        x = torch.cat((x, xi), 1)
        x = F.leaky_relu(self.dense1(x))
        x = F.leaky_relu(self.dense2(x))
        x = F.leaky_relu(self.dense3(x))
        x = F.leaky_relu(self.dense4(x))
        x = self.dense5(x)
        return x


_net = None


def _load():
    global _net
    if _net is None:
        _net = Net2()
        _net.load_state_dict(torch.load(WEIGHTS, map_location='cpu'))
        _net.eval()
    return _net


def predict_score(env_cards):
    """env_cards: env 牌值列表（3..30），返回叫牌分数"""
    net = _load()
    oh = torch.zeros((4, 15))
    for c in env_cards:
        oh[0, ENV2IDX[c]] += 1  # 占位，下面重算
    # 正确的 one-hot：每列最多 4 张
    oh = torch.zeros((4, 15))
    cnt = {}
    for c in env_cards:
        idx = ENV2IDX[c]
        cnt[idx] = cnt.get(idx, 0) + 1
        if cnt[idx] <= 4:
            oh[cnt[idx] - 1, idx] = 1
    xi = oh.flatten().unsqueeze(0)  # 1 x 60
    with torch.no_grad():
        out = net(xi)
    return float(out[0].item())


def suggest_bid(env_cards):
    s = predict_score(env_cards)
    if s >= 0.4:
        verdict = '抢地主'
    elif s >= 0.2:
        verdict = '叫地主'
    else:
        verdict = '不叫'
    return s, verdict


def suggest_bid_action(env_cards, max_bid=0):
    """结合当前场上最高叫分 max_bid(0/1/2)，给出具体叫分建议（1/2/3 分或不叫）。"""
    s = predict_score(env_cards)
    if s >= 0.45:
        target = 3
    elif s >= 0.28:
        target = 2
    elif s >= 0.15:
        target = 1
    else:
        target = 0

    if target > max_bid:
        return s, target, f'叫 {target} 分'
    return s, 0, '不叫'


if __name__ == '__main__':
    # 之前那张截图的手牌：3 4 6 6 8 9 9 10 10 J Q Q K 2 2 大王 小王
    hand = [3, 4, 6, 6, 8, 9, 9, 10, 10, 11, 12, 12, 13, 17, 17, 20, 30]
    s, v = suggest_bid(hand)
    print('手牌 %d 张  叫牌分数 %.3f  ->  %s' % (len(hand), s, v))
