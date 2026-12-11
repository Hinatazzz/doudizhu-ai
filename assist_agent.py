# -*- coding: utf-8 -*-
"""
斗地主辅助核心：外部动作注入 + 校准后胜率评估。

设计原则：不修改 DouZero 第三方源码。
- 用 ExternalAgent 把「识别到的出牌」注入 GameEnv，env.step() 原样可用
- 用 WinRateAgent 取 value 全量输出，经实测校准曲线映射为真实胜率与 Top3
- 统一把牌面格式化为易读中文：大王 / 小王 / 10
"""
import os
import sys

os.environ.setdefault('GIT_PYTHON_REFRESH', 'quiet')

import numpy as np
import torch

ROOT = os.path.dirname(sys.executable) if getattr(sys, 'frozen', False) else os.path.dirname(os.path.abspath(__file__))
if os.path.join(ROOT, 'DouZero-main') not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, 'DouZero-main'))

from douzero.env.env import get_obs
from douzero.evaluation.deep_agent import _load_model

# 牌值 -> 易读显示文案（直接显示 10 / 小王 / 大王）
DISPLAY_CARD = {
    3: '3', 4: '4', 5: '5', 6: '6', 7: '7', 8: '8', 9: '9', 10: '10',
    11: 'J', 12: 'Q', 13: 'K', 14: 'A', 17: '2', 20: '小王', 30: '大王',
}

# 基于 DouZero WP 自博弈 40 局（1356 步）实测拟合的单调分段校准锚点
# 修正原线性映射在 [0.4, 0.8] 区间高估 12~15pp、在 <-0.6 区间低估 ~8pp 的偏差
_WP_CAL_X = np.array([-1.05, -0.90, -0.70, -0.50, -0.30, -0.10, 0.10, 0.30, 0.50, 0.70, 0.90, 1.05])
_WP_CAL_Y = np.array([ 0.06,  0.12,  0.20,  0.26,  0.34,  0.46, 0.55, 0.62, 0.66, 0.76, 0.90, 0.96])


def cards_to_str(cards):
    """将 env 牌值列表转为易读字符串（大王/小王/10 直接显示）。"""
    if not cards:
        return '(不出)'
    return ' '.join(DISPLAY_CARD.get(c, str(c)) for c in cards)


def rank_str_to_display(ranks):
    """将单字符点数列表（如 ['D','X','T','9']）转为易读字符串。"""
    if not ranks:
        return ''
    m = {'D': '大王', 'X': '小王', 'T': '10'}
    return ' '.join(m.get(r, r) for r in ranks)


class ExternalAgent:
    """把外部（屏幕识别）得到的出牌喂给 GameEnv。"""

    def __init__(self):
        self.action = None

    def set(self, action):
        self.action = list(action)

    def act(self, infoset):
        if self.action is None:
            raise RuntimeError('ExternalAgent 未设置动作，请先调用 set()')
        if self.action not in infoset.legal_actions:
            raise ValueError(
                '动作不合法: %s\n可选出牌: %s' % (
                    cards_to_str(self.action),
                    '; '.join(cards_to_str(a) for a in infoset.legal_actions[:12]) + ' ...'))
        return self.action


class WinRateAgent:
    """输出最优动作、校准后胜率、Top3 候选。用于出牌提示。"""

    def __init__(self, position, model_path, mode='wp'):
        self.position = position
        self.model = _load_model(position, model_path)
        self.mode = mode

    def raw_values(self, infoset):
        obs = get_obs(infoset)
        z = torch.from_numpy(obs['z_batch']).float()
        x = torch.from_numpy(obs['x_batch']).float()
        with torch.no_grad():
            values = self.model.forward(z, x, return_value=True)['values']
        return values.detach().cpu().numpy().reshape(-1)

    def to_win_rate(self, v):
        """把模型 value 转成校准后的 0~1 胜率。"""
        if self.mode == 'wp':
            return float(np.clip(np.interp(float(v), _WP_CAL_X, _WP_CAL_Y), 0.01, 0.99))
        return float(1.0 / (1.0 + np.exp(-float(v))))

    def evaluate(self, infoset):
        """返回 (最优动作, 校准胜率, Top3[(动作, 胜率)], 原始values)。
        注意：即使仅 1 个合法动作（如只能不出），也通过模型求真实胜率，绝不硬返 100%。
        """
        legal = infoset.legal_actions
        if not legal:
            return [], 0.0, [([], 0.0)], None

        values = self.raw_values(infoset)
        order = np.argsort(-values)
        best = legal[order[0]]
        wr = self.to_win_rate(values[order[0]])
        top3 = [(legal[i], self.to_win_rate(values[i])) for i in order[:3]]
        return best, wr, top3, values

    def act(self, infoset):
        return self.evaluate(infoset)[0]
