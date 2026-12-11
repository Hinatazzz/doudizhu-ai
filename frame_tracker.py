# -*- coding: utf-8 -*-
"""连续帧跟踪（用 vision 模块）：还原出牌历史。"""
import glob
import os
import sys
from collections import Counter

sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from vision import detect_hand, detect_play_area, to_env

SHOTS = os.path.join(HERE, 'shots_live')


def main():
    files = sorted(glob.glob(os.path.join(SHOTS, '*.jpg')))
    frames = []
    for i, p in enumerate(files):
        img = np.array(Image.open(p).convert('RGB'))
        found = detect_hand(img)
        hand, _ = to_env(found)
        pa = detect_play_area(img)
        frames.append({'i': i, 'f': os.path.basename(p), 'hand': hand,
                       'L': pa['left'], 'R': pa['right']})
        if i % 20 == 0:
            print('  ... %d/%d' % (i, len(files)), flush=True)

    print('\n%-4s %3s  %-12s %-12s' % ('#', '手', '左出牌', '右出牌'))
    for fr in frames:
        ls = ' '.join(n for _, n, _, _ in fr['L']) or '-'
        rs = ' '.join(n for _, n, _, _ in fr['R']) or '-'
        print('%-4d %3d  %-12s %-12s' % (fr['i'], len(fr['hand']), ls, rs))

    print('\n===== 事件 =====')
    for k in range(1, len(frames)):
        a, b = frames[k - 1], frames[k]
        ca, cb = Counter(a['hand']), Counter(b['hand'])
        if len(cb) < len(ca):
            played = ca - cb
            cards = []
            for v, c in played.items():
                cards += [v] * c
            print('[%3d] 我出: %s  (%d -> %d 张)' % (b['i'], cards, len(ca), len(cb)))
        if b['L'] and not a['L']:
            print('[%3d] 左家出: %s' % (b['i'], ' '.join(n for _, n, _, _ in b['L'])))
        if b['R'] and not a['R']:
            print('[%3d] 右家出: %s' % (b['i'], ' '.join(n for _, n, _, _ in b['R'])))


if __name__ == '__main__':
    main()
