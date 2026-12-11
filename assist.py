# -*- coding: utf-8 -*-
"""
最终入口：截图 -> 识别手牌 -> 实战建议。

用法:
    venv/Scripts/python.exe assist.py 截图.jpg
    venv/Scripts/python.exe assist.py 截图.jpg --last "5"          # 要压单张5
    venv/Scripts/python.exe assist.py 截图.jpg --last "7 7"        # 要压对子7
    venv/Scripts/python.exe assist.py 截图.jpg --last "4 5 6 7 8" --from down
"""
import argparse
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from vision import detect_hand, to_env
from live_assist import suggest, cards_to_str

NAME2ENV = {'3': 3, '4': 4, '5': 5, '6': 6, '7': 7, '8': 8, '9': 9, '10': 10,
            'J': 11, 'Q': 12, 'K': 13, 'A': 14, '2': 17, 'X': 20, 'D': 30}


def parse_cards(s):
    out = []
    for tok in s.replace(',', ' ').split():
        t = tok.upper()
        if t in NAME2ENV:
            out.append(NAME2ENV[t])
        else:
            sys.exit('无法识别的牌名: %s（可用 3-10 J Q K A 2 X D）' % tok)
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('img')
    ap.add_argument('--last', default=None, help='对手最后出的牌，如 "5" 或 "7 7"')
    ap.add_argument('--from', dest='src', default='up', choices=['up', 'down'])
    args = ap.parse_args()

    if not os.path.exists(args.img):
        sys.exit('文件不存在: %s' % args.img)

    img = np.array(Image.open(args.img).convert('RGB'))
    found = detect_hand(img)
    my, unk = to_env(found)
    if not my:
        sys.exit('没识别到手牌')

    print('手牌 %d 张: %s' % (len(my), ' '.join(cards_to_str([c]) for c in my)))
    if unk:
        print('未识别(缺模板): %s' % unk)

    last = parse_cards(args.last) if args.last else None
    me, best, wr, top3, legal = suggest(my, last_move=last, last_from=args.src)

    if last:
        print('需要压: %s' % cards_to_str(last))
    print('座位: %s   合法着法 %d 种' % (me, len(legal)))
    print('推荐: %s   胜率 %.1f%%' % (cards_to_str(best), wr * 100))
    print('候选: ' + ' | '.join('%s %.1f%%' % (cards_to_str(a), w * 100) for a, w in top3))


if __name__ == '__main__':
    main()
