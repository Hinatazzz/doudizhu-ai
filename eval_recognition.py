# -*- coding: utf-8 -*-
"""
全项视觉识别评估脚本：在 52 帧人工真值集 eval_gt.json 上评测：
1. 手牌整副全对率
2. 左家/右家/我方出牌全对率
3. 阶段（idle/bid/play）准确率
4. 当前轮次（left/right/self/None）准确率
5. 地主座位准确率
6. 不出气泡准确率
7. 叫分气泡准确率
8. 左右翻页剩余张数准确率
9. 平均单帧耗时
"""
import json
import os
import sys
import time

import numpy as np
from PIL import Image

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from vision import detect_hand_detail, detect_play_detail
from table_state import analyze_table


def main():
    gt = json.load(open(os.path.join(HERE, 'eval_gt.json'), encoding='utf-8'))
    stats = {k: [0, 0] for k in (
        'hand', 'play_left', 'play_right', 'play_self',
        'phase', 'turn', 'landlord', 'pass', 'bids', 'rem_left', 'rem_right',
    )}
    errors = []

    t0 = time.time()
    for item in gt:
        img = np.array(Image.open(os.path.join(HERE, item['file'])).convert('RGB'))
        hd = detect_hand_detail(img)
        ts = analyze_table(img, has_hand=bool(hd['ranks']))

        # 1. phase
        stats['phase'][1] += 1
        if ts['phase'] == item['phase']:
            stats['phase'][0] += 1
        else:
            errors.append(('PHASE', item['file'], item['phase'], ts['phase']))

        # 2. hand
        pred_h = ''.join(sorted(hd['ranks']))
        gt_h = ''.join(sorted(item['hand']))
        stats['hand'][1] += 1
        if pred_h == gt_h:
            stats['hand'][0] += 1
        else:
            errors.append(('HAND', item['file'], gt_h, pred_h))

        # 3. turn
        stats['turn'][1] += 1
        if ts['turn'] == item['turn']:
            stats['turn'][0] += 1
        else:
            errors.append(('TURN', item['file'], item['turn'], f"{ts['turn']}({ts['turn_score']})"))

        # 4. bids (bid phase)
        if item['phase'] == 'bid':
            stats['bids'][1] += 1
            if ts['bids'] == item['bids']:
                stats['bids'][0] += 1
            else:
                errors.append(('BIDS', item['file'], item['bids'], ts['bids']))

        # 5. play-phase items
        if item['phase'] == 'play':
            pd = detect_play_detail(img)
            for side, key, st_key in (
                ('left', 'left_play', 'play_left'),
                ('right', 'right_play', 'play_right'),
                ('self', 'self_play', 'play_self'),
            ):
                stats[st_key][1] += 1
                pred = ''.join(sorted(pd[side]['ranks']))
                gold = ''.join(sorted(item[key]))
                if pred == gold:
                    stats[st_key][0] += 1
                else:
                    errors.append((st_key.upper(), item['file'], gold, pred))

            if not item.get('landlord_anim'):
                stats['landlord'][1] += 1
                if ts['landlord'] == item['landlord']:
                    stats['landlord'][0] += 1
                else:
                    errors.append(('LANDLORD', item['file'], item['landlord'], ts['landlord']))

            stats['pass'][1] += 1
            if sorted(ts['pass_sides']) == sorted(item['pass_sides']):
                stats['pass'][0] += 1
            else:
                errors.append(('PASS', item['file'], item['pass_sides'], ts['pass_sides']))

            if item['rem_left'] is not None:
                stats['rem_left'][1] += 1
                if ts['rem_left'] == item['rem_left']:
                    stats['rem_left'][0] += 1
                else:
                    errors.append(('REM_L', item['file'], item['rem_left'], ts['rem_left']))

            if item['rem_right'] is not None:
                stats['rem_right'][1] += 1
                if ts['rem_right'] == item['rem_right']:
                    stats['rem_right'][0] += 1
                else:
                    errors.append(('REM_R', item['file'], item['rem_right'], ts['rem_right']))

    dt = time.time() - t0
    print(f'=== 新版全项识别评测 ({len(gt)} 帧, 总耗时 {dt:.2f}s, {dt/len(gt)*1000:.1f}ms/帧) ===')
    names = {
        'hand': '手牌整副全对  ',
        'play_left': '左家出牌全对  ',
        'play_right': '右家出牌全对  ',
        'play_self': '我方出牌全对  ',
        'phase': '阶段判定      ',
        'turn': '当前轮次(闹钟)',
        'landlord': '地主座位(非动画)',
        'pass': '不出气泡      ',
        'bids': '叫分气泡      ',
        'rem_left': '左家剩余张数  ',
        'rem_right': '右家剩余张数  ',
    }
    for k, label in names.items():
        ok, tot = stats[k]
        pct = (ok / tot * 100.0) if tot else 0.0
        print(f'  {label}: {ok:2d}/{tot:2d} ({pct:5.1f}%)')

    print(f'\n错误明细 ({len(errors)}):')
    for e in errors:
        print(' ', e)


if __name__ == '__main__':
    main()
