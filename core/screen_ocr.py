"""本机 WinRT OCR，返回中文和英文引擎的文字框。"""
import json
from pathlib import Path
import subprocess
import unicodedata

import cv2


def chunks_for(words):
    """WinRT 中文 OCR 常把每个汉字拆成一个框，先按行合并相邻字符。"""
    rows = []
    for text, x, y, w, h in sorted(words, key=lambda a: a[2] + a[4] / 2):
        text = unicodedata.normalize('NFKC', text).replace(' ', '')
        if not text or min(w, h) <= 0:
            continue
        cy = y + h / 2
        if not rows or cy - rows[-1][0] > max(h, rows[-1][1]) * .5:
            rows.append((cy, h, []))
        rows[-1][2].append((x, y, x+w, y+h, text))
    for _, _, row in rows:
        chunk = None
        for left, top, right, bottom, text in sorted(row):
            if chunk and left - chunk[2] <= .65 * max(bottom-top, chunk[3]-chunk[1]):
                x, y, r, b, prev = chunk
                chunk = (x, min(y, top), max(r, right), max(b, bottom), prev+text)
            else:
                if chunk:
                    yield chunk
                chunk = (left, top, right, bottom, text)
        if chunk:
            yield chunk


def _restore_positions(words, angle, frame):
    # WinRT 返回去倾斜后的坐标。按图像中心反转，避免稀疏列表中点到相邻行。
    if not angle:
        return words
    h, w = frame.shape[:2]
    matrix = cv2.getRotationMatrix2D((w/2, h/2), -angle, 1)
    restored = []
    for text, x, y, width, height in words:
        cx, cy = matrix @ (x+width/2, y+height/2, 1)
        restored.append((text, cx-width/2, cy-height/2, width, height))
    return restored


def read_words(frame, *, restore=False):
    """本机 Windows OCR；不上传图片，不创建截图文件。"""
    if frame is None or not frame.size:
        return None
    try:
        ok, png = cv2.imencode('.png', frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            return None
        script = Path(__file__).with_name('damage_ocr.ps1').read_text(encoding='utf-8-sig')
        result = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', script],
                                input=png.tobytes(), capture_output=True, timeout=8, check=True,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        words = json.loads(result.stdout)
        if restore:
            return tuple(_restore_positions(words[k], words[k+'Angle'], frame) for k in ('zh', 'en'))
        return words['zh'], words['en']
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, IndexError, KeyError, cv2.error) as exc:
        print(f'文字识别不可用（{type(exc).__name__}），请检查 Windows 简体中文 OCR 语言包。')
        return None
