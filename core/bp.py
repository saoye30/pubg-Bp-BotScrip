"""从结算页的本机 OCR 框中读取本局 BP，不使用无标签数字猜测收益。"""
import re

from core.screen_ocr import chunks_for


_LABEL = r'(?:(?:本局|本场|本次)?(?:获得的?|获取的?|奖励)?(?:BP|战斗点数)(?:奖励|收益)?)'
_AMOUNT = r'\+?(?:[0-9]{1,3},[0-9]{3}|[0-9]{1,6})'
_PREFIX = re.compile(rf'{_LABEL}:?({_AMOUNT})?', re.I)
_SUFFIX = re.compile(rf'({_AMOUNT})BP', re.I)


def _candidates(chunks):
    for x, y, r, b, text in chunks:
        match = _PREFIX.fullmatch(text) or _SUFFIX.fullmatch(text)
        if not match:
            continue
        if match[1]:
            yield int(match[1].replace(',', ''))
            continue
        # 标签和数值也可能分成两个框。只查同一行或同一统计栏。
        h = b - y
        for left, top, right, bottom, number in chunks:
            if not re.fullmatch(_AMOUNT, number):
                continue
            same_row = abs(top + bottom - y - b) <= h and 0 <= left - r <= 5*h
            same_column = (x - h/2 <= (left + right)/2 <= r + h/2
                           and 0 <= max(top - b, y - bottom) <= 2.5*h)
            if same_row or same_column:
                yield int(number.replace(',', ''))


def parse_bp(words, english=()):
    """两种语言分别解析，同页多个不同金额不选取、不相加。"""
    zh, en = list(chunks_for(words)), list(chunks_for(english))
    values = set(_candidates(zh)) | set(_candidates(en))
    # 中文标签与单独的英文数字框互补；避免重复拼接两种引擎的行。
    if not values:
        missing = [box for box in en if re.fullmatch(_AMOUNT, box[-1]) and not any(
            min(box[2], z[2]) > max(box[0], z[0]) and min(box[3], z[3]) > max(box[1], z[1])
            for z in zh)]
        values.update(_candidates(zh + missing))
    return next(iter(values)) if len(values) == 1 else None
