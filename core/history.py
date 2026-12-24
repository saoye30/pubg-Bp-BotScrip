"""战绩导航：只定位顶部导航和第二排比赛记录，不使用固定点击坐标。"""
import cv2
import numpy as np

from core.display import match_hud_template
from core.screen_ocr import chunks_for, read_words


class HistoryVision:
    labels = {'play': '开始游戏', 'career': '战绩', 'history': '比赛记录'}

    def __init__(self, load):
        self.templates = {}
        for key in self.labels:
            image = load(key + '_tab.png')
            if image is not None and np.ptp(image):
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                # 兼容固定字号和按客户区高度缩放的字号（参考图高 992）。
                self.templates[key] = (gray, cv2.resize(gray, None, fx=1080/992, fy=1080/992))

    def detect(self, frame, info, *, ocr=True):
        if not isinstance(frame, np.ndarray) or frame.shape[:2] != (1080, 1920):
            return {}
        points = {}
        for key, variants in self.templates.items():
            region = (420, 55, 1460, 165) if key == 'history' else (280, 0, 1240, 78)
            for template in variants:
                hit = match_hud_template(frame, info, template, region, .76)
                if hit:
                    points[key] = hit[:2]
                    break
        if ocr and len(points) < 3:
            words = read_words(frame[:165, 280:1460], restore=True)
            chunks = list(chunks_for(words[0])) if words else []
            for key, text in self.labels.items():
                hits = [(280 + round((x+r)/2), round((y+b)/2)) for x, y, r, b, t in chunks
                        if t == text and (y >= 52 if key == 'history' else b <= 78)]
                if len(hits) == 1:
                    points.setdefault(key, hits[0])
        # 大厅高亮的「开始游戏」可能与战绩页的暗色模板不同。孤立的战绩
        # 标签只可配合独立确认的大厅模式栏使用，不能据此回大厅。
        if 'career' not in points:
            return {}
        x, y = points['career']
        if 'play' in points:
            px, py = points['play']
            if not (90 < x-px < 360 and abs(y-py) <= 10):
                return {}
        if 'history' in points and not 34 < points['history'][1]-y < 115:
            del points['history']
        return points
