"""开屏活动中心：只匹配固定界面元素，不依赖具体活动海报。"""
import cv2
import numpy as np

from core.display import match_hud_template


class ActivityPopup:
    def __init__(self, load):
        self.title = self._gray(load('activity_title.png'))
        self.close = self._gray(load('activity_close.png'))

    @staticmethod
    def _gray(image):
        if image is None or not np.ptp(image):
            return None
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def visible(self, frame, info):
        return bool(match_hud_template(frame, info, self.title, (0, 0, 540, 170), .82)
                    and match_hud_template(frame, info, self.close, (0, 895, 390, 1080), .82))
