"""地面视觉：交互提示和短程避障，不读取游戏内部状态。"""
import cv2
import numpy as np


def _match(region, template):
    h, w = template.shape
    if region.shape[0] < h or region.shape[1] < w:
        return 0.
    return cv2.minMaxLoc(cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED))[1]


def _letter_edges(gray):
    # 去掉门板、室外亮地面等低频背景，保留白色描边文字。
    return cv2.subtract(gray, cv2.GaussianBlur(gray, (0, 0), 2.))


class DoorPrompt:
    """按亮色按键字形的实际尺寸寻找右侧的完整动词，不能把「关闭门」当作推门。"""
    def __init__(self, key, push, close):
        self.key, self.push, self.close = [cv2.cvtColor(t, cv2.COLOR_BGR2GRAY) if t is not None else None
                                           for t in (key, push, close)]

    def read(self, frame):
        if self.key is None or self.push is None:
            return None
        h, w = frame.shape[:2]
        roi = frame[int(.3*h):int(.76*h), int(.31*w):int(.82*w)]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, _, stats, _ = cv2.connectedComponentsWithStats(cv2.inRange(gray, 170, 255))
        # F 模板中的亮字宽 8 高 16；从字形估计横纵缩放，兼容非 16:9 裁剪。
        for x, y, bw, bh, area in stats[1:]:
            if not (8 <= bh <= 32 and .30*bh <= bw <= .87*bh and .16 <= area/(bw*bh) <= .67):
                continue
            if x < bw or y < bh//2 or gray[y:y+bh, x-bw:x].mean() > 115:
                continue
            key_roi = gray[max(0, y-bh//2):y+bh*3//2, x-bw:x+2*bw]
            key = cv2.resize(self.key[6:30, 12:28], (2*bw, round(1.5*bh)))
            if _match(key_roi, key) < .68:
                continue
            text = gray[max(0, y-bh):y+2*bh, x+2*bw:x+19*bw]
            letters = _letter_edges(text)
            for label, template in (('close', self.close), ('push', self.push)):
                if template is None:
                    continue
                # 部分界面只放大键帽，不同步放大动词。
                if _match(letters, _letter_edges(template)) >= .80:
                    return label
                for scale in (1., 1.08, .92, .84, 1.16):
                    size = (round(template.shape[1]*bw/6*scale), round(template.shape[0]*bh/12))
                    if _match(letters, _letter_edges(cv2.resize(template, size))) >= .77:
                        return label
        return None


class DoorEntry:
    """逐帧处理门口动作，不凭一次 F 推断人物在室内或门已关闭。"""
    def __init__(self, now, *, pushed=False, approaching=False):
        self.phase = 'opening' if pushed else 'confirm_open'
        self.approaching = approaching
        self.deadline = now + .9
        self.confirmations = self.turns = self.attempts = 0
        self.next_turn = now

    def update(self, prompt, now):
        if self.phase == 'confirm_open':
            if prompt != 'close' or now > self.deadline:
                return 'cancel'
            if not self.approaching:
                # 启动时已经站在敞开的门旁，不要再往门外走。
                self.phase = 'seek'
                self.confirmations = 1
        if self.phase == 'opening' and prompt == 'push':
            return 'retry' if now >= self.deadline else 'wait'
        if self.phase in ('opening', 'confirm_open'):
            self.phase, self.deadline = 'cross', now + .85
        if self.phase == 'cross':
            if prompt == 'push':
                return 'retry'
            if now < self.deadline:
                return 'walk'
            self.phase, self.deadline = 'seek', now + 2.6
            self.next_turn = now + .15
        if self.phase == 'closing':
            if prompt == 'push':
                return 'closed'
            if now < self.deadline:
                return 'wait'
            if prompt != 'close' or self.attempts >= 2:
                return 'loot'
            self.phase, self.deadline = 'seek', now + .6
        if now >= self.deadline:
            return 'loot'
        if prompt == 'close':
            self.confirmations += 1
            if self.confirmations >= 2:
                self.attempts += 1
                self.confirmations = 0
                self.phase, self.deadline = 'closing', now + .85
                return 'close'
            return 'wait'
        self.confirmations = 0
        if prompt == 'push':
            return 'closed'
        if self.turns < 4 and now >= self.next_turn:
            self.turns += 1
            self.next_turn = now + .42
            return 'turn'
        return 'wait'


def detour_side(gray):
    """从近到远比较两侧的连续走廊。边缘密度只是障碍代价，不代表实际深度。"""
    # 中间被自身遮挡，右下有小地图。每侧分六段、四列，近端从靠角色的一列开始。
    def cost(strip):
        edges = cv2.Canny(cv2.GaussianBlur(strip, (3, 3), 0), 40, 100)
        grid = cv2.resize(edges, (4, 6), interpolation=cv2.INTER_AREA).astype(float)
        costs = np.array([0., np.inf, np.inf, np.inf])
        for row in grid[::-1]:
            # 每段只能直行或横向改变一列；避免把互不连通的几块空地算成通路。
            prev = np.pad(costs, 1, constant_values=np.inf)
            costs = row + np.minimum(costs, 8 + np.minimum(prev[:-2], prev[2:]))
        return costs.min()

    left = cost(gray[46:100, 24:80][:, ::-1])
    right = cost(gray[46:100, 154:210])
    return 'a' if left <= right else 'd'


class LocalRoute:
    """在持续前进时监测左右背景，卡住先翻越，仍受阻时比较两侧走廊。"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.previous = None
        self.sample_at = self.not_before = self.until = 0.
        self.still = self.attempt = 0
        self.side = None

    def update(self, frame, now, forward):
        if not forward:
            self.reset()
            return None
        if now < self.until:
            return self.side
        if self.until:
            self.until = 0.
            self.previous = None
            self.not_before = now + .4
            return 'resume'
        if now < self.not_before or now-self.sample_at < .25:
            return None
        # 排除第三人称角色、天空、罗盘及小地图。静止时容许微小的镜头抖动。
        gray = cv2.cvtColor(cv2.resize(frame, (240, 135), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        lanes = (gray[51:102, 30:77], gray[51:102, 159:196])
        old, self.previous = self.previous, lanes
        gap, self.sample_at = now-self.sample_at, now
        if old is None or gap > .85:
            self.still = 0
            return None
        scores = [_match(a, b[2:-2, 2:-2]) for a, b in zip(lanes, old) if min(a.std(), b.std()) > 5]
        if not scores or min(scores) < .90:
            self.still = 0
            if scores and max(scores) < .60:
                self.attempt = 0
            return None
        self.still += 1
        if self.still < 4:
            return None
        self.still = 0
        self.previous = None
        self.attempt += 1
        if self.attempt == 1:
            self.not_before = now + 1.1
            return 'vault'
        if self.attempt > 3:
            self.reset()
            return 'blocked'
        if self.attempt == 2:
            self.side = detour_side(gray)
        else:
            self.side = 'd' if self.side == 'a' else 'a'
        self.until = now + (.75 if self.attempt == 2 else 1.4)
        return self.side
