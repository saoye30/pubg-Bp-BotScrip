"""类人镜头控制器的离线回归测试（不发送任何真实输入）。"""
import random
import unittest

from core.aim import HumanAim, human_sweep_step
from core.mixins import ActionMixin


class HumanAimTests(unittest.TestCase):
    def make_aim(self, seed=0, **kw):
        params = dict(rng=random.Random(seed), gain=0.6, deadzone=8.0, max_step=100.0,
                      latency=(0.15, 0.25), tick=(0.10, 0.18))
        params.update(kw)
        return HumanAim(**params)

    def test_reaction_latency_before_first_move(self):
        aim = self.make_aim()
        self.assertEqual(aim.update(300, 0.0), 0)
        self.assertEqual(aim.update(300, 0.12), 0)   # 还在反应时间之内
        self.assertNotEqual(aim.update(300, 0.30), 0)  # 反应结束后才动

    def test_deadzone_is_silent(self):
        aim = self.make_aim()
        for i in range(50):
            self.assertEqual(aim.update(5, i * 0.1), 0)

    def test_move_is_bounded_and_throttled(self):
        aim = self.make_aim()
        moves = [aim.update(1000, i * 0.01) for i in range(200)]
        nonzero = [m for m in moves if m]
        self.assertTrue(nonzero)
        self.assertLessEqual(max(abs(m) for m in nonzero), 100)
        # 200 * 0.01s = 2s，每拍间隔 >= 0.10s，因此修正次数应远少于帧数
        self.assertLess(len(nonzero), 25)

    def test_no_sign_reversal_on_single_direction_error(self):
        aim = self.make_aim()
        for i in range(200):
            self.assertGreaterEqual(aim.update(400, i * 0.01), 0)

    def test_sign_flip_rearms_reaction(self):
        aim = self.make_aim()
        self.assertEqual(aim.update(300, 0.0), 0)
        self.assertNotEqual(aim.update(300, 0.30), 0)
        # 目标换边：立刻重新进入反应期
        self.assertEqual(aim.update(-300, 0.31), 0)
        self.assertEqual(aim.update(-300, 0.40), 0)
        self.assertLess(aim.update(-300, 0.60), 0)

    def test_converges_to_deadzone(self):
        for seed in range(5):
            aim = self.make_aim(seed=seed)
            error, t = 300.0, 0.0
            for _ in range(400):
                t += 0.03
                delta = aim.update(error, t)
                if delta:
                    error -= delta * 0.85
                if abs(error) <= aim.deadzone:
                    break
            self.assertLessEqual(abs(error), 8.0)
            self.assertGreater(t, 0.3)   # 不是一瞬间贴上去
            self.assertLess(t, 4.0)

    def test_sweep_step_is_random_but_bounded(self):
        rng = random.Random(3)
        steps = [human_sweep_step(1, rng=rng) for _ in range(100)]
        self.assertTrue(all(40 <= s <= 110 for s in steps))
        self.assertGreater(len(set(steps)), 5)


class NoToggleTests(unittest.TestCase):
    def test_humanized_input_has_no_fallback_switch(self):
        from config import Config
        self.assertFalse(hasattr(Config, 'HUMANIZE_INPUT'))
        self.assertFalse(hasattr(ActionMixin, '_humanized'))


if __name__ == '__main__':
    unittest.main()
