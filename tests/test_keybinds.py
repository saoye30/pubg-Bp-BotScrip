"""键位绑定的离线测试：不发送任何真实输入。"""
import json
import os
import tempfile
import threading
import unittest
from unittest.mock import patch

from core import keybinds
from logic.bot import PUBGSmartMarkerV9


class KeybindTableTests(unittest.TestCase):
    def test_defaults_cover_all_actions_and_are_valid(self):
        clean = keybinds.validate(keybinds.DEFAULTS, allow_missing=False)
        self.assertEqual(clean, keybinds.DEFAULTS)
        self.assertEqual(len(keybinds.ACTIONS), len({a[0] for a in keybinds.ACTIONS}))
        self.assertEqual(len(keybinds.DEFAULTS), len(set(keybinds.DEFAULTS.values())))

    def test_normalize_aliases(self):
        self.assertEqual(keybinds.normalize("  Escape "), "esc")
        self.assertEqual(keybinds.normalize("Return"), "enter")
        self.assertEqual(keybinds.normalize("SHIFT"), "shift")
        self.assertEqual(keybinds.normalize("F1"), "f1")

    def test_invalid_key_rejected_with_label(self):
        bad = dict(keybinds.DEFAULTS, move_forward="notakey")
        with self.assertRaises(ValueError) as ctx:
            keybinds.validate(bad)
        self.assertIn("前进", str(ctx.exception))

    def test_duplicate_bindings_rejected(self):
        bad = dict(keybinds.DEFAULTS, map="f")  # 和交互键 F 冲突
        with self.assertRaises(ValueError) as ctx:
            keybinds.validate(bad)
        self.assertIn("不能同时绑定", str(ctx.exception))

    def test_missing_keys_filled_when_allowed(self):
        clean = keybinds.validate({"move_forward": "up"})
        self.assertEqual(clean["move_forward"], "up")
        self.assertEqual(clean["map"], "m")
        with self.assertRaises(ValueError):
            keybinds.validate({"move_forward": "up"}, allow_missing=False)

    def test_save_load_roundtrip(self):
        custom = dict(keybinds.DEFAULTS, move_forward="up", move_back="down",
                      interact="f", jump="space")
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "keybinds.json")
            saved = keybinds.save(custom, target)
            self.assertEqual(saved, custom)
            self.assertEqual(keybinds.load(target), custom)
            with open(target, encoding="utf-8") as fh:
                self.assertEqual(json.load(fh)["move_forward"], "up")

    def test_load_missing_or_broken_falls_back_to_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(keybinds.load(os.path.join(tmp, "nope.json")), keybinds.DEFAULTS)
            broken = os.path.join(tmp, "broken.json")
            with open(broken, "w", encoding="utf-8") as fh:
                fh.write("{not json")
            with patch("builtins.print"):
                self.assertEqual(keybinds.load(broken), keybinds.DEFAULTS)
            bad_value = os.path.join(tmp, "bad.json")
            with open(bad_value, "w", encoding="utf-8") as fh:
                json.dump(dict(keybinds.DEFAULTS, sprint="???"), fh)
            with patch("builtins.print"):
                self.assertEqual(keybinds.load(bad_value), keybinds.DEFAULTS)

    def test_resolve_maps_logical_to_bound(self):
        custom = dict(keybinds.DEFAULTS, move_forward="up", map="tab")
        self.assertEqual(keybinds.resolve("w", custom), "up")
        self.assertEqual(keybinds.resolve("m", custom), "tab")
        self.assertEqual(keybinds.resolve("enter", custom), "enter")  # 非逻辑键原样返回
        self.assertEqual(keybinds.resolve("w", None), "w")


class KeybindIntegrationTests(unittest.TestCase):
    def make_bot(self, bindings):
        bot = PUBGSmartMarkerV9.__new__(PUBGSmartMarkerV9)
        bot.keybinds = dict(bindings)
        bot.running = True
        bot.is_paused = False
        bot.pubg_hwnd = 101
        bot._input_lock = threading.RLock()
        bot._ground_keys = dict.fromkeys(('w', 'shift', 'd'), False)
        return bot

    def test_ground_key_state_uses_logical_name_but_sends_bound_key(self):
        bot = self.make_bot(dict(keybinds.DEFAULTS, move_forward="up"))
        with patch('logic.bot.win32gui.GetForegroundWindow', return_value=101), \
                patch('logic.bot.pydirectinput.keyDown', return_value=True) as down, \
                patch('logic.bot.pydirectinput.keyUp', return_value=True) as up, \
                patch('builtins.print'):
            bot._set_ground_key('w', True)
            down.assert_called_once_with('up')
            self.assertTrue(bot._ground_keys['w'])
            bot.request_stop()
            up.assert_called_once_with('up', _pause=False)
            self.assertFalse(bot._ground_keys['w'])

    def test_apply_keybinds_releases_with_old_keys_first(self):
        bot = self.make_bot(dict(keybinds.DEFAULTS, move_forward="up"))
        bot._ground_keys['w'] = True
        with patch('logic.bot.pydirectinput.keyUp', return_value=True) as up, \
                patch('builtins.print'):
            bot.apply_keybinds(dict(keybinds.DEFAULTS, move_forward="i"))
        up.assert_called_once_with('up', _pause=False)
        self.assertEqual(bot.keybinds['move_forward'], 'i')

    def test_apply_keybinds_rejects_invalid(self):
        bot = self.make_bot(dict(keybinds.DEFAULTS))
        with self.assertRaises(ValueError):
            bot.apply_keybinds(dict(keybinds.DEFAULTS, map="not-a-key"))
        self.assertEqual(bot.keybinds['map'], 'm')

    def test_tap_and_interact_send_bound_keys(self):
        bot = self.make_bot(dict(keybinds.DEFAULTS, interact="g", jump="j"))
        bot.image_dir = 'image'
        with patch('logic.bot.win32gui.GetForegroundWindow', return_value=101), \
                patch('logic.bot.pydirectinput.keyDown', return_value=True) as down, \
                patch('logic.bot.pydirectinput.keyUp', return_value=True) as up, \
                patch('core.mixins.time.sleep'), \
                patch('builtins.print'):
            self.assertTrue(bot._ground_interact())
            bot._ground_press('space')  # 代码里写默认键名，由 resolve 映射到绑定键 j
        self.assertEqual([c.args[0] for c in down.call_args_list], ['g', 'j'])
        self.assertEqual([c.args[0] for c in up.call_args_list], ['g', 'j'])


if __name__ == '__main__':
    unittest.main()
