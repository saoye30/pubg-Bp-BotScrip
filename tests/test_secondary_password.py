"""模拟验证弹窗、窗口和鼠标。测试只用合成数字串与临时配置。"""
from pathlib import Path
from threading import RLock
from unittest.mock import Mock, call, patch
import json
import unittest

import cv2
import numpy as np
import pytest

from core.display import normalize_frame
from core.strategy import StrategySettings, load_strategy, save_strategy, validate_password
from logic.bot import PUBGSmartMarkerV9


@pytest.mark.parametrize('value', ['12345', '012345678', '１２３４５６', '12 456', '1a3456', 123456, None])
def test_bad_password(value):
    with pytest.raises(ValueError):
        validate_password(value)


def test_protected_storage_and_legacy_migration(tmp_path):
    path = tmp_path / 'settings.json'
    pin = '00700123'
    path.write_text(json.dumps(dict(secondary_password=pin, daily_supply_time='13:57')), encoding='utf-8')
    settings = load_strategy(path)
    assert settings.secondary_password == pin
    assert pin not in repr(settings)
    save_strategy(settings, path)
    data = json.loads(path.read_text(encoding='utf-8'))
    assert 'secondary_password' not in data and pin not in str(data)
    assert load_strategy(path) == settings
    data.update(secondary_password_dpapi='invalid blob', secondary_password=pin)
    path.write_text(json.dumps(data), encoding='utf-8')
    assert load_strategy(path) == StrategySettings(daily_supply_time='13:57')
    save_strategy(StrategySettings(), path)
    assert 'secondary_password' not in path.read_text(encoding='utf-8')


class PasswordDialogTests(unittest.TestCase):
    def setUp(self):
        bot = self.bot = PUBGSmartMarkerV9.__new__(PUBGSmartMarkerV9)
        bot.running, bot.is_paused, bot.pubg_hwnd = True, False, 91
        bot._input_lock, bot._ground_keys = RLock(), None
        bot._wait_while_running = Mock(return_value=True)
        bot.secondary_password = '001234'
        bot.human_click = Mock()
        bot.image_dir = str(Path(__file__).resolve().parents[1] / 'image')
        self.dialog = bot.password_dialog
        self.info = {'screen_pos': (0, 0), 'border': (0, 0), 'real_client_size': (1920, 1080)}
        self.enterContext(patch('logic.bot.win32gui.GetForegroundWindow', return_value=91))
        self.enterContext(patch('logic.bot.win32gui.IsIconic', return_value=False))
        self.log = self.enterContext(patch('builtins.print'))
        self.move = self.enterContext(patch('logic.bot.win32api.SetCursorPos'))
        self.enterContext(patch('logic.bot.win32gui.GetCursorPos', side_effect=lambda: self.move.call_args.args[0]))

    def frame(self, count=0, layout='6752809143', enabled=True):
        im = np.full((1080, 1920), 28, np.uint8)
        im[241:293, 760:1060] = self.dialog.title
        if not count:
            im[339:369, 751:877] = self.dialog.empty
        for n in range(count):
            cv2.circle(im, (760 + 14*n, 353), 4, 215, -1)
        for i, digit in enumerate(layout):
            x, y = 740 + i % 5 * 66, 447 + i // 5 * 66
            im[y-12:y+12, x-10:x+10] = self.dialog.keys[int(digit)]
        if enabled and count >= 6:
            im[690:745, 801:1019] = self.dialog.confirm
        return cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)

    def test_reordered_keys_and_normalized_frames(self):
        for layout in ('6752809143', '9876543210'):
            frame = self.frame(layout=layout)
            for size in ((1920, 1080), (1280, 720), (2560, 1440)):
                with self.subTest(size=size, layout=layout):
                    image = normalize_frame(cv2.resize(frame, size))
                    action = self.dialog.action(image, {'content_size': size}, 0, '0')
                    index = layout.index('0')
                    self.assertEqual(action, ('key', (740 + 66*(index % 5), 447 + 66*(index // 5))))

    def test_one_submission_repeated_digits_and_no_secret_in_logs(self):
        bot = self.bot
        bot.capture_game_screen = Mock(side_effect=lambda: (self.frame(bot.human_click.call_count), self.info))
        self.assertTrue(bot.handle_password_input(self.frame(), self.info))
        self.assertEqual(bot.human_click.call_count, 7)
        self.assertEqual(bot._wait_while_running.call_args_list[:3], [call(1.)] * 3)
        self.assertEqual([c.args[0] for c in self.move.call_args_list],
                         [(740, 513), (740, 513), (872, 513), (938, 447), (1004, 513), (938, 513), (910, 717)])
        bot.capture_game_screen = Mock(return_value=(self.frame(), self.info))
        self.assertTrue(bot.handle_password_input(self.frame(), self.info))
        self.assertTrue(bot.running)
        self.assertTrue(bot.is_paused)
        self.assertEqual(bot.human_click.call_count, 7)
        self.assertNotIn(bot.secondary_password, str(self.log.call_args_list))

    def test_no_generic_confirm_or_incomplete_keyboard(self):
        self.assertIsNone(self.dialog.action(self.frame(6, enabled=False), self.info, 6))
        self.assertIsNone(self.dialog.action(self.frame(5), self.info, 5))
        self.assertIsNone(self.dialog.action(self.frame(layout='0123456788'), self.info, 0, '1'))
        self.assertIsNone(self.dialog.action(self.frame(1), self.info, 0, '1'))
        self.assertIsNone(self.dialog.action(self.frame(7), self.info, 6))
        self.assertFalse(self.bot.handle_password_input(np.zeros_like(self.frame()), self.info))
        self.bot.human_click.assert_not_called()

    def test_no_dialog_never_waits_even_when_password_is_configured(self):
        bot = self.bot
        bot.capture_game_screen = Mock()
        blank = np.zeros_like(self.frame())
        for _ in range(3):
            self.assertFalse(bot.handle_password_input(blank, self.info))
        bot._wait_while_running.assert_not_called()
        bot.capture_game_screen.assert_not_called()
        self.assertFalse(bot.is_paused)
        self.assertFalse(getattr(bot, 'password_attempted', False))

    def test_title_or_unfinished_keyboard_is_not_enough_to_pause(self):
        bot = self.bot
        bot.secondary_password = ''
        title = self.frame()
        title[310:] = 28
        for frame in (title, self.frame(layout='0123456788')):
            self.assertTrue(bot.handle_password_input(frame, self.info))
            self.assertFalse(bot.is_paused)
            self.assertFalse(getattr(bot, 'password_attempted', False))
        bot.human_click.assert_not_called()

    def test_transient_dialog_does_not_consume_later_opportunity(self):
        bot = self.bot
        frame = self.frame()
        blank = np.zeros_like(frame)
        for changed in (blank, self.frame(layout='0123456789'), self.frame(1)):
            bot.capture_game_screen = Mock(side_effect=[(frame, self.info), (changed, self.info)])
            self.assertTrue(bot.handle_password_input(frame, self.info))
            self.assertFalse(bot.is_paused)
            self.assertFalse(getattr(bot, 'password_attempted', False))
            bot.human_click.assert_not_called()
        self.assertFalse(bot.handle_password_input(blank, self.info))
        bot.capture_game_screen = Mock(side_effect=lambda: (self.frame(bot.human_click.call_count), self.info))
        self.assertTrue(bot.handle_password_input(frame, self.info))
        self.assertEqual(bot.human_click.call_count, 7)

    def test_stop_during_settle_cancels_before_capture(self):
        bot = self.bot
        bot.capture_game_screen = Mock()
        bot._wait_while_running.side_effect = lambda _: bot.request_stop()
        self.assertTrue(bot.handle_password_input(self.frame(), self.info))
        bot.capture_game_screen.assert_not_called()
        bot.human_click.assert_not_called()
        self.assertFalse(bot.running)
        self.assertFalse(bot.is_paused)

    def test_changed_key_before_click_pauses_without_input(self):
        self.bot.capture_game_screen = Mock(side_effect=[(self.frame(), self.info)] * 3 + [
            (self.frame(layout='0123456789'), self.info)])
        self.bot.handle_password_input(self.frame(), self.info)
        self.bot.human_click.assert_not_called()
        self.assertTrue(self.bot.running)
        self.assertTrue(self.bot.is_paused)

    def test_delayed_progress_rechecks_without_duplicate_input(self):
        bot = self.bot
        def capture():
            count = bot.human_click.call_count
            if bot.capture_game_screen.call_count == 5:
                count = 0
            return self.frame(count), self.info
        bot.capture_game_screen = Mock(side_effect=capture)
        self.assertTrue(bot.handle_password_input(self.frame(), self.info))
        self.assertEqual(bot.human_click.call_count, 7)
        self.assertTrue(bot.running)

    def test_window_move_between_digits_cancels_rest(self):
        self.bot.capture_game_screen = Mock(side_effect=[(self.frame(), self.info)] * 4 + [
            (self.frame(1), dict(self.info, screen_pos=(10, 0)))])
        self.bot.handle_password_input(self.frame(), self.info)
        self.bot.human_click.assert_called_once_with(move=False)
        self.assertTrue(self.bot.running)
        self.assertTrue(self.bot.is_paused)

    def test_training_waits_for_manual_verification_and_resumes_on_fresh_frames(self):
        bot = self.bot
        dialog = self.frame(1)
        island = np.zeros_like(dialog)
        bot.capture_game_screen = Mock(side_effect=[(dialog, self.info)] * 4 + [(island, self.info)] * 2)
        bot.training_vision = Mock()
        bot.training_vision.lobby_action.return_value = None
        bot.training_ready = Mock(return_value=True)
        bot.close_activity_popup = bot.loading_visible = Mock(return_value=False)
        bot.find_image = Mock(return_value=(False, None))

        def wait(_):
            if bot.is_paused:
                self.assertTrue(bot.running)
                self.assertIn('HOME', bot.pause_hint)
                bot.training_vision.lobby_action.assert_not_called()
                bot.toggle_pause()  # 模拟已在前台手动完成验证后按 HOME。
            return bot.running

        bot._wait_while_running.side_effect = wait
        self.assertTrue(bot.enter_training())
        self.assertTrue(bot.running)
        self.assertFalse(bot.is_paused)
        self.assertTrue(bot.password_attempted)
        bot.human_click.assert_not_called()

    def test_early_resume_does_not_fill_again_and_stop_still_works(self):
        bot = self.bot
        bot.capture_game_screen = Mock(return_value=(self.frame(1), self.info))
        bot.handle_password_input(self.frame(1), self.info)
        self.assertTrue(bot.is_paused)
        bot.toggle_pause()
        bot.capture_game_screen.return_value = self.frame(), self.info
        bot.handle_password_input(self.frame(), self.info)
        self.assertTrue(bot.running)
        self.assertTrue(bot.is_paused)
        bot.human_click.assert_not_called()
        bot.request_stop()
        self.assertFalse(bot.running)
        self.assertFalse(bot.is_paused)

    def test_missing_progress_pauses_instead_of_retrying(self):
        self.bot.capture_game_screen = Mock(return_value=(self.frame(), self.info))
        self.bot.handle_password_input(self.frame(), self.info)
        self.bot.human_click.assert_called_once_with(move=False)
        self.assertTrue(self.bot.running)
        self.assertTrue(self.bot.is_paused)
