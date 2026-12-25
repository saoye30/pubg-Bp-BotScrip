"""使用模拟窗口和内存图片检查客户区与坐标，不截取真实桌面。"""
import unittest
from unittest.mock import patch

import numpy as np
import win32con
from PIL import Image

from core.display import (ClientArea, client_area, content_rect, describe_window, find_pubg_window,
                          map_to_virtual, map_view, normalize_frame, screen_point)
from core.mixins import MathMixin, WindowMixin
from core.window_focus import has_keyboard_focus, request_keyboard_focus


class KeyboardFocusTests(unittest.TestCase):
    def test_keyboard_focus_must_belong_to_the_active_game_or_its_child(self):
        def query(thread, info):
            self.assertEqual(thread, 0)
            info._obj.hwndActive, info._obj.hwndFocus = active, focus
            return True

        with patch('core.window_focus.ctypes.windll.user32.GetGUIThreadInfo', side_effect=query), \
                patch('core.window_focus.win32gui.IsChild', side_effect=lambda parent, child: child == 13):
            for active, focus, expected in [(12, 12, True), (12, 13, True), (12, None, False),
                                             (12, 99, False), (99, 12, False)]:
                self.assertEqual(has_keyboard_focus(12), expected)

    def test_uia_releases_node_and_com_when_request_fails(self):
        def from_handle(hwnd, node):
            self.assertEqual(hwnd.value, 12)
            node._obj.value = 17
            return 0

        with patch('core.window_focus.ctypes.WinDLL') as dll, patch('core.window_focus.pythoncom') as com:
            uia = dll.return_value
            uia.UiaNodeFromHandle.side_effect = from_handle
            uia.UiaSetFocus.side_effect = OSError('unavailable')
            with self.assertRaises(OSError):
                request_keyboard_focus(12)
            uia.UiaNodeRelease.assert_called_once_with(uia.UiaSetFocus.call_args.args[0])
            com.CoUninitialize.assert_called_once_with()


class DisplayTests(unittest.TestCase):
    def setUp(self):
        self.gui = self.enterContext(patch('core.display.win32gui'))
        self.gui.error = OSError
        self.gui.IsWindow.return_value = True
        self.gui.IsIconic.return_value = False
        self.gui.GetClientRect.return_value = (0, 0, 1280, 720)
        self.gui.ClientToScreen.return_value = (40, 61)
        api = self.enterContext(patch('core.display.win32api'))
        self.monitor = api.GetMonitorInfo
        self.monitor.return_value = {'Monitor': (0, 0, 1920, 1080), 'Flags': 1}
        self.grab = self.enterContext(patch('core.mixins.ImageGrab.grab'))
        self.bot = WindowMixin()
        self.bot.running, self.bot.is_paused = True, False
        self.bot._monitor_focus = False
        self.has_focus = self.enterContext(patch('core.mixins.has_keyboard_focus', return_value=True))
        self.focus = self.enterContext(patch('core.mixins.request_keyboard_focus'))
        self.bot.pubg_hwnd, self.bot.MAP_SIZE = 12, 1080

    def test_discovery_rejects_dashboard_explorer_and_title_only_matches(self):
        self.gui.IsWindowVisible.return_value = True
        titles = {1: 'PUBG BP Bot · 控制中心', 2: 'pubg-Bp-BotScrip', 3: 'PUBG：绝地求生 ',
                  4: 'PUBG: BATTLEGROUNDS', 5: 'PUBG：绝地求生 '}
        self.gui.GetWindowText.side_effect = titles.get
        self.gui.GetClassName.side_effect = lambda h: 'UnrealWindow' if h in (4, 5) else 'TkTopLevel'
        self.gui.GetForegroundWindow.return_value = 4
        handles = [1, 2, 3, 4]
        self.gui.EnumWindows.side_effect = lambda callback, arg: [callback(h, arg) for h in handles]
        names = {1: 'pythonw.exe', 2: 'explorer.exe', 3: 'steam.exe', 4: 'other.exe', 5: 'TslGame.exe'}
        with patch('core.display.win32process.GetWindowThreadProcessId', side_effect=lambda h: (0, h)), \
                patch('core.display.psutil.Process') as proc:
            from unittest.mock import Mock
            proc.side_effect = lambda pid: Mock(**{'name.return_value': names[pid]})
            self.assertEqual(find_pubg_window(), 0)
            handles.append(5)
            self.assertEqual(find_pubg_window(), 5)
            self.gui.IsWindowVisible.side_effect = lambda h: h != 5
            self.assertEqual(find_pubg_window(), 0)

    def _mock_game_windows(self, handles, foreground):
        self.gui.EnumWindows.side_effect = lambda callback, arg: [callback(h, arg) for h in handles]
        self.gui.IsWindowVisible.return_value = True
        self.gui.GetClassName.return_value = 'UnrealWindow'
        self.gui.GetWindowText.return_value = 'PUBG'
        self.gui.GetForegroundWindow.return_value = foreground
        self.enterContext(patch('core.display.win32process.GetWindowThreadProcessId', return_value=(1, 42)))
        proc = self.enterContext(patch('core.display.psutil.Process'))
        proc.return_value.name.return_value = 'TslGame.exe'

    def test_discovery_prefers_foreground_game_over_larger_or_equal_startup_window(self):
        self._mock_game_windows([20, 10], foreground=10)
        for startup_size in [(1920, 1080), (1280, 720)]:
            with self.subTest(startup_size=startup_size):
                rects = {10: (0, 0, 1280, 720), 20: (0, 0, *startup_size)}
                self.gui.GetClientRect.side_effect = rects.__getitem__
                self.assertEqual(find_pubg_window(), 10)

    def test_discovery_prefers_usable_unreal_over_foreground_title_match(self):
        self._mock_game_windows([10, 20], foreground=20)
        self.gui.GetClassName.side_effect = lambda h: 'UnrealWindow' if h == 10 else 'Startup'
        self.assertEqual(find_pubg_window(), 10)

    def test_discovery_empty_foreground_unreal_does_not_hide_usable_title_match(self):
        self._mock_game_windows([10, 20], foreground=20)
        self.gui.GetClassName.side_effect = lambda h: 'UnrealWindow' if h == 20 else 'Startup'
        rects = {10: (0, 0, 1280, 720), 20: (0, 0, 0, 720)}
        self.gui.GetClientRect.side_effect = rects.__getitem__
        self.assertEqual(find_pubg_window(), 10)

    def test_discovery_minimized_window_is_only_a_restore_fallback(self):
        handles = [10, 20]
        self._mock_game_windows(handles, foreground=20)
        self.gui.IsIconic.side_effect = lambda h: h == 20
        rects = {10: (0, 0, 1280, 720), 20: (0, 0, 1920, 1080)}
        self.gui.GetClientRect.side_effect = rects.__getitem__
        self.assertEqual(find_pubg_window(), 10)
        handles.remove(10)
        rects[20] = (0, 0, 0, 0)
        self.assertEqual(find_pubg_window(), 20)

    def test_startup_falls_back_to_window_focus_without_mouse_input(self):
        self.bot.find_pubg_window = lambda: 12
        with patch('core.mixins.win32gui') as gui, patch('core.mixins.time.sleep'), \
                patch('core.mixins.win32api.mouse_event') as mouse:
            gui.IsWindow.return_value = True
            gui.IsIconic.return_value = False
            gui.GetForegroundWindow.return_value = 99
            gui.error = OSError
            gui.SetForegroundWindow.side_effect = OSError('foreground denied')
            self.focus.side_effect = lambda hwnd: setattr(gui.GetForegroundWindow, 'return_value', hwnd)
            self.assertTrue(self.bot.bring_pubg_to_front())
            self.focus.assert_called_once_with(12)
            mouse.assert_not_called()
            gui.SetWindowPos.assert_not_called()

    def test_foreground_without_keyboard_focus_is_not_ready(self):
        self.bot.find_pubg_window = lambda: 12
        self.has_focus.return_value = False
        with patch('core.mixins.win32gui') as gui, patch('core.mixins.time.sleep'):
            gui.IsWindow.return_value = True
            gui.IsIconic.return_value = False
            gui.GetForegroundWindow.return_value = 12
            self.assertFalse(self.bot.bring_pubg_to_front())
            self.focus.assert_called_once_with(12)

    def test_stop_during_delayed_focus_does_not_accept_or_retry(self):
        self.bot.find_pubg_window = lambda: 12
        self.has_focus.return_value = False

        def stop(_):
            self.bot.running = False
            self.has_focus.return_value = True

        with patch('core.mixins.win32gui') as gui, patch('core.mixins.time.sleep', side_effect=stop) as sleep:
            gui.IsWindow.return_value = True
            gui.IsIconic.return_value = False
            gui.GetForegroundWindow.return_value = 12
            self.assertFalse(self.bot.bring_pubg_to_front())
            self.focus.assert_called_once_with(12)
            sleep.assert_called_once()
            gui.SetForegroundWindow.assert_not_called()

    def test_restore_minimized_game_does_not_request_focus_again_if_already_active(self):
        self.bot.find_pubg_window = lambda: 12
        with patch('core.mixins.win32gui') as gui, patch('core.mixins.time.sleep'):
            gui.IsWindow.return_value = True
            gui.IsIconic.side_effect = [True, False]
            gui.GetForegroundWindow.side_effect = [99, 12]
            self.assertTrue(self.bot.bring_pubg_to_front())
            gui.ShowWindow.assert_called_once_with(12, win32con.SW_RESTORE)
            gui.SetForegroundWindow.assert_not_called()
            self.focus.assert_not_called()

    def test_no_fallback_on_replaced_window_or_stopped_startup(self):
        with patch('core.mixins.win32gui') as gui, patch('core.mixins.time.sleep') as sleep:
            gui.IsWindow.return_value = True
            gui.IsIconic.return_value = False
            gui.GetForegroundWindow.return_value = 99
            self.bot.find_pubg_window = iter([12, 13]).__next__
            self.assertFalse(self.bot.bring_pubg_to_front())
            self.bot.find_pubg_window = lambda: 12
            gui.SetForegroundWindow.reset_mock()
            sleep.side_effect = lambda _: setattr(self.bot, 'running', False)
            self.assertFalse(self.bot.bring_pubg_to_front())
            gui.SetForegroundWindow.assert_called_once_with(12)
            self.focus.assert_not_called()

    def test_bring_pubg_to_front_uses_verified_foreground_request(self):
        self.bot.find_pubg_window = lambda: 12
        with patch('core.mixins.win32gui') as focus_gui:
            focus_gui.IsWindow.return_value = True
            focus_gui.IsIconic.return_value = False
            focus_gui.GetForegroundWindow.side_effect = [99, 12]
            self.assertTrue(self.bot.bring_pubg_to_front())
        focus_gui.BringWindowToTop.assert_called_once_with(12)
        focus_gui.SetForegroundWindow.assert_called_once_with(12)
        focus_gui.SetWindowPos.assert_not_called()

    def test_bring_pubg_to_front_does_not_attach_threads_or_force_topmost(self):
        self.bot.find_pubg_window = lambda: 12
        with patch('core.mixins.win32gui') as focus_gui, patch('core.mixins.time.sleep'), patch('builtins.print'):
            focus_gui.IsWindow.return_value = True
            focus_gui.IsIconic.return_value = False
            focus_gui.GetForegroundWindow.return_value = 99
            self.assertFalse(self.bot.bring_pubg_to_front())
        self.assertEqual(focus_gui.SetForegroundWindow.call_count, 3)
        focus_gui.SetWindowPos.assert_not_called()

    def test_capture_and_screen_points_use_same_real_origin(self):
        self.grab.return_value = Image.new('RGB', (1280, 720), (10, 20, 30))
        frame, info = self.bot.capture_game_screen()
        self.grab.assert_called_once_with(bbox=(40, 61, 1320, 781), all_screens=False)
        self.assertEqual(frame.shape, (1080, 1920, 3))
        self.assertEqual(frame[0, 0].tolist(), [30, 20, 10])
        self.assertEqual(screen_point(info, 960, 540), (680, 421))
        self.assertEqual(MathMixin().convert_to_screen((540, 540), info), (680, 421))

    def test_secondary_monitor_and_negative_coordinates(self):
        self.monitor.return_value = {'Monitor': (-1920, 0, 0, 1080), 'Flags': 0}
        self.gui.ClientToScreen.return_value = (-1800, 40)
        self.grab.return_value = Image.new('RGB', (1280, 720))
        _, info = self.bot.capture_game_screen()
        self.grab.assert_called_once_with(bbox=(-1800, 40, -520, 760), all_screens=True)
        self.assertEqual(screen_point(info, 960, 540), (-1160, 400))

    def test_all_common_resolutions_are_automatically_supported(self):
        for width, height in ((1280, 720), (1920, 1080), (2560, 1440),
                              (3840, 2160), (1280, 800), (3440, 1440)):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            normalized = normalize_frame(frame, (width, height))
            self.assertEqual(normalized.shape, (1080, 1920, 3))
            info = ClientArea((17, -23), (width, height), False).window_info(1080)
            self.assertEqual(screen_point(info, 960, 540), (17 + width // 2, -23 + height // 2))
            self.assertFalse(ClientArea((0, 0), (width, height), True).warning)

    def test_resize_and_move_between_frames_updates_off_center_clicks(self):
        self.monitor.return_value = {'Monitor': (0, 0, 4096, 2304), 'Flags': 1}
        for width, height, x, y in [(1920, 1080, 0, 0), (2560, 1440, 57, 63),
                                   (3840, 2160, 0, 0), (1366, 768, 45, 60), (1280, 800, 21, 8)]:
            with self.subTest(size=(width, height)):
                self.gui.GetClientRect.return_value = (0, 0, width, height)
                self.gui.ClientToScreen.return_value = (x, y)
                shot = Image.new('RGB', (width, height), (25, 25, 25))
                px, py = width * 7 // 8, height // 4
                shot.paste((200, 0, 0), (px-4, py-4, px+5, py+5))
                self.grab.return_value = shot
                frame, info = self.bot.capture_game_screen()
                self.assertGreater(frame[270, 1680, 2], 180)
                self.assertEqual(screen_point(info, 1680, 270), (x + px, y + py))
                self.assertIn('自动适配', describe_window(12, compact=True))

    def test_change_during_capture_discards_frame_then_recovers(self):
        self.gui.ClientToScreen.side_effect = [(40, 61), (90, 56), (90, 56), (90, 56)]
        self.grab.return_value = Image.new('RGB', (1280, 720))
        with patch('builtins.print'):
            self.assertEqual(self.bot.capture_game_screen(), (None, None))
            _, info = self.bot.capture_game_screen()
        self.assertEqual(screen_point(info, 480, 270), (410, 236))

    def test_black_bars_adjust_both_image_and_screen_coordinates(self):
        self.monitor.return_value = {'Monitor': (0, 0, 3840, 2160), 'Flags': 1}
        for w, h, x, y in [(3440, 1440, 440, 0), (1920, 1200, 0, 60)]:
            self.gui.GetClientRect.return_value = (0, 0, w, h)
            shot = Image.new('RGB', (w, h))
            shot.paste((120, 60, 30), (x, y, w-x, h-y))
            self.grab.return_value = shot
            frame, info = self.bot.capture_game_screen()
            self.assertEqual(info['real_client_size'], (w, h))
            self.assertEqual(info['content_size'], (w-2*x, h-2*y))
            self.assertEqual(frame[0, 0].tolist(), [30, 60, 120])
            self.assertEqual(screen_point(info, 0, 0), (40+x, 61+y))
            self.assertIs(map_view(frame, info), frame)

    def test_dark_and_one_sided_scenes_are_not_cropped(self):
        rgb = np.zeros((800, 1280, 3), np.uint8)
        self.assertEqual(content_rect(rgb), (0, 0, 1280, 800))
        rgb[40:] = 100
        self.assertEqual(content_rect(rgb), (0, 0, 1280, 800))

    def test_native_aspect_map_image_and_click_share_centered_square(self):
        for w, h in [(3440, 1440), (1280, 800), (1024, 768), (1920, 1051), (2560, 1440)]:
            with self.subTest(size=(w, h)):
                info = ClientArea((100, 50), (w, h), False).window_info(1080)
                side = min(w, h)
                left, top = (w-side)//2, (h-side)//2
                for mx, my in [(0, 0), (270, 810), (1079, 1079)]:
                    sx, sy = MathMixin().convert_to_screen((mx, my), info)
                    self.assertAlmostEqual(sx, 100 + left + mx * side / 1080, delta=1)
                    self.assertAlmostEqual(sy, 50 + top + my * side / 1080, delta=1)
                frame = np.zeros((h, w, 3), np.uint8)
                px, py = left + side//4, top + 3*side//4
                frame[py-4:py+5, px-4:px+5] = 200
                corrected = map_view(normalize_frame(frame), info)
                self.assertGreater(corrected[810, 420+270, 0], 180)
                self.assertEqual(screen_point(info, *map_to_virtual(info, 690, 810)),
                                 MathMixin().convert_to_screen((270, 810), info))

    def test_title_bar_height_does_not_change_game_client_geometry(self):
        self.gui.GetClientRect.return_value = (0, 0, 1920, 1051)
        self.gui.ClientToScreen.return_value = (0, 29)
        self.assertIn('自动缩放', describe_window(12))
        self.assertEqual(client_area(12).bbox, (0, 29, 1920, 1080))
        self.assertEqual(screen_point(client_area(12).window_info(1080), 960, 540), (960, 554))
        for size in [(1280, 720), (1920, 1080), (2560, 1440)]:
            self.assertFalse(ClientArea((0, 0), size, True).warning)
        self.grab.assert_not_called()

    def test_clipped_minimized_or_partial_images_do_not_generate_click_coordinates(self):
        with patch('builtins.print') as log:
            self.gui.ClientToScreen.return_value = (-1, 30)
            for _ in range(2):
                self.assertEqual(self.bot.capture_game_screen(), (None, None))
            log.assert_called_once()
            self.gui.IsIconic.return_value = True
            self.assertEqual(self.bot.capture_game_screen(), (None, None))
            self.grab.assert_not_called()
            self.gui.IsIconic.return_value = False
            self.gui.ClientToScreen.return_value = (0, 0)
            self.grab.return_value = Image.new('RGB', (1200, 720))
            self.assertEqual(self.bot.capture_game_screen(), (None, None))
