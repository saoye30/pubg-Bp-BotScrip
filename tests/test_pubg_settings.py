"""Guarded PUBG GameUserSettings editing tests (temporary files only)."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from core.pubg_settings import apply_settings, candidate_paths, display_size, read_values

SAMPLE = """[/Script/Engine.GameUserSettings]
ResolutionSizeX=1280
ResolutionSizeY=720
FullscreenMode=0
LastConfirmedFullscreenMode=0
PreferredFullscreenMode=0

[/Script/TslGame.TslGameUserSettings]
ScreenScale=100.000000
InGameFrameRateLimitType=Customizable
InGameCustomFrameRateLimit=90.000000
"""


class PubgSettingsTests(unittest.TestCase):
    def test_display_detection_uses_physical_pixels_and_existing_game_monitor(self):
        with patch('win32api.EnumDisplaySettings', return_value=SimpleNamespace(PelsWidth=3840, PelsHeight=2160)) as query, \
                patch('core.display.find_pubg_window', return_value=123) as find, \
                patch('win32api.MonitorFromWindow', return_value=456), \
                patch('win32api.GetMonitorInfo', return_value={'Device': 'secondary'}):
            self.assertEqual(display_size(), (3840, 2160))
            find.assert_not_called()
            self.assertIsNone(query.call_args.args[0])
            self.assertEqual(display_size(running=True), (3840, 2160))
            self.assertEqual(query.call_args.args[0], 'secondary')
            query.return_value.PelsWidth = 0
            with self.assertRaises(RuntimeError):
                display_size()

    def test_locate_candidates_use_windows_config_roots(self):
        paths = candidate_paths(r'C:\Users\test\AppData\Local')
        self.assertEqual(len(paths), 3)
        self.assertTrue(str(paths[0]).endswith('WindowsNoEditor\\GameUserSettings.ini'))

    def test_read_and_apply_performance_values_preserves_other_content_and_backup(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'GameUserSettings.ini'
            path.write_text(SAMPLE, encoding='utf-8')
            backup = apply_settings(path, fps=120, scale=90, running=False)
            values = read_values(path)
            self.assertEqual(values['InGameCustomFrameRateLimit'], '120.000000')
            self.assertEqual(values['ScreenScale'], '90.000000')
            self.assertIn('ResolutionSizeX=1280', path.read_text(encoding='utf-8'))
            self.assertEqual(backup.read_text(encoding='utf-8'), SAMPLE)

    def test_apply_template_updates_resolution_mode_and_creates_backup(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'GameUserSettings.ini'
            path.write_text(SAMPLE, encoding='utf-8')
            apply_settings(path, preset='1080p_borderless', running=False)
            values = read_values(path)
            self.assertEqual(values['ResolutionSizeX'], '1920')
            self.assertEqual(values['ResolutionSizeY'], '1080')
            self.assertEqual(values['FullscreenMode'], '1')
            self.assertTrue(path.with_suffix('.ini.codex-backup').is_file())

    def test_refuse_when_game_running_and_reject_invalid_values_without_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'GameUserSettings.ini'
            path.write_text(SAMPLE, encoding='utf-8')
            with self.assertRaises(RuntimeError):
                apply_settings(path, fps=120, running=True)
            with self.assertRaises(ValueError):
                apply_settings(path, fps=10, running=False)
            self.assertEqual(path.read_text(encoding='utf-8'), SAMPLE)

    def test_missing_section_fails_without_creating_backup_or_changing_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'GameUserSettings.ini'
            path.write_text('[OtherSection]\nValue=1\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                apply_settings(path, scale=90, running=False)
            self.assertFalse(path.with_suffix('.ini.codex-backup').exists())
            self.assertEqual(path.read_text(encoding='utf-8'), '[OtherSection]\nValue=1\n')


if __name__ == '__main__':
    unittest.main()
