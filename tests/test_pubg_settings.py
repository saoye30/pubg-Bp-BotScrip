"""Guarded PUBG GameUserSettings editing tests (temporary files only)."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from core.pubg_settings import apply_settings, candidate_paths, describe_settings, display_size, fixed_config, read_values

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
    def test_default_keys_patch_only_the_input_lists_and_keep_mouse_settings(self):
        raw = (b'\xef\xbb\xbf[/Script/TslGame.TslGameUserSettings]\r\n'
               b'CustomInputSettins=(ActionKeyList=((ActionName="Test,#;)",Keys=((Key=G),()))),'
               b'AxisKeyList=((AxisName="Move",Scale=-1,Keys=((Key=Down),()))),'
               b'MouseSensitiveList=((Name="Targeting",Sensitivity=45)),bHasKeySettingsChanged=True) ; keep\r\n'
               b'TslPersistantData=(Other=(X=1),CustomInputSettings=(ActionKeyList=((Key=H)),AxisKeyList=),Tail=7)\r\n'
               b'[ScalabilityGroups]\r\nsg.ResolutionQuality=85\r\n'
               b'[Other]\r\nCustomInputSettins=(ActionKeyList=((Key=W)))\r\n')
        result = fixed_config(raw)
        self.assertIn(b'CustomInputSettins=(ActionKeyList=(),AxisKeyList=(),MouseSensitiveList=((Name="Targeting",'
                      b'Sensitivity=45)),bHasKeySettingsChanged=False) ; keep\r\n', result)
        self.assertIn(b'Other=(X=1),CustomInputSettings=(ActionKeyList=(),AxisKeyList=),Tail=7', result)
        self.assertTrue(result.endswith(raw[raw.index(b'[Other]'):]))
        self.assertEqual(fixed_config(result), result)
        self.assertTrue(result.startswith(b'\xef\xbb\xbf'))
        self.assertNotIn(b'\n', result.replace(b'\r\n', b''))

    def test_read_summary_ignores_unrelated_sections_and_inactive_limits(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'GameUserSettings.ini'
            path.write_text(SAMPLE + 'LobbyFrameRateLimitType=Unlimited\nInGameFrameRateLimitType=DisplayBased\n'
                            'culturenAme = zh-CN # language\nColorBlindType=2\nbHasKeySettingsChanged=False\n'
                            '[Other]\nCultureName=en-US\nColorBlindType=0\nResolutionSizeX=999\n', encoding='utf8')
            text = describe_settings(read_values(path))
            for item in ('1280×720', '大厅 不限帧', '对局 跟随显示器', '简体中文', '色盲模式：开启', '键位：默认'):
                self.assertIn(item, text)
            self.assertNotIn('90 FPS', text)
        self.assertIn('对局 不限帧', describe_settings({'FrameRateLimit': '0.000000'}))
        self.assertIn('键位：未记录', describe_settings({}))
        self.assertIn('语言：—', describe_settings({}))
        self.assertIn('键位：自定义', describe_settings({
            'CustomInputSettins': '(AxisKeyList=)',
            'TslPersistantData': '(CustomInputSettings=(ActionKeyList=((Key=G))))',
        }))

    def test_damaged_input_is_not_replaced_by_a_partial_patch(self):
        raw = SAMPLE.encode() + b'CustomInputSettins=(ActionKeyList=((Key=G)),AxisKeyList=(\n'
        with self.assertRaisesRegex(ValueError, '键位'):
            fixed_config(raw)
        self.assertIn('键位：未知', describe_settings({'CustomInputSettins': '(ActionKeyList=('}))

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
