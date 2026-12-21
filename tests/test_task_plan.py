"""Regression tests for the bundled map layers and point-library adaptation."""
import json
import tempfile
import unittest
from pathlib import Path
from datetime import datetime, timezone

from PIL import Image
from unittest.mock import patch

from logic.bot import PUBGSmartMarkerV9

from core.task_plan import (MAP_CODES, MAP_NAMES, MAP_SIZE, OFFSET_X, REFERENCE,
                            TaskPlan, apply_profile, clean_points, load_plan, preview,
                            discover_reference, profiles, read_template, save_plan)


@unittest.skipUnless((REFERENCE/'launcher_extracted'/'dianwei.json').is_file(),
                     'optional _unpacked reference files are not present')
class BundledMapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan, cls.points = read_template()
        cls.groups = profiles(cls.points)

    def test_reference_discovery_uses_neutral_resource_markers(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = root/'local-assets'/'_unpacked'
            (data/'launcher_extracted').mkdir(parents=True)
            (data/'files'/'定时调度').mkdir(parents=True)
            (data/'launcher_extracted'/'dianwei.json').write_text('{}', encoding='utf-8')
            (data/'files'/'定时调度'/'config.json').write_text('{}', encoding='utf-8')
            self.assertEqual(discover_reference(root), data)

    def test_all_six_prefixes_and_point_counts_match_reference(self):
        self.assertEqual(MAP_NAMES, {'alg': '艾伦格', 'mlm': '米拉玛', 'rd': '荣都',
                                     'sn': '萨诺', 'tg': '泰戈', 'whd': '维寒迪'})
        self.assertEqual({name: len([p for p in self.points if p['map'] == name])
                          for name in MAP_CODES},
                         {'艾伦格': 21, '米拉玛': 15, '荣都': 24, '萨诺': 2, '泰戈': 26, '维寒迪': 8})
        for code, name in MAP_NAMES.items():
            map_points = [p for p in self.points if p['map'] == name]
            row = map_points[0]
            for alias in (code, code.upper()):
                adapted = clean_points([dict(row, map=alias)])
                self.assertEqual(adapted[0]['map'], name)
                self.assertEqual((adapted[0]['x'], adapted[0]['y']), (row['x'], row['y']))
            for layer in ('ai', 'guo'):
                path = REFERENCE/'client_files'/'images'/f'{code}-{layer}.bmp'
                with Image.open(path) as image:
                    self.assertEqual((image.format, image.size), ('BMP', (1080, 1080)))

    def test_reference_route_schema_is_validated_and_preserved(self):
        point = next(p for p in self.points if any(
            isinstance(step[0], float) for step in json.loads(p['resource_path_raw'])[4]))
        original = json.loads(point['resource_path_raw'])
        self.assertEqual(len(original), 7)
        self.assertIsInstance(original[4], list)
        self.assertTrue(all(type(value) is int for value in original[5:7]))
        cleaned = clean_points([point])[0]
        self.assertEqual(cleaned['resource_path_raw'], point['resource_path_raw'])
        self.assertEqual(json.loads(cleaned['resource_path_raw']), original)
        broken = dict(point, resource_path_raw=json.dumps(original[:6]))
        with self.assertRaises(ValueError):
            clean_points([broken])
        broken_route = json.loads(point['resource_path_raw'])
        broken_route[4][0][0] = 99
        with self.assertRaises(ValueError):
            clean_points([dict(point, resource_path_raw=json.dumps(broken_route))])

    def test_profiles_preserve_point_coordinates_and_centered_capture_offset(self):
        point = next(p for p in self.points if p['point_type'] == 'bp')
        group = point['map'] + ' · BP'
        target = next(t for t in self.groups[group] if t['id'] == point['point_id'])
        self.assertEqual((target['x'], target['y']), (point['x']-OFFSET_X, point['y']))
        self.assertEqual((MAP_SIZE, OFFSET_X), (1080, 420))
        bot = type('Bot', (), {'MAP_SIZE': 1080, 'ref_width': 1080, 'ref_height': 1080})()
        self.assertEqual(PUBGSmartMarkerV9.transform_coordinates(bot, target['x'], target['y']),
                         (target['x'], target['y']))

    def test_apply_profile_resets_prior_match_and_never_mix_maps(self):
        bot = type('Bot', (), {'initial_target_coords': (1, 2), 'best_jump_point_coords': (3, 4),
                               'current_target_id': 9, 'has_marked_this_match': True,
                               'is_waiting_for_jump': True})()
        apply_profile(bot, self.points, '泰戈 · BP')
        self.assertEqual((bot.MAP_SIZE, bot.ref_width, bot.ref_height), (1080, 1080, 1080))
        self.assertTrue(all(t['name'].startswith('泰戈 · BP') for t in bot.target_points))
        self.assertIsNone(bot.initial_target_coords)
        self.assertIsNone(bot.best_jump_point_coords)
        self.assertIsNone(bot.current_target_id)
        self.assertFalse(bot.has_marked_this_match or bot.is_waiting_for_jump)

    def test_reference_preview_is_map_specific_and_uses_only_available_profiles(self):
        for name, code in MAP_CODES.items():
            profile = name + ' · BP'
            image = preview(profile, self.groups[profile])
            self.assertEqual(image.size, (324, 324))
        self.assertEqual({k: len(v) for k, v in self.groups.items()},
                         {'艾伦格 · BP': 16, '米拉玛 · BP': 7, '荣都 · BP': 16,
                          '萨诺 · BP': 0, '泰戈 · BP': 11, '维寒迪 · BP': 8})
        self.assertTrue(all('经验' not in key and '内置' not in key for key in self.groups))

    def test_invalid_saved_profile_recovers_from_reference(self):
        data = dict(self.plan.__dict__, profile='not-a-map', points=self.points)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'task_plan.json'
            path.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
            loaded, points = load_plan(path)
        self.assertEqual(loaded.profile, self.plan.profile)
        self.assertEqual(points, self.points)

    def test_removed_builtin_profile_migrates_without_dropping_schedule(self):
        data = dict(self.plan.__dict__, profile='内置 · 艾伦格厕所', enabled=True,
                    start='09:30', stop='21:30', points=self.points)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'task_plan.json'
            path.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
            loaded, points = load_plan(path)
        self.assertEqual(loaded.profile, '艾伦格 · BP')
        self.assertTrue(loaded.enabled)
        self.assertEqual((loaded.start, loaded.stop), ('09:30', '21:30'))
        self.assertEqual(points, self.points)

    def test_missing_or_corrupt_reference_falls_back_without_blocking_startup(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = root/'task_plan.json'
            config.write_text('{broken', encoding='utf-8')
            with patch('core.task_plan.REFERENCE', root/'missing-reference'):
                plan, points = load_plan(config)
        self.assertEqual(plan.profile, '艾伦格 · BP')
        self.assertEqual(points, [])

    def test_schedule_uses_beijing_time_and_fires_once_per_day(self):
        plan = TaskPlan(enabled=True, start='15:00', stop='12:00', profile=self.plan.profile)
        start = datetime(2026, 12, 20, 7, 0, tzinfo=timezone.utc)
        due = plan.due(start)
        self.assertEqual(due[0], 'start')
        self.assertIsNone(due[1].due(start))
        stop = datetime(2026, 12, 20, 4, 0, tzinfo=timezone.utc)
        due = plan.due(stop)
        self.assertEqual(due[0], 'stop')
        previous = datetime(2026, 12, 20, 3, 59, tzinfo=timezone.utc)
        self.assertEqual(plan.due(stop, previous)[0], 'stop')

    def test_invalid_profile_save_is_rejected_without_overwriting_current_plan(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'task_plan.json'
            save_plan(self.plan, self.points, path)
            before = path.read_bytes()
            with self.assertRaises(ValueError):
                save_plan(TaskPlan(profile='missing'), self.points, path)
            self.assertEqual(path.read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
