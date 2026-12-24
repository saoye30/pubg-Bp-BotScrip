"""Regression tests for the bundled map layers and point-library adaptation."""
import json
import tempfile
import unittest
from pathlib import Path
from datetime import datetime, timezone

from unittest.mock import patch

from logic.bot import PUBGSmartMarkerV9

from core.task_plan import (EXTRA_LIBRARY, merge_landmarks, MAP_CODES, MAP_NAMES, MAP_SIZE, OFFSET_X, REFERENCE,
                            TaskPlan, apply_profile, clean_points, load_plan, preview,
                            discover_reference, profiles, read_points, save_plan)


class LandmarkTests(unittest.TestCase):
    def test_landmarks_deduplicate_without_losing_houses_at_exp_coordinates(self):
        source = clean_points([dict(map='萨诺', point_type='exp', point_id=1, x=798, y=435)])
        house = {'地图': '萨诺', '资源类型': '萨诺房区', '资源点位': [798, 435, 920, 495]}
        toilet = {'地图': '萨诺', '资源类型': '萨诺厕所', '资源点位': [1212, 593, 1212, 595]}
        rows = [house, toilet, toilet, dict(house, 资源类型='萨诺房区新'),
                dict(toilet, 资源点位=[419, 593]), dict(house, 资源点位=[600, 1080]),
                dict(house, 资源点位=[765, 435], 是否伤害=True), None,
                dict(house, 资源类型='泰戈房区', 资源点位=[812, 345]),
                dict(toilet, 资源点位=[750.5, 593]), dict(toilet, 资源类型=None)]
        with tempfile.TemporaryDirectory() as folder, patch('core.task_plan.REFERENCE', Path(folder)):
            library = Path(folder) / 'points_library.json'
            library.write_text(json.dumps(rows), encoding='utf-8')
            merged = merge_landmarks(source, library)
            self.assertEqual(merge_landmarks(merged, library), merged)
            self.assertEqual(len(source), 1)
            self.assertTrue(all('resource_path_raw' not in p for p in merged))
            plan = TaskPlan(profile='萨诺 · BP')
            config = Path(folder) / 'plan.json'
            save_plan(plan, merged, config)
            self.assertEqual(load_plan(config, extra_library=library), (plan, merged))
            library.write_text('broken', encoding='utf-8')
            self.assertEqual(load_plan(config, extra_library=library), (plan, merged))
            bot = type('Bot', (), {})()
            apply_profile(bot, merged, plan.profile)
            self.assertEqual([(p['kind'], p['x'], p['y']) for p in bot.target_points],
                             [('house', 378, 435), ('toilet', 792, 593)])
            self.assertEqual(len({p['id'] for p in bot.target_points}), 2)

class IndependentPlanTests(unittest.TestCase):
    def test_saved_plan_does_not_import_missing_maps_or_routes(self):
        row = dict(map='泰戈', point_type='bp', point_id=1, x=755, y=280, priority=42)
        plan = TaskPlan(profile='泰戈 · BP', start='08:23', stop='10:45', last_start='2026-12-20')
        with tempfile.TemporaryDirectory() as folder, patch('core.task_plan._read_library') as read:
            path = Path(folder) / 'task_plan.json'
            for rows in ([], [row], [dict(row, resource_path_raw='unused')]):
                with self.subTest(rows=rows):
                    path.write_text(json.dumps(dict(plan.__dict__, points=rows)), encoding='utf-8')
                    before = path.read_bytes()
                    loaded, points = load_plan(path)
                    self.assertEqual(path.read_bytes(), before)
                    self.assertEqual(loaded, plan)
                    self.assertEqual(points, [row] if rows else [])
                    save_plan(loaded, points, path)
                    self.assertNotIn('resource_path_raw', path.read_text(encoding='utf-8'))
            read.assert_not_called()

    def test_preview_draws_points_without_external_images(self):
        with patch('core.task_plan.REFERENCE') as root:
            image = preview('泰戈 · BP', [dict(x=500, y=500, kind='house')])
            self.assertEqual(image.size, (324, 324))
            self.assertEqual(image.getpixel((150, 150)), (85, 188, 255))
            self.assertFalse(root.mock_calls)


@unittest.skipUnless((REFERENCE/'launcher_extracted'/'dianwei.json').is_file(),
                     'optional _unpacked reference files are not present')
class BundledMapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan, cls.points = TaskPlan(), read_points()
        cls.groups = profiles(cls.points)

    @unittest.skipUnless(EXTRA_LIBRARY.is_file(), 'optional local landmark library is not present')
    def test_combined_library_has_six_runnable_maps(self):
        points = read_points(include_extra=True)
        groups = profiles(points)
        self.assertEqual({key: len(rows) for key, rows in groups.items()},
                         {'艾伦格 · BP': 22, '米拉玛 · BP': 25, '荣都 · BP': 25,
                          '萨诺 · BP': 12, '泰戈 · BP': 40, '维寒迪 · BP': 8})
        self.assertEqual(sum(p['kind'] == 'toilet' for p in groups['萨诺 · BP']), 10)
        self.assertEqual(sum(p['kind'] == 'house' for p in groups['萨诺 · BP']), 2)
        self.assertEqual(clean_points(points), points)

    def test_reference_discovery_uses_neutral_resource_markers(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = root/'local-assets'/'_unpacked'
            (data/'launcher_extracted').mkdir(parents=True)
            (data/'launcher_extracted'/'dianwei.json').write_text('{}', encoding='utf-8')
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
        self.assertTrue(all(t['name'].startswith('泰戈 · 资源') for t in bot.target_points))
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
