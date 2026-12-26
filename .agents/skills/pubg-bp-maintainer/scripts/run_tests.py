"""Select repository pytest suites and keep profile discovery in a temporary directory."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[4]
GROUPS = {
    "ui": ("dashboard_settings", "keybinds", "strategy", "task_plan", "ground_navigation"),
    "session": ("auto_session", "match_log", "pubg_settings", "manual_backup", "dashboard_settings", "run_safety"),
    "safety": ("run_safety", "ground_safety", "display", "humanize"),
    "lobby": ("lobby", "party", "activity", "strategy", "run_safety"),
    "pin": ("secondary_password", "lobby", "activity", "run_safety"),
    "training": ("training", "training_map", "training_radar", "run_safety"),
    "navigation": ("flight", "landing_map", "map_vision", "obstacle_route", "ground_navigation", "ground_safety", "buildings",
                   "circle", "circle_runner", "resource_walker", "solo", "combat_hud"),
    "vision": ("camera_vision", "display", "aim", "yolo_overlay", "buildings", "combat_hud"),
    "stats": ("damage", "damage_mode", "activity", "observer", "solo"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+", choices=[*GROUPS, "all"])
    args = parser.parse_args()
    if not (ROOT / "main.py").is_file() or not (ROOT / "tests" / "conftest.py").is_file():
        parser.error("Expected the project root and tests/conftest.py above this skill")
    if "all" in args.groups:
        targets = ["tests"]
    else:
        targets = list(dict.fromkeys(f"tests/test_{name}.py" for group in args.groups
                                     for name in GROUPS[group]))
        for target in targets:
            if not (ROOT / target).is_file():
                parser.error(f"Missing {target}; check the test groups before running")

    with TemporaryDirectory(prefix="pubg-bp-tests-") as tmp:
        env = dict(os.environ, LOCALAPPDATA=tmp, YOLO_OFFLINE="true",
                   YOLO_CONFIG_DIR=str(Path(tmp) / "yolo"), PYTHONUTF8="1",
                   PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
        cmd = [sys.executable, "-m", "pytest", "-q", "--tb=short", "-rs",
               "-p", "no:cacheprovider", *targets]
        print("pytest:", *targets, flush=True)
        return subprocess.run(cmd, cwd=ROOT, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
