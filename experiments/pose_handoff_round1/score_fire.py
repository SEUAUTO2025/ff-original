import sys,importlib.util
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
s=importlib.util.spec_from_file_location('registered_geom_shared',ROOT/'experiments/motion_writer_round1/score.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
m.score_scene(ROOT/'outputs/write_value_round1/handoff/live/7scenes-fire/r0')
