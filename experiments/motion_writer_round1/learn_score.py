from pathlib import Path
import importlib.util
import csv,json
base=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('motion_archive_score',base/'score.py');score=importlib.util.module_from_spec(s);s.loader.exec_module(score)
score.DEST=score.ROOT/'outputs/write_value_round1/learned'
for split in ('test2','third4'):
    for path in (score.DEST/split).glob('7scenes-*'):score.score_scene(path)
score.tables()
