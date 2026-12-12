"""Atomic results and explicit run status for dashboard collection."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import time


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    temp.replace(path)


class RunState:
    def __init__(self, directory, run_key):
        self.path = Path(directory)/'state.json'
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.value = dict(run_key=run_key, sequence=0, status='running', pid=os.getpid(),
                          process_start=Path(f'/proc/{os.getpid()}/stat').read_text().split()[21],
                          summary='Loading model', progress={'done': 0, 'total': 0})
        self.update()
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)
        self.thread.start()

    def update(self, **changes):
        with self.lock:
            self.value.update(changes)
            self.value['sequence'] = max(self.value['sequence']+1, time.time_ns())
            self.value['heartbeat'] = time.time()
            self.value['updated_at'] = datetime.now(timezone.utc).isoformat()
            dump(self.path, self.value)

    def _heartbeat(self):
        while not self.stop.wait(15):
            self.update()

    def finish(self, status, summary):
        self.stop.set()
        self.thread.join()
        self.update(status=status, summary=summary)


def read_state(path):
    value = json.loads(Path(path).read_text())
    if value['status'] == 'running':
        try:
            identity = Path(f'/proc/{value["pid"]}/stat').read_text().split()[21]
            alive = identity == value.get('process_start') and time.time()-value.get('heartbeat', 0) < 180
        except (OSError, KeyError, IndexError):
            alive = False
        if not alive:
            value.update(status='unknown', summary='Run heartbeat expired or matching process absent',
                         sequence=max(value['sequence']+1, time.time_ns()))
    return value


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('path')
    args = parser.parse_args()
    print(json.dumps(read_state(args.path), ensure_ascii=False))
