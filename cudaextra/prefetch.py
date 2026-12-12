"""Decode a bounded number of KITTI image files ahead, in order. Accuracy runs only."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from metric_relay.data import KittiSequence
from metric_relay.experiment import main
original = KittiSequence.frame
workers = ThreadPoolExecutor(max_workers=2)
def frame(self, index):
    if index == 0:
        self._jobs=deque()
        self._start=0
    if self._start!=index: raise ValueError('Need sequential input')
    while len(self._jobs)<6 and index+len(self._jobs)<len(self):
        self._jobs.append(workers.submit(original,self,index+len(self._jobs)))
    self._start+=1
    return self._jobs.popleft().result()
KittiSequence.frame=frame
raise SystemExit(main())
