import time


class Timer:
    def __init__(self):
        self._start = None
        self._stop = None
        self._elapsed = None

    def start(self):
        self._start = time.time()
        return self

    def stop(self):
        self._stop = time.time()
        self._elapsed = self._stop - self._start
        return self

    def get_elapsed(self):
        return self._elapsed

    def log(self, label):
        print(f"{label}: {self.get_elapsed():.2f}s")
