"""Keep native graphics and physics resources on their creation thread."""
from concurrent.futures import ThreadPoolExecutor


class OwnedAdapter:
    def __init__(self, factory):
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="environment-owner")
        self.closed = False
        try:
            self.backend = self.pool.submit(factory).result()
            self.description = self.backend.description
            # Independent camera readers and out-of-band motion abort run off the owner
            # thread so background recording and cancellation never block behind motion.
            capture_cameras = getattr(self.backend, "capture_cameras", None)
            if capture_cameras is not None:
                self.capture_cameras = capture_cameras
            abort_motion = getattr(self.backend, "abort_motion", None)
            if abort_motion is not None:
                self.abort_motion = abort_motion
        except BaseException:
            self.pool.shutdown()
            raise

    def __getattr__(self, name):
        method = getattr(self.backend, name)
        return lambda *args, **kwargs: self.pool.submit(method, *args, **kwargs).result()

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.pool.submit(self.backend.close).result()
        finally:
            self.pool.shutdown()
