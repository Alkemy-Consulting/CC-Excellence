"""Download pinned public model artifacts without sending workspace information."""

from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from urllib.request import urlopen

from ccx_engine.forecast.timestral import SIZES, checkpoint_path

CHUNK = 1024 * 1024


class ModelDownloads:
    def __init__(self, path: Path):
        self.path = path
        self.jobs = {}
        self.lock = Lock()

    @staticmethod
    def available():
        return find_spec("timestral") is not None and find_spec("torch") is not None

    def catalog(self):
        with self.lock:
            return {"runtime_available": self.available(), "models": [
                {"size": size, "bytes": weight_bytes, "revision": revision,
                 "license_url": f"https://huggingface.co/mistralai/Timestral-{size}/raw/{revision}/LICENSE",
                 **self.jobs.get(size, {"state": "ready" if checkpoint_path(self.path, size).is_dir() else "missing",
                                         "downloaded": weight_bytes if checkpoint_path(self.path, size).is_dir() else 0})}
                for size, (revision, weight_bytes, _) in SIZES.items()
            ]}

    def start(self, size):
        if not self.available():
            raise ValueError("The optional local Timestral runtime is unavailable in this build.")
        with self.lock:
            if checkpoint_path(self.path, size).is_dir() or self.jobs.get(size, {}).get("state") == "downloading":
                return
            self.jobs[size] = {"state": "downloading", "downloaded": 0}
            Thread(target=self._download, args=(size,), daemon=True).start()

    def _download(self, size):
        revision, expected_size, expected_hash = SIZES[size]
        destination = checkpoint_path(self.path, size)
        base = f"https://huggingface.co/mistralai/Timestral-{size}/resolve/{revision}/"
        received = 0
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=destination.parent) as tmp:
                stage = Path(tmp) / revision
                stage.mkdir()
                for name in ("config.json", "LICENSE"):
                    with urlopen(base + name, timeout=30) as response:
                        data = response.read(64 * 1024 + 1)
                    if len(data) > 64 * 1024:
                        raise ValueError("Unexpected checkpoint metadata size.")
                    (stage / name).write_bytes(data)
                digest = sha256()
                with urlopen(base + "model.safetensors", timeout=60) as response, (stage / "model.safetensors").open("wb") as file:
                    while block := response.read(CHUNK):
                        received += len(block)
                        if received > expected_size:
                            raise ValueError("Unexpected checkpoint size.")
                        digest.update(block)
                        file.write(block)
                        with self.lock:
                            self.jobs[size]["downloaded"] = received
                if received != expected_size or digest.hexdigest() != expected_hash:
                    raise ValueError("Checkpoint verification failed.")
                try:
                    stage.rename(destination)
                except OSError:
                    if not destination.is_dir():
                        raise
            with self.lock:
                self.jobs[size] = {"state": "ready", "downloaded": received}
        except (OSError, ValueError):
            with self.lock:
                self.jobs[size] = {"state": "error", "downloaded": received,
                                   "message": "Download or verification failed. Check the connection and available disk space."}
