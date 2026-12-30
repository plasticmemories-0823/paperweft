"""Shared resource checks and one-shot publication of completed local runs."""

from __future__ import annotations

import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from scibranch.safety import Watch, room


def _desktop_sample():
    """Recognize light compositor work at a low graphics clock."""
    try:
        line = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=temperature.gpu,memory.free,utilization.gpu,power.draw,clocks.gr,pstate",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
        temp, free, busy, watts, mhz, state = (s.strip() for s in line.split(","))
        temp, free, busy, watts, mhz = map(float, (temp, free, busy, watts, mhz))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    if not (
        state in {"P5", "P8"}
        and 10 < temp <= 51
        and 6500 <= free < float("inf")
        and 0 <= busy <= 72
        and 0 < watts <= 14.5
        and 0 < mhz <= 650
    ):
        return None
    return {
        "temperature_c": temp,
        "free_mib": free,
        "utilization_percent": busy,
        "watts": watts,
        "graphics_mhz": mhz,
        "pstate": state,
    }


@contextmanager
def destination(out):
    """Never expose a partial run or overwrite a previous model or submission."""
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as stage:
        new = Path(stage) / "result"
        new.mkdir()
        yield new
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        new.rename(out)


class Monitor:
    def __init__(self, device, directory):
        from residual.run import preflight

        self.stop = directory / "STOP"
        self.device = device
        self.watch = Watch(device)
        light = []
        for attempt in range(31):
            self.check_stop()
            try:
                self.startup = preflight(device)
                break
            except RuntimeError as exc:
                if str(exc) != "Insufficient GPU headroom" or device != "cuda":
                    raise
                # The original preflight already checked CUDA, BF16 and
                # host RAM. Utilization measures busy time even at 315 MHz.
                sample = _desktop_sample()
                if sample is None:
                    light.clear()
                else:
                    light.append(sample)
                    if len(light) == 4:
                        self.check_stop()
                        self.startup = {**sample, "desktop_samples": light}
                        break
                if attempt == 30:
                    raise
                time.sleep(2)
        self.watch(starting=True)

    def check_stop(self):
        if self.stop.exists():
            raise InterruptedError("Stopped before next batch")

    def __call__(self):
        self.check_stop()
        room(2500)
        temp = self.watch()
        room(2500)
        self.check_stop()
        return temp

    def before_reader(self):
        """Space the denser FP32 graph batches apart without changing model inputs."""
        if self.device == "cpu":
            return self()
        time.sleep(0.32)
        deadline = time.monotonic() + 90
        while (temperature := self()) >= 62:
            if time.monotonic() >= deadline:
                raise InterruptedError("Graph reader cooling interval exceeded")
            time.sleep(0.65)
        return temperature

    def stats(self):
        return {"startup": self.startup, "monitor": self.watch.stats()}
