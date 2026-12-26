"""Local resource checks shared by training and standalone replay."""
from __future__ import annotations

import ctypes
import os
import time
import subprocess
import math


def available():
    if os.name=="nt":
        data=(ctypes.c_ulonglong*8)()
        data[0]=ctypes.sizeof(data)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(data)):
            raise OSError("Windows memory status unavailable")
        return data[2]//1048576
    if os.path.isfile("/proc/meminfo"):
        with open("/proc/meminfo") as f:
            for row in f:
                if row.startswith("MemAvailable:"):
                    return int(row.split()[1])//1024
    return None


def room(minimum=1250, timeout=165):
    t0=time.monotonic()
    while True:
        free=available()
        if free is None or free>=minimum:
            return free
        if time.monotonic()-t0>=timeout:
            raise MemoryError("Insufficient free memory")
        time.sleep(1.5)


def sample():
    reply=subprocess.run(
        ["nvidia-smi","-i","0","--query-gpu=temperature.gpu,memory.free",
         "--format=csv,noheader,nounits"],capture_output=True,check=True,
        text=True,timeout=10,
    )
    temp,free=(float(x.strip()) for x in reply.stdout.strip().split(","))
    if not 10<temp<=125 or not math.isfinite(free) or free<0:
        raise RuntimeError("Invalid sensor data")
    return temp,int(free)


class Watch:
    def __init__(self, device):
        self.enabled=str(device)=="cuda"
        self.peak=None
        self.samples=0
        self.pauses=0
        self.min_ram=None
        self.last=None

    def __call__(self,*,starting=False):
        low=3650 if starting else 1250
        free=room(low)
        if free is not None:
            self.min_ram=free if self.min_ram is None else min(free,self.min_ram)
        if self.enabled:
            t0=time.monotonic()
            limit=74.
            while True:
                temp,video=sample()
                self.samples+=1
                self.peak=temp if self.peak is None else max(temp,self.peak)
                self.last=temp
                if temp<limit and (not starting or video>=3800):
                    break
                if time.monotonic()-t0>=180:
                    raise RuntimeError("GPU has insufficient headroom")
                if temp>=74.:
                    limit=68.
                self.pauses+=1
                time.sleep(1.5)
            room()
        return self.last

    def stats(self):
        return {"temperature_checks":self.samples,"cooling_intervals":self.pauses,
                "sampled_max_c":self.peak,"available_before_batches_mib":self.min_ram}
