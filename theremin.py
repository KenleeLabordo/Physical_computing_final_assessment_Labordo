#!/usr/bin/env python3
"""
UART theremin — one filter stage on PC (Arduino sends raw cm only).

  raw → drop garbage → median(5) → spike vs median → slew limit → EMA → audio
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from statistics import median

import numpy as np
import serial
import serial.tools.list_ports
import sounddevice as sd
from colorama import Fore, Style, init as colorama_init

DEBUG = True
REVERB = True

BAUD = 200000
SAMPLE_RATE = 11100
BLOCK_SIZE = 64

# Audio mapping range (hand playing zone)
MAP_MIN = 5.0
MAP_MAX = 40.0

# Accept into median buffer (slightly wider than map range)
ACCEPT_MIN = 3.0
ACCEPT_MAX = 55.0

# Drop UART samples outside this (341 cm etc.)
HARD_MIN = 2.0
HARD_MAX = 80.0

MEDIAN_N = 5
SPIKE_CM = 15.0
MAX_STEP_CM = 2.5
EMA_ALPHA = 0.35

PITCH_SMOOTH_MS = 22.0
TREMOLO_SMOOTH_MS = 22.0
HOLD_BEFORE_MUTE_MS = 200.0

FREQ_MIN = 200.0
FREQ_MAX = 2400.0
TREMOLO_RATE_MIN = 2.5
TREMOLO_RATE_MAX = 15.0
TREMOLO_DEPTH_MIN = 0.0
TREMOLO_DEPTH_MAX = 0.9
MASTER_VOLUME = 0.42

LINE_RE = re.compile(
    r"^\s*(-?[0-9]+(?:\.[0-9]+)?)\s*,\s*(-?[0-9]+(?:\.[0-9]+)?)\s*$"
)

SINE_MIX = 0.72
VIBRATO_HZ = 5.2
VIBRATO_DEPTH = 0.012
REVERB_WET = 0.28
REVERB_DRY = 0.88
REVERB_COMB_DELAYS = (1557, 1617, 1491, 1422)
REVERB_AP_DELAYS = (225, 556)
REVERB_COMB_FB = 0.79
REVERB_AP_FB = 0.62


def _smooth_coef(ms: float) -> float:
    if ms <= 0:
        return 1.0
    return 1.0 - math.exp(-1.0 / (ms * 0.001 * SAMPLE_RATE))


PITCH_ALPHA = _smooth_coef(PITCH_SMOOTH_MS)
TREMOLO_ALPHA = _smooth_coef(TREMOLO_SMOOTH_MS)


@dataclass
class FilterDebug:
    bad_sample: bool = False
    spike: bool = False
    hold: bool = False
    slew: bool = False


@dataclass
class SensorFilter:
    name: str
    _hist: deque[float] = field(default_factory=lambda: deque(maxlen=MEDIAN_N))
    _out: float = 22.0
    _ema: float = 22.0
    _have_out: bool = False
    spike_rejects: int = 0
    bad_samples: int = 0
    last_debug: FilterDebug = field(default_factory=FilterDebug)

    def reset(self, seed: float = 22.0) -> None:
        self._hist.clear()
        self._out = seed
        self._ema = seed
        self._have_out = False
        self.spike_rejects = 0
        self.bad_samples = 0

    @property
    def median_val(self) -> float:
        if self._hist:
            return float(median(self._hist))
        return self._ema

    @property
    def smooth(self) -> float:
        return self._ema

    def process(self, raw: float) -> float:
        dbg = FilterDebug()
        self.last_debug = dbg

        if raw < 0.0 or raw < HARD_MIN or raw > HARD_MAX:
            self.bad_samples += 1
            dbg.bad_sample = True
            dbg.hold = True
            return self._ema

        if raw < ACCEPT_MIN or raw > ACCEPT_MAX:
            self.bad_samples += 1
            dbg.bad_sample = True
            dbg.hold = True
            return self._ema

        if len(self._hist) >= 3:
            ref = float(median(self._hist))
            if abs(raw - ref) > SPIKE_CM:
                self.spike_rejects += 1
                dbg.spike = True
                dbg.hold = True
                return self._ema

        self._hist.append(raw)
        med = float(median(self._hist))

        if not self._have_out:
            self._out = med
            self._ema = med
            self._have_out = True
            return self._ema

        step = med - self._out
        if abs(step) > MAX_STEP_CM:
            self._out += math.copysign(MAX_STEP_CM, step)
            dbg.slew = True
        else:
            self._out = med

        self._ema += (self._out - self._ema) * EMA_ALPHA
        return self._ema


filter_a = SensorFilter("A")
filter_b = SensorFilter("B")


@dataclass
class ControlState:
    raw_a: float = -1.0
    raw_b: float = -1.0
    smooth_a: float = 22.0
    smooth_b: float = 22.0
    pitch_valid: bool = False
    trem_valid: bool = False
    target_freq: float = FREQ_MIN
    target_trem_rate: float = TREMOLO_RATE_MIN
    target_trem_depth: float = TREMOLO_DEPTH_MIN
    last_uart_ms: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock)


control = ControlState()


def clamp01(t: float) -> float:
    return max(0.0, min(1.0, t))


def dist_to_norm(d: float) -> float | None:
    if d < MAP_MIN or d > MAP_MAX:
        return None
    return clamp01(1.0 - (d - MAP_MIN) / (MAP_MAX - MAP_MIN))


def norm_to_freq(n: float) -> float:
    return FREQ_MIN + n * (FREQ_MAX - FREQ_MIN)


def norm_to_tremolo(n: float) -> tuple[float, float]:
    rate = TREMOLO_RATE_MIN + n * (TREMOLO_RATE_MAX - TREMOLO_RATE_MIN)
    depth = TREMOLO_DEPTH_MIN + n * (TREMOLO_DEPTH_MAX - TREMOLO_DEPTH_MIN)
    return rate, depth


def triangle_vec(phase: np.ndarray) -> np.ndarray:
    p = phase - np.floor(phase)
    return np.where(p < 0.5, 4.0 * p - 1.0, 3.0 - 4.0 * p)


def one_pole_lowpass(x: np.ndarray, state: float, cutoff_hz: float) -> tuple[np.ndarray, float]:
    cutoff_hz = max(80.0, min(cutoff_hz, SAMPLE_RATE * 0.45))
    a = math.exp(-2.0 * math.pi * cutoff_hz / SAMPLE_RATE)
    out = np.empty_like(x)
    y = state
    b = 1.0 - a
    for i in range(x.shape[0]):
        y = a * y + b * x[i]
        out[i] = y
    return out, y


class SchroederReverb:
    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self.comb_bufs = [np.zeros(d, dtype=np.float32) for d in REVERB_COMB_DELAYS]
        self.comb_idx = [0] * len(self.comb_bufs)
        self.ap_bufs = [np.zeros(d, dtype=np.float32) for d in REVERB_AP_DELAYS]
        self.ap_idx = [0] * len(self.ap_bufs)

    def _comb(self, x: float, buf: np.ndarray, idx: int, fb: float) -> tuple[float, int]:
        delayed = buf[idx]
        buf[idx] = x + delayed * fb
        return delayed, (idx + 1) % buf.shape[0]

    def _allpass(self, x: float, buf: np.ndarray, idx: int, fb: float) -> tuple[float, int]:
        delayed = buf[idx]
        y = -fb * x + delayed
        buf[idx] = x + delayed * fb
        return y, (idx + 1) % buf.shape[0]

    def process_block(self, dry: np.ndarray) -> np.ndarray:
        if not self.enabled:
            return dry
        wet = np.empty_like(dry)
        for n in range(dry.shape[0]):
            s = dry[n]
            acc = 0.0
            for c, buf in enumerate(self.comb_bufs):
                o, self.comb_idx[c] = self._comb(s, buf, self.comb_idx[c], REVERB_COMB_FB)
                acc += o
            acc *= 0.25
            for a, buf in enumerate(self.ap_bufs):
                acc, self.ap_idx[a] = self._allpass(acc, buf, self.ap_idx[a], REVERB_AP_FB)
            wet[n] = acc
        return dry * REVERB_DRY + wet * REVERB_WET


class AudioEngine:
    def __init__(self, reverb_on: bool) -> None:
        self.phase = 0.0
        self.vibrato_phase = 0.0
        self.tremolo_phase = 0.0
        self.freq = FREQ_MIN
        self.trem_rate = TREMOLO_RATE_MIN
        self.trem_depth = TREMOLO_DEPTH_MIN
        self.lp_state = 0.0
        self.reverb = SchroederReverb(reverb_on)

    def _read_control(self) -> tuple[bool, bool, float, float, float]:
        with control.lock:
            return (
                control.pitch_valid,
                control.trem_valid,
                control.target_freq,
                control.target_trem_rate,
                control.target_trem_depth,
            )

    def callback(self, outdata: np.ndarray, frames: int, _time, status) -> None:
        if status:
            print(f"audio: {status}", file=sys.stderr)

        pitch_ok, trem_ok, f_tgt, tr_tgt, td_tgt = self._read_control()
        n = frames
        inv_sr = 1.0 / SAMPLE_RATE

        if not pitch_ok:
            self.freq = FREQ_MIN
            outdata[:n, 0] = 0.0
            return

        if not trem_ok:
            tr_tgt = TREMOLO_RATE_MIN
            td_tgt = TREMOLO_DEPTH_MIN

        self.trem_rate += (tr_tgt - self.trem_rate) * TREMOLO_ALPHA
        self.trem_depth += (td_tgt - self.trem_depth) * TREMOLO_ALPHA
        self.freq += (f_tgt - self.freq) * PITCH_ALPHA

        freq_arr = np.linspace(self.freq, f_tgt, n, dtype=np.float64)
        self.freq = freq_arr[-1]

        vph = self.vibrato_phase + np.cumsum(np.full(n, VIBRATO_HZ * inv_sr))
        self.vibrato_phase = vph[-1] % 1.0
        vib = 1.0 + VIBRATO_DEPTH * np.sin(2.0 * np.pi * (vph % 1.0))
        freq_mod = freq_arr * vib

        phases = (self.phase + np.cumsum(freq_mod) * inv_sr) % 1.0
        self.phase = phases[-1]

        tri = triangle_vec(phases)
        sin = np.sin(2.0 * np.pi * phases)
        carrier = SINE_MIX * sin + (1.0 - SINE_MIX) * tri

        tph = self.tremolo_phase + np.cumsum(np.full(n, self.trem_rate * inv_sr))
        self.tremolo_phase = tph[-1] % 1.0
        lfo = 0.5 + 0.5 * np.sin(2.0 * np.pi * (tph % 1.0))
        amp = (1.0 - self.trem_depth) + self.trem_depth * lfo

        x = carrier * amp * MASTER_VOLUME
        lp_cut = float(np.clip(np.mean(freq_mod) * 4.5, 400.0, 12000.0))
        x, self.lp_state = one_pole_lowpass(x.astype(np.float64), self.lp_state, lp_cut)
        x = np.tanh(x * 1.15).astype(np.float32)
        outdata[:n, 0] = self.reverb.process_block(x)


def apply_audio(smooth_a: float, smooth_b: float, now: float) -> None:
    with control.lock:
        control.smooth_a = smooth_a
        control.smooth_b = smooth_b
        control.last_uart_ms = now

        na = dist_to_norm(smooth_a)
        if na is not None:
            control.trem_valid = True
            control.target_trem_rate, control.target_trem_depth = norm_to_tremolo(na)
        else:
            control.trem_valid = False
            control.target_trem_rate = TREMOLO_RATE_MIN
            control.target_trem_depth = TREMOLO_DEPTH_MIN

        nb = dist_to_norm(smooth_b)
        if nb is not None:
            control.pitch_valid = True
            control.target_freq = norm_to_freq(nb)
        else:
            control.pitch_valid = False
            control.target_freq = FREQ_MIN


def check_mute(now: float) -> None:
    with control.lock:
        if now - control.last_uart_ms > HOLD_BEFORE_MUTE_MS / 1000.0:
            control.pitch_valid = False
            control.trem_valid = False


def on_uart(raw_a: float, raw_b: float) -> None:
    with control.lock:
        control.raw_a = raw_a
        control.raw_b = raw_b

    sa = filter_a.process(raw_a)
    sb = filter_b.process(raw_b)
    apply_audio(sa, sb, time.perf_counter())


def serial_reader(port: str) -> None:
    ser = serial.Serial(port, BAUD, timeout=0.02)
    ser.reset_input_buffer()
    buf = bytearray()
    print(f"Serial {port} @ {BAUD}  (rawA,rawB per line)")

    while True:
        chunk = ser.read(512)
        now = time.perf_counter()
        if not chunk:
            check_mute(now)
            continue
        buf.extend(chunk)
        while True:
            nl = buf.find(b"\n")
            if nl < 0:
                break
            line = bytes(buf[:nl]).decode("ascii", errors="ignore").strip()
            del buf[: nl + 1]
            m = LINE_RE.match(line)
            if not m:
                continue
            on_uart(float(m.group(1)), float(m.group(2)))
            if DEBUG:
                debug_print()
        check_mute(now)


_last_debug = 0.0
DEBUG_HZ = 15.0


def debug_print() -> None:
    global _last_debug
    now = time.perf_counter()
    if now - _last_debug < 1.0 / DEBUG_HZ:
        return
    _last_debug = now

    with control.lock:
        ra, rb = control.raw_a, control.raw_b
        sa, sb = control.smooth_a, control.smooth_b
        freq = control.target_freq
        td = control.target_trem_depth

    def line(label: str, raw: float, sf: SensorFilter, smooth: float) -> str:
        d = sf.last_debug
        flags = []
        if d.bad_sample:
            flags.append("BAD")
        if d.spike:
            flags.append("SPIKE")
        if d.hold:
            flags.append("HOLD")
        if d.slew:
            flags.append("SLEW")
        fl = " ".join(flags)
        s = (
            f"{label} raw={raw:6.2f} med={sf.median_val:6.2f} "
            f"out={smooth:6.2f} rej={sf.spike_rejects} bad={sf.bad_samples} {fl}"
        )
        if raw < 0 or d.bad_sample or d.spike:
            return f"{Fore.RED}{s}{Style.RESET_ALL}"
        return s

    print(
        f"{line('A', ra, filter_a, sa)} | {line('B', rb, filter_b, sb)} | "
        f"freq={freq:7.1f} depth={td:.2f}",
        end="\r",
        flush=True,
    )


def list_ports() -> None:
    for p in serial.tools.list_ports.comports():
        print(f"  {p.device}  —  {p.description}")


def main() -> int:
    global DEBUG, REVERB

    colorama_init()
    parser = argparse.ArgumentParser(description="UART theremin")
    parser.add_argument("--port", "-p")
    parser.add_argument("--list-ports", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--reverb", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()

    if args.list_ports:
        list_ports()
        return 0

    DEBUG = args.debug or DEBUG
    if args.reverb is not None:
        REVERB = args.reverb

    port = args.port
    if not port:
        ports = [p.device for p in serial.tools.list_ports.comports()]
        if not ports:
            print("No COM port.", file=sys.stderr)
            return 1
        port = ports[0]
        print(f"Auto port: {port}")

    control.last_uart_ms = time.perf_counter()
    engine = AudioEngine(reverb_on=REVERB)
    threading.Thread(target=serial_reader, args=(port,), daemon=True).start()

    print("Filter: garbage drop → median(5) → spike → slew → EMA → audio")
    print(f"  Map {MAP_MIN}-{MAP_MAX} cm | ~12 Hz UART | audio smooth {PITCH_SMOOTH_MS:.0f} ms")

    try:
        with sd.OutputStream(
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK_SIZE,
            channels=1,
            dtype="float32",
            latency="low",
            callback=engine.callback,
        ):
            while True:
                time.sleep(0.25)
    except KeyboardInterrupt:
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
