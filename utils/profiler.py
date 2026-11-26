from contextlib import contextmanager
from time import perf_counter

import torch
import drjit as dr


class TrainingProfiler:
    """Synchronous stage timer used only by the optional profiling mode."""

    def __init__(self, steps):
        self.steps = steps
        self.step_times = []
        self._stage_step_times = []
        self._stage_order = []
        self._stage_nested = {}
        self._step = None
        self._step_start = None
        self._measure_depth = 0
        self._top_level_times = []
        self._segments = {}

    @property
    def active(self):
        return self._step is not None and self._step < self.steps

    def _sync(self):
        dr.sync_thread()
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def start_step(self, step):
        self._sync()
        self._step = step
        self._step_start = perf_counter()
        self._stage_step_times.append({})
        self._top_level_times.append(0.0)
        self._measure_depth = 0
        self._segments.clear()

    def finish_step(self):
        if not self.active:
            return
        self._sync()
        self.step_times.append(perf_counter() - self._step_start)
        self._step_start = None
        self._segments.clear()

    def _record(self, name, elapsed, top_level):
        stage_times = self._stage_step_times[-1]
        stage_times[name] = stage_times.get(name, 0.0) + elapsed
        self._register_stage(name, top_level)
        if top_level:
            self._top_level_times[-1] += elapsed

    def _register_stage(self, name, top_level):
        if name not in self._stage_order:
            self._stage_order.append(name)
            self._stage_nested[name] = not top_level

    @contextmanager
    def measure(self, name):
        if not self.active:
            yield
            return

        self._sync()
        start = perf_counter()
        top_level = self._measure_depth == 0
        self._register_stage(name, top_level)
        self._measure_depth += 1
        try:
            yield
        finally:
            self._sync()
            elapsed = perf_counter() - start
            self._measure_depth -= 1
            self._record(name, elapsed, top_level)

    def start_segment(self, name):
        if not self.active:
            return
        self._sync()
        top_level = self._measure_depth == 0
        self._register_stage(name, top_level)
        self._segments[name] = (
            perf_counter(),
            top_level,
        )

    def stop_segment(self, name):
        if not self.active:
            return
        segment = self._segments.pop(name, None)
        if segment is None:
            return
        start, top_level = segment
        self._sync()
        self._record(name, perf_counter() - start, top_level)

    def report(self):
        if not self.step_times:
            return

        step_count = len(self.step_times)
        all_step_avg = sum(self.step_times) / step_count
        steady_step_times = (
            self.step_times[1:] if step_count > 1 else self.step_times
        )
        steady_step_avg = sum(steady_step_times) / len(steady_step_times)

        print("\n=== Training profile ===", flush=True)
        print(f"Profiled steps: {step_count}", flush=True)
        print(
            f"Average step time: {all_step_avg:.4f} s "
            f"({1.0 / all_step_avg:.2f} steps/s)",
            flush=True,
        )
        print(
            f"Steady step time: {steady_step_avg:.4f} s "
            f"({1.0 / steady_step_avg:.2f} steps/s, excluding step 0)",
            flush=True,
        )

        print(
            "\nStage                            all steps     steady     first   steady %",
            flush=True,
        )
        print(
            "-------------------------------- ---------- ---------- ---------- ----------",
            flush=True,
        )
        for name in self._stage_order:
            values = [
                stage_times.get(name, 0.0)
                for stage_times in self._stage_step_times
            ]
            all_avg = sum(values) / len(values)
            steady_values = values[1:] if len(values) > 1 else values
            steady_avg = sum(steady_values) / len(steady_values)
            steady_percent = (
                100.0 * steady_avg / steady_step_avg
                if steady_step_avg > 0
                else 0.0
            )
            display_name = (
                f"  {name}" if self._stage_nested[name] else name
            )
            print(
                f"{display_name:32} {all_avg:8.4f}s {steady_avg:8.4f}s "
                f"{values[0]:8.4f}s {steady_percent:8.1f}%",
                flush=True,
            )

        unmeasured = [
            max(step_time - measured_time, 0.0)
            for step_time, measured_time in zip(
                self.step_times, self._top_level_times
            )
        ]
        steady_unmeasured = unmeasured[1:] if len(unmeasured) > 1 else unmeasured
        unmeasured_avg = sum(steady_unmeasured) / len(steady_unmeasured)
        print(
            f"{'unmeasured/overhead':32} {'':10} {unmeasured_avg:8.4f}s "
            f"{'':10} {100.0 * unmeasured_avg / steady_step_avg:8.1f}%",
            flush=True,
        )
        print(
            "\nIndented stages are nested inside a top-level stage; "
            "their percentages overlap with the parent.",
            flush=True,
        )
