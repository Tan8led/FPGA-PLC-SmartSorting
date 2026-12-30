"""Production entry point. Six XSim workers feed one ordered virtual conveyor."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import random
import sys
import time
from line_hmi import (
    LineWindowBase,
    QApplication,
    Arrival,
    DATASET_DIR,
    preprocess_rgb565,
    pil_to_qpixmap,
    pixel_key,
)
from xsim_pool import Pool


def verify_item(item, result):
    if (
        not result.get("fresh")
        or result.get("request_id") != item.number
        or result.get("pixel_key") != item.key
    ):
        raise ValueError(f"Infeed #{item.number} and XSim image mismatch")


class Bank:
    """Only interact with futures from the Qt thread. Never reuse a slot while draining."""

    def __init__(self, count, profile):
        self.count = count
        self.profile = profile
        self.control = ThreadPoolExecutor(max_workers=1)
        self.pool = None
        self.starting = None
        self.inflight = {}
        self.cursor = 0
        self.closed = False

    def poll(self, needed):
        if self.starting and self.starting.done():
            f, self.starting = self.starting, None
            self.pool = f.result()
        if self.pool and any(w.proc.poll() is not None for w in self.pool.workers):
            self.recycle()
            if needed:
                raise RuntimeError("XSim exited, Pending frames invalidated")
        if self.pool:
            try:
                self.pool.keep_alive()
            except OSError:
                self.recycle()
                if needed:
                    raise
                return
        if needed and self.pool is None and not self.starting:
            self.starting = self.control.submit(Pool, self.count, self.profile)
        for i, (item, f) in list(self.inflight.items()):
            if not f.done():
                continue
            del self.inflight[i]
            if f.cancelled() and item is None:
                continue
            try:
                r = f.result()
            except Exception as exc:
                self.recycle()
                if needed:
                    context = f"Infeed #{item.number}" if item else "Cancelled request"
                    raise RuntimeError(f"Worker {i + 1} {context} failed {exc}") from exc
                return
            if item is None:
                continue
            try:
                verify_item(item, r)
            except ValueError:
                self.recycle()
                raise
            item.result = dict(
                r, icon=item.icon, origin=f"{r['origin']} · Infeed #{item.number}"
            )

    def recycle(self):
        if self.pool:
            self.control.submit(self.pool.close)
        self.pool = None
        self.inflight.clear()

    def submit(self, item, px):
        i = next(
            j
            for offset in range(self.count)
            if (j := (self.cursor + offset) % self.count) not in self.inflight
        )
        self.cursor = (i + 1) % self.count
        self.inflight[i] = (item, self.pool.submit(i, px, item.number))

    def cancel(self):
        for i, (_, f) in self.inflight.items():
            f.cancel()
            self.inflight[i] = (None, f)

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.cancel()
        self.recycle()
        if self.starting:

            def teardown(f):
                if not f.cancelled() and not f.exception():
                    f.result().close()

            self.starting.add_done_callback(teardown)
            self.starting.cancel()
        self.control.shutdown(wait=False)


class VivadoWindow(LineWindowBase):
    def __init__(self, demo=False, *, workers=6, profile="fast"):
        self.queue = deque()
        if profile not in ("fast", "tiny") or not 1 <= workers <= 8:
            raise ValueError("Unknown XSim configuration")
        self.bank = Bank(workers, profile)
        self.next_arrival = 0
        self.limit = None
        self.discarded = 0
        super().__init__(demo, backend="vivado")
        name = (
            "V4"
            if profile == "fast" and workers == 6
            else ("V4 · Test" if profile == "fast" else "Retired · Lite")
        )
        self.engine = f"XSim {name} ×{workers}"
        self.setWindowTitle(f"BSAS402 · Five-Station Sorting · Vivado 2018.3 · {self.engine}")
        self.auto.setToolTip(
            "Full inference per arrival RTL, FIFO release. Uncheck to cancel pending frames. "
        )
        self.render_state()

    def setup_runner(self, backend):
        self.runner = self.bank

    def isolate(self):
        if not self.queue:
            return
        if hasattr(self.line, "return_gate"):
            self.line.return_gate([i.number for i in self.queue])
        self.discarded += len(self.queue)
        self.queue.clear()
        self.job = None
        self.bank.cancel()

    def mode(self, manual):
        if manual:
            self.isolate()
        super().mode(manual)

    def inject(self, k, v):
        if v and k in ("link", "hb"):
            self.isolate()
        super().inject(k, v)

    def animate(self):
        line = self.line
        # Read terminal statuses before the scan that can restart after a bin swap.
        # A full-bin stop keeps staged items, so workers are still required.
        needed = self.auto.isChecked() and (
            (line.p.M["M0.5"] and not line.alarm) or line.swap_deadline is not None
        )
        try:
            self.bank.poll(needed)
            pending = {
                item.number
                for item, _ in self.bank.inflight.values()
                if item is not None
            }
            if needed and any(
                item.result is None and item.number not in pending
                for item in self.queue
            ):
                raise RuntimeError("Missing vision task")
        except Exception as e:
            self.failed(str(e) or type(e).__name__, source=str(e)[:85] or "XSim worker pool")
        super().animate()

    def upstream_step(self):
        line = self.line
        try:
            enabled = self.auto.isChecked() and line.p.M["M0.5"] and not line.alarm
            if line.swap_deadline is not None:
                return
            if (
                not enabled
                or line.p.M["M17.0"]
                or not line.s.link_up
                or not line.s.hb_enabled
            ):
                self.isolate()
                return
            if line.paused or line.storage_error or not self.bank.pool:
                return
            item = self.job
            if item and item.result is not None and line.ready:
                verify_item(item, item.result)
                if line.feed(item.path, item.result):
                    self.queue.popleft()
                    self.job = self.queue[0] if self.queue else None
                return
            # This is a separate, bounded staging area, never a queue of known labels.
            if (
                line.now < self.next_arrival
                or line.p.M["M14.6"]
                or not getattr(line, "accepting", True)
                or len(self.queue) >= self.bank.count
                or len(self.bank.inflight) >= self.bank.count
                or (self.limit is not None and self.arrivals >= self.limit)
            ):
                return
            start = time.monotonic()
            if hasattr(line, "claim"):
                line.gate_request = True
                unit = line.claim(self.arrivals + 1)
                if not unit:
                    return
                path = line.raw_paths[unit]
            else:
                path = random.choice(self.upstream)
            try:
                _, pic, px = preprocess_rgb565(DATASET_DIR / path)
            except Exception:
                if hasattr(line, "return_gate"):
                    line.return_gate([self.arrivals + 1])
                raise
            self.arrivals += 1
            item = Arrival(
                self.arrivals, path, pil_to_qpixmap(pic, 56), pixel_key(px), start
            )
            self.queue.append(item)
            self.job = self.queue[0]
            self.bank.submit(item, px)
            self.next_arrival = (
                line.now
                + max(
                    1,
                    round(
                        random.randint(18, 32)
                        * 10000
                        / (getattr(line, "rate", 100) * getattr(line, "arrival", 100))
                    ),
                )
                * 20
            )
        except Exception as exc:
            self.failed(
                str(exc) or type(exc).__name__, source=str(exc)[:85] or "XSim Released"
            )

    def render_state(self):
        super().render_state()
        if not self.bank:
            return
        ready = sum(item.result is not None for item in self.queue)
        status = (
            "Starting simulation"
            if self.bank.starting
            else f"Staged {len(self.queue)}/{self.bank.count} Completed {ready}"
        )
        self.route.setText(f"{self.engine} · {status} · Cancelled {self.discarded}")
        self.route.setToolTip(
            "FIFO release\n"
            + "\n".join(
                f"#{i.number}  {i.path.split('/')[-1]}  "
                + ("Awaiting release" if i.result else "Inferring")
                for i in self.queue
            )
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    parser.add_argument("--profile", choices=("fast", "tiny"), default="fast")
    args = parser.parse_args()
    app = QApplication(sys.argv)
    if args.profile == "fast" and args.workers == 6:
        sys.modules.setdefault("vivado_line", sys.modules[__name__])
        from twin_hmi import TwinWindow as FactoryWindow

        w = FactoryWindow()
    else:
        w = VivadoWindow(**vars(args))
    app.aboutToQuit.connect(w.runner.close)
    w.showMaximized()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
