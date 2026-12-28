"""Optional plain-text progress reports with process and GPU memory diagnostics."""
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

import torch


class RunProgress:
    def __init__(self, phase, total, device, enabled):
        self.phase = phase
        self.total = total
        self.device = device
        self.enabled = enabled
        self.next_report = 0.0

    def report(self, completed):
        if not self.enabled:
            return
        now = monotonic()
        if now < self.next_report and completed != self.total:
            return
        self.next_report = now + 120
        fields = [datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  self.phase, f"completed={completed}/{self.total}"]
        try:
            for line in Path("/proc/self/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    fields.append(f"process_RSS={int(line.split()[1]) / 2**20:.2f}GiB")
                    break
        except (OSError, ValueError):
            pass
        try:
            cgroup = Path("/sys/fs/cgroup")
            used = int((cgroup / "memory.current").read_text())
            limit = (cgroup / "memory.max").read_text().strip()
            fields.append(f"cgroup_used={used / 2**30:.2f}GiB")
            if limit != "max":
                fields.append(f"cgroup_limit={int(limit) / 2**30:.2f}GiB")
        except (OSError, ValueError):
            pass
        if self.device.type == "cuda":
            free, total = torch.cuda.mem_get_info(self.device)
            fields.append(f"GPU_free={free / 2**30:.2f}/{total / 2**30:.2f}GiB")
        print(" ".join(fields), flush=True)
