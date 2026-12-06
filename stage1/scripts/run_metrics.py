"""Record one experiment invocation and its GPU telemetry."""
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import zipfile
import sys
import time

import torch


class RunMetrics:
    def __init__(self, args):
        self.args = args
        self.start = time.perf_counter()
        self.stages = []
        self.rows = self.tokens = self.answers = self.correct = 0
        self.weighted_loss = 0.0
        self.folder = args.metrics_dir / (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
            + f"-{args.manifest.parent.name}-{args.stage}-{args.tokens}"
        )
        self.folder.mkdir(parents=True)
        self.steps = (self.folder / "steps.jsonl").open("w", buffering=1)
        self.rate = os.environ.get("GPU_USD_PER_HOUR")
        if self.rate:
            self.rate = float(self.rate)
        self.summary = {
            "command": sys.argv, "hostname": platform.node(),
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
            "python": platform.python_version(),
            "packages": {k: importlib.metadata.version(k) for k in
                         ("torch", "transformers", "datasets", "pillow", "huggingface_hub")},
            "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
            "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in Path(__file__).parent.glob("*.py")},
            "gpu_usd_per_hour": self.rate, "status": "running",
        }
        self.save()

    def save(self):
        path = self.folder / "summary.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.summary, indent=2))
        tmp.replace(path)

    def __enter__(self):
        fields = ("timestamp,index,uuid,driver_version,utilization.gpu,utilization.memory,"
                  "memory.used,memory.total,power.draw,temperature.gpu,clocks.sm,clocks.mem")
        # On Linux, end the samplers even if the training process is killed.
        launcher = ["setpriv", "--pdeathsig", "TERM", "--"] if shutil.which("setpriv") else []
        for name, command in [
            ("gpu.csv", ["nvidia-smi", "--query-gpu=" + fields, "--format=csv", "-l", "1"]),
            ("pcie.log", ["nvidia-smi", "dmon", "-s", "t", "-o", "DT", "-d", "1"]),
        ]:
            with (self.folder / name).open("w") as out:
                self.stages.append(subprocess.Popen(launcher + command, stdout=out, stderr=out))
        return self

    def record(self, started, image, *, prompt=0, answer=0, visual=0, loss=None, correct=None):
        torch.cuda.synchronize()
        duration = time.perf_counter() - started
        self.rows += 1
        tokens = prompt + answer + visual
        self.tokens += tokens
        self.answers += answer
        if loss is not None:
            self.weighted_loss += loss * answer
        self.correct += int(bool(correct))
        row = dict(step=self.rows, image=image, elapsed_s=time.perf_counter()-self.start,
                   duration_s=duration, visual_tokens=visual, prompt_tokens=prompt,
                   answer_tokens=answer, tokens_per_s=tokens/duration,
                   examples_per_s=1/duration, cuda_allocated_bytes=torch.cuda.memory_allocated(),
                   cuda_reserved_bytes=torch.cuda.memory_reserved())
        if loss is not None:
            row.update(loss=loss, learning_rate=1e-4)
        if correct is not None:
            row["exact_match"] = correct
        print(json.dumps(row), file=self.steps)

    def __exit__(self, typ, error, traceback):
        elapsed = time.perf_counter() - self.start
        for process in self.stages:
            process.terminate()
            process.wait()
        self.steps.close()
        energy_wh = 0.0
        last = None
        samples = 0
        with (self.folder / "gpu.csv").open() as stream:
            for row in list(csv.reader(stream))[1:]:
                try:
                    stamp = datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f")
                    watts = float(row[8].split()[0])
                except (IndexError, ValueError):
                    continue
                if last:
                    energy_wh += (stamp-last[0]).total_seconds()*(watts+last[1])/7200
                last = (stamp, watts)
                samples += 1
        self.summary.update(
            status="failed" if typ else "complete", error=str(error) if typ else None,
            elapsed_s=elapsed, gpu_hours=elapsed/3600,
            estimated_cost_usd=elapsed*self.rate/3600 if self.rate is not None else None,
            sampled_gpu_energy_wh=energy_wh if samples >= 2 else None,
            examples=self.rows, examples_per_s=self.rows/elapsed,
            tokens=self.tokens, tokens_per_s=self.tokens/elapsed,
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
        )
        if self.args.stage == "train" and self.answers:
            self.summary["mean_answer_token_loss"] = self.weighted_loss/self.answers
        if self.args.stage == "evaluate" and self.rows:
            self.summary["exact_match_accuracy"] = self.correct/self.rows
        self.save()
        # Keep live streams readable during execution, then retain one lossless archive.
        if typ is None:
            files = [self.folder / name for name in ("steps.jsonl", "gpu.csv", "pcie.log")]
            temp = self.folder / "telemetry.zip.tmp"
            with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
                for path in files:
                    archive.write(path, path.name)
            with zipfile.ZipFile(temp) as archive:
                if archive.testzip() is not None:
                    raise IOError("Could not verify telemetry archive")
            temp.replace(self.folder / "telemetry.zip")
            for path in files:
                path.unlink()
