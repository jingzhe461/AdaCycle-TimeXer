"""Shared window batching, finite-gradient checks and atomic experiment files."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import weakref
from time import perf_counter
import torch


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def atomic_file(path, mode="wb"):
    """Publish a file only after its full contents have reached the filesystem."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open(mode) as handle:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    with atomic_file(path, "w") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


class WindowCache:
    def __init__(self, data, device):
        self.data = weakref.proxy(data)
        self.device = device
        self.splits = {}
        self.bytes = 0
        self.limit = int(float(os.environ.get("ADACYCLE_CACHE_GIB", "8")) * 1024**3)

    def prepare(self, split):
        if split in self.splits:
            return self.splits[split]
        origins, groups = self.data.pairs(split)
        started = perf_counter()
        sample, target = self.data.batch(origins[:1], groups[:1])
        templates = (*sample, target)
        needed = len(origins) * sum(x[0].numel() * x.element_size() for x in templates)
        free, _ = torch.cuda.mem_get_info(self.device)
        if self.bytes + needed > self.limit or needed + 4 * 1024**3 > free:
            raise RuntimeError(
                f"Window cache requires {needed / 1024**3:.2f} GiB more; "
                "reduce --workers or set ADACYCLE_CACHE=off."
            )
        arrays = tuple(
            torch.empty((len(origins), *x.shape[1:]), dtype=x.dtype, device=self.device)
            for x in templates
        )
        for start in range(0, len(origins), 1024):
            stop = min(start + 1024, len(origins))
            batch, target = self.data.batch(origins[start:stop], groups[start:stop])
            for destination, source in zip(arrays, (*batch, target)):
                destination[start:stop].copy_(source)
        torch.cuda.synchronize(self.device)
        self.splits[split] = arrays
        self.bytes += needed
        print(
            f"Cached {self.data.site} H{self.data.horizon} {split}: "
            f"{needed / 1024**3:.2f} GiB in {perf_counter() - started:.2f}s",
            flush=True,
        )
        return arrays


def training_order(data, split):
    """Shuffle origins only, keeping every origin's clusters together."""
    origins, groups = data.pairs(split)
    if split == "train":
        selected = torch.randperm(len(data.origins[split]))
        order = (selected[:, None] * data.groups + torch.arange(data.groups)).flatten()
        return origins, groups, order
    return origins, groups, None


def batches(data, split, batch_size, device):
    origins, groups, order = training_order(data, split)
    if device.type == "cuda" and os.environ.get("ADACYCLE_CACHE", "gpu") == "gpu":
        if not hasattr(data, "window_cache"):
            data.window_cache = WindowCache(data, device)
        arrays = data.window_cache.prepare(split)
        cached_order = order.to(device) if order is not None else None
        for start in range(0, len(origins), batch_size):
            if cached_order is None:
                items = tuple(x[start : start + batch_size] for x in arrays)
            else:
                idx = cached_order[start : start + batch_size]
                items = tuple(x.index_select(0, idx) for x in arrays)
            yield items[:-1], items[-1]
    else:
        for start in range(0, len(origins), batch_size):
            idx = (
                slice(start, start + batch_size)
                if order is None
                else order[start : start + batch_size]
            )
            batch, target = data.batch(origins[idx], groups[idx])
            yield tuple(x.to(device) for x in batch), target.to(device)


def check_finite(loss, model):
    # One concatenation and one finite reduction instead of a reduction per
    # parameter. This only inspects gradients; it never rescales them.
    values = [loss.detach().reshape(1)]
    values.extend(
        p.grad.detach().reshape(-1) for p in model.parameters() if p.grad is not None
    )
    return bool(torch.isfinite(torch.cat(values)).all())
