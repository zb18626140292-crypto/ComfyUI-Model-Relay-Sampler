"""Small, in-memory decode history. No tensors, models or prompts are stored."""
from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock

MIB = 1 << 20


@dataclass
class History:
    average: float = 0.0
    extra: int = 0
    good: int = 0

    def observe(self, elapsed):
        threshold = max(2.0, self.average * 3)
        if elapsed > threshold:
            self.extra = min(2048, self.extra + 512)
            self.good = 0
        else:
            self.average = elapsed if self.average == 0 else self.average * 0.75 + elapsed * 0.25
            self.good += 1
            if self.good >= 3:
                self.extra = max(0, self.extra - 256)
                self.good = 0
        return threshold


_entries = OrderedDict()
_lock = Lock()


def margin(key):
    with _lock:
        state = _entries.get(key)
        return state.extra if state else 0


def feedback(key, seconds):
    with _lock:
        state = _entries.pop(key, History())
        limit = state.observe(seconds)
        _entries[key] = state
        if len(_entries) > 64:
            _entries.popitem(last=False)
        return limit, state.extra


def budget(per_image, batch, missing_vae, system, reserve_mib, extra_mib, total):
    # The stock decoder can split a batch. Don't try to reserve a batch larger
    # than the device, and let the decoder retain its native tiled fallback.
    headroom = max(system, reserve_mib * MIB) + extra_mib * MIB
    room = total - headroom - missing_vae
    count = min(batch, max(1, int(room // max(per_image, 1))))
    return min(total, int(per_image * count + headroom + missing_vae)), count
