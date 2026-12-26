"""Frozen design. No environment defaults or implicit grants."""
import hashlib
import json
import math
from typing import NamedTuple

SEEDS = (1111, 2222, 3333)
WIDTH = dict(S=49, C=2, M=3)
SIZES = dict(S=(8438, 1190, 1227), M=(6815, 1333, 1929), C=(6815, 1333, 1929))
SPLITS = ('train', 'val', 'test')
POINTS = tuple(range(1000, 10001, 1000))
SWITCH = {
    'NN': ('nearest', 'sample', False, None),
    'G': ('area', 'raw', False, None),
    'P': ('area', 'raw', True, None),
    'H': ('area', 'raw', False, 'joint'),
    'Pool': ('area', 'raw', True, 'pool'),
    'Full': ('area', 'raw', True, 'joint'),
}
ORDER = ('S-NN', 'C-P', 'S-G', 'C-Pool', 'S-P', 'C-Full', 'S-H', 'S-Pool')
OLD = {'S-Full': (10, 8, 8), 'C-NN': (8, 7, 3), 'M-NN': (8, 10, 9),
       'M-G': (9, 10, 8), 'M-P': (9, 10, 10), 'M-H': (8, 10, 9),
       'M-Pool': (8, 9, 8), 'M-Full': (8, 9, 9)}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(obj):
    return sha(canonical(obj))


def number(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


class Key(NamedTuple):
    ds: str
    arm: str
    seed: int

    @property
    def group(self):
        return self.ds + '-' + self.arm

    @property
    def uid(self):
        return 'U1-%s-%d' % (self.group, self.seed)

    @property
    def old_step(self):
        if self.group in OLD:
            return OLD[self.group][SEEDS.index(self.seed)] * 1000

    def check(self, switches):
        require(self in ALL and type(self.seed) is int, 'unknown position')
        require(canonical(switches) == canonical(SWITCH[self.arm]), 'switch mismatch')
        return self


ALL = tuple(Key(ds, arm, seed) for ds in WIDTH for arm in SWITCH
            if ds != 'C' or arm not in ('H', 'G') for seed in SEEDS)
FORMAL = tuple(Key(*group.split('-'), seed) for seed in SEEDS for group in ORDER)
TRIAL = (FORMAL[7], FORMAL[5]) + tuple(k for k in FORMAL[:8] if k.arm not in ('Full',) and k != FORMAL[7])
HISTORY = tuple(k for k in ALL if k not in FORMAL)


def manifest():
    return [dict(uid=k.uid, switches=SWITCH[k.arm], width=WIDTH[k.ds],
                 order=FORMAL.index(k)+1 if k in FORMAL else None,
                 trial=k.uid.replace('U1-', 'T11-') if k in TRIAL else None,
                 old_step=k.old_step) for k in ALL]


def cursor(ds, u):
    require(type(u) is int and 0 <= u <= 10000, 'cursor')
    n = SIZES[ds][0]
    epoch, step = divmod(u, (n+31)//32)
    return epoch, step, epoch*n + step*32


def lr(u):
    require(type(u) is int and 1 <= u <= 10000, 'update')
    return .0002 * (u/500 if u <= 500 else .05+.95*(.5*(1+math.cos(math.pi*((u-501)/9499)))))
