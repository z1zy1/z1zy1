"""Sampling-auditor functions. Only approved TRAIN projections cross this boundary.

No dataset constructor, DataLoader workers, default/global RNG or truth inferred
from the two computation paths. Consumers get only the released current batch.
"""
import hashlib
import json
import platform
import random
from pathlib import Path

from .design import SEEDS, SIZES, SPLITS, SWITCH, canonical, cursor, digest, require, sha

C_TRAIN = 'fbeed6f8712fbe71615a1a8140e7f1fe22ed0df138bfe0a5fb73968d0bfc5957'
C_INPUT = 'e824cfb095359fa82df878397015b2a1a326ad83db6a99ea87ed0ac0b9d06b02'
C_SOURCE = 'b3ac0be5462073a0c203515a9765cf7c2190a984'
C_RUNTIME = dict(python='3.8.20', numpy='1.24.4', torch='1.8.0+cu111')
# v1.2 table 12: digest([str(seed), batch_plan_sha256, per_epoch_worker_seeds_sha256]).
S_PLAN = {
    "1111": "a43ce72407be3152743f222b2e7d8d6ff91a545477e6307f89d19639444aa3b7",
    "2222": "312532a0cdcb67c88a03cd044d0590eb150e8c99975004b3772d31913b91a2e2",
    "3333": "34a219dc2162d0f28385bd484198b6b0653291df2fe11c06cde1c7e9f892dd47"
}

# Evidence commitments bind the read-only projection to the three reviewed runs.
# A02 can report a drift; C05 and D02 cannot issue decisions on it.
N05_PINS = {
    1111: '3afbb21481d83c0d6c13690f945110178054621dfe0c449e17c80a3410429dac',
    2222: '69317e4c4e32b1965f837dcccd575f2561b55cb7f5b8169cae9946f886f31130',
    3333: '22820209dce4ec3bbf3562ff34952b3beed609383e9c466a94870a1b8b370e84',
}

OFFSETS = dict(train=101, val=202, test=303)


def _run(seed):
    require(type(seed) is int and seed in SEEDS, 'N05 seed')
    return 'runs/dense_local/dense_local_levir_cc_seed%d' % seed


def _fields(seed):
    return {'train.seed': seed, 'data.dataset': 'levir_cc',
            'data.num_workers': 8, 'data.seed_workers': True,
            'data.isolate_loader_rng': True, 'data.train.seq_per_img': 1,
            'data.train.batch_size': 32, 'data.val.batch_size': 64,
            'data.test.batch_size': 1, 'data.num_semantic_classes': 7,
            'data.semantic_diff_only': True, 'data.semantic_diff_binary': True,
            'data.semantic_unknown_change_class': 6}


def _projection(cfg, expected, tag, issues):
    values = {}
    for path, ref in expected.items():
        v = cfg
        for part in path.split('.'):
            if not isinstance(v, dict) or part not in v:
                issues.append(tag + ':missing:' + path)
                break
            v = v[part]
        else:
            values[path] = v
            if type(v) is not type(ref):
                issues.append(tag + ':type:' + path)
            elif v != ref:
                issues.append(tag + ':mismatch:' + path)
    return values


def n05_fields(seed, lock, resolved, request, cfg, actual):
    """Pure projection. Missing, null, false, integer zero and overrides stay distinct."""
    expected = _fields(seed)
    issues, fields = [], {}
    for tag, obj in zip(('lock', 'resolved', 'request', 'cfg', 'actual'),
                        (lock, resolved, request, cfg, actual)):
        fields[tag] = _projection(obj, expected, tag, issues)
        _projection(obj, {'model.num_semantic_classes': 8 if tag == 'actual' else 7}, tag, issues)
        if fields[tag] != fields['lock']:
            issues.append(tag + ':conflict')
    return fields, issues


def _read(root, rel):
    p = root / rel
    require(root in p.parents and p == p.resolve(strict=True) and p.is_file(), 'N05 path drift')
    return p.read_bytes()


def audit_n05(root, seed, training_sha=C_TRAIN, input_sha=C_INPUT):
    """A02 read-only. Does not inspect dataset payloads, training logs or checkpoints."""
    root = Path(root).absolute()
    run = _run(seed)
    lock = _read(root, 'training.json')
    inp = 'inputs/levir_cc_fusion.json'
    require(sha(lock) == training_sha == C_TRAIN, 'N05 training digest')
    require(sha(_read(root, inp)) == input_sha == C_INPUT, 'N05 input digest')
    training = json.loads(lock)
    original_input = training['inputs']['levir_cc']['fusion']
    source, runtime = (training['execution'][k] for k in ('source', 'runtime'))
    require(original_input == str(root / inp) and training['input_digests'][original_input] == input_sha
            and source['commit'] == C_SOURCE and source['dirty_execution'] is False
            and {k: runtime[k] for k in C_RUNTIME} == C_RUNTIME, 'N05 source')
    cfg = training['configurations'][run]
    hashes = {}
    def load(stem):
        raw = _read(root, run + '/' + stem + '.json')
        hashes[stem] = sha(raw)
        return json.loads(raw)
    resolved, request, effective, actual = [load(k) for k in
        ('resolved_config', 'request_config', 'cfg', 'actual_model_config')]
    fields, issues = n05_fields(seed, cfg, resolved, request, effective, actual)
    predicted = dict(cfg, model=dict(cfg['model'], num_semantic_classes=8))
    if not (resolved == request == effective == cfg and actual == predicted):
        issues.append('configuration drift outside loader fields')
    prov, summary = load('supplement_training_provenance'), load('run_summary')
    run_bound = prov == dict(key=run, manifest_sha256=input_sha, training_sha256=training_sha)
    expected = dict(seed=seed, status='completed', final_global_step=10000, train_samples=6815,
                    dataset='levir_cc', experiment_name=Path(run).name)
    finished = canonical({k: summary.get(k) for k in expected}) == canonical(expected)
    return dict(seed=seed, run=run, training=training_sha, input=input_sha, source=C_SOURCE,
                runtime=C_RUNTIME.copy(), hashes=hashes, fields=fields, issues=issues,
                configured=not issues, execution=run_bound and finished,
                worker_execution='unobserved', sampling='reconstruction-only' if
                not issues and run_bound and finished else 'blocked')


def require_n05(report, seed):
    expected = _fields(seed)
    require(report and report['run'] == _run(seed) and report['seed'] == seed
            and report['training'] == C_TRAIN and report['input'] == C_INPUT
            and report['source'] == C_SOURCE and report['runtime'] == C_RUNTIME
            and report['configured'] is True and report['execution'] is True and not report['issues']
            and report['worker_execution'] == 'unobserved'
            and report['sampling'] == 'reconstruction-only', 'N05 missing or conflicting evidence')
    for name in ('lock', 'resolved', 'request', 'cfg', 'actual'):
        require(canonical(report['fields'][name]) == canonical(expected), 'N05 ' + name)
    for name in ('resolved_config', 'request_config', 'cfg', 'actual_model_config',
                 'supplement_training_provenance', 'run_summary'):
        require(len(bytes.fromhex(report['hashes'][name])) == 32, 'N05 metadata digest')
    return digest(report)


def verified_n05(report, seed):
    observed = require_n05(report,seed)
    require(observed == N05_PINS[seed], 'N05 metadata drift')
    return observed


def _c_generators(seed, n05):
    require_n05(n05, seed)
    import numpy as np
    import torch
    require(dict(python=platform.python_version(), numpy=np.__version__,
                 torch=torch.__version__) == C_RUNTIME, 'C loader version')
    return {phase: torch.Generator().manual_seed(seed + OFFSETS[phase]) for phase in SPLITS}


def _index(key, train):
    key.check(SWITCH[key.arm])
    require(key.ds in ('S', 'C'), 'historical M has no new plan')
    require(len(train) == SIZES[key.ds][0] and len(set(r['id'] for r in train)) == len(train)
            and len(set(r['global_index'] for r in train)) == len(train), 'TRAIN identity')
    slots = set()
    for row in train:
        lo, hi = row['start'], row['end']
        require(type(lo) is type(hi) is type(row['global_index']) is int and
                row['global_index'] >= 0 and 0 <= lo <= hi and
                isinstance(row['id'], str) and row['id'], 'TRAIN slot bounds')
        for slot in range(lo, hi+1):
            require(slot not in slots, 'overlapping absolute slots')
            slots.add(slot)
    return slots


def candidate_batches(key, train, *, n05=None, trajectory=None):
    """Candidate side. S uses recorded order; C consumes Torch's own BatchSampler."""
    _index(key, train)
    if key.ds == 'S':
        require(trajectory is not None and n05 is None, 'S r6 only')
        for record in trajectory:
            common = record['common']
            d = common['draws']
            yield dict(step=record['step'], worker=d['worker'], seed=d['seed'],
                       refs=d['refs'], ids=common['ids'])
        return
    require(trajectory is None, 'C has no recorded trajectory')
    import torch
    from torch.utils.data import RandomSampler, BatchSampler
    gen = _c_generators(key.seed, n05)['train']
    sampler = BatchSampler(RandomSampler(train, generator=gen), 32, False)
    step = 0
    while step < 10000:
        batches = iter(sampler)
        base = torch.empty((), dtype=torch.int64).random_(generator=gen).item()
        streams = [random.Random((base+i) % 2**32) for i in range(8)]
        for idx, indices in enumerate(batches):
            worker = idx % 8
            refs = [[i, streams[worker].randint(train[i]['start'], train[i]['end'])] for i in indices]
            step += 1
            yield dict(step=step, worker=worker, seed=base+worker, refs=refs,
                       ids=[train[i]['id'] for i in indices])
            if step == 10000:
                return


def checked_batch(key, batch, train, tokens):
    """Only selected labels leave the audit projection. Preserve absolute H5 indices."""
    step = batch['step']
    size = cursor(key.ds, step)[2] - cursor(key.ds, step-1)[2]
    require(len(batch['refs']) == len(batch['ids']) == size, 'batch size')
    length, vocab = (23, 956) if key.ds == 'S' else (41, 860)
    result = []
    for (i, slot), name in zip(batch['refs'], batch['ids']):
        require(type(i) is type(slot) is int and 0 <= i < len(train), 'index')
        row = train[i]
        require(row['id'] == name and row['start'] <= slot <= row['end'], 'ID/absolute slot')
        seq = tokens[str(slot)]
        require(type(seq) is list and 2 <= len(seq) <= length and seq[0] == 2 and seq[-1] == 3
                and all(type(t) is int and 0 < t < vocab for t in seq), 'label')
        padded = seq + [0]*(length-len(seq))
        mask = [t != 0 for t in padded]
        target = [t if t else -1 for t in padded[1:]] + [-1]
        result.append(dict(id=name, index=i, global_index=row['global_index'], slot=slot,
                           tokens=padded, mask=mask, target=target))
    return result


def _observed_batches(key, train, trajectory):
    """S: preserve observed r6 order, verify worker assignment and re-draw separately."""
    for step, record in enumerate(trajectory, 1):
        b = record['common']
        d = b['draws']
        require(step == record['step'] == b['step'], 'r6 step')
        pos = (step-1) % 264
        if pos == 0:
            streams, seeds, seen = {}, {}, set()
        worker = pos % 8
        seed = d['seed']
        require(worker == d['worker'] and type(seed) is int and 0 <= seed < 2**64, 'r6 worker')
        if worker not in streams:
            seeds[worker] = seed
            streams[worker] = random.Random(seed % 2**32)
        require(seeds[worker] == seed, 'r6 epoch seed')
        require(len(d['refs']) == len(b['ids']) == (22 if pos == 263 else 32), 'r6 tail')
        for (i, slot), name in zip(d['refs'], b['ids']):
            require(type(i) is int and 0 <= i < len(train) and i not in seen, 'r6 coverage')
            seen.add(i)
            row = train[i]
            require(name == row['id'] and streams[worker].randint(row['start'], row['end']) == slot,
                    'r6 name/absolute slot')
        if pos == 263:
            require(len(seen) == 8438, 'r6 epoch')
        yield dict(step=step, worker=worker, seed=seed, refs=d['refs'], ids=b['ids'])


def _old_c(key, train, n05, event_log):
    """Torch 1.8: iter(sampler) lazy; _base_seed BEFORE the first randperm.

    train_card_spot creates train then val, starts a fresh train iterator per
    epoch and iterates VAL at each 1000 steps. Its isolated RNG consumption
    cannot change TRAIN. No TEST iterator is opened. NumPy is seeded by the
    same low 32 bits as Python, but caption slots use Python only.
    """
    import torch
    generators = _c_generators(key.seed, n05)
    require(len({id(g) for g in generators.values()}) == 3 and
            [g.initial_seed()-key.seed for g in generators.values()] == [101,202,303],
            'generator isolation')
    def start(phase, step):
        g = generators[phase]
        base = torch.empty((), dtype=torch.long).random_(generator=g).item()
        event_log.append([phase,step,base,sha(g.get_state().numpy().tobytes())])
        return base
    for u in range(1,10001):
        batch = (u-1) % 213
        if batch == 0:
            base = start('train', u)
            order = torch.randperm(6815, generator=generators['train']).tolist()
            require(sorted(order) == list(range(6815)), 'C epoch')
            streams = [random.Random((base+i) & 0xffffffff) for i in range(8)]
        worker = batch % 8
        refs, names = [], []
        for i in order[32*batch:32*(batch+1)]:
            row = train[i]
            slot = streams[worker].randrange(row['start'], row['end']+1)
            refs.append([i,slot])
            names.append(row['id'])
        yield dict(step=u, worker=worker, seed=base+worker, refs=refs, ids=names)
        if u % 1000 == 0:
            state = generators['train'].get_state()
            start('val', u)
            require(torch.equal(state, generators['train'].get_state()), 'validation RNG leak')


def _verify_row(key, actual, expected, train, tokens):
    require(canonical(actual) == canonical(expected), 'order/worker/seed/absolute slot')
    rows = checked_batch(key, actual, train, tokens)
    for row in rows:
        # Independent dense mask/shift, matching the old ignore-then-shift rule.
        seq = tokens[str(row['slot'])]
        n = len(seq)
        require(row['tokens'][:n] == seq and not any(row['tokens'][n:]), 'token mismatch')
        require(row['mask'] == [i < n for i in range(len(row['tokens']))], 'mask mismatch')
        require(row['target'] == seq[1:]+[-1]*(len(row['tokens'])-n+1), 'target mismatch')
    return digest([actual,rows])


def verify_plan(key, train, tokens, candidate, *, n05=None, trajectory=None, anchors=None):
    """C05. Verify two independently derived streams and bind every release.

    No old rule receives candidate outputs. The TRAIN projection is zero-based,
    inclusive H5 bounds with unpadded [START,...,END] per absolute slot.
    Bind the returned proof in a signed audit before consumer access.
    """
    slots = _index(key, train)
    require(set(tokens) == {str(i) for i in slots}, 'TRAIN labels only')
    events = []
    if key.ds == 'S':
        require(n05 is None and trajectory is not None and anchors and
                anchors['key'] == 'hp_formal_second_cc_%d' % key.seed, 'S anchor')
        expected = _observed_batches(key, train, trajectory)
    else:
        verified_n05(n05, key.seed)
        require(trajectory is None and anchors is None, 'C source')
        expected = _old_c(key, train, n05, events)
    plan = hashlib.sha256(b'[')
    seeds, batch_hashes, prefix, schedule = [], {}, [], {}
    count = 0
    it = iter(candidate)
    for step, old in enumerate(expected,1):
        require(step <= 10000 and old['step'] == step, 'unexpected historical length')
        item = next(it,None)
        require(item is not None, 'missing candidate')
        batch_hashes[str(step)] = _verify_row(key, item, old, train, tokens)
        schedule[str(step)] = digest(item['ids'])
        if step <= 2:
            draw = [[i, train[i]['global_index'], slot] for i,slot in item['refs']]
            prefix.append([digest(item['ids']), digest(draw)])
        if step > 1:
            plan.update(b',')
        plan.update(canonical(item['refs']))
        count += len(item['refs'])
        _,pos,_ = cursor(key.ds,step-1)
        if pos == 0:
            seeds.append([])
        if pos < 8:
            seeds[-1].append(item['seed'])
    plan.update(b']')
    require(len(batch_hashes) == 10000 and count == cursor(key.ds,10000)[2]
            and not any(True for _ in it), 'unexpected plan length')
    proof = dict(ds=key.ds, seed=key.seed, train=digest(train), steps=10000,
                 exposures=count, plan=plan.hexdigest(), workers=digest(seeds),
                 n05=n05, events=events, batch_hashes=batch_hashes,schedule_hashes=schedule,
                 prefix=prefix, offsets=OFFSETS.copy(), sampling='r6-observed' if key.ds=='S' else 'reconstruction-only')
    if key.ds == 'S':
        require(len(seeds) == 38 and anchors['batch_plan_sha256'] == proof['plan'] and
                anchors['per_epoch_worker_seeds_sha256'] == proof['workers'] and
                digest([str(key.seed), proof['plan'], proof['workers']]) == S_PLAN[str(key.seed)],
                'S double digest')
    else:
        require(len(seeds) == 47 and len(events) == 57, 'C iterator order')
    proof['stream'] = digest(proof)
    return proof


def validate_plan(key, proof):
    require(proof['seed'] == key.seed and proof['ds'] == key.ds and
            proof['steps'] == 10000 and proof['exposures'] == cursor(key.ds,10000)[2]
            and set(proof['batch_hashes']) == set(proof['schedule_hashes']) == {str(i) for i in range(1,10001)}
            and proof['stream'] == digest({k:v for k,v in proof.items() if k != 'stream'}),
            'plan identity')
    if key.ds == 'C':
        verified_n05(proof['n05'],key.seed)
        require(proof['sampling'] == 'reconstruction-only' and proof['offsets'] == OFFSETS
                and len(proof['events']) == 57, 'C historical scope')
    else:
        require(key.ds == 'S' and proof['sampling'] == 'r6-observed' and proof['n05'] is None
                and digest([str(key.seed),proof['plan'],proof['workers']]) == S_PLAN[str(key.seed)],
                'S historical scope')
    return proof['stream']


def release(key, proof, step, batch, train, tokens):
    """Recheck each batch against the authenticated plan, not against the peer path."""
    require(type(step) is int and 1 <= step <= 10000 and step == batch['step'] and key.ds == proof['ds']
            and key.seed == proof['seed'], 'release identity')
    if key.ds == 'C':
        verified_n05(proof['n05'], key.seed)
    rows = checked_batch(key, batch, train, tokens)
    require(digest([batch,rows]) == proof['batch_hashes'][str(step)], 'unapproved batch')
    return rows
