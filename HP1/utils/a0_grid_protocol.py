"""Identity, schedule and statistics for the four external semantic grid groups."""
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import mean, stdev
import re

from utils.checkpoint_integrity import sha256_file
from utils.experiment_tracking import stable_hash
from utils.semantic_control_audit import metrics, read
from utils.semantic_controls import A0_GRID_GROUPS, METRICS, SEEDS

BASELINE = 'b3ac0be5462073a0c203515a9765cf7c2190a984'
DATASETS = ('second_cc', 'levir_mci')
OFFICIAL = dict(zip(DATASETS, ((8438, 1190, 1227), (6815, 1333, 1929))))
STRATA_SHA256 = '6500f38e32fefa7343fba1eccd1babab921c7ce6ffaa64d41299e30509eb0212'
SCHEDULE = dict(zip(SEEDS, (('10', '11', '01'), ('11', '01', '10'), ('01', '10', '11'))))
LABELS = dict(zip(DATASETS, ('SECOND-CC-AUG', 'LEVIR-MCI')))


def matrix_entries(root, dataset=None, group=None, seed=None):
    entries = []
    for name in DATASETS:
        order = [(value, '00') for value in SEEDS]
        order += [(value, arm) for value in SEEDS for arm in SCHEDULE[value]]
        for value, arm in order:
            if ((dataset is None or dataset == name) and (group is None or group == arm)
                    and (seed is None or seed == value)):
                entries.append((name, value, arm, root/'runs'/arm/f'a0_{arm}_{name}_seed{value}'))
    return entries


def execution_source(project):
    project = Path(project)
    paths = [*project.glob('*.py')]
    for directory in ('configs', 'models', 'datasets', 'utils', 'scripts', 'tools'):
        paths.extend(p for p in (project/directory).rglob('*')
                     if p.suffix in ('.py', '.yaml', '.yml', '.sh'))
    paths.extend((project/'configs').glob('a0_grid_*.json'))
    paths.extend((project/'configs').glob('a0_grid_mmodalcc_*.csv'))
    files = {p.relative_to(project).as_posix(): sha256_file(p) for p in sorted(paths)}
    return dict(commit=BASELINE, execution_files=files, execution_sha256=stable_hash(files),
                dirty_execution=False)


def validation_groups(project):
    path = Path(project)/'configs/a0_grid_validation_groups.json'
    if sha256_file(path) != STRATA_SHA256:
        raise ValueError('Registered validation grouping digest changed')
    data = read(path)['datasets']
    result = {}
    for dataset, title in LABELS.items():
        entry = data[title]
        ids = {}
        templates = set(entry['template_match_ids'])
        for group, samples in entry['validation_strata'].items():
            if len(set(samples)) != len(samples) or set(ids).intersection(samples):
                raise ValueError('Validation strata overlap')
            if [len(samples), len(templates.intersection(samples))] != entry['validation_strata_counts'][group]:
                raise ValueError('Validation stratum counts changed')
            ids.update({sample: group for sample in samples})
        if len(ids) != OFFICIAL[dataset][1] or not templates <= set(ids):
            raise ValueError('Validation strata coverage differs')
        result[dataset] = dict(entry, ids=ids)
    return result


def ranking(rows):
    by_key = {}
    for row in rows:
        key = row['dataset'], row['arm'], row['seed']
        if key in by_key:
            raise ValueError('Duplicate ranking run')
        by_key[key] = metrics(row['metrics'])
    expected = {(d, a, s) for d in DATASETS for a in A0_GRID_GROUPS for s in SEEDS}
    if set(by_key) != expected:
        raise ValueError('Validation ranking requires all 24 prescribed runs')
    table = {}
    for scope in (*DATASETS, 'combined'):
        datasets = DATASETS if scope == 'combined' else (scope,)
        values = []
        for arm in A0_GRID_GROUPS:
            def average(metric):
                return mean(mean(Decimal(str(by_key[d, arm, s][metric])) for s in SEEDS)
                            for d in datasets)
            cider, spice = average('CIDEr'), average('SPICE')
            values.append((cider.quantize(Decimal('0.001'), rounding=ROUND_HALF_UP), spice, arm, cider))
        table[scope] = [dict(group=arm, CIDEr=float(cider), CIDEr_3dp=str(rounded), SPICE=float(spice))
                        for rounded, spice, arm, cider in sorted(
                            values, key=lambda x: (-x[0], -x[1], A0_GRID_GROUPS.index(x[2])))]
    return table


def describe(values):
    return {'by_seed': dict(zip(map(str, SEEDS), values)), 'mean': mean(values),
            'sample_sd': stdev(values), 'positive': sum(v > 0 for v in values),
            'zero': sum(v == 0 for v in values), 'negative': sum(v < 0 for v in values)}


def contrasts(scores, ranks):
    result = {}
    for dataset in DATASETS:
        result[dataset] = {}
        for metric in METRICS:
            per_seed = []
            winner = ranks['combined'][0]['group']
            for seed in SEEDS:
                y00, y10, y01, y11 = (scores[dataset, arm, seed][metric] for arm in A0_GRID_GROUPS)
                r0, r1, g0, g1 = y10-y00, y11-y01, y01-y00, y11-y10
                per_seed.append(dict(main=y11-y00, representation_original_gate=r0,
                                     representation_area_gate=r1, gate_nearest=g0, gate_area=g1,
                                     representation_average=(r0+r1)/2, gate_average=(g0+g1)/2,
                                     interaction=g1-g0,
                                     validation_winner=scores[dataset, winner, seed][metric]-y00))
            result[dataset][metric] = {k: describe([v[k] for v in per_seed]) for k in per_seed[0]}
    return result


def validate_digest(value):
    if not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{64}', value):
        raise ValueError('Invalid SHA-256 identity')
    return value


def diagnostic_rows(fusion, sample_ids):
    data = fusion.grid_diagnostics
    if data is None:
        raise ValueError('Missing A0 grid diagnostics')
    columns = {key: values.detach().cpu().tolist() for key, values in data.items()}
    if not all(len(values) == len(sample_ids) for values in columns.values()):
        raise ValueError('Grid diagnostics are misaligned with sample IDs')
    return {str(sample): dict(zip(columns, row))
            for sample, row in zip(sample_ids, zip(*columns.values()))}
