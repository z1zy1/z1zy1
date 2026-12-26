"""D01-D03 adjudication from authenticated, read-only projections, never scores as gates.

adjudicate(key, evidence, authority) consumes the following auditor records. No implicit
fallback or run scheduling. Exceptions hold the affected group for review.

* identity: uid plus SHA256 strings for initial (formal binding), backend, source
  (restricted reference), input (original lock), vocab, plan, weight, optimizer,
  config, recipe, prediction, reference, score, val_prediction, val_score.
  The last five are the three TEST digests and two VAL digests from table 12.
* selected: {rows: [{step,weight,receipt,metrics}], ranking: [steps], step,weight}.
  S-only nonwinners may have utility instead of metrics; rank is still checked.
* S/C: plan from sampling.verify_plan, compat from the independent two-path
  comparison, validation {original,current}. Each validation signature binds the
  content, serializer, ID order and original batch boundaries by digest. Include
  tokens only when recorded. Identity.val_prediction is the historical source
  digest, which need not be the digest of the normalized text.
* M: history uses the arm-specific field names in m_scope. Paired digests are
  independently produced summaries of matching projections, not entire files.
  NN has separate training and inference records. P's 125 boundaries are never
  promoted to full trajectories. m_links checks inter-arm evidence by seed.

Call group({Key: evidence, ...}, authorities) for a three-seed decision. The caller must
authenticate each record, code/environment, current input and budget separately.
"""
import math
import re

from .design import HISTORY, POINTS, SEEDS, SIZES, SWITCH, cursor, digest, lr, require
from .sampling import C_INPUT, verified_n05, validate_plan
from .evaluation import utility


M_INPUT = '60cd46a10e4d9786ca96c26270d94b67852cabc6ef3e38c0bd9e29443733d789'
# Compact commitments only. Table 12 projection order is explicit in identity_check.
PINS = {
    "U1-C-NN-1111": "48c98934f1eb5dc6b6864ec2f6ce92fe6694b7654cc74cdba67809683546e52c",
    "U1-C-NN-2222": "eaa7a938e96dd9a0df76a2cb585ec25c2b9755bc4a024929fca27a327398a805",
    "U1-C-NN-3333": "0ad059d8b9a2e5bcbf28300fcc8c1ed79e2cefb1b22614ccfeefea3fefef038e",
    "U1-M-Full-1111": "85774bfcfac2a775f612d7c41e67b6ef10ea2391bb24268d229fa1f9022947ad",
    "U1-M-Full-2222": "71e559efd4068c69613f59ec36f3c6d57a83385ac5ca8ff065d8665175003e07",
    "U1-M-Full-3333": "35d5dccca1923dd5b738ba263bba802ea1ac90f93c77b01d0f7ae743f70e9eb0",
    "U1-M-G-1111": "fc1407f097c1e2f58c0fcddb38889cf8906e1ba3fdd03764b8cd8a8fc27b11ee",
    "U1-M-G-2222": "246a01becc56c8925bac6f7ad5a786b7a5945f3b37bdf776036b1cc831c76282",
    "U1-M-G-3333": "ec374d6c0b36436380545f9d8525af2d1c4cd36f817849f8e532d576d8dac191",
    "U1-M-H-1111": "ecc119918ffc31445bd3e4a5c4b7af4b1245ced188fd220ec142a64f3029e811",
    "U1-M-H-2222": "d3a743f16b7b6d1ffd6fdac42b0edfb58a0560acf690eaa37f8bf2192f01850a",
    "U1-M-H-3333": "d26d0dfff9c0b25b8b8e74f2475717d9b77510ef713d71bf5bc8407666e2fb33",
    "U1-M-NN-1111": "48933f1335ca06a32ebe4a38b8e687bd9892a749db82a22ab0abae1659090c34",
    "U1-M-NN-2222": "5b3b3d58d55fe8c101dc4e7112291154a90dcc132aeecc48e73872c0c8c0d88e",
    "U1-M-NN-3333": "1352d5b5891c4bbf62b3cb07f3c2e66389c4ed8f5206bfeb7cc830020a86d29e",
    "U1-M-P-1111": "39822d70053bae075799e95cc8a18d3297c2a9e5776740e820704ad69556d3af",
    "U1-M-P-2222": "081e7e2e2fc64c7657f89b02deef930fec80bae4e8462bea8fcd8c8a792366a7",
    "U1-M-P-3333": "d59cf99fc5578ea240a5212092f9e6ce6c2a73d1bcee743d02c1876a5cb956fb",
    "U1-M-Pool-1111": "8f71e5585a5db8b4e79ed1d27540b573a8fbf4c5ab269f73a5f9b3f43e7bdca9",
    "U1-M-Pool-2222": "d648c4cf1498105cb150476a0b1aac18fe02421c03205c709ce9f9ac116f1830",
    "U1-M-Pool-3333": "b62c375be3f4f2d2f4f18bb3493fd075eb0885043bf3e5a5e5db969516c7d16a",
    "U1-S-Full-1111": "3b825b63f49731ee3da2f67f1735a5e3593f2eaae54001e7d9e7df1bb7e0cbb2",
    "U1-S-Full-2222": "ac7effb3dd092ac0e3aa65cdd867f591003cfddcac5d6bfa004b9618ded4be57",
    "U1-S-Full-3333": "9cacd65fb80494a06e20c71ab88ac04de84b180fff95ae7d985332ddfd88e6a7"
}


def hashes(row, names):
    for name in names:
        require(isinstance(row.get(name),str) and re.fullmatch('[a-f0-9]{64}',row[name]),
                'missing digest: ' + name)


def identity_check(key, record):
    require(key in HISTORY and record['uid'] == key.uid, 'historical identity')
    pinned = ('weight', 'prediction', 'reference', 'score', 'val_prediction', 'val_score')
    hashes(record, pinned + ('initial','backend','source','input','vocab','plan',
                             'optimizer','config','recipe'))
    require(digest([key.uid, key.old_step] + [record[k] for k in pinned]) == PINS[key.uid],
            'table 12 binding')
    if key.ds in ('C','M'):
        require(record['input'] == (C_INPUT if key.ds == 'C' else M_INPUT), 'original input')


def old_selection(key, selected, weight):
    rows = selected['rows']
    require(len(rows) == 10 and sorted(r['step'] for r in rows) == list(POINTS), 'ten VAL records')
    rank, exact = [], 0
    for row in rows:
        step = row['step']
        require(type(step) is int and row.get('uid') == key.uid
                and row.get('split') == 'val', 'candidate key')
        hashes(row, ('weight','receipt'))
        if 'metrics' in row:
            value = utility(row['metrics'])
            require(abs(value-row.get('utility',value)) <= 1e-12, 'stored utility')
            exact += 1
        else:
            require(key.ds == 'S' and step != key.old_step and type(row['utility']) in (int,float)
                    and math.isfinite(row['utility']), 'missing original scores')
            value = row['utility']
        rank.append((-value,step,row['weight']))
    rank.sort()
    require([r[1] for r in rank] == selected['ranking']
            and key.old_step == selected['step'] == rank[0][1]
            and weight == selected['weight'] == rank[0][2], 'historical winner')
    return dict(raw=exact, utility_only=10-exact, rank=digest(rank))


def val_signature(ds, ids, texts, serializer, tokens=None):
    """For normalized complete old/new VAL content, in 64-wide original batches."""
    require(len(ids) == len(set(ids)) == len(texts) == SIZES[ds][1]
            and all(type(t) is str for t in texts) and serializer, 'VAL completeness')
    out = dict(ids=digest(ids), text=digest(texts), serialization=digest(serializer),
               bounds=digest([ids[i:i+64] for i in range(0,len(ids),64)]))
    if tokens is not None:
        require(len(tokens) == len(ids), 'VAL token count')
        out['tokens'] = digest(tokens)
    return out


def compare_val(original,current):
    fields = ('ids','text','serialization','bounds')
    if 'tokens' in original:
        fields += ('tokens',)
    for record in (original,current):
        hashes(record,fields)
    require(all(original[k] == current[k] for k in fields), 'old VAL mismatch')
    return 'tokens+text' if 'tokens' in fields else 'text-only'


def _trace(key, row, step):
    require(row['forward_step'] == step-1 and all(row[k] for k in
            ('inputs','forward','loss','temperature','rng')), 'incomplete forward')
    require({'Q','Z','T','near','valid','changed','pre','post','memory','position',
             'pad','rho','summary','gate','word','mask','target'} <= set(row['forward']),
            'layer coverage')
    branch = set(row['forward']) & {'X','R','B'}
    require(branch == ({'X','R','B'} if key.ds=='S' else set()), 'unexpected residual')
    n = len(row['inputs']['ids'])
    require(type(row['nonempty']) is int and 0 <= row['nonempty'] <= n, 'nonempty count')
    return n


def compare_updates(key, rows, proof):
    """Only first two actual updates can establish nonempty learning support."""
    require(len(rows) == 2, 'two updates only')
    hits = []
    for u,row in enumerate(rows,1):
        require(_trace(key,row,u) == 32 and row['step'] == u and row['lr'] == lr(u)
                and row['cursor'] == list(cursor(key.ds,u)), 'step or schedule')
        require([row['ids'],row['draw']] == proof['prefix'][u-1]
                and digest(row['inputs']['ids']) == row['ids'], 'unverified prefix')
        require(all(row[k] for k in ('before','after','grad','adam','scheduler',
                                    'adam_before','scheduler_before','loader','backward','update')),
                'missing update evidence')
        if u == 2:
            first = rows[0]
            require(first['after'] == row['before'] and first['adam'] == row['adam_before']
                    and first['scheduler'] == row['scheduler_before'], 'update discontinuity')
        if row['nonempty']:
            active = set(row['backward']) & set(row['update'])
            if any('.reliability_gate.' in name for name in active):
                hits.append(u)
    require(hits, 'no effective nonempty gate gradient and update')
    if key.ds == 'S':
        require(any('detector.semantic_cross_fusion.lsce_encoder.out.weight' in
                    set(row['backward']) & set(row['update']) for row in rows if row['nonempty']),
                'no supported exit update')
    return hits


def compare_compat(key, record, proof, identity):
    require(record['uid'] == key.uid and record['compared'] is True and
            all(record[k] == identity[k] for k in ('initial','plan','backend')) and
            record['old_source'] == identity['source'] and record['plan'] == proof['plan'],
            'compatibility binding')
    from .jobs import actions
    from .training import observation_sources
    updates = record['updates']
    require(record['actions']==actions(key,proof,[s['step'] for s in record['supplement']]),
            'compatibility action coverage')
    for row in updates:
        hashes(row,('connected','adam_reference'))
    for row in list(updates)+[s['trace'] for s in record['supplement']]:
        probe = set(row['forward'])-{'word','mask','target'}
        require('D' in probe and row['observations']==observation_sources(key,probe),
                'route observation provenance')
    hits = compare_updates(key, updates, proof)
    first = next(i for i,row in enumerate(updates,1) if row['nonempty'])
    require(record['first_nonempty'] == first, 'nonempty audit')
    # A later hit or an isolated supplemental forward cannot rescue missing
    # nonempty update evidence. The two updates above already covered that class.
    tail = (SIZES[key.ds][0]+31)//32
    supplements = record['supplement']
    require([s['step'] for s in supplements] == [tail], 'first tail not covered exactly once')
    trace = supplements[0]['trace']
    require(_trace(key,trace,1) == SIZES[key.ds][0] % 32 and
            not set(trace) & {'grad','adam','update','backward','scheduler'}, 'forward only')
    return hits


def _paired(history, field):
    pair = history[field]
    hashes(pair, ('old','comparison'))
    require(pair['old'] == pair['comparison'], 'M mismatch: '+field)
    return pair['old']


def m_scope(key, history):
    require(key.ds == 'M' and history['uid'] == key.uid, 'M key')
    hashes(history, ('scorer','receipt','input_index'))
    if key.arm == 'NN':
        require(history['updates'] == 2 and history['validation_ids'] == 1333, 'M NN coverage')
        return dict(updates=2, train=_paired(history,'training'),
                    val=_paired(history,'inference'))
    if key.arm == 'G':
        probes = history['loader_steps']
        require(history['updates'] == 20 and len(set(probes)) == len(probes) == 11
                and sorted(probes) == probes and 0 < probes[0] and probes[-1] == 1001,
                'M G coverage')
        return dict(updates=20, loader_steps=probes, train=_paired(history,'training'),
                    loader=_paired(history,'loader'))
    require(history['common_count'] == 92 and history['boundaries'] == 125 and
            history['lr_count'] == 10000, 'M common scope')
    meta = dict(common=_paired(history,'common'), boundaries=_paired(history,'boundary_stream'),
                schedule=_paired(history,'schedule'))
    if key.arm == 'P':
        return dict(meta, evidence='125 boundaries')
    require(key.arm in ('H','Pool','Full') and history['extra_count'] == 8 and
            history['updates'] == 10000 and history['exposures'] == 319954, 'M branch scope')
    return dict(meta, extra=_paired(history,'extra'), stream=_paired(history,'stream'),
                evidence='10000 common draws')


def m_links(verdicts):
    """Cross-arm comparison requires the matching M seed. Do not compare losses."""
    require(len(verdicts) == 18 and {v['uid'] for v in verdicts} ==
            {k.uid for k in HISTORY if k.ds=='M'}, 'M matrix')
    by_id = {r['uid']:r['scope'] for r in verdicts}
    for seed in SEEDS:
        group = [by_id['U1-M-%s-%d' % (arm,seed)] for arm in ('P','H','Pool','Full')]
        for field in ('common','boundaries','schedule'):
            require(len({v[field] for v in group}) == 1, 'M shared '+field)
        for field in ('extra','stream'):
            require(len({v[field] for v in group[1:]}) == 1, 'M branch '+field)
    return digest(by_id)


# File identities from table 12. Normalized M content is checked separately.
M_ORIGIN = {
    "NN": [
        "60cd46a10e4d9786ca96c26270d94b67852cabc6ef3e38c0bd9e29443733d789",
        "7ad45e1d0f630c11de67d1dbc674825ad3f69a4b5533524a7794b665f158eaaa"
    ],
    "G": [
        "60cd46a10e4d9786ca96c26270d94b67852cabc6ef3e38c0bd9e29443733d789",
        "7ad45e1d0f630c11de67d1dbc674825ad3f69a4b5533524a7794b665f158eaaa"
    ],
    "P": [
        "0d8d10b3b485c1fc8bd55f562482fc720d31926ac1f1c3b412b490e4623b0ee5",
        "2131cabac36641a31f820bbe1b219b5fe84b9354afe7373d0ee06279205d2b52"
    ],
    "H": [
        "ce893b32e1fd4fb35f492c6c56033469a5a0764b502ed06cfe30006c243f14c6",
        "56c1d91cb8799a10d31f1077e686d9b020158b6fdaa18aa1cade64291036ea25"
    ],
    "Pool": [
        "e8c5a2a2f059d9f0d3285b5b3a2fe49fb4df824e7872526d01bae728cd6c4983",
        "04c8ff81031d45c1b23ae67afa93b8b256a288926b5f4a4d092f150aeba4f3ca"
    ],
    "Full": [
        "9b0355cf5150e7d0375a81612f6556039e5448e424a8f3db36e7a4ec10fb46c2",
        "216fe37ed785d191076249ff2d5681f0167687abb0fd3c9844bf03b9df3673f3"
    ]
}


def archive_check(key, identity, selected, archive, approval, history=None):
    """Bind typed, independent archive index entries before looking at rank."""
    require(digest(archive)==approval and archive['uid']==key.uid and
            archive['identity']==digest(identity),'archive authority')
    rows = archive['points']
    require(set(rows)==set(map(str,POINTS)),'archived points')
    for row in selected['rows']:
        t = row['step']
        source = rows[str(t)]
        kind = 'metrics' if 'metrics' in row else 'utility'
        require(source['uid']==key.uid and source['split']=='val' and source['step']==t and
                source['kind']==kind and source['weight']==row['weight'] and
                source['config']==identity['config'] and source['value']==digest(row[kind])
                and source['file']==row['receipt'],'archive point origin')
        if t==key.old_step:
            require(source['file']==identity['val_score'] and
                    source['prediction']==identity['val_prediction'],'selected VAL origin')
    if key.ds=='M':
        from .scoring import M_ENV
        require([history['input_index'],history['scorer']]==M_ORIGIN[key.arm] and
                archive['normalized']==M_ENV and archive['comparison']==digest(history),
                'M provenance')
        if key.arm=='G':
            require(archive['loader_steps']==history['loader_steps'] and
                    all(type(u) is int for u in history['loader_steps']),'G loader origin')


def val_origin(key,identity,signature,contract,binding,serializer,ids):
    """Authority covers the original file AND its typed content projection."""
    identity_check(key,identity)
    require(set(signature) in ({'ids','text','serialization','bounds'},
                               {'ids','text','serialization','bounds','tokens'}),'signature fields')
    hashes(signature,signature)
    require(key.ds in ('S','C') and identity['plan']==contract['plan'] and
            identity['initial']==contract['initial'] and signature['ids']==ids and
            digest(serializer)==signature['serialization'],'historical VAL projection')
    return dict(uid=key.uid,seed=key.seed,arm=key.arm,ds=key.ds,split='val',
                purpose='compatval',step=key.old_step,weight=identity['weight'],
                prediction_file=identity['val_prediction'],score_file=identity['val_score'],
                vocab=identity['vocab'],config=identity['config'],source=identity['source'],
                contract=digest(contract),binding=digest(binding),signature=digest(signature),
                tokens='tokens' in signature,ids=ids,serializer=digest(serializer))


def validation_check(key,v,identity,contract,origin):
    model = v['model']
    require((origin['ds'],origin['arm'],origin['seed'])==tuple(key) and
            origin['purpose']=='compatval' and origin['split']=='val' and
            origin['step']==key.old_step and origin['source']==identity['source'] and
            origin['weight']==identity['weight'],'original VAL source')
    require(v['origin']==origin and origin['signature']==digest(v['original']) and
            origin['tokens']==('tokens' in v['original']) and
            origin['contract']==digest(contract) and origin['uid']==key.uid and
            origin['prediction_file']==identity['val_prediction'] and
            origin['score_file']==identity['val_score'] and origin['config']==identity['config'] and
            origin['vocab']==identity['vocab'] and origin['serializer']==v['original']['serialization']
            and origin['ids']==v['original']['ids'],'original VAL source')
    require(model['uid']==key.uid and model['purpose']=='compatval' and
            model['step']==key.old_step and model['weight']==identity['weight'] and
            model['binding']==origin['binding'] and v['backend']==identity['backend'],
            'wrong VAL model')
    return compare_val(v['original'],v['current'])


def adjudicate(key, evidence, authority):
    key.check(SWITCH[key.arm])
    identity = evidence['identity']
    identity_check(key,identity)
    archive = evidence['archive']
    archive_check(key,identity,evidence['selected'],archive,authority,evidence.get('history'))
    selection = old_selection(key,evidence['selected'],identity['weight'])
    if key.ds == 'M':
        scope = m_scope(key,evidence['history'])
    else:
        plan = evidence['plan']
        validate_plan(key,plan)
        if key.ds == 'C':
            verified_n05(plan['n05'],key.seed)
        record = evidence['compat']
        hits = compare_compat(key,record,plan,identity)
        contract = evidence['contract']
        require(record['contract']==contract and contract['stream']==plan['stream'] and
                contract['plan']==identity['plan'] and contract['initial']==identity['initial'],
                'plan compatibility')
        level = validation_check(key,evidence['validation'],identity,contract,archive['origin'])
        scope = dict(nonempty_updates=hits,validation=level,contract=contract,
                     stream=plan['stream'],sampling=plan['sampling'])
    result = dict(uid=key.uid,step=key.old_step,weight=identity['weight'],selection=selection,
                  scope=scope,evidence=digest(evidence),val_prediction=identity['val_prediction'],
                  val_score=identity['val_score'],score=identity['score'],prediction=identity['prediction'])
    result['decision'] = digest(result)
    return result


def group(keys_evidence, authorities=None):
    require(len(keys_evidence) == 3 and len({k.group for k in keys_evidence}) == 1 and
            sorted(k.seed for k in keys_evidence) == list(SEEDS) and authorities, 'whole group only')
    return [adjudicate(k,keys_evidence[k],authorities[k.uid]) for k in sorted(keys_evidence)]
