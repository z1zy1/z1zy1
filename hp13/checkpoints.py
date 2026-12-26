"""Initial metadata and pure models for authorized read-only projected files.

The caller must supply the exact path and digest from its verified grant. Never
scan an experiment directory or resolve a current/best alias. Historical S has
a string chain inside the model. Historical C has the actual model config.
"""
import io
import json
from pathlib import Path

import torch
from torch import nn

from models.transformer_decoder import PositionEncoding
from .design import FORMAL, TRIAL, SEEDS, POINTS, WIDTH, SWITCH, digest, require, sha
from .model import isolated
from .training import BRANCH, UNUSED, fingerprint, parts, finite, strict_weights

# Table 12, ordered by seed. Digests only, no historical config or test payload.
WEIGHTS = {
    'S': ('7422202194372ca95f6e1d65062352c780db34b8844872794074083e362bc4d2',
          '536a286684a341b9a5eb257c394e38a148b7761344f0ab6168426e1087430b7c',
          'e92133302018843c3773eb8c8503837dba33f7749fbf0d640c35a1da88a136ae'),
    'C': ('ef27b38f143378209d947919b300e54f83b5800a707eaa3a037138f3c1bdf5ed',
          '091f9685917fd83eaef97446d39522a119c189835d523257bb49cecc0d059904',
          'ae2620b2cde24efc1239719477e90a79a829737cb7f06b1802ea820cfcb95bf3')}
INITIAL = {
    # S15 canonical initial manifests checked against formal binding metadata.
    'S': ('a356ca707f94be06c9d04683b333f646bc87e8ddfcedc0735ddcfe9367b55391',
          '34401b3db283ee3800fe5afc8acb4359868c579dc4b7a5e18a7209938cfa68f2',
          '937f16cd47b267527cb75bbbe7e09d6258c6b054d141e54a3013402dc450f423'),
    'C': ('681ccd23f9d20880de9a09b99547d41e3602d9e40d6cd88982606b7c919a7955',
          '1be390613adf6b9be2b344f1288ff4458af3c8c002f741c97983eee3a2140654',
          '4039e70859d42e0ba221aa2a7613f75375d4cc872b6d24e7d073e07dc212af93')}
# Canonical S15 formal binding.chain and C actual_model_config.json,
# not the S15 local inspection copies or C requested config. Seed order SEEDS.
BINDING = {
    'S': ('4ea1864e5ca623d24419c8dd7767832b5dc10ccfb1297de66dc30fa4a240c5a6',
          'fac316b1cb8615457e7e588c78394309b66f808303d0bb185e44b5a87e9d61d8',
          'f1d155c44508cbd40703597fa622a73db1258052b4b6a557be03ac27444a006d'),
    'C': ('09fafd69b491a46c11a56b3e37b5ca0df727170910cb58a9780d17a040514a72',
          'e2c33652d93fbb35af52199438533a4ad8a10470420e060d4593f3ede6344191',
          '48e8d63787ef5e3e53d159587e6826d43941b36086de71b634c1c631de4fc10a')}
S_FORMAL_PLAN = ('f3fd01274af622f974b4116248a2f497ae317c403ff804bb8edc65141ddddc11',
                 'a172fca2bd839a26857c193332eef5d3e28a4021f99b57aec2aecd2fe216d5dc',
                 '5988b36c861d19c61f0e11101b625c7fbdfbf77a83da52920b530c0af62cfdf3')
BUFFER = 'speaker.core.position_enc.pe'
C_PROTOCOL = 'rsaca_paper_supplement_20261125'


def historical_digest(obj):
    return sha(json.dumps(obj,sort_keys=True,separators=(',',':'),
                          ensure_ascii=False,allow_nan=False).encode())


def historical_parts(obj):
    if torch.is_tensor(obj):
        x = obj.detach().cpu().contiguous().numpy()
        return [str(x.dtype),list(x.shape),sha(x.tobytes())]
    if isinstance(obj,dict):
        return {str(k):historical_parts(v) for k,v in obj.items()}
    if isinstance(obj,(tuple,list)):
        return [historical_parts(x) for x in obj]
    return obj


def binding_check(key, binding):
    if key.ds == 'S':
        info = dict(binding)
        chain = info.pop('chain')
        require(chain == historical_digest(info) and info['version']=='v15'
                and info['identity']==['HP13','second_cc','hp',49,'C','v1.5']
                and info['seed']==key.seed and info['key']=='HP13_formal_hp_second_cc_%d'%key.seed
                and info['initial']==INITIAL['S'][SEEDS.index(key.seed)]
                and all(info[k] for k in ('config','plan','environment','data','protocol')),
                'S formal binding')
        require(info['plan']==S_FORMAL_PLAN[SEEDS.index(key.seed)], 'S formal plan')
        require(chain==BINDING['S'][SEEDS.index(key.seed)], 'S formal chain')
        return chain
    require(key.ds=='C','no replacement M')
    data,model,train = (binding[k] for k in ('data','model','train'))
    dec = model['transformer_decoder']
    require(train['protocol_id']==C_PROTOCOL and train['seed']==key.seed
            and binding['exp_name']=='dense_local_levir_cc_seed%d'%key.seed
            and data['dataset']=='levir_cc' and data['num_semantic_classes']==7
            and data['semantic_diff_only'] is True and data['semantic_diff_binary'] is True
            and data['semantic_unknown_change_class']==6 and model['num_semantic_classes']==8
            and dec['vocab_size']==860 and dec['seq_length']==41
            and model['semantic_fusion_dense_local_access'] is True
            and model['semantic_fusion_gate_whole_adapter'] is True
            and model['semantic_fusion_global_token'] is True
            and model['semantic_fusion_global_token_mode']=='all_mean', 'C actual config')
    require(digest(binding)==BINDING['C'][SEEDS.index(key.seed)], 'C actual digest')
    return digest(binding)


def registration(model):
    named = dict(model.named_parameters())
    items = {}
    for k,v in model.state_dict().items():
        items[k] = dict(shape=list(v.shape),dtype=str(v.dtype),buffer=k not in named,
                        requires_grad=k in named and named[k].requires_grad,
                        sha256=parts(v)['sha256'])
    return items


def reference_branch(key):
    """Independent FP64 Haar reference, including Pool."""
    def xavier(shape,offset):
        with isolated(key.seed+offset):
            return nn.init.xavier_uniform_(torch.empty(*shape,dtype=torch.float32))
    k = WIDTH[key.ds]
    base = xavier((64,4*k,1,1),7001)
    matrix = torch.tensor([[1,1,1,1],[-1,1,-1,1],[-1,-1,1,1],[1,-1,-1,1]],
                          dtype=torch.float64)/2
    mapped = (matrix.t() @ base.double().view(64,4,k)).float().view_as(base)
    weights = {'stem.weight':mapped,'out.weight':torch.zeros(512,64,1,1)}
    for i in range(2):
        prefix = 'blocks.%d.'%i
        weights[prefix+'norm.weight'] = torch.ones(64)
        weights[prefix+'norm.bias'] = torch.zeros(64)
        weights[prefix+'conv.weight'] = xavier((64,64,3,3),7002+i)
    extra = {BRANCH+k:dict(shape=list(v.shape),dtype=str(v.dtype),buffer=False,
                           requires_grad=True,sha256=parts(v)['sha256']) for k,v in weights.items()}
    source = dict(base=parts(base)['sha256'],matrix=parts(matrix)['sha256'],
                  mapped=parts(mapped)['sha256'],version='FP64-p-x-y-xy-v1')
    return extra,source


def match_registration(expected, live):
    require(set(expected)==set(live),'registration keys')
    for name in sorted(live):
        require(digest(expected[name])==digest(live[name]),'initial tensor '+name)


def c04_digest(reg):
    """The full C04 receipt keeps both observations. Compare only stable fields."""
    rng = reg['construction_rng']
    require(set(rng)=={'before','after'} and rng['before']==rng['after']
            and set(rng['before'])=={'python','numpy','cpu','cuda'}, 'constructor streams')
    return digest({k:v for k,v in reg.items() if k!='construction_rng'})


def provenance(model, full, common, extra, source):
    """One row per registered name in state order and a separate Adam order."""
    match_registration(model.common_manifest, common)
    require(list(model.common_manifest)==list(common), 'common order')
    order = [n for n,_ in model.named_parameters()]
    require(order==[n for n,t in full.items() if not t['buffer']]
            and UNUSED.issubset(order), 'parameter order')
    origins = {}
    for name in full:
        if name.startswith(BRANCH):
            layer = name[len(BRANCH):]
            origin = {'stem.weight':'haar7001','blocks.0.conv.weight':'xavier7002',
                      'blocks.1.conv.weight':'xavier7003','out.weight':'zero'}.get(layer,'norm7000')
        elif name.startswith('detector.'):
            origin = model.origins[name[len('detector.'):]]
        else:
            origin = 'decoder'
        origins[name] = origin
    return dict(state_order=list(full), optimizer_order=order, unused=sorted(UNUSED),
                common={k:v for k,v in common.items() if not v['buffer']},
                buffers={BUFFER:common[BUFFER]}, branch=extra, origins=origins,
                offsets=dict(public=1001,decoder=2001,template=3001,detector=4001,
                             speaker=5001,branch=[7000,7001,7002,7003] if extra else []),
                source=source, seed=model.key.seed, switches=list(SWITCH[model.key.arm]))


def check_initial(model, payload):
    """Match S15 or C NN common weights. A source branch never attaches to P/NN/G."""
    key = model.key.check(SWITCH[model.key.arm])
    initial = payload['initial']
    binding = binding_check(key,payload['binding'])
    require(initial['seed']==key.seed and
            historical_digest(initial)==INITIAL[key.ds][SEEDS.index(key.seed)], 'initial identity')
    full = registration(model)
    common = {n:t for n,t in full.items() if not n.startswith(BRANCH)}
    extra = {n:t for n,t in full.items() if n.startswith(BRANCH)}
    require(len(common)==92 and [k for k,v in common.items() if v['buffer']]==[BUFFER]
            and all(v['requires_grad'] for k,v in common.items() if k!=BUFFER), 'parameter schema')
    length = 23 if key.ds=='S' else 41
    expected_pe = PositionEncoding(n_filters=300,max_len=length).pe
    require(torch.equal(expected_pe,model.speaker.core.position_enc.pe.detach().cpu()),'word positions')
    expected,source = reference_branch(key) if key.ds=='S' or SWITCH[key.arm][3] else ({},{})
    match_registration(expected if SWITCH[key.arm][3] else {},extra)
    if key.ds=='S':
        require(initial['dataset']=='second_cc' and initial['arm']=='hp'
                and initial['source']==source and initial['trainable_names']==
                sorted([k for k in common if k!=BUFFER]+list(expected)), 'S source')
        match_registration(initial['common'],common)
        match_registration(initial['extra'],expected)
    else:
        require(initial['protocol_id']==C_PROTOCOL, 'C protocol')
        for old,current in (('change_detector','detector.'),('speaker','speaker.')):
            original = {k[len(current):]:{field:t[field] for field in ('shape','dtype','sha256')}
                        for k,t in common.items() if k.startswith(current) and k!=BUFFER}
            match_registration(initial[old],original)
    manifest = provenance(model,full,common,extra,source)
    return dict(uid=key.uid,common=digest(common),extra=digest(extra),source=digest(source),
                historical_binding=binding, formal_plan=payload['binding'].get('plan'),
                manifest=manifest, construction_rng=model.construction_rng,
                buffer=common[BUFFER]['sha256'],registration=digest([key.uid,full]),
                initial=historical_digest(initial))


def c_sidecar(key,step,weight,proof,filename,size):
    # The isolated view projects the original file under model.pt.
    # Metadata and the checksum must still name the historical basename.
    original = 'dense_local_levir_cc_seed%d_checkpoint_%d.pt' % (key.seed,step)
    require(filename in ('model.pt',original) and proof['filename']==original
            and proof['size_bytes']==size and proof['sha256']==weight and proof['step']==step
            and proof['checksum'].rstrip('\n')==weight+'  '+original,'C metadata')


def check_request(key, expected, proof, filename, size):
    """Reject mismatched requests and sidecars before deserializing trusted bytes."""
    step,weight,purpose = (expected[n] for n in ('step','weight','purpose'))
    require(key.uid==expected['uid'] and type(step) is int and type(weight) is str
            and len(weight)==64 and all(c in '0123456789abcdef' for c in weight)
            and expected['binding'] and size>0 and type(proof) is dict, 'model request')
    if purpose=='compatval':
        require(key.group in ('S-Full','C-NN') and key.old_step==step and
                weight==WEIGHTS[key.ds][SEEDS.index(key.seed)], 'historical winner')
        chain = binding_check(key,expected['binding'])
        if key.ds=='C':
            c_sidecar(key,step,weight,proof,filename,size)
        else:
            require(proof['kind']=='model' and proof['binding']==chain and proof['bytes']==size
                    and proof['step']==step and proof['sha']==weight and proof['parent'] is None,
                    'S model proof')
    else:
        require((purpose=='formal' and key in FORMAL and step in POINTS)
                or (purpose=='trial' and key in TRIAL and step==650), 'new model scope')
        require(proof['sha']==weight and proof['step']==step and proof['parts'], 'new model proof')


def unpack(obj,key,expected,proof):
    """Strictly separate three serialization formats. Full training states are refused."""
    purpose,binding,step = (expected[n] for n in ('purpose','binding','step'))
    if purpose=='compatval':
        if key.ds=='C':
            require(set(obj)=={'change_detector_state','speaker_state','global_step','model_cfg'}
                    and obj['global_step']==step and digest(obj['model_cfg'])==digest(binding),
                    'C model schema or effective config')
            return obj['change_detector_state'],obj['speaker_state']
        require(set(obj)=={'det','sp','step','binding'} and obj['step']==step
                and obj['binding']==binding['chain'] and
                {k:historical_digest(historical_parts(v)) for k,v in obj.items()}==proof['parts'],
                'S model schema or tensor proof')
    else:
        require(set(obj)=={'det','sp','uid','step','binding','purpose'} and obj['uid']==key.uid
                and obj['step']==step and obj['purpose']==purpose
                and digest(obj['binding'])==digest(binding) and fingerprint(obj)==proof['parts'],
                'new model schema or tensor proof')
    return obj['det'],obj['sp']


def install(model,det,sp):
    for module,weights in ((model.detector,det),(model.speaker,sp)):
        ref = module.state_dict()
        require(set(ref)==set(weights), 'unknown or missing layer')
        for name,t in weights.items():
            require(torch.is_tensor(t) and t.shape==ref[name].shape and t.dtype==ref[name].dtype,
                    'layer schema '+name)
        finite(weights.values())
    expected = fingerprint([det,sp])
    strict_weights(model.detector,det)
    strict_weights(model.speaker,sp)
    require(fingerprint([model.detector.state_dict(),model.speaker.state_dict()])==expected,
            'installed values')
    return expected


def load_model(model, path, proof, expected):
    """Invoke only from the authorized generation role after path/lease verification."""
    key = model.key.check(SWITCH[model.key.arm])
    p = Path(path)
    require(p.is_absolute() and p.resolve(strict=True)==p and p.is_file(), 'unresolved weight path')
    check_request(key,expected,proof,p.name,p.stat().st_size)
    raw = p.read_bytes()
    require(sha(raw)==expected['weight'], 'wrong weight bytes')
    # Read exactly the verified bytes. The historical runtime predates weights_only.
    obj = torch.load(io.BytesIO(raw),map_location='cpu')
    det,sp = unpack(obj,key,expected,proof)
    require(torch.equal(sp['core.position_enc.pe'],model.speaker.core.position_enc.pe.detach().cpu()),
            'position buffer')
    actual = install(model,det,sp)
    model.detector.set_global_step(expected['step'])
    model.eval()
    return dict(uid=key.uid,step=expected['step'],weight=expected['weight'],
                purpose=expected['purpose'],binding=digest(expected['binding']),
                state=actual,temperature=float(model.detector.temp))
