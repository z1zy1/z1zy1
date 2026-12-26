# HP13 unified CARD implementation

This directory implements the v1.2 **24-M0** design. The parent repository provides
CARD, DynamicSpeaker and the RNG utilities. No legacy launcher is imported. A checkout
does not include data, grants, evaluator binaries, secrets, or any running service.
There is no queue, auto-retry, automatic retirement, or promotion to the next stage.

## Inspection and CPU checks

Use a separate workspace and an already qualified environment. The development
environment was CPython 3.8.20, PyTorch 1.8.0+cu111, torchvision 0.9.0+cu111,
NumPy 1.24.4, Pillow 10.4 and h5py 3.11. From the repository root, use a private
empty TMPDIR outside all historical materials. These commands use no real inputs.

```sh
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B -m unittest -v hp13.checks.test_interfaces \
    hp13.checks.test_protocol \
    hp13.checks.test_inputs \
    hp13.checks.test_sampling \
    hp13.checks.test_training \
    hp13.checks.test_checkpoints \
    hp13.checks.test_evaluation \
    hp13.checks.test_operators \
    hp13.checks.test_model \
    hp13.checks.test_fusion hp13.checks.test_gradients hp13.checks.test_release \
    hp13.checks.test_storage hp13.checks.test_resources hp13.checks.test_analysis \
    hp13.checks.test_scoring hp13.checks.test_handoffs
```

The tests use generated integer maps, CPU tensor operators, controlled decoder
codes and fictional receipts. They never execute the training loop or a scorer.
Inspect the listed modules before changing the test scope.

## Scope and lineage

* Base commit b3ac0be5462073a0c203515a9765cf7c2190a984 supplies the C dense_local
  constructor and the original decoder. In the paper this historical arm is A0.
  The S decoder adds optional observations around identical score/choice operations.
* S15 archive cc05c53b54e3ff6505eaabfa64bdfd0cab0767f850ccbe3853efff73248c7e85.
  The visual path in operators.py preserves the computation in models/CARD.py
  (SHA-256 37b5022d856c9eed646763f491e7fd3d8fc15842edc17261f82926f2377e389f),
  with single-example HSIC excluded. The S15 spatial encoder and coordinates are
  adapted from models/lsce.py and models/semantic_resnet.py. B22 supplies the
  marginal comparison, with its models/lsce.py at
  37cf4147d62de4d9bb30a59bb3b9a50cb96e85cf146b0fdd4b3fcfd37d2ad135.
* legacy.py retains the S15 TRAIN operator subset, including the original shape
  checks and parameter mapping. C uses the parent CARD forward. The reference
  replaces orchestration, I/O, grant, and observation code. It requires the
  dedicated compatibility lease and cannot claim a historical run identity.
  Both paths share the audited batch projection and numerical update harness.
  Independent slot reconstruction, closed-form tests and archived metadata
  address common-mode errors. Historical equivalence still needs actual evidence.
* design.py fixes 16 configurations, each with seeds 1111/2222/3333. S adds
  NN/G/P/H/Pool and C adds P/Pool/Full. S Full and C NN are conditional.
  M is historical by arm. No fallback has execution authority. The eight 1111
  technical keys are separate from all 24 formal jobs and cannot initialize them.

## External trust and request contract

The sole business entry is dispatch.execute(grant). A grant is a **path** supplied
by an independent supervisor. This code has no grant issuer. A dedicated non-root
worker reads a root-owned JSON file under root-owned ancestors with no group/world
write permission. The supervisor must keep the interpreter, dependencies, source,
and views immutable, isolate identities and mount namespaces, and restrict writes to
that request's output and the role registry. It must independently validate the
operator approval, scope, prior artifacts, deployment, device and live cost limits.
A hash alone does not establish that the external evidence is genuine. Never run a
historical script to supply a grant. The CLI refuses root workers and optimized Python.

* protocol.RULES defines operation, role, split and minimum evidence. validate,
  verify_decisions and frozen_check further restrict scope. The grant identifies
  protocol HP13-v1.2-r2, digest(manifest()), package(), batch, scope, worker, root,
  registry, request, attempt, op, key [dataset,arm,seed], uid, switches, role,
  split, start, step, payload, environment, data, expires, suspended, limits and
  evidence. Use design.digest for canonical JSON commitments, design.sha for
  exact file bytes. Approval expiry is Unix time. The code package covers the
  runtime Python modules and the imported files in the parent repository.
* The pre-provisioned root basename is CARD-HPU1-<batch>. Under it, expose only
  views/<role>/<request> as read-only and output/<role>/<request> as writable.
  Use one persistent HP13-24-M0/<role> registry across all attempts and revisions.
  Keep it private and durable. Each request has a unique ID. Never recreate a lost
  registry or write into an old root. Mount only trusted, digest-verified PyTorch
  serializations. This historical runtime uses pickle.
* The view contains payload.json with exactly the top-level fields in
  dispatch.SCHEMA and dispatch.payload. No broad data directory is needed.
  The input broker must authenticate all split projections against the original
  metadata and keep other splits hidden. inputs.audit_files checks source.json,
  the split-only ordered bounds, references, captions, vocabulary and H5 labels,
  including the absolute_slot dataset. Single-phase C/M use A, B and diff assets.
  S uses A, B, semA and semB. Row fields are id, ds, split, index, global_index,
  assets. Each asset names id, phase, file, bytes and sha256 under the view.
* Model operations require workers=8 and configuration matching jobs.configuration.
  initial checks the registered tensors against pinned historical manifests.
  A02 obtains C provenance via sampling.audit_n05 in a read-only metadata context.
  C05 and D02 revalidate the exact signed summary. A reconstructed C stream
  cannot establish a historical per-step record.
* For input/generation, data commits to ordered rows. For planning/training it
  commits to the ordered list of row digests from the input audit. B04.labels
  covers [bounds,tokens], with zero-based inclusive global caption slots.
  B04.coverage binds the audit bitmap. Only the sampling role receives them.
  S also needs r6.jsonl.gz and the two original worker commitments. The broker
  holds released.jsonl.gz privately. Workers receive only an ID schedule and assets.
  The main process accepts one current batch via release.current. Never mount
  segment.jsonl.gz, the archive, the bitmap or any extra file for a consumer.
* Compatibility has exactly two updates per route. A separate supplement digest
  binds the distinct approved forward-only batch numbers. A positive forward
  cannot supply missing gradient evidence. compatval sees model.pt and only the
  original validation signature. Missing original tokens limit the comparison.
* candidate and authorize produce two different D04 documents for external
  sign-off. Provide history and, for formal operations, the eight trial documents,
  E03 and E04. Trial windows are 0..650, 650..651 and 640..651. The formal
  windows start at multiples of 1000 and use new states. Each restore needs a
  committed parent and the exact state bytes. Separate state, model and proof
  outputs remain on the server. Retain all generations unless independently
  authorized for rolling retention. retirement_candidate only identifies the
  superseded state. The custodian owns physical retirement and verification.
* Input and output roles exchange only committed projections. G01 consumes two
  independently assembled candidate sets. G02 binds all historical decisions,
  selected weights, reload observations and TEST deployment IDs. A separate
  TEST authorization and subsequent B04.test are required before generation.
  The persistent journal records intent before each singleton decode and seals
  the text and event chain. An unresolved intent or a partial score receipt must
  be reconciled manually. An ordinary score retry cannot open a generation slot.
* The score role sees fixed text and dependency metadata only. Deploy a qualified
  read-only guard, runtime and static evaluator tree separately. scoring.score
  verifies their identities, isolation and observed opens. The original replica,
  cold and warm layouts use independent directories. Approval for a static copy
  never implies permission to remove it. H01 events go only to audit.
* analysis.cases expects explicit ordered IDs and Full/Pool maps. Each 1111 VAL
  endpoint binds uid, step, weight, prediction and digest({ids,values}) in that
  order. Unavailable evidence stays missing. close uses resources.closeout for
  attempts, physical counts, incomplete work, retained bytes and open charges.
  Limits must be supplied from current observations. Times use seconds, rates
  use currency per hour, space uses bytes. estimates never authorize spending.

All transitions require a new externally approved operation. Stop on any identity,
resource, privilege, input or receipt conflict. Preserve failed attempts and the
earliest divergence. CPU unit checks do not qualify a real dataset, deployment,
optimizer update, restore, reuse decision, scorer or model result.

## Revision 2 handoffs

This is a protocol revision of v1.2. Old grants, receipts and registries cannot
be implicitly converted. A signed projection means an independent supervisor
has authenticated the original and included the canonical projection digest in
the immutable grant. This library never signs, infers permission or starts a
service. The operator must provision one isolated process per role and request.
No CPU check demonstrates deployment, real scoring compatibility or permission.

1. The root-owned meter_path record has worker, package, request, grant (the
   request digest) and limits. Supply observed, valid_until, meter and space,
   plus available/peak byte pairs vram, ram, shm for compute. Refresh from the
   actual quota, ledger and remaining obligations. Used time and paid or written
   items belong to the observed side only. Check every guard and before the first
   payload read. Close uses a distinct accounting-only grant. E04 requires the
   actual measurements in resources._measurement, including retained witnesses,
   archives and the per-row reload bounds. Keep ten generations unless rolling
   is independently approved. Include all additional witnesses in peak estimates.
2. B04 seals metadata.origin as projection before the restricted audit, including
   the original row identities, slot conversion and support. Hand off only the
   approval returned by input_check as audit. Pin its digest as B04.val or,
   after G02 plus TEST permission and input audit, B04.test. Reference and vocab
   commitments are canonical object digests. Never expose references to generation.
3. Keep the full registration including construction_rng. Use c04_digest for
   the stable C04 commitment. plan takes that registration and produces proof,
   schedule.json, a private archive, and contract. C05.offline is proof.stream.
   C05.contract is digest(contract). N05 is the matching reviewed C seed pin.
   Send only this contract to compatval. All same-condition, same-seed arms use
   the same common registration, initial, plan, stream and inventory commitments.
4. Follow release.py for supervisor deployment. delivery binds worker_pid and
   supervisor_pid. Use a common PID and network namespace with verified peer
   credentials. The external custodian owns read-only archives and durable,
   single-use release intents. The schedule is the ID-only subset for this grant.
   Eight workers can prefetch image features. They cannot request labels.
   Each compat route has its own approved jobs.actions entry and intent/done or
   uncertain witness. Count both physical routes even if a comparison later fails.
5. reuse.archive is an independent ten-point source index under evidence.archive.
   archive_check specifies the per-point file, key, split, value and config fields.
   Preserve the original metric projection or an explicitly retained S nonwinner
   utility. M also requires its original index, scorer, normalization and a signed
   comparison including the exact G loader steps. An absent source blocks reuse.
   For compatval, pin val_origin from original metadata before loading a model.
   Keep file bytes distinct from normalized signature content, ordered IDs and
   batch bounds. Tokens may be absent only when the original lacks them.
6. D04 candidate takes all decisions and a common map keyed by lineage.slot.
   Issue technical requests in TRIAL order with the previous approved document.
   main, from650, from640 denote full authenticated segment results. For VAL use
   only lineage.projection(segment) pinned as trial650 or F01.segment with the
   final commit digest as F02.segment. No training rows in generation views.
   Bind trialval or val to the generation subobject. Pin trialscore to shared.raw.
   resume_check consumes the three segments, model receipt, generation and raw.
   E03 pins the eight resulting documents. E04.capacity includes trial_index
   from the custodian's independent resume_check receipts (uid to document digest).
   Its digest is resume_index. Authorize binds E04 to that capacity object.
   Formal continuation uses completion plus the committed parent. A key boundary
   requires the previous formal key's 10000 completion, without copying weights.
7. E02 uses the historical VAL origin plus original, cold and warm records.
   Pin proof and its digest separately from the generation backend. shared.json
   holds raw and summary and, for formal VAL, completion. For G01 authenticate
   ledger from candidate summaries and originals from the independent generation
   and raw score records. The second reader reconstructs every candidate. The
   approved per-key winner.reload projection alone is G01 for reload. Supply
   that as winner, plus generation and the original targets. For freeze G01 is
   the full winners map digest. Carry binding, VAL prediction/vector/score digests,
   scorers and the exact signed history map in the batch lock.
8. Preserve registry digests, per-attempt witnesses and immutable completed
   outputs. A verified interrupted 640 publication may continue from 641 inside
   the original main window. Require independent replay approval and complete
   prefix equality. A completed layout, seal or result is adopted read-only.
   Ambiguous work stays on hold. Never regenerate lost event evidence.
   I01 consumes the approved frozen, selected, scores and diagnostic projections
   specified by analysis.report. I02 uses storage.logical and per-layout actual
   calls, keeping 274 planned scoring requests distinct from 278 logical items.
