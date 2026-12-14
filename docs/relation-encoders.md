# Relational embeddings and decision preservation

Both APIs are Rust exports of `jcube_arrow_ipc`. Pass typed Arrow record batches.
When crossing a process boundary use bounded Zstandard-compressed IPC streams.
There is no new C ABI symbol or Python dependency.

## RelationEncoder

Call `RelationEncoder::new(train, query)` with disjoint anchor IDs. Feed
`observe` batches of `(anchor, path, value)` in that order, all UInt64.
Anchor and path must be present. Null values contribute no observation.
Each occurrence contributes one unit of mass. A path scopes a vocabulary.
Use separate channels for different field projections and continuations.

For symbol x in a channel, form a column of conditional frequencies
p(x | anchor). Keep symbols seen on at least two training anchors with
nonconstant training frequencies. Center each retained column over the
training anchors and divide by its Euclidean norm. The embedding of an
anchor is the sum of the resulting basis vectors weighted by its own
conditional frequencies. This includes every matching row in the supplied
support. Renaming symbols and changing batch boundaries preserve the result.

`fit()` returns vectors in the common training-anchor basis and a fingerprint
of the learned profiles. `a.swaps(&b, &query)` tests disjoint adjacent pairs
by the sign of the dot product of their two vector differences. An unmatched
last key is unused. Ties contribute neither a win nor a loss. The caller
must keep both views independent and track source coverage. The limits
are 2,048 anchors, 131,072 observations and 32 million fitting work units.
Discard a model after an error.

## DecisionAudit

The independent [finite check](../rust/src/decision.rs) asks if a required
decision factors through a projection on a specified support. Start a new
`jcube_arrow_ipc::decision::DecisionAudit::default()` per scope. Feed both
maps separately so that a missing origin cannot disappear through an inner join.

| Method | Ordered Arrow fields | Meaning |
| --- | --- | --- |
| `require(&batch)` | `origin`, `required` | Independent obligations |
| `observe(&batch)` | `origin`, `projection` | Output of the actual composed map |
| `finish(support_complete)` | Boolean from the source contract | Report with counts and a finding |

Both columns use UInt64 with no null values. Zero is a valid ID in every
column. Use a common origin index across streams. Intern projection and
decision classes independently, by exact equality across **all** batches.
Keep the reverse dictionaries and support attestation at the source.
Never substitute hashes or nearest neighbors for equality. Identical rows
are idempotent. Conflicting assignments are errors. Discard the audit on
error. The limit is 1,048,576 distinct origins per map and rows per batch.

A report gives `required`, `paired`, `extra`, `complete` and `finding`.
Completeness requires the caller's attestation and equal nonempty origin
sets. A pair of origins with equal projections and different obligations
yields `Collision(Witness)` even when coverage is partial. The witness is
deterministic in ascending origin order. Otherwise the result is
`PreservedOnSupport` only with complete coverage, and `Incomplete` elsewhere.

For initial wealth 1, paths (−50%, −50%, +100%, +100%) and
(−50%, +100%, −50%, +100%) both end at 1. Their maximum drawdowns are
75% and 50%. Under an inclusive 50% limit, feed origins [0, 1], required
classes [0, 1] and terminal wealth classes [0, 0]. The witness is
`{projection: 0, origins: [0, 1], required: [0, 1]}`. A legitimate reduction
maps [11, 12, 13] to [4, 5, 4] with requirements [71, 72, 71]. Composing
4 and 5 into one class 9 destroys sufficiency. The tests cover both steps.

Preservation concerns only the specified decision and support. It cannot
establish entity identity, authorize a join, or certify an upstream sample.
