# Typed Measure Algebra & Ontology Graph (`event_jepa_cube`)

> **Navigation:** [Docs Hub](README.md) · [Ontology & Rust Kernels](ontology-and-rust-kernels.md) · [Relation Encoders](relation-encoders.md) · [TailFlow Guide](tailflow-guide.md)

This layer sits **on top of** JCube's existing Arrow-first ontology, relational encoder, native TailFlow, and Event-JEPA / `predict_sequence` kernels. It does not replace `TBoxContract`, `OntologyModel`, or `RelationEncoder`. It generalizes tables, fields, embeddings, and operators into one typed semantic-probabilistic substrate that stays zero-`torch` (`INV-002`).

Runnable walkthrough: [`examples/ontology_measure_algebra.py`](../examples/ontology_measure_algebra.py).

---

## 1. Data model

| Type | Role |
| :--- | :--- |
| `Space` | Named embedding / value space: `space_id`, `version`, `dimension`, `geometry`, `metric`, `provenance`. |
| `Atom` | Immutable Dirac point mass `δ_e` in one `Space`. |
| `Measure` | Canonical mixed law `μ = (1-α) μ_cont + α Σ_i w_i δ_{x_i}` with `atom_weight` `α ∈ [0, 1]`. |
| `Morphism` | Explicit typed map (`identity`, `affine`, `orthogonal`, `tailflow`, `jepa`, `constraint`, `derivation`, `compose`). |
| `ValueKind` | Semantic role of a cell: `observed`, `distribution`, `bounded`, `missing`, `future`, `computable`. |
| `GeneralizedTable` | Arrow table compiled so **every cell is a `Measure`**. |
| `OntologyGraph` | Nodes/edges for classes, properties, tables, fields, spaces, constraints, relations, morphisms, and audits. |

Comparing or combining objects from incompatible spaces **without** an explicit morphism raises `SpaceMismatchError`.

### Mixed-measure representation

- Dirac and empirical / categorical laws use `atom_weight = 1` and normalized atomic weights.
- Gaussian, Student-t, Uniform, and uninformative continuous laws use `atom_weight = 0` plus analytic `mean` / `scale` / `df` / bounds.
- `combine_measures` builds `MeasureKind.MIXTURE` when an atomic law is combined with a continuous law, preserving both components. Combining an existing mixture with another continuous law pools both continuous components with their outer mixing masses.
- Out-of-bounds observed scalars stay Dirac observations and are flagged in `params["bounds_violation"]` instead of being replaced by a uniform prior.

### Value kinds as measures

| Kind | Measure |
| :--- | :--- |
| Observed exact value | Dirac `δ_x` |
| Continuous / heavy-tailed | Gaussian or Student-t |
| Bounded interval | Uniform, or a Gaussian conditioned on `[low, high]` |
| Missing | Explicit uninformative / conditioned prior — never an opaque null |
| Future | Predictive measure from `JEPAPredictMorphism` |
| Computable | Pushforward through a `DerivationMorphism` (`bmi`, `ratio`, `sum`, …) |

Arrow interchange (`spaces_to_arrow`, `atoms_to_arrow`, `measures_to_arrow`, `OntologyGraph.to_arrow`) stamps `jcube.measure = jcube-measure-v1`. W3C JSON-LD 1.1 interchange (`OntologyGraph.to_jsonld`, `OntologyGraph.from_jsonld`, `jsonld_expand`, `jsonld_compact`, `jsonld_flatten`, `jsonld_to_rdf`, `jsonld_from_rdf`) layers `JCUBE_MEASURE_CONTEXT` on the offline W3C Recommended Context (`w3c/json-ld-rc`).

---

## 2. Algebra & API

```python
import event_jepa_cube as jc

src = jc.Space("labs.panel", "1", 2)
dst = jc.Space("labs.tailflow", "1", 1, geometry="interval")
flow = jc.TailFlowMorphism("labs.tailflow", src, dst, ("glucose", "sodium"))

panel = jc.Measure.empirical(src, [(5.4, 140.0), (11.8, 138.5)])
scores = panel.transport(flow)

# Fails closed: different spaces, no morphism
jc.compare_atoms(jc.Atom(src, (5.4, 140.0)), jc.Atom(dst, (0.2,)))
```

Invertible `IdentityMorphism`, square `AffineMorphism`, `OrthogonalMorphism`, and compositions of invertible morphisms (`ComposeMorphism`) expose `inverse()` and chain-rule `log_det_jacobian`. Gaussian transport keeps a diagonal Gaussian law when the transformed coordinates are uncorrelated. The check uses correlations so it is independent of coordinate scale. Maps that introduce correlation use transformed continuous particles (`atom_weight = 0.0`). Independent Student-t coordinates stay analytic under permutations and coordinate-wise scaling. Atoms transform as `T_# δ_x = δ_{T(x)}` with no Jacobian distortion. Signed-permutation bounds, including identity maps, are transformed axis-wise rather than by enumerating `2^d` box corners. `OrthogonalMorphism` rejects matrices that fail `Q^T Q ≈ I`.

`TailFlowMorphism` is a many-to-one density / tail **scoring** morphism. It is not invertible. It calls native `tailflow_score_table` when `libjcube_arrow_ipc` is loaded, otherwise a finite NumPy Student-t surrogate. `JEPAPredictMorphism` likewise prefers native `predict_sequence`. When `JCUBE_REQUIRE_NATIVE=1`, a missing or failing native kernel raises instead of selecting the NumPy fallback (`INV-008`). `OrthogonalMorphism.from_pairs` reuses the Python/NumPy `fit_orthogonal_procrustes` helper. Geometry monitors reuse `mutual_knn` and `unbiased_linear_cka`.

`ConstraintMorphism` conditions laws rather than clipping them onto a boundary:

- Uniform `[0, 10]` constrained to `[0, 2]` becomes Uniform `[0, 2]`.
- Gaussian / particle laws are truncated and renormalized; empty support fails closed.
- Continuous mixtures condition each component and renormalize surviving weights, so a nonbinding bound cannot fill gaps between disjoint supports.
- Repeated conditioning of an already truncated law is idempotent.
- Vocabulary constraints filter and renormalize allowed category mass; zero remaining mass fails closed.

Compile a relational schema:

```python
graph = jc.compile_ontology_graph(tables, schema=schema, tbox=ttl, morphisms=(flow,))
result, receipt = graph.execute("labs.tailflow", panel)
print(jc.geometry_report(observed, missing))
print(graph.parallel_information_gain("field:labs::glucose", observed))
```

---

## 3. Ontology graph

`compile_ontology_graph` binds:

1. Existing `load_tbox` / `TBoxContract` classes, properties, domains, and ranges.
2. Arrow tables lifted by `compile_arrow_table` (null → missing prior; declared bounds/vocabularies hashed into discrete space identity; out-of-bounds observations preserved and flagged; computable and future fields that keep declared space versions, categorical support, and independent source draws).
3. `RelationSpec` foreign keys, audited with `evaluate_foreign_keys` (missing keys stay missing).
4. First-class morphism nodes that `OntologyGraph.execute` can apply with an audit receipt.

This composes with, rather than duplicating, `OntologyModel.verify_invariants` and the O-Laya alignment bridge.

---

## 4. Theoretical grounding (engineering links)

### John Holland — implicit parallelism

Holland's schema theorem treats a schema as a building block shared by many strings. Here a **schema block** is a field plus its overlapping ontological facets (table, space, value kind, TBox property, constraints). `OntologyGraph.schema_blocks` enumerates those blocks; `parallel_information_gain` measures local entropy reduction on the observed field **and** the drop in mutual information with sibling fields that share a block. Sibling overlap MI is estimated from row-aligned cell means, including siblings that live in distinct per-column spaces of the same table. Independent missing priors do not look dependent from one synthetic draw per cell. When an observation supplies one particle per row, the graph recomputes mutual information using that order. Reordering values can change their association with a sibling even if the field has the same marginal distribution. Field-level observations without row-aligned particles preserve the prior coupling. Each sibling is counted once even when it appears in multiple schema blocks. Static prior–sibling MI remains available as `overlap_mi_bits`.

### Generalized Shannon information

Exact values, missing priors, bounds, futures, and computable pushforwards must be commensurable. `generalized_entropy_bits` assigns Dirac observations **0 bits**, uses exact discrete Shannon entropy for atomic / categorical laws, and uses closed-form differential entropy for Uniform, Gaussian, and Student-t laws. Student-t entropy uses the magnitude of each scale, so reflecting a coordinate leaves its entropy unchanged. Continuous mixtures evaluate entropy and KL from their component densities. Bounded Gaussian, predictive, computable, and Student-t laws that fall back to a histogram add the differential bin-width correction so a law supported on an interval of width 1 cannot report positive discrete entropy. Empirical continuous particles fall back to a bin-dependent histogram estimator. `kl_divergence_bits` returns `inf` on support mismatch, including Dirac-vs-Dirac, Dirac-vs-continuous, and positive mass where the reference has zero mass. Missingness is an explicit high-entropy prior, so "unknown" is comparable to "bounded" and "observed" instead of being dropped as SQL `NULL`.

For two continuous laws with analytic densities, KL uses a closed form when available. Otherwise it estimates the mean log density ratio in bits on draws from the first law. This includes standalone Student-t distributions. Empty bins in a finite reference sample do not establish a support mismatch. The histogram fallback remains available for empirical particles.

### John von Neumann — data / operator duality

Computable values, constraints, TailFlow scores, and JEPA predictors are `Morphism` nodes in the same Arrow/graph substrate as the measures they transform. `OntologyGraph.execute` runs an operator node against a measure and returns both the output measure and an audit receipt (`kind`, spaces, value kinds, output entropy). Composition (`Morphism.then`) is itself a morphism, so pipelines are inspectable graph structure rather than hidden host-language side effects.

---

## 5. Implementation boundaries

- Runtime is Python / NumPy / PyArrow. Native Rust kernels are used only for TailFlow scoring and `predict_sequence` when the library is present.
- Core algebraic, conditioning, entropy/KL/MI, Student-t envelope, zero-lookahead causal forecasting, and W3C JSON-LD 1.1 API / Recommended Context theorems are machine-verified in Lean 4 `v4.36.0` (`lean/TailFlow/MeasureAlgebra.lean` and `lean/TailFlow/JsonLd.lean`, `0 sorry`, `0 admit`, standard axioms only, with 8 new zero-axiom theorems).
- No PyTorch runtime dependency and no replacement of existing TailFlow Lean proofs.
- No silent cross-space arithmetic; callers must supply a morphism.
- Native TailFlow / `predict_sequence` remain the preferred kernels; NumPy fallbacks exist only so the typed algebra stays executable when the Rust library is absent and `JCUBE_REQUIRE_NATIVE` is unset.
