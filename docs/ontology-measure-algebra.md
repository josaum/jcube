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
| `Measure` | Mixed atomic + continuous representation: Dirac, empirical, Gaussian, Student-t, uniform, uninformative, predictive, computable. |
| `Morphism` | Explicit typed map (`identity`, `affine`, `orthogonal`, `tailflow`, `jepa`, `constraint`, `derivation`, `compose`). |
| `ValueKind` | Semantic role of a cell: `observed`, `distribution`, `bounded`, `missing`, `future`, `computable`. |
| `GeneralizedTable` | Arrow table compiled so **every cell is a `Measure`**. |
| `OntologyGraph` | Nodes/edges for classes, properties, tables, fields, spaces, constraints, relations, morphisms, and audits. |

Comparing or combining objects from incompatible spaces **without** an explicit morphism raises `SpaceMismatchError`.

### Value kinds as measures

| Kind | Measure |
| :--- | :--- |
| Observed exact value | Dirac `δ_x` |
| Continuous / heavy-tailed | Gaussian or Student-t (TailFlow-compatible) |
| Bounded interval | Uniform (or clipped Dirac) on `[low, high]` |
| Missing | Explicit uninformative / conditioned prior — never an opaque null |
| Future | Predictive measure from `JEPAPredictMorphism` (`predict_sequence` when native kernels are present) |
| Computable | Pushforward through a `DerivationMorphism` (`bmi`, `ratio`, `sum`, …) |

Arrow interchange (`spaces_to_arrow`, `atoms_to_arrow`, `measures_to_arrow`, `OntologyGraph.to_arrow`) stamps `jcube.measure = jcube-measure-v1`.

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

`TailFlowMorphism` calls native `tailflow_score_table` when `libjcube_arrow_ipc` is loaded, otherwise a finite NumPy Student-t surrogate so the algebra remains runnable. `JEPAPredictMorphism` likewise prefers native `predict_sequence`. When `JCUBE_REQUIRE_NATIVE=1`, a missing or failing native kernel raises instead of selecting the NumPy fallback (`INV-008`). `OrthogonalMorphism.from_pairs` reuses `fit_orthogonal_procrustes`. Geometry monitors reuse `mutual_knn` and `unbiased_linear_cka`.

Compile a relational schema:

```python
graph = jc.compile_ontology_graph(tables, schema=schema, tbox=ttl, morphisms=(flow,))
result, receipt = graph.execute("labs.tailflow", panel)
print(jc.geometry_report(observed, missing))
print(graph.parallel_information_gain("field:labs.glucose", observed))
```

---

## 3. Ontology graph

`compile_ontology_graph` binds:

1. Existing `load_tbox` / `TBoxContract` classes, properties, domains, and ranges.
2. Arrow tables lifted by `compile_arrow_table` (null → missing prior; declared bounds/vocabularies hashed into discrete space identity; computable and future fields that keep declared space versions, categorical support, and independent source draws).
3. `RelationSpec` foreign keys, audited with `evaluate_foreign_keys` (missing keys stay missing).
4. First-class morphism nodes that `OntologyGraph.execute` can apply with an audit receipt.

This composes with, rather than duplicating, `OntologyModel.verify_invariants` and the O-Laya alignment bridge.

---

## 4. Theoretical grounding (engineering links)

### John Holland — implicit parallelism

Holland's schema theorem treats a schema as a building block shared by many strings. Here a **schema block** is a field plus its overlapping ontological facets (table, space, value kind, TBox property, constraints). `OntologyGraph.schema_blocks` enumerates those blocks; `parallel_information_gain` measures local entropy reduction on the observed field **and** the drop in mutual information with sibling fields that share a block. Sibling overlap MI is estimated from row-aligned cell means, so independent missing priors do not look dependent from one synthetic draw per cell. An observation that only re-encodes the prior law keeps the prior sibling coupling. Static prior–sibling MI remains available as `overlap_mi_bits`. Updating or querying one atom therefore reports information that is already carried by overlapping facets, which is the operational content of implicit parallelism on this graph.

### Generalized Shannon information

Exact values, missing priors, bounds, futures, and computable pushforwards must be commensurable. `generalized_entropy_bits` assigns Dirac observations **0 bits**, then discretizes samples of continuous / missing / bounded / predictive measures on a shared grid so entropy, `kl_divergence_bits`, and `mutual_information_bits` are reported in bits. Missingness is an explicit high-entropy prior, so "unknown" is comparable to "bounded" and "observed" instead of being dropped as SQL `NULL`.

### John von Neumann — data / operator duality

Computable values, constraints, TailFlow pushforwards, and JEPA predictors are `Morphism` nodes in the same Arrow/graph substrate as the measures they transform. `OntologyGraph.execute` runs an operator node against a measure and returns both the output measure and an audit receipt (`kind`, spaces, value kinds, output entropy). Composition (`Morphism.then`) is itself a morphism, so pipelines are inspectable graph structure rather than hidden host-language side effects.

---

## 5. Non-goals

- No PyTorch runtime dependency and no replacement of Lean TailFlow proofs.
- No silent cross-space arithmetic; callers must supply a morphism.
- Native TailFlow / `predict_sequence` remain the preferred kernels; NumPy fallbacks exist only so the typed algebra stays executable when the Rust library is absent and `JCUBE_REQUIRE_NATIVE` is unset.
