# JCube + O-Laya Joint Ontology Alignment Benchmark (`olaya-align-v1`)

**Date:** `2026-12-18` · **JCube:** `v0.8.0` (`rust-graph-v1`, ABI `v1`, SHA-256 `f06cfeab…1a2`) · **O-Laya:** `v0.16.0` (`olaya.align`)  
**Machine-Readable Artifact:** [`joint-ontology-alignment.json`](joint-ontology-alignment.json)  
**Reproduce:** `JCUBE_REQUIRE_NATIVE=1 .venv/bin/python scripts/benchmark_joint_alignment.py`

---

## 1. Tracks 1, 1b & 1c — Cryptic Enterprise ERP, Mixed Migration & 5,000-Row Stress *(Synthetic Controlled)*

- **Track 1 (3 seeds, 21 gold mappings/seed):** 4-table cryptic legacy ERP (`T_A1..T_D4`, `F_01..F_17` — zero lexical overlap with canonical OWL commerce TBox, injected `"N/A"`/`"UNKNOWN"` placeholders, 3 multi-table foreign keys, Pareto vs. uniform distributions, pairwise disjoint entity classes). JCube standalone and Joint timings include full ABox profiling; O-Laya intensional operates on the pre-extracted candidate TBox with matching `selection="hungarian"`.
- **Track 1b (28 gold mappings):** Adds 7 named TBox-only logistics classes/properties (`Shipment`, `Carrier`, `Warehouse`, ...) with zero reference ABox rows to prove strict complementarity.
- **Track 1c (5,000-row Stress ERP, 11 gold mappings + 2 unmapped distractors):** Shuffled 5,000-row parent/child tables (`> 2,275` rows to stress bottom-$k$ hash sketching), **zero overlapping entity ID strings** (`SRC-A-*` vs. `REF-A-*`), signed negative profit margins (`N(-12, 35)`), `0`/`1` binary flags, and 2 unmapped distractor columns (`A_CHECKSUM_DISTRACTOR`, `X_LEGACY_BATCH_DISTRACTOR`).

| Track | System | Precision | Recall | **F1** | Mean Runtime | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Track 1** *(21 cryptic ERP × 3 seeds)* | O-Laya only (intensional `lexical+ppr+hungarian`) | `0.0000` | `0.0000` | `0.0000` | `7.44 ms` | Zero lexical overlap on opaque ERP codes |
| **Track 1** *(21 cryptic ERP × 3 seeds)* | JCube only (extensional standalone, incl. profiling) | `1.0000` | `1.0000` | `1.0000` | `88.91 ms` | No OWL 2 RL coherence / Abbreviatio warrants / RDF export |
| **Track 1** *(21 cryptic ERP × 3 seeds)* | **JCube + O-Laya Joint (`olaya-align-v1`)** | **`1.0000`** | **`1.0000`** | **`1.0000`** | `98.94 ms` | `1.0000` FK recall · `1.0000` `●` Sealed prec · `axioms_verified=True` |
| **Track 1b** *(28 mixed: 21 cryptic + 7 TBox-only)* | O-Laya only (intensional `lexical+ppr+hungarian`) | `1.0000` | `0.2500` | `0.4000` | — | Solves TBox-only half (`7/7`), misses cryptic ABox (`0/21`) |
| **Track 1b** *(28 mixed: 21 cryptic + 7 TBox-only)* | JCube only (extensional standalone) | `1.0000` | `0.7500` | `0.8571` | — | Solves cryptic ABox (`21/21`), misses TBox-only half (`0/7`) |
| **Track 1b** *(28 mixed: 21 cryptic + 7 TBox-only)* | **JCube + O-Laya Joint (`olaya-align-v1`)** | **`1.0000`** | **`1.0000`** | **`1.0000`** | — | Solves both halves (`28/28`), `axioms_verified=True` |
| **Track 1c** *(5,000-row stress, disjoint IDs, 2 distractors)* | **JCube + O-Laya Joint (`olaya-align-v1`)** | **`1.0000`** | **`1.0000`** | **`1.0000`** | `291.93 ms` | Exact `5,000` distinct · shuffled FK recovered · FK-referenced PK disambiguated from unreferenced distractor · `0/2` distractor FPs · `0`/`1` flag intact · negative margins safe · `axioms_verified=True` |

---

## 2. Track 2 — Subsumption (`<`) & Many-to-One (`n:1`) Alignment *(Synthetic Controlled)*

6 gold correspondences (1 `=` equivalence + 5 `<` strict specializations across disjoint subclasses `WholesaleOrder`/`RetailOrder` `<` `Order`, `EnterpriseCustomer`/`ConsumerCustomer` `<` `Customer`, and extensional strict value-subset `eu_country` `<` `country_code`):

| System | TP / FP / FN | Precision | Recall | **F1** | Coherent (`axioms_verified`) |
| :--- | :---: | ---: | ---: | ---: | :---: |
| O-Laya `1:1 =` only (`allow_subsumption=False`) | `1 / 0 / 5` | `1.0000` | `0.1667` | `0.2857` | `✓` |
| **JCube + O-Laya (`allow_subsumption=True, allow_many_to_one=True`)** | **`6 / 0 / 0`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`✓` (`0` dropped)** |

---

## 3. Track 3 — Adversarial Coherence & Decision-Erasure Trap Suite (`5/5` Passed)

| Trap | Failure Mode Tested | Result |
| :--- | :--- | :--- |
| **Trap 1** | 3-hop cross-ontology unsatisfiability (`A ⊑ B = X ⊑ Y ⊑ Z = C`, `A ⊥ C`) | Pairwise missed (`False`); **merged OWL 2 RL caught `src::A` and repaired (`unsat_after=[]`)** |
| **Trap 2** | Equating two disjoint source classes (`Vendor1P ⊥ Seller3P`) to one target class | **Merged OWL 2 RL caught & repaired (`1` dropped, `unsat_after=[]`)** |
| **Trap 3** | Decision erasure **without** declared OWL disjointness (`1P`/`3P` merged to `TotalAmazon`) | **Rust `decision_audit_native` emitted exact witness and downgraded all colliding mappings to `◐` `conflict`** |
| **Trap 4** | Near-tie between disjoint target rivals (`GrossSales ⊥ NetMargin`) | **Abbreviatio `classify_warrant` emitted `◐` `conflict` (zero false `●` seals)** |
| **Trap 5** | Total path & value symbol recoding across anonymous relational views | **Rust `relation_encode_native` exact `training_sha256` match, `1.0000` query Top-1, `1.0000` cosine** |

---

## 4. Track 4 — Official External OAEI Conference Track (`ra1`, All 21 Pairs)

Evaluated via O-Laya's public `olaya.align_ontologies(..., coherence="merged_owl2rl")` with **zero network calls, zero LLMs, and zero external KBs** (`a-priori` thresholds `0.45` default and `0.50`):

| Configuration | Effective Method | M1 P / R / **F1** | M2 P / R / **F1** | M3 P / R / **F1** | Runtime | Unsat Before → After | **`●` Sealed Prec** vs **`○` Open Prec** |
| :--- | :---: | :---: | :---: | :---: | ---: | :---: | :---: |
| `lexical` (`th=0.45`, default) | `lexical` | `0.821 / 0.656 /` `0.7296` | `0.741 / 0.435 /` `0.5479` | `0.812 / 0.623 /` `0.7050` | `7.44 s` | `103 → 0` (`23` dropped) | **`90.86%`** (`179/197`) vs `29.73%` (`11/37`) |
| **`lexical` (`th=0.50`, a-priori)** | `lexical` | `0.874 / 0.645 /` **`0.7422`** | `0.833 / 0.435 /` **`0.5714`** | `0.870 / 0.613 /` **`0.7192`** | `7.27 s` | `85 → 0` (`20` dropped) | **`90.86%`** (`179/197`) vs `44.44%` (`8/18`) |
| `lexical + ppr` (`th=0.50`) | `lexical` | `0.878 / 0.641 /` `0.7411` | `0.769 / 0.435 /` `0.5556` | `0.865 / 0.610 /` `0.7154` | `8.52 s` | `72 → 0` (`16` dropped) | **`89.66%`** (`182/203`) vs `33.33%` (`4/12`) |
| `hybrid[NativeEncoder]` (`th=0.50`) | `hybrid` | `0.880 / 0.622 /` `0.7285` | `0.708 / 0.370 /` `0.4857` | `0.860 / 0.584 /` `0.6953` | `7.30 s` | `73 → 0` (`16` dropped) | **`90.58%`** (`173/191`) vs `31.25%` (`5/16`) |
| `hybrid[NativeEncoder] + ppr` (`th=0.50`) | `hybrid` | `0.884 / 0.618 /` `0.7273` | `0.750 / 0.391 /` `0.5143` | `0.868 / 0.584 /` `0.6980` | `8.56 s` | `70 → 0` (`15` dropped) | **`90.10%`** (`173/192`) vs `38.46%` (`5/13`) |

**Anchored Reference Comparators** (exact sources in sibling `olaya/docs/evaluation-claims.md` and `olaya/benchmarks/results/oaei-conference-ra1.json` → `runs.*` / `published.ra1-{M1,M2,M3}`):
- Prior O-Laya lexical baseline without merged-TBox OWL 2 RL class+property repair (`conference.lexical`, a-priori `th=0.50`): M1 `0.73` F1 / M3 `0.66` F1.
- O-Laya dense-encoder hybrid (`conference.hybrid_e5`, LOPO-CV): M1 `0.75` / M3 `0.68`; O-Laya LLM ensemble (`conference.llm_ensemble`, LOPO-CV): M1 `0.83` / M2 `0.64` / M3 `0.80`.
- Published OAEI `ra1` micro M3 comparators (`published.ra1-M3`): Matcha `0.67`, LogMap `0.68`, SORBETMtch `0.70`, GraphMatcher `0.78`.

---

## 5. Honest Scope & Remaining Limits

- **Synthetic vs. external benchmarks:** Tracks 1, 1b, 1c, 2, and 3 are controlled synthetic enterprise suites; Track 4 is the official external OAEI Conference (`ra1`) benchmark. OAEI `rar2`, LargeBio, Bio-ML, Complex, and Multilingual tracks remain unevaluated on the joint stack.
- **Zero-overlap opaque string keys without incoming FK references:** On Track 1c, FK-referenced primary keys (`Z_ACC.A_ID = account_id`) are cleanly disambiguated from unreferenced unique string distractors (`A_CHECKSUM_DISTRACTOR`, `0/2` false positives); unreferenced opaque string columns with zero value overlap and zero lexical similarity remain inherently harder to separate from distractors without a reference sample or relational link.
- **Offline `NativeEncoder` vs. dense semantic models (Track 4):** O-Laya's zero-network Rust `NativeEncoder` increases M1 precision (`0.884`) on Conference `ra1` but does not exceed pure lexical M3 recall (`0.698` vs. `0.719`); closing the remaining recall gap to `0.78+` on natural-language ontology tracks still benefits from plugging in a dense pretrained encoder or LLM judge.
- **Complex OWL class expressions:** Current alignment supports `=`, `<`, `>`, `!=`, and `1:1` / `n:1` mappings; complex `n:m` OWL class expression synthesis (e.g., `Order ⊓ ∃hasLineItem.LineItem`) is not yet implemented.
- **Cross-crate Rust Arrow version (`TD-013`):** Python and cross-process interoperability works over the binary-compatible Arrow IPC wire contract (`olaya-align-v1`); direct in-process Rust Cargo linking between `jcube-arrow-ipc` (`arrow-* = "=60.1.0"`) and `olaya-core` (`arrow = "=58.3.0"`) is tracked in [`docs/engineering/TECH_DEBT.md`](../engineering/TECH_DEBT.md#td-013).
