//! Pure-Rust Arrow IPC kernels for name-free edge discovery, level-split detection,
//! placeholder clustering, and multi-hop inherited reads.
//!
//! Zero external crates beyond `arrow-array`, `arrow-ipc`, `arrow-schema`, and `rayon`.
//! Zero Python row materialization: all inputs and outputs cross the C-ABI boundary as
//! Arrow IPC streams (`IpcBuffer`).

use std::collections::{HashMap, HashSet};
use std::io::Cursor;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::{
    Array, ArrayRef, BooleanArray, Date32Array, Date64Array, Decimal128Array, Float32Array,
    Float64Array, Int16Array, Int32Array, Int64Array, Int8Array, LargeListArray, LargeStringArray,
    ListArray, RecordBatch, StringArray, StringViewArray, TimestampMicrosecondArray,
    TimestampMillisecondArray, TimestampNanosecondArray, TimestampSecondArray, UInt16Array,
    UInt32Array, UInt64Array, UInt8Array,
};
use arrow_ipc::reader::StreamReader;
use arrow_ipc::writer::StreamWriter;
use arrow_schema::{DataType, Field, Schema};
use rayon::prelude::*;

use crate::IpcBuffer;

// ── Arrow IPC helpers ────────────────────────────────────────────────────────

fn read_ipc_batches(bytes: &[u8]) -> Result<(Arc<Schema>, Vec<RecordBatch>), String> {
    let cursor = Cursor::new(bytes);
    let reader =
        StreamReader::try_new(cursor, None).map_err(|e| format!("Arrow IPC read failed: {e}"))?;
    let schema = reader.schema();
    let mut batches = Vec::new();
    for item in reader {
        batches.push(item.map_err(|e| format!("Arrow IPC batch decode failed: {e}"))?);
    }
    Ok((schema, batches))
}

fn write_ipc_batch(batch: &RecordBatch) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    {
        let mut writer = StreamWriter::try_new(&mut out, &batch.schema())
            .map_err(|e| format!("Arrow IPC writer init failed: {e}"))?;
        writer
            .write(batch)
            .map_err(|e| format!("Arrow IPC write failed: {e}"))?;
        writer
            .finish()
            .map_err(|e| format!("Arrow IPC finish failed: {e}"))?;
    }
    Ok(out)
}

// ── Placeholder & value normalization ────────────────────────────────────────

#[derive(Default)]
struct PlaceholderLookup {
    global: HashSet<String>,
    per_col: HashMap<String, HashSet<String>>,
}

impl PlaceholderLookup {
    fn from_ipc(bytes: &[u8]) -> Result<Self, String> {
        let mut out = Self::default();
        if bytes.is_empty() {
            return Ok(out);
        }
        let (_, batches) = read_ipc_batches(bytes)?;
        for batch in &batches {
            if batch.num_columns() == 0 {
                continue;
            }
            if batch.num_columns() == 1 {
                let vals = extract_column_strings(&[batch.column(0).as_ref()], false, None);
                for v in vals.into_iter().flatten() {
                    out.global.insert(v.to_ascii_lowercase());
                }
            } else {
                let cols = extract_column_strings(&[batch.column(0).as_ref()], false, None);
                let vals = extract_column_strings(&[batch.column(1).as_ref()], false, None);
                for (c, v) in cols.into_iter().zip(vals) {
                    if let Some(val) = v {
                        let norm = val.to_ascii_lowercase();
                        match c {
                            Some(cname) if !cname.is_empty() => {
                                out.per_col.entry(cname).or_default().insert(norm);
                            }
                            _ => {
                                out.global.insert(norm);
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    fn is_placeholder(&self, col_name: Option<&str>, trimmed: &str) -> bool {
        if self.global.is_empty() && self.per_col.is_empty() {
            return false;
        }
        let low = trimmed.to_ascii_lowercase();
        if self.global.contains(&low) {
            return true;
        }
        if let Some(name) = col_name {
            if let Some(set) = self.per_col.get(name) {
                return set.contains(&low);
            }
        }
        false
    }
}

/// Detect whether a trimmed string is a syntactic JSON array (`[...]`).
pub fn is_json_array_str(s: &str) -> bool {
    let t = s.trim();
    if t.len() < 2 || !t.starts_with('[') || !t.ends_with(']') {
        return false;
    }
    let bytes = t.as_bytes();
    let mut depth: i32 = 0;
    let mut in_str = false;
    let mut escape = false;
    for (idx, &b) in bytes.iter().enumerate() {
        if in_str {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'[' | b'{' => depth += 1,
            b']' | b'}' => {
                depth -= 1;
                if depth < 0 {
                    return false;
                }
                if depth == 0 && idx + 1 != bytes.len() {
                    return false;
                }
            }
            _ => {}
        }
    }
    depth == 0 && !in_str
}

fn json_escape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn format_list_element(arr: &dyn Array, idx: usize) -> String {
    if arr.is_null(idx) {
        return "null".to_string();
    }
    if let Some(a) = arr.as_any().downcast_ref::<StringArray>() {
        return json_escape_str(a.value(idx));
    }
    if let Some(a) = arr.as_any().downcast_ref::<LargeStringArray>() {
        return json_escape_str(a.value(idx));
    }
    if let Some(a) = arr.as_any().downcast_ref::<StringViewArray>() {
        return json_escape_str(a.value(idx));
    }
    if let Some(a) = arr.as_any().downcast_ref::<Int64Array>() {
        return a.value(idx).to_string();
    }
    if let Some(a) = arr.as_any().downcast_ref::<Int32Array>() {
        return a.value(idx).to_string();
    }
    if let Some(a) = arr.as_any().downcast_ref::<Float64Array>() {
        let v = a.value(idx);
        return if v.is_finite() {
            v.to_string()
        } else {
            "null".to_string()
        };
    }
    if let Some(a) = arr.as_any().downcast_ref::<BooleanArray>() {
        return if a.value(idx) { "true" } else { "false" }.to_string();
    }
    "null".to_string()
}

fn format_decimal128(val: i128, scale: i8, normalize_key: bool) -> Option<String> {
    if scale <= 0 {
        let factor = 10_i128.checked_pow((-scale) as u32)?;
        return Some(val.checked_mul(factor)?.to_string());
    }
    let scale_u = scale as u32;
    let div = 10_i128.checked_pow(scale_u)?;
    let neg = val < 0;
    let abs = val.unsigned_abs();
    let div_u = div as u128;
    let int_part = abs / div_u;
    let frac_part = abs % div_u;
    if frac_part == 0 {
        return Some(if neg && int_part > 0 {
            format!("-{int_part}")
        } else {
            int_part.to_string()
        });
    }
    if normalize_key {
        return None;
    }
    let frac_str = format!("{:0width$}", frac_part, width = scale as usize);
    let trimmed = frac_str.trim_end_matches('0');
    Some(if neg {
        format!("-{int_part}.{trimmed}")
    } else {
        format!("{int_part}.{trimmed}")
    })
}

/// Extract normalized string values and multi-valued flags for an Arrow column across batches.
fn extract_column_values(
    chunks: &[&dyn Array],
    normalize_key: bool,
    placeholders: Option<(&PlaceholderLookup, Option<&str>)>,
) -> (Vec<Option<String>>, Vec<bool>) {
    let total: usize = chunks.iter().map(|c| c.len()).sum();
    let mut vals: Vec<Option<String>> = Vec::with_capacity(total);
    let mut multi: Vec<bool> = Vec::with_capacity(total);

    let push_str = |s: &str, vals: &mut Vec<Option<String>>, multi: &mut Vec<bool>| {
        let t = s.trim();
        if t.is_empty() {
            vals.push(None);
            multi.push(false);
            return;
        }
        if let Some((pl, cname)) = placeholders {
            if pl.is_placeholder(cname, t) {
                vals.push(None);
                multi.push(false);
                return;
            }
        }
        let is_m = !normalize_key && is_json_array_str(t);
        vals.push(Some(t.to_string()));
        multi.push(is_m);
    };

    for &chunk in chunks {
        let len = chunk.len();
        if let Some(a) = chunk.as_any().downcast_ref::<StringArray>() {
            for i in 0..len {
                if a.is_null(i) {
                    vals.push(None);
                    multi.push(false);
                } else {
                    push_str(a.value(i), &mut vals, &mut multi);
                }
            }
        } else if let Some(a) = chunk.as_any().downcast_ref::<LargeStringArray>() {
            for i in 0..len {
                if a.is_null(i) {
                    vals.push(None);
                    multi.push(false);
                } else {
                    push_str(a.value(i), &mut vals, &mut multi);
                }
            }
        } else if let Some(a) = chunk.as_any().downcast_ref::<StringViewArray>() {
            for i in 0..len {
                if a.is_null(i) {
                    vals.push(None);
                    multi.push(false);
                } else {
                    push_str(a.value(i), &mut vals, &mut multi);
                }
            }
        } else if let Some(a) = chunk.as_any().downcast_ref::<Int64Array>() {
            for i in 0..len {
                if a.is_null(i) {
                    vals.push(None);
                    multi.push(false);
                } else {
                    push_str(&a.value(i).to_string(), &mut vals, &mut multi);
                }
            }
        } else if let Some(a) = chunk.as_any().downcast_ref::<Int32Array>() {
            for i in 0..len {
                if a.is_null(i) {
                    vals.push(None);
                    multi.push(false);
                } else {
                    push_str(&a.value(i).to_string(), &mut vals, &mut multi);
                }
            }
        } else if let Some(a) = chunk.as_any().downcast_ref::<Int16Array>() {
            for i in 0..len {
                if a.is_null(i) {
                    vals.push(None);
                    multi.push(false);
                } else {
                    push_str(&a.value(i).to_string(), &mut vals, &mut multi);
                }
            }
        } else if let Some(a) = chunk.as_any().downcast_ref::<Int8Array>() {
            for i in 0..len {
                if a.is_null(i) {
                    vals.push(None);
                    multi.push(false);
                } else {
                    push_str(&a.value(i).to_string(), &mut vals, &mut multi);
                }
            }
        } else if let Some(a) = chunk.as_any().downcast_ref::<UInt64Array>() {
            for i in 0..len {
                if a.is_null(i) {
                    vals.push(None);
                    multi.push(false);
                } else {
                    push_str(&a.value(i).to_string(), &mut vals, &mut multi);
                }
            }
        } else if let Some(a) = chunk.as_any().downcast_ref::<UInt32Array>() {
            for i in 0..len {
                if a.is_null(i) {
                    vals.push(None);
                    multi.push(false);
                } else {
                    push_str(&a.value(i).to_string(), &mut vals, &mut multi);
                }
            }
        } else if let Some(a) = chunk.as_any().downcast_ref::<UInt16Array>() {
            for i in 0..len {
                if a.is_null(i) {
                    vals.push(None);
                    multi.push(false);
                } else {
                    push_str(&a.value(i).to_string(), &mut vals, &mut multi);
                }
            }
        } else if let Some(a) = chunk.as_any().downcast_ref::<UInt8Array>() {
            for i in 0..len {
                if a.is_null(i) {
                    vals.push(None);
                    multi.push(false);
                } else {
                    push_str(&a.value(i).to_string(), &mut vals, &mut multi);
                }
            }
        } else if let Some(a) = chunk.as_any().downcast_ref::<Float64Array>() {
            for i in 0..len {
                if a.is_null(i) || !a.value(i).is_finite() {
                    vals.push(None);
                    multi.push(false);
                } else {
                    let v = a.value(i);
                    if v.fract() == 0.0 && v >= (i64::MIN as f64) && v <= (i64::MAX as f64) {
                        push_str(&(v as i64).to_string(), &mut vals, &mut multi);
                    } else if normalize_key {
                        vals.push(None);
                        multi.push(false);
                    } else {
                        push_str(&v.to_string(), &mut vals, &mut multi);
                    }
                }
            }
        } else if let Some(a) = chunk.as_any().downcast_ref::<Float32Array>() {
            for i in 0..len {
                if a.is_null(i) || !a.value(i).is_finite() {
                    vals.push(None);
                    multi.push(false);
                } else {
                    let v = a.value(i) as f64;
                    if v.fract() == 0.0 && v >= (i64::MIN as f64) && v <= (i64::MAX as f64) {
                        push_str(&(v as i64).to_string(), &mut vals, &mut multi);
                    } else if normalize_key {
                        vals.push(None);
                        multi.push(false);
                    } else {
                        push_str(&v.to_string(), &mut vals, &mut multi);
                    }
                }
            }
        } else if let Some(a) = chunk.as_any().downcast_ref::<Decimal128Array>() {
            let scale = a.scale();
            for i in 0..len {
                if a.is_null(i) {
                    vals.push(None);
                    multi.push(false);
                } else if let Some(s) = format_decimal128(a.value(i), scale, normalize_key) {
                    push_str(&s, &mut vals, &mut multi);
                } else {
                    vals.push(None);
                    multi.push(false);
                }
            }
        } else if let Some(a) = chunk.as_any().downcast_ref::<BooleanArray>() {
            for i in 0..len {
                if a.is_null(i) {
                    vals.push(None);
                    multi.push(false);
                } else {
                    push_str(
                        if a.value(i) { "true" } else { "false" },
                        &mut vals,
                        &mut multi,
                    );
                }
            }
        } else if let Some(a) = chunk.as_any().downcast_ref::<Date32Array>() {
            for i in 0..len {
                if a.is_null(i) {
                    vals.push(None);
                    multi.push(false);
                } else {
                    push_str(&a.value(i).to_string(), &mut vals, &mut multi);
                }
            }
        } else if let Some(a) = chunk.as_any().downcast_ref::<Date64Array>() {
            for i in 0..len {
                if a.is_null(i) {
                    vals.push(None);
                    multi.push(false);
                } else {
                    push_str(&a.value(i).to_string(), &mut vals, &mut multi);
                }
            }
        } else if let Some(a) = chunk.as_any().downcast_ref::<TimestampSecondArray>() {
            for i in 0..len {
                if a.is_null(i) {
                    vals.push(None);
                    multi.push(false);
                } else {
                    push_str(&a.value(i).to_string(), &mut vals, &mut multi);
                }
            }
        } else if let Some(a) = chunk.as_any().downcast_ref::<TimestampMillisecondArray>() {
            for i in 0..len {
                if a.is_null(i) {
                    vals.push(None);
                    multi.push(false);
                } else {
                    push_str(&a.value(i).to_string(), &mut vals, &mut multi);
                }
            }
        } else if let Some(a) = chunk.as_any().downcast_ref::<TimestampMicrosecondArray>() {
            for i in 0..len {
                if a.is_null(i) {
                    vals.push(None);
                    multi.push(false);
                } else {
                    push_str(&a.value(i).to_string(), &mut vals, &mut multi);
                }
            }
        } else if let Some(a) = chunk.as_any().downcast_ref::<TimestampNanosecondArray>() {
            for i in 0..len {
                if a.is_null(i) {
                    vals.push(None);
                    multi.push(false);
                } else {
                    push_str(&a.value(i).to_string(), &mut vals, &mut multi);
                }
            }
        } else if let Some(a) = chunk.as_any().downcast_ref::<ListArray>() {
            for i in 0..len {
                if a.is_null(i) {
                    vals.push(None);
                    multi.push(false);
                } else {
                    let sub = a.value(i);
                    let mut elems = Vec::with_capacity(sub.len());
                    for j in 0..sub.len() {
                        elems.push(format_list_element(sub.as_ref(), j));
                    }
                    vals.push(Some(format!("[{}]", elems.join(","))));
                    multi.push(true);
                }
            }
        } else if let Some(a) = chunk.as_any().downcast_ref::<LargeListArray>() {
            for i in 0..len {
                if a.is_null(i) {
                    vals.push(None);
                    multi.push(false);
                } else {
                    let sub = a.value(i);
                    let mut elems = Vec::with_capacity(sub.len());
                    for j in 0..sub.len() {
                        elems.push(format_list_element(sub.as_ref(), j));
                    }
                    vals.push(Some(format!("[{}]", elems.join(","))));
                    multi.push(true);
                }
            }
        } else if let Some(dict) = chunk.as_any_dictionary_opt() {
            // Decode dictionary values once O(D), then project per-row keys O(N) preserving nulls.
            let (dict_vals, dict_multi) =
                extract_column_values(&[dict.values().as_ref()], normalize_key, placeholders);
            let keys = dict.normalized_keys();
            for (i, k) in keys.into_iter().enumerate() {
                if dict.is_null(i) || k >= dict_vals.len() {
                    vals.push(None);
                    multi.push(false);
                } else {
                    vals.push(dict_vals[k].clone());
                    multi.push(dict_multi[k]);
                }
            }
        } else {
            for _ in 0..len {
                vals.push(None);
                multi.push(false);
            }
        }
    }

    (vals, multi)
}

fn extract_column_strings(
    chunks: &[&dyn Array],
    normalize_key: bool,
    placeholders: Option<(&PlaceholderLookup, Option<&str>)>,
) -> Vec<Option<String>> {
    extract_column_values(chunks, normalize_key, placeholders).0
}

// ── Kernel 1: Edge Scoring + Partition Purity + Multi-hop Cycle Detection ───

#[derive(Debug, Clone)]
pub struct EdgeScoreResult {
    pub value_containment: f64,
    pub row_containment: f64,
    pub coverage: f64,
    pub key_unique: bool,
    pub key_unique_in_partition: bool,
    pub key_duplicate_rows: i64,
    pub key_blank_rows: i64,
    pub self_loop_rate: f64,
    pub cycle_rate: f64,
    pub partition_purity: f64,
    pub from_rows: i64,
    pub from_non_blank: i64,
    pub from_distinct: i64,
    pub matched_distinct: i64,
    pub matched_rows: i64,
    pub partition_child_rows: i64,
    pub best_partition_col_idx: i32,
    pub best_child_value: Option<String>,
    pub best_parent_value: Option<String>,
}

fn score_edge_rs(
    from_batches: &[RecordBatch],
    to_batches: &[RecordBatch],
    is_self_ref: bool,
    max_depth: usize,
    placeholders: &PlaceholderLookup,
) -> Result<EdgeScoreResult, String> {
    if from_batches.is_empty() || from_batches[0].num_columns() < 1 {
        return Err("from_ipc must contain at least 1 column (referencing column)".into());
    }
    if to_batches.is_empty() || to_batches[0].num_columns() < 1 {
        return Err("to_ipc must contain at least 1 column (referenced key column)".into());
    }

    let from_c_chunks: Vec<&dyn Array> =
        from_batches.iter().map(|b| b.column(0).as_ref()).collect();
    let from_c = extract_column_strings(&from_c_chunks, true, Some((placeholders, None)));

    let from_k: Vec<Option<String>> = if is_self_ref && from_batches[0].num_columns() >= 2 {
        let chunks: Vec<&dyn Array> = from_batches.iter().map(|b| b.column(1).as_ref()).collect();
        extract_column_strings(&chunks, true, Some((placeholders, None)))
    } else {
        vec![None; from_c.len()]
    };

    let to_k_chunks: Vec<&dyn Array> = to_batches.iter().map(|b| b.column(0).as_ref()).collect();
    let to_k = extract_column_strings(&to_k_chunks, true, Some((placeholders, None)));

    // 1. Key uniqueness and lookup on target side
    let to_total = to_k.len();
    let mut key_counts: HashMap<&str, usize> = HashMap::with_capacity(to_total);
    let mut key_blank_rows: usize = 0;
    for v in &to_k {
        match v.as_deref() {
            Some(s) => *key_counts.entry(s).or_insert(0) += 1,
            None => key_blank_rows += 1,
        }
    }
    let key_duplicate_rows: usize = key_counts.values().filter(|&&cnt| cnt > 1).copied().sum();
    let key_unique = to_total > 0 && key_blank_rows == 0 && key_duplicate_rows == 0;

    // 2. Value containment, row containment, self-loop rate
    let from_rows = from_c.len();
    let mut from_non_blank: usize = 0;
    let mut matched_rows: usize = 0;
    let mut self_loop_rows: usize = 0;
    let mut distinct_c: HashSet<&str> = HashSet::new();
    let mut matched_distinct_set: HashSet<&str> = HashSet::new();

    for i in 0..from_rows {
        if let Some(cval) = from_c[i].as_deref() {
            from_non_blank += 1;
            distinct_c.insert(cval);
            if key_counts.contains_key(cval) {
                matched_rows += 1;
                matched_distinct_set.insert(cval);
            }
            if is_self_ref {
                if let Some(kval) = from_k[i].as_deref() {
                    if kval == cval {
                        self_loop_rows += 1;
                    }
                }
            }
        }
    }

    let from_distinct = distinct_c.len();
    let matched_distinct = matched_distinct_set.len();
    let value_containment = if from_distinct > 0 {
        matched_distinct as f64 / from_distinct as f64
    } else {
        0.0
    };
    let row_containment = if from_non_blank > 0 {
        matched_rows as f64 / from_non_blank as f64
    } else {
        0.0
    };
    let self_loop_rate = if is_self_ref && from_non_blank > 0 {
        self_loop_rows as f64 / from_non_blank as f64
    } else {
        0.0
    };

    // 3. Multi-hop cycle rate (for self-references)
    let mut cycle_rows: usize = 0;
    if is_self_ref && from_non_blank > 0 && max_depth > 0 {
        let mut parent_of: HashMap<&str, &str> = HashMap::with_capacity(from_non_blank);
        for i in 0..from_rows {
            if let (Some(k), Some(c)) = (from_k[i].as_deref(), from_c[i].as_deref()) {
                parent_of.entry(k).or_insert(c);
            }
        }
        let mut known_acyclic: HashSet<&str> = HashSet::with_capacity(parent_of.len());
        let mut visited: Vec<&str> = Vec::with_capacity(max_depth + 2);

        for i in 0..from_rows {
            let Some(cval) = from_c[i].as_deref() else {
                continue;
            };
            let start = from_k[i].as_deref();
            // Immediate length-1 self-loop is measured by self_loop_rate; check chains >= 2 hops
            // and any downstream cycle reachable from cval.
            if start == Some(cval) {
                continue;
            }
            if known_acyclic.contains(cval) {
                continue;
            }
            visited.clear();
            if let Some(s) = start {
                visited.push(s);
            }
            let mut cur = cval;
            let mut is_cycle = false;
            let mut hit_terminal = false;
            for _ in 0..max_depth {
                if visited.contains(&cur) {
                    is_cycle = true;
                    break;
                }
                if known_acyclic.contains(cur) {
                    hit_terminal = true;
                    break;
                }
                visited.push(cur);
                match parent_of.get(cur) {
                    Some(&nxt) => {
                        if nxt == cur {
                            // Downstream self-loop in chain
                            is_cycle = true;
                            break;
                        }
                        cur = nxt;
                    }
                    None => {
                        hit_terminal = true;
                        break;
                    }
                }
            }
            if is_cycle {
                cycle_rows += 1;
            } else if hit_terminal {
                for &node in &visited {
                    known_acyclic.insert(node);
                }
            }
        }
    }
    let cycle_rate = if is_self_ref && from_non_blank > 0 {
        cycle_rows as f64 / from_non_blank as f64
    } else {
        0.0
    };

    // 4. Partition discovery & purity across candidate discriminator columns
    // Convention: from_ipc columns 2.. are partition candidates; to_ipc columns 1.. match them.
    const FROM_PART_START: usize = 2;
    let n_from_parts = from_batches[0]
        .num_columns()
        .saturating_sub(FROM_PART_START);
    let n_to_parts = to_batches[0].num_columns().saturating_sub(1);
    let n_parts = n_from_parts.min(n_to_parts);

    let mut best_purity: f64 = 0.0;
    let mut best_part_idx: i32 = -1;
    let mut best_child_val: Option<String> = None;
    let mut best_parent_val: Option<String> = None;
    let mut best_coverage: f64 = if from_rows > 0 {
        from_non_blank as f64 / from_rows as f64
    } else {
        0.0
    };
    let mut best_part_child_rows: usize = from_rows;
    let mut best_key_unique_part: bool = key_unique;

    let referenced_indices: Vec<usize> = (0..to_total)
        .filter(|&i| {
            to_k[i]
                .as_deref()
                .map(|k| distinct_c.contains(k))
                .unwrap_or(false)
        })
        .collect();
    let referenced_total = referenced_indices.len();

    for p_idx in 0..n_parts {
        let fc_chunks: Vec<&dyn Array> = from_batches
            .iter()
            .map(|b| b.column(FROM_PART_START + p_idx).as_ref())
            .collect();
        let f_part = extract_column_strings(&fc_chunks, false, None);

        let tc_chunks: Vec<&dyn Array> = to_batches
            .iter()
            .map(|b| b.column(1 + p_idx).as_ref())
            .collect();
        let t_part = extract_column_strings(&tc_chunks, false, None);

        // Low-cardinality gate on discriminator (2..=64 distinct values on combined sides)
        let mut distinct_d: HashSet<&str> = HashSet::new();
        for v in f_part.iter().chain(t_part.iter()) {
            if let Some(s) = v.as_deref() {
                distinct_d.insert(s);
                if distinct_d.len() > 64 {
                    break;
                }
            }
        }
        if distinct_d.len() < 2 || distinct_d.len() > 64 {
            continue;
        }

        // Modal value on referencing rows (C non-blank)
        let mut child_counts: HashMap<&str, usize> = HashMap::new();
        for i in 0..from_rows {
            if from_c[i].is_some() {
                if let Some(dv) = f_part[i].as_deref() {
                    *child_counts.entry(dv).or_insert(0) += 1;
                }
            }
        }
        let Some((&d_child, &child_match)) = child_counts
            .iter()
            .max_by(|(ka, va), (kb, vb)| va.cmp(vb).then_with(|| kb.cmp(ka)))
        else {
            continue;
        };

        // Modal value on referenced rows (K in distinct_c)
        let mut parent_counts: HashMap<&str, usize> = HashMap::new();
        for &ti in &referenced_indices {
            if let Some(dv) = t_part[ti].as_deref() {
                *parent_counts.entry(dv).or_insert(0) += 1;
            }
        }
        let Some((&d_parent, &parent_match)) = parent_counts
            .iter()
            .max_by(|(ka, va), (kb, vb)| va.cmp(vb).then_with(|| kb.cmp(ka)))
        else {
            continue;
        };

        if is_self_ref && d_child == d_parent {
            continue;
        }

        let denom = from_non_blank + referenced_total;
        if denom == 0 {
            continue;
        }
        let purity = (child_match + parent_match) as f64 / denom as f64;
        if purity > best_purity && purity >= 0.5 {
            best_purity = purity;
            best_part_idx = p_idx as i32;
            best_child_val = Some(d_child.to_string());
            best_parent_val = Some(d_parent.to_string());

            let mut part_child_total: usize = 0;
            let mut part_child_filled: usize = 0;
            for i in 0..from_rows {
                if f_part[i].as_deref() == Some(d_child) {
                    part_child_total += 1;
                    if from_c[i].is_some() {
                        part_child_filled += 1;
                    }
                }
            }
            best_part_child_rows = part_child_total;
            best_coverage = if part_child_total > 0 {
                part_child_filled as f64 / part_child_total as f64
            } else {
                0.0
            };

            // Check key uniqueness within the parent partition
            let mut p_seen: HashSet<&str> = HashSet::new();
            let mut p_ok = true;
            let mut p_rows = 0usize;
            for i in 0..to_total {
                if t_part[i].as_deref() == Some(d_parent) {
                    p_rows += 1;
                    match to_k[i].as_deref() {
                        Some(kv) => {
                            if !p_seen.insert(kv) {
                                p_ok = false;
                                break;
                            }
                        }
                        None => {
                            p_ok = false;
                            break;
                        }
                    }
                }
            }
            best_key_unique_part = p_rows > 0 && p_ok;
        }
    }

    Ok(EdgeScoreResult {
        value_containment,
        row_containment,
        coverage: best_coverage,
        key_unique,
        key_unique_in_partition: best_key_unique_part,
        key_duplicate_rows: key_duplicate_rows as i64,
        key_blank_rows: key_blank_rows as i64,
        self_loop_rate,
        cycle_rate,
        partition_purity: best_purity,
        from_rows: from_rows as i64,
        from_non_blank: from_non_blank as i64,
        from_distinct: from_distinct as i64,
        matched_distinct: matched_distinct as i64,
        matched_rows: matched_rows as i64,
        partition_child_rows: best_part_child_rows as i64,
        best_partition_col_idx: best_part_idx,
        best_child_value: best_child_val,
        best_parent_value: best_parent_val,
    })
}

fn encode_edge_score(r: &EdgeScoreResult) -> Result<Vec<u8>, String> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("value_containment", DataType::Float64, false),
        Field::new("row_containment", DataType::Float64, false),
        Field::new("coverage", DataType::Float64, false),
        Field::new("key_unique", DataType::Boolean, false),
        Field::new("key_unique_in_partition", DataType::Boolean, false),
        Field::new("key_duplicate_rows", DataType::Int64, false),
        Field::new("key_blank_rows", DataType::Int64, false),
        Field::new("self_loop_rate", DataType::Float64, false),
        Field::new("cycle_rate", DataType::Float64, false),
        Field::new("partition_purity", DataType::Float64, false),
        Field::new("from_rows", DataType::Int64, false),
        Field::new("from_non_blank", DataType::Int64, false),
        Field::new("from_distinct", DataType::Int64, false),
        Field::new("matched_distinct", DataType::Int64, false),
        Field::new("matched_rows", DataType::Int64, false),
        Field::new("partition_child_rows", DataType::Int64, false),
        Field::new("best_partition_col_idx", DataType::Int32, false),
        Field::new("best_child_value", DataType::Utf8, true),
        Field::new("best_parent_value", DataType::Utf8, true),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Float64Array::from(vec![r.value_containment])),
            Arc::new(Float64Array::from(vec![r.row_containment])),
            Arc::new(Float64Array::from(vec![r.coverage])),
            Arc::new(BooleanArray::from(vec![r.key_unique])),
            Arc::new(BooleanArray::from(vec![r.key_unique_in_partition])),
            Arc::new(Int64Array::from(vec![r.key_duplicate_rows])),
            Arc::new(Int64Array::from(vec![r.key_blank_rows])),
            Arc::new(Float64Array::from(vec![r.self_loop_rate])),
            Arc::new(Float64Array::from(vec![r.cycle_rate])),
            Arc::new(Float64Array::from(vec![r.partition_purity])),
            Arc::new(Int64Array::from(vec![r.from_rows])),
            Arc::new(Int64Array::from(vec![r.from_non_blank])),
            Arc::new(Int64Array::from(vec![r.from_distinct])),
            Arc::new(Int64Array::from(vec![r.matched_distinct])),
            Arc::new(Int64Array::from(vec![r.matched_rows])),
            Arc::new(Int64Array::from(vec![r.partition_child_rows])),
            Arc::new(Int32Array::from(vec![r.best_partition_col_idx])),
            Arc::new(StringArray::from(vec![r.best_child_value.as_deref()])),
            Arc::new(StringArray::from(vec![r.best_parent_value.as_deref()])),
        ],
    )
    .map_err(|e| format!("Failed to build edge score batch: {e}"))?;
    write_ipc_batch(&batch)
}

/// # Safety
/// Each non-null input must reference its declared number of immutable bytes
/// for the duration of this call. Free the returned buffer once with jcube_ipc_free_buffer.
#[no_mangle]
pub unsafe extern "C" fn jcube_score_edge_ipc(
    from_ptr: *const u8,
    from_len: usize,
    to_ptr: *const u8,
    to_len: usize,
    placeholders_ptr: *const u8,
    placeholders_len: usize,
    is_self_ref: u32,
    max_depth: u32,
) -> IpcBuffer {
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<Vec<u8>, String> {
        if from_ptr.is_null() || from_len == 0 || to_ptr.is_null() || to_len == 0 {
            return Err("empty input IPC buffer".into());
        }
        let from_bytes = unsafe { slice::from_raw_parts(from_ptr, from_len) };
        let to_bytes = unsafe { slice::from_raw_parts(to_ptr, to_len) };
        let pl_bytes = if placeholders_ptr.is_null() || placeholders_len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(placeholders_ptr, placeholders_len) }
        };
        let (_, from_batches) = read_ipc_batches(from_bytes)?;
        let (_, to_batches) = read_ipc_batches(to_bytes)?;
        let pl = PlaceholderLookup::from_ipc(pl_bytes)?;
        let scored = score_edge_rs(
            &from_batches,
            &to_batches,
            is_self_ref != 0,
            max_depth as usize,
            &pl,
        )?;
        encode_edge_score(&scored)
    }));
    match result {
        Ok(Ok(bytes)) => IpcBuffer::ok(bytes),
        Ok(Err(msg)) => IpcBuffer::err(msg),
        Err(_) => IpcBuffer::err("panic inside jcube_score_edge_ipc"),
    }
}

// ── Kernel 2: Level-Split Detection ──────────────────────────────────────────

/// # Safety
/// Each non-null input must reference its declared number of immutable bytes
/// for the duration of this call. Free the returned buffer once with jcube_ipc_free_buffer.
#[no_mangle]
pub unsafe extern "C" fn jcube_level_split_ipc(
    child_ptr: *const u8,
    child_len: usize,
    parent_ptr: *const u8,
    parent_len: usize,
    placeholders_ptr: *const u8,
    placeholders_len: usize,
    low_bound: f64,
    high_bound: f64,
) -> IpcBuffer {
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<Vec<u8>, String> {
        if child_ptr.is_null() || child_len == 0 || parent_ptr.is_null() || parent_len == 0 {
            return Err("empty child or parent IPC buffer".into());
        }
        let child_bytes = unsafe { slice::from_raw_parts(child_ptr, child_len) };
        let parent_bytes = unsafe { slice::from_raw_parts(parent_ptr, parent_len) };
        let pl_bytes = if placeholders_ptr.is_null() || placeholders_len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(placeholders_ptr, placeholders_len) }
        };

        let (c_schema, c_batches) = read_ipc_batches(child_bytes)?;
        let (p_schema, p_batches) = read_ipc_batches(parent_bytes)?;
        let pl = PlaceholderLookup::from_ipc(pl_bytes)?;

        let p_index: HashMap<&str, usize> = p_schema
            .fields()
            .iter()
            .enumerate()
            .map(|(idx, f)| (f.name().as_str(), idx))
            .collect();

        let c_rows: usize = c_batches.iter().map(|b| b.num_rows()).sum();
        let p_rows: usize = p_batches.iter().map(|b| b.num_rows()).sum();

        let cols: Vec<(String, f64, f64, &'static str, bool, bool)> = c_schema
            .fields()
            .par_iter()
            .enumerate()
            .map(|(c_idx, field)| {
                let name = field.name().clone();
                let c_chunks: Vec<&dyn Array> =
                    c_batches.iter().map(|b| b.column(c_idx).as_ref()).collect();
                let (c_vals, c_multi) =
                    extract_column_values(&c_chunks, false, Some((&pl, Some(name.as_str()))));
                let c_filled = c_vals.iter().filter(|v| v.is_some()).count();
                let c_fill = if c_rows > 0 {
                    c_filled as f64 / c_rows as f64
                } else {
                    0.0
                };
                let mut has_mv = c_multi.iter().any(|&m| m);

                let p_fill = if let Some(&p_idx) = p_index.get(name.as_str()) {
                    let p_chunks: Vec<&dyn Array> =
                        p_batches.iter().map(|b| b.column(p_idx).as_ref()).collect();
                    let (p_vals, p_multi) =
                        extract_column_values(&p_chunks, false, Some((&pl, Some(name.as_str()))));
                    if p_multi.iter().any(|&m| m) {
                        has_mv = true;
                    }
                    let p_filled = p_vals.iter().filter(|v| v.is_some()).count();
                    if p_rows > 0 {
                        p_filled as f64 / p_rows as f64
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };

                let (side, split) = if c_fill >= high_bound && p_fill <= low_bound {
                    ("child", true)
                } else if p_fill >= high_bound && c_fill <= low_bound {
                    ("parent", true)
                } else if c_fill > low_bound && p_fill > low_bound {
                    ("both", false)
                } else {
                    ("neither", false)
                };
                (name, c_fill, p_fill, side, split, has_mv)
            })
            .collect();

        let out_schema = Arc::new(Schema::new(vec![
            Field::new("column", DataType::Utf8, false),
            Field::new("child_fill", DataType::Float64, false),
            Field::new("parent_fill", DataType::Float64, false),
            Field::new("level_split_side", DataType::Utf8, false),
            Field::new("is_level_split", DataType::Boolean, false),
            Field::new("has_multi_valued", DataType::Boolean, false),
        ]));
        let batch = RecordBatch::try_new(
            out_schema,
            vec![
                Arc::new(StringArray::from(
                    cols.iter().map(|x| x.0.as_str()).collect::<Vec<_>>(),
                )),
                Arc::new(Float64Array::from(
                    cols.iter().map(|x| x.1).collect::<Vec<_>>(),
                )),
                Arc::new(Float64Array::from(
                    cols.iter().map(|x| x.2).collect::<Vec<_>>(),
                )),
                Arc::new(StringArray::from(
                    cols.iter().map(|x| x.3).collect::<Vec<_>>(),
                )),
                Arc::new(BooleanArray::from(
                    cols.iter().map(|x| x.4).collect::<Vec<_>>(),
                )),
                Arc::new(BooleanArray::from(
                    cols.iter().map(|x| x.5).collect::<Vec<_>>(),
                )),
            ],
        )
        .map_err(|e| format!("Failed to build level-split batch: {e}"))?;
        write_ipc_batch(&batch)
    }));
    match result {
        Ok(Ok(bytes)) => IpcBuffer::ok(bytes),
        Ok(Err(msg)) => IpcBuffer::err(msg),
        Err(_) => IpcBuffer::err("panic inside jcube_level_split_ipc"),
    }
}

// ── Kernel 3: Placeholder Detection (Cross-Group Recurrence + Lexical Cluster) ─

fn alnum_skeleton(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn levenshtein(a: &str, b: &str) -> usize {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.is_empty() {
        return bb.len();
    }
    if bb.is_empty() {
        return ab.len();
    }
    let mut prev: Vec<usize> = (0..=bb.len()).collect();
    let mut curr: Vec<usize> = vec![0; bb.len() + 1];
    for (i, &ca) in ab.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in bb.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[bb.len()]
}

fn lexically_close(skel_a: &str, skel_b: &str, max_edit_ratio: f64) -> bool {
    if skel_a.is_empty() || skel_b.is_empty() {
        return false;
    }
    if skel_a == skel_b {
        return true;
    }
    let (shorter, longer) = if skel_a.len() <= skel_b.len() {
        (skel_a, skel_b)
    } else {
        (skel_b, skel_a)
    };
    if shorter.len() >= 6 && longer.starts_with(shorter) {
        return true;
    }
    let max_len = longer.len();
    if max_len < 4 {
        return false;
    }
    let dist = levenshtein(skel_a, skel_b);
    (dist as f64) / (max_len as f64) <= max_edit_ratio
}

/// # Safety
/// Each non-null input must reference its declared number of immutable bytes
/// for the duration of this call. Free the returned buffer once with jcube_ipc_free_buffer.
#[no_mangle]
pub unsafe extern "C" fn jcube_detect_placeholders_ipc(
    table_ptr: *const u8,
    table_len: usize,
    min_groups: u32,
    min_group_share: f64,
    max_edit_ratio: f64,
) -> IpcBuffer {
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<Vec<u8>, String> {
        if table_ptr.is_null() || table_len == 0 {
            return Err("empty input IPC buffer".into());
        }
        let bytes = unsafe { slice::from_raw_parts(table_ptr, table_len) };
        let (_, batches) = read_ipc_batches(bytes)?;
        if batches.is_empty() || batches[0].num_columns() < 2 {
            return Err("placeholder detection requires 2 columns: (group, target)".into());
        }

        let g_chunks: Vec<&dyn Array> = batches.iter().map(|b| b.column(0).as_ref()).collect();
        let t_chunks: Vec<&dyn Array> = batches.iter().map(|b| b.column(1).as_ref()).collect();
        let groups = extract_column_strings(&g_chunks, false, None);
        let targets = extract_column_strings(&t_chunks, false, None);

        let mut all_groups: HashSet<&str> = HashSet::new();
        let mut stats: HashMap<&str, (usize, HashSet<&str>)> = HashMap::new();
        for (g, t) in groups.iter().zip(targets.iter()) {
            if let Some(gv) = g.as_deref() {
                all_groups.insert(gv);
                if let Some(tv) = t.as_deref() {
                    let entry = stats.entry(tv).or_insert_with(|| (0, HashSet::new()));
                    entry.0 += 1;
                    entry.1.insert(gv);
                }
            }
        }

        let total_groups = all_groups.len();
        let min_g = (min_groups as usize).max(2);

        // Compute median distinct groups per value to avoid flagging naturally cross-group
        // low-cardinality attributes (e.g. colors shared across all brands).
        let mut group_counts: Vec<usize> = stats.values().map(|(_, gs)| gs.len()).collect();
        group_counts.sort_unstable();
        let median_groups = if group_counts.is_empty() {
            0.0
        } else {
            let mid = group_counts.len() / 2;
            if group_counts.len() % 2 == 1 {
                group_counts[mid] as f64
            } else {
                0.5 * (group_counts[mid - 1] + group_counts[mid]) as f64
            }
        };

        let mut seeds: Vec<(&str, String, usize, usize)> = Vec::new();
        if total_groups >= min_g {
            for (&val, (cnt, gs)) in &stats {
                let dg = gs.len();
                let share = dg as f64 / total_groups as f64;
                if dg >= min_g
                    && share >= min_group_share
                    && (median_groups <= 1.5 || (dg as f64) >= 2.0 * median_groups)
                {
                    seeds.push((val, alnum_skeleton(val), *cnt, dg));
                }
            }
        }
        seeds.sort_by(|a, b| {
            b.3.cmp(&a.3)
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| a.0.cmp(b.0))
        });

        let seed_set: HashSet<&str> = seeds.iter().map(|s| s.0).collect();
        let mut proposals: Vec<(String, i64, i64, i64, f64, &'static str, String)> = Vec::new();

        for (val, _, cnt, dg) in &seeds {
            proposals.push((
                (*val).to_string(),
                *cnt as i64,
                *dg as i64,
                total_groups as i64,
                *dg as f64 / total_groups as f64,
                "cross-group-recurrence",
                (*val).to_string(),
            ));
        }

        // Lexical cluster expansion around detected seeds
        if !seeds.is_empty() {
            let mut others: Vec<(&str, usize, usize)> = stats
                .iter()
                .filter(|(&val, _)| !seed_set.contains(val))
                .map(|(&val, (cnt, gs))| (val, *cnt, gs.len()))
                .collect();
            others.sort_by(|a, b| a.0.cmp(b.0));

            for (val, cnt, dg) in others {
                let skel = alnum_skeleton(val);
                if let Some((seed_val, seed_skel, _, _)) = seeds
                    .iter()
                    .find(|(_, ss, _, _)| lexically_close(&skel, ss, max_edit_ratio))
                {
                    // Accept exact-skeleton match or truncated prefix (>=6) immediately;
                    // for fuzzy edits, require recurrence across >= 2 groups or >= 2 rows.
                    let strong_lex = skel == *seed_skel
                        || (skel.len() >= 6 && seed_skel.starts_with(&skel))
                        || (seed_skel.len() >= 6 && skel.starts_with(seed_skel.as_str()));
                    if strong_lex || dg >= 2 {
                        proposals.push((
                            val.to_string(),
                            cnt as i64,
                            dg as i64,
                            total_groups as i64,
                            if total_groups > 0 {
                                dg as f64 / total_groups as f64
                            } else {
                                0.0
                            },
                            "lexical-cluster",
                            (*seed_val).to_string(),
                        ));
                    }
                }
            }
        }

        let out_schema = Arc::new(Schema::new(vec![
            Field::new("value", DataType::Utf8, false),
            Field::new("row_count", DataType::Int64, false),
            Field::new("distinct_groups", DataType::Int64, false),
            Field::new("total_groups", DataType::Int64, false),
            Field::new("group_share", DataType::Float64, false),
            Field::new("reason", DataType::Utf8, false),
            Field::new("cluster_seed", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            out_schema,
            vec![
                Arc::new(StringArray::from(
                    proposals.iter().map(|x| x.0.as_str()).collect::<Vec<_>>(),
                )),
                Arc::new(Int64Array::from(
                    proposals.iter().map(|x| x.1).collect::<Vec<_>>(),
                )),
                Arc::new(Int64Array::from(
                    proposals.iter().map(|x| x.2).collect::<Vec<_>>(),
                )),
                Arc::new(Int64Array::from(
                    proposals.iter().map(|x| x.3).collect::<Vec<_>>(),
                )),
                Arc::new(Float64Array::from(
                    proposals.iter().map(|x| x.4).collect::<Vec<_>>(),
                )),
                Arc::new(StringArray::from(
                    proposals.iter().map(|x| x.5).collect::<Vec<_>>(),
                )),
                Arc::new(StringArray::from(
                    proposals.iter().map(|x| x.6.as_str()).collect::<Vec<_>>(),
                )),
            ],
        )
        .map_err(|e| format!("Failed to build placeholder batch: {e}"))?;
        write_ipc_batch(&batch)
    }));
    match result {
        Ok(Ok(bytes)) => IpcBuffer::ok(bytes),
        Ok(Err(msg)) => IpcBuffer::err(msg),
        Err(_) => IpcBuffer::err("panic inside jcube_detect_placeholders_ipc"),
    }
}

// ── Kernel 4: Multi-Hop Inherited Read Graph Walk ────────────────────────────

/// # Safety
/// Each non-null input must reference its declared number of immutable bytes
/// for the duration of this call. Free the returned buffer once with jcube_ipc_free_buffer.
#[no_mangle]
pub unsafe extern "C" fn jcube_inherited_walk_ipc(
    child_ptr: *const u8,
    child_len: usize,
    parent_ptr: *const u8,
    parent_len: usize,
    placeholders_ptr: *const u8,
    placeholders_len: usize,
    max_depth: u32,
) -> IpcBuffer {
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<Vec<u8>, String> {
        if child_ptr.is_null() || child_len == 0 || parent_ptr.is_null() || parent_len == 0 {
            return Err("empty child or parent IPC buffer".into());
        }
        let child_bytes = unsafe { slice::from_raw_parts(child_ptr, child_len) };
        let parent_bytes = unsafe { slice::from_raw_parts(parent_ptr, parent_len) };
        let pl_bytes = if placeholders_ptr.is_null() || placeholders_len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(placeholders_ptr, placeholders_len) }
        };

        let (c_schema, c_batches) = read_ipc_batches(child_bytes)?;
        let (p_schema, p_batches) = read_ipc_batches(parent_bytes)?;
        let pl = PlaceholderLookup::from_ipc(pl_bytes)?;

        if c_schema.fields().len() < 3 || p_schema.fields().len() < 3 {
            return Err(
                "child_ipc and parent_ipc require [ref/key, self_key/next_ref, field_0, ...]"
                    .into(),
            );
        }
        let n_fields = c_schema.fields().len() - 2;
        if p_schema.fields().len() - 2 != n_fields {
            return Err(
                "child_ipc and parent_ipc must carry the same number of requested fields".into(),
            );
        }

        let depth = (max_depth as usize).max(1);

        // Extract parent key & verify strict uniqueness (F6 fan-out guarantee!)
        let p_key_chunks: Vec<&dyn Array> =
            p_batches.iter().map(|b| b.column(0).as_ref()).collect();
        let p_keys = extract_column_strings(&p_key_chunks, true, Some((&pl, None)));
        let mut parent_index: HashMap<&str, usize> = HashMap::with_capacity(p_keys.len());
        let mut dup_count: usize = 0;
        for (idx, kv) in p_keys.iter().enumerate() {
            if let Some(k) = kv.as_deref() {
                if parent_index.insert(k, idx).is_some() {
                    dup_count += 1;
                }
            }
        }
        if dup_count > 0 {
            return Err(format!(
                "referenced key is not unique ({dup_count} duplicate key entries): fan-out prevented"
            ));
        }

        let p_next_chunks: Vec<&dyn Array> =
            p_batches.iter().map(|b| b.column(1).as_ref()).collect();
        let p_next = extract_column_strings(&p_next_chunks, true, Some((&pl, None)));

        let c_ref_chunks: Vec<&dyn Array> =
            c_batches.iter().map(|b| b.column(0).as_ref()).collect();
        let c_refs = extract_column_strings(&c_ref_chunks, true, Some((&pl, None)));

        let c_self_chunks: Vec<&dyn Array> =
            c_batches.iter().map(|b| b.column(1).as_ref()).collect();
        let c_self_keys = extract_column_strings(&c_self_chunks, true, Some((&pl, None)));

        let n_child = c_refs.len();

        // Pre-extract requested attribute columns on child and parent sides
        let mut c_fields: Vec<(String, Vec<Option<String>>, Vec<bool>)> =
            Vec::with_capacity(n_fields);
        let mut p_fields: Vec<(Vec<Option<String>>, Vec<bool>)> = Vec::with_capacity(n_fields);
        for f_idx in 0..n_fields {
            let fname = c_schema.field(2 + f_idx).name().clone();
            let cc: Vec<&dyn Array> = c_batches
                .iter()
                .map(|b| b.column(2 + f_idx).as_ref())
                .collect();
            let pc: Vec<&dyn Array> = p_batches
                .iter()
                .map(|b| b.column(2 + f_idx).as_ref())
                .collect();
            let (cv, cm) = extract_column_values(&cc, false, Some((&pl, Some(fname.as_str()))));
            let (pv, pm) = extract_column_values(&pc, false, Some((&pl, Some(fname.as_str()))));
            c_fields.push((fname, cv, cm));
            p_fields.push((pv, pm));
        }

        // Compute row-level reference resolution flags
        let mut has_ref = Vec::with_capacity(n_child);
        let mut ref_resolved = Vec::with_capacity(n_child);
        let mut row_cycle = Vec::with_capacity(n_child);

        for i in 0..n_child {
            match c_refs[i].as_deref() {
                None => {
                    has_ref.push(false);
                    ref_resolved.push(false);
                    row_cycle.push(false);
                }
                Some(r) => {
                    has_ref.push(true);
                    let mut cyc = false;
                    if c_self_keys[i].as_deref() == Some(r) {
                        cyc = true;
                    }
                    let resolved = !cyc && parent_index.contains_key(r);
                    ref_resolved.push(resolved);
                    row_cycle.push(cyc);
                }
            }
        }

        // Compute inherited values for every requested field in parallel across fields
        type InheritedField = (
            String,
            Vec<Option<String>>,
            Vec<&'static str>,
            Vec<i32>,
            Vec<Option<&'static str>>,
            Vec<bool>,
            Vec<bool>,
        );
        let per_field_cols: Vec<InheritedField> = (0..n_fields)
            .into_par_iter()
            .map(|f_idx| {
                let (ref fname, ref cv, ref cm) = c_fields[f_idx];
                let (ref pv, ref pm) = p_fields[f_idx];

                let mut out_val: Vec<Option<String>> = Vec::with_capacity(n_child);
                let mut out_origin: Vec<&'static str> = Vec::with_capacity(n_child);
                let mut out_hops: Vec<i32> = Vec::with_capacity(n_child);
                let mut out_gap: Vec<Option<&'static str>> = Vec::with_capacity(n_child);
                let mut out_mv: Vec<bool> = Vec::with_capacity(n_child);
                let mut hit_cycle: Vec<bool> = vec![false; n_child];

                let mut visited: Vec<&str> = Vec::with_capacity(depth + 2);

                for i in 0..n_child {
                    // Own non-blank (and non-placeholder) value takes precedence (F12)
                    if let Some(ref own) = cv[i] {
                        out_val.push(Some(own.clone()));
                        out_origin.push("own");
                        out_hops.push(0);
                        out_gap.push(None);
                        out_mv.push(cm[i]);
                        continue;
                    }

                    let Some(first_ref) = c_refs[i].as_deref() else {
                        out_val.push(None);
                        out_origin.push("gap");
                        out_hops.push(0);
                        out_gap.push(Some("no_reference"));
                        out_mv.push(false);
                        continue;
                    };

                    visited.clear();
                    if let Some(sk) = c_self_keys[i].as_deref() {
                        visited.push(sk);
                    }
                    let mut cur = first_ref;
                    let mut resolved_val: Option<String> = None;
                    let mut resolved_mv = false;
                    let mut resolved_hops: i32 = 0;
                    let mut gap: Option<&'static str> = Some("inherited_blank");

                    for hop in 1..=depth {
                        if visited.contains(&cur) {
                            gap = Some("cycle");
                            resolved_hops = hop as i32;
                            hit_cycle[i] = true;
                            break;
                        }
                        visited.push(cur);
                        let Some(&p_row) = parent_index.get(cur) else {
                            gap = Some("unresolved_reference");
                            resolved_hops = hop as i32;
                            break;
                        };
                        if let Some(ref val) = pv[p_row] {
                            resolved_val = Some(val.clone());
                            resolved_mv = pm[p_row];
                            resolved_hops = hop as i32;
                            gap = None;
                            break;
                        }
                        if hop == depth {
                            gap = Some("inherited_blank");
                            resolved_hops = hop as i32;
                            break;
                        }
                        match p_next[p_row].as_deref() {
                            Some(nxt) => cur = nxt,
                            None => {
                                gap = Some("inherited_blank");
                                resolved_hops = hop as i32;
                                break;
                            }
                        }
                    }

                    if resolved_val.is_some() {
                        out_val.push(resolved_val);
                        out_origin.push("inherited");
                        out_hops.push(resolved_hops);
                        out_gap.push(None);
                        out_mv.push(resolved_mv);
                    } else {
                        out_val.push(None);
                        out_origin.push("gap");
                        out_hops.push(resolved_hops);
                        out_gap.push(gap);
                        out_mv.push(false);
                    }
                }

                (
                    fname.clone(),
                    out_val,
                    out_origin,
                    out_hops,
                    out_gap,
                    out_mv,
                    hit_cycle,
                )
            })
            .collect();

        // Merge any field-walk cycle detections into row_cycle
        for (_, _, _, _, _, _, ref cycs) in &per_field_cols {
            for (i, &c) in cycs.iter().enumerate() {
                if c {
                    row_cycle[i] = true;
                }
            }
        }

        let mut schema_fields: Vec<Field> = vec![
            Field::new("__has_reference", DataType::Boolean, false),
            Field::new("__reference_resolved", DataType::Boolean, false),
            Field::new("__cycle_detected", DataType::Boolean, false),
        ];
        let mut arrays: Vec<ArrayRef> = vec![
            Arc::new(BooleanArray::from(has_ref)),
            Arc::new(BooleanArray::from(ref_resolved)),
            Arc::new(BooleanArray::from(row_cycle)),
        ];

        for (fname, vals, origins, hops, gaps, mvs, _) in per_field_cols {
            schema_fields.push(Field::new(format!("{fname}__value"), DataType::Utf8, true));
            schema_fields.push(Field::new(
                format!("{fname}__origin"),
                DataType::Utf8,
                false,
            ));
            schema_fields.push(Field::new(format!("{fname}__hops"), DataType::Int32, false));
            schema_fields.push(Field::new(
                format!("{fname}__gap_reason"),
                DataType::Utf8,
                true,
            ));
            schema_fields.push(Field::new(
                format!("{fname}__multi_valued"),
                DataType::Boolean,
                false,
            ));

            arrays.push(Arc::new(StringArray::from(
                vals.iter().map(|v| v.as_deref()).collect::<Vec<_>>(),
            )));
            arrays.push(Arc::new(StringArray::from(origins)));
            arrays.push(Arc::new(Int32Array::from(hops)));
            arrays.push(Arc::new(StringArray::from(gaps)));
            arrays.push(Arc::new(BooleanArray::from(mvs)));
        }

        let out_batch = RecordBatch::try_new(Arc::new(Schema::new(schema_fields)), arrays)
            .map_err(|e| format!("Failed to build inherited walk batch: {e}"))?;
        write_ipc_batch(&out_batch)
    }));
    match result {
        Ok(Ok(bytes)) => IpcBuffer::ok(bytes),
        Ok(Err(msg)) => IpcBuffer::err(msg),
        Err(_) => IpcBuffer::err("panic inside jcube_inherited_walk_ipc"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn batch_to_ipc(batch: &RecordBatch) -> Vec<u8> {
        write_ipc_batch(batch).unwrap()
    }

    #[test]
    fn test_score_edge_partition_and_cycles() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("ref", DataType::Utf8, true),
            Field::new("key", DataType::Utf8, false),
            Field::new("part", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec![
                    Some("P1"),
                    Some("P1"),
                    Some("P2"),
                    None,
                    None,
                ])),
                Arc::new(StringArray::from(vec!["C1", "C2", "C3", "P1", "P2"])),
                Arc::new(StringArray::from(vec!["ch", "ch", "ch", "pa", "pa"])),
            ],
        )
        .unwrap();
        let to_schema = Arc::new(Schema::new(vec![
            Field::new("key", DataType::Utf8, false),
            Field::new("part", DataType::Utf8, false),
        ]));
        let to_batch = RecordBatch::try_new(
            to_schema,
            vec![batch.column(1).clone(), batch.column(2).clone()],
        )
        .unwrap();

        let pl = PlaceholderLookup::default();
        let res = score_edge_rs(&[batch], &[to_batch], true, 8, &pl).unwrap();
        assert!((res.value_containment - 1.0).abs() < 1e-9);
        assert!((res.row_containment - 1.0).abs() < 1e-9);
        assert!((res.coverage - 1.0).abs() < 1e-9);
        assert!(res.key_unique);
        assert_eq!(res.self_loop_rate, 0.0);
        assert_eq!(res.cycle_rate, 0.0);
        assert!((res.partition_purity - 1.0).abs() < 1e-9);
        assert_eq!(res.best_child_value.as_deref(), Some("ch"));
        assert_eq!(res.best_parent_value.as_deref(), Some("pa"));

        // Cycle test (A -> B -> A)
        let cyc_batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec![Some("B"), Some("A"), None])),
                Arc::new(StringArray::from(vec!["A", "B", "C"])),
                Arc::new(StringArray::from(vec!["ch", "ch", "pa"])),
            ],
        )
        .unwrap();
        let cyc_to = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("key", DataType::Utf8, false),
                Field::new("part", DataType::Utf8, false),
            ])),
            vec![cyc_batch.column(1).clone(), cyc_batch.column(2).clone()],
        )
        .unwrap();
        let cyc = score_edge_rs(&[cyc_batch], &[cyc_to], true, 8, &pl).unwrap();
        assert!(cyc.cycle_rate > 0.99);
    }

    #[test]
    fn test_placeholder_detection_and_lexical_cluster() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("g", DataType::Utf8, false),
            Field::new("v", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec![
                    "B1", "B2", "B3", "B4", "B1", "B2", "B3", "B4", "B1", "B2",
                ])),
                Arc::new(StringArray::from(vec![
                    "No Sub Brand",
                    "No Sub Brand",
                    "No Sub Brand",
                    "No Sub Brand",
                    "Real1",
                    "Real2",
                    "Real3",
                    "Real4",
                    "NOSUBBRAND",
                    "NO SUB BRA",
                ])),
            ],
        )
        .unwrap();
        let ipc = batch_to_ipc(&batch);
        let buf = unsafe { jcube_detect_placeholders_ipc(ipc.as_ptr(), ipc.len(), 3, 0.5, 0.35) };
        assert_eq!(buf.status, 0);
        let out_bytes = unsafe { slice::from_raw_parts(buf.ptr, buf.len) };
        let (_, batches) = read_ipc_batches(out_bytes).unwrap();
        let vals = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let found: HashSet<&str> = (0..vals.len()).map(|i| vals.value(i)).collect();
        assert!(found.contains("No Sub Brand"));
        assert!(found.contains("NOSUBBRAND"));
        assert!(found.contains("NO SUB BRA"));
        assert!(!found.contains("Real1"));
        crate::jcube_ipc_free_buffer(buf);
    }

    #[test]
    fn test_inherited_walk_multi_hop_and_cycle_and_array() {
        let c_schema = Arc::new(Schema::new(vec![
            Field::new("ref", DataType::Utf8, true),
            Field::new("self_k", DataType::Utf8, true),
            Field::new("attr", DataType::Utf8, true),
        ]));
        let child = RecordBatch::try_new(
            c_schema.clone(),
            vec![
                Arc::new(StringArray::from(vec![
                    Some("M1"),
                    Some("P_ARR"),
                    Some("CYC_B"),
                    None,
                    Some("MISSING"),
                ])),
                Arc::new(StringArray::from(vec![
                    Some("C1"),
                    Some("C2"),
                    Some("CYC_A"),
                    Some("C4"),
                    Some("C5"),
                ])),
                Arc::new(StringArray::from(vec![
                    None,
                    None,
                    None,
                    Some("OWN_VAL"),
                    None,
                ])),
            ],
        )
        .unwrap();

        let p_schema = Arc::new(Schema::new(vec![
            Field::new("key", DataType::Utf8, true),
            Field::new("next_ref", DataType::Utf8, true),
            Field::new("attr", DataType::Utf8, true),
        ]));
        let parent = RecordBatch::try_new(
            p_schema,
            vec![
                Arc::new(StringArray::from(vec![
                    Some("M1"),
                    Some("TOP"),
                    Some("P_ARR"),
                    Some("CYC_A"),
                    Some("CYC_B"),
                ])),
                Arc::new(StringArray::from(vec![
                    Some("TOP"),
                    None,
                    None,
                    Some("CYC_B"),
                    Some("CYC_A"),
                ])),
                Arc::new(StringArray::from(vec![
                    None,
                    Some("TOP_VAL"),
                    Some(r#"["FamA","FamB"]"#),
                    None,
                    None,
                ])),
            ],
        )
        .unwrap();

        let c_ipc = batch_to_ipc(&child);
        let p_ipc = batch_to_ipc(&parent);
        let buf = unsafe {
            jcube_inherited_walk_ipc(
                c_ipc.as_ptr(),
                c_ipc.len(),
                p_ipc.as_ptr(),
                p_ipc.len(),
                std::ptr::null(),
                0,
                2,
            )
        };
        assert_eq!(buf.status, 0);
        let out_bytes = unsafe { slice::from_raw_parts(buf.ptr, buf.len) };
        let (_, batches) = read_ipc_batches(out_bytes).unwrap();
        let b = &batches[0];
        let vals = b.column(3).as_any().downcast_ref::<StringArray>().unwrap();
        let origins = b.column(4).as_any().downcast_ref::<StringArray>().unwrap();
        let hops = b.column(5).as_any().downcast_ref::<Int32Array>().unwrap();
        let gaps = b.column(6).as_any().downcast_ref::<StringArray>().unwrap();
        let mvs = b.column(7).as_any().downcast_ref::<BooleanArray>().unwrap();

        // Row 0: 2-hop inherited from TOP
        assert_eq!(vals.value(0), "TOP_VAL");
        assert_eq!(origins.value(0), "inherited");
        assert_eq!(hops.value(0), 2);
        // Row 1: 1-hop JSON array preserved & flagged multi_valued
        assert_eq!(vals.value(1), r#"["FamA","FamB"]"#);
        assert_eq!(origins.value(1), "inherited");
        assert!(mvs.value(1));
        // Row 2: cycle detected cleanly without looping
        assert_eq!(origins.value(2), "gap");
        assert_eq!(gaps.value(2), "cycle");
        // Row 3: own value precedence
        assert_eq!(vals.value(3), "OWN_VAL");
        assert_eq!(origins.value(3), "own");
        assert_eq!(hops.value(3), 0);
        // Row 4: unresolved reference
        assert_eq!(origins.value(4), "gap");
        assert_eq!(gaps.value(4), "unresolved_reference");

        crate::jcube_ipc_free_buffer(buf);
    }

    #[test]
    fn test_score_edge_ipc_handles_dictionary_encoded_columns() {
        use arrow_array::types::Int32Type;
        use arrow_array::DictionaryArray;

        let from_dict: DictionaryArray<Int32Type> =
            vec![Some("C-1"), Some("C-2"), None, Some("C-1")]
                .into_iter()
                .collect();
        let to_dict: DictionaryArray<Int32Type> = vec![Some("C-1"), Some("C-2"), Some("C-3")]
            .into_iter()
            .collect();

        let f_schema = Arc::new(Schema::new(vec![Field::new(
            "ref",
            from_dict.data_type().clone(),
            true,
        )]));
        let t_schema = Arc::new(Schema::new(vec![Field::new(
            "key",
            to_dict.data_type().clone(),
            true,
        )]));
        let f_batch =
            RecordBatch::try_new(f_schema, vec![Arc::new(from_dict) as ArrayRef]).unwrap();
        let t_batch = RecordBatch::try_new(t_schema, vec![Arc::new(to_dict) as ArrayRef]).unwrap();

        let f_ipc = batch_to_ipc(&f_batch);
        let t_ipc = batch_to_ipc(&t_batch);
        let buf = unsafe {
            jcube_score_edge_ipc(
                f_ipc.as_ptr(),
                f_ipc.len(),
                t_ipc.as_ptr(),
                t_ipc.len(),
                std::ptr::null(),
                0,
                0,
                16,
            )
        };
        assert_eq!(buf.status, 0);
        let out_bytes = unsafe { slice::from_raw_parts(buf.ptr, buf.len) };
        let (_, batches) = read_ipc_batches(out_bytes).unwrap();
        let b = &batches[0];
        let cont = b
            .column_by_name("row_containment")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .value(0);
        let key_uniq = b
            .column_by_name("key_unique")
            .unwrap()
            .as_any()
            .downcast_ref::<BooleanArray>()
            .unwrap()
            .value(0);
        assert!(
            (cont - 1.0).abs() < 1e-9,
            "expected 1.0 containment, got {cont}"
        );
        assert!(key_uniq);
        crate::jcube_ipc_free_buffer(buf);
    }
}
