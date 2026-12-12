use super::{graph, read_ipc_batches, write_f64_vector_ipc_stream, IpcBuffer};
use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Float32Array, Float64Array, LargeStringArray, RecordBatch,
    StringArray,
};
use arrow_schema::{DataType, Field, Schema};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

struct Stream(u64);
impl Stream {
    fn next(&mut self) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 16) as usize
    }
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

fn unit(x: &mut [f64]) {
    let norm = dot(x, x).sqrt().max(f64::EPSILON);
    for a in x {
        *a /= norm;
    }
}

fn strings(a: &ArrayRef) -> Result<Vec<&str>, String> {
    if a.null_count() > 0 {
        return Err("null graph endpoint".into());
    }
    if let Some(x) = a.as_any().downcast_ref::<StringArray>() {
        Ok((0..x.len()).map(|i| x.value(i)).collect())
    } else if let Some(x) = a.as_any().downcast_ref::<LargeStringArray>() {
        Ok((0..x.len()).map(|i| x.value(i)).collect())
    } else {
        Err("expected string graph endpoints".into())
    }
}

fn canonical(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b))
}

type Triple = (usize, usize, usize);

fn diagnostics(z: &[Vec<f64>], triples: &[Triple]) -> [f64; 4] {
    let mut result = [0.; 4];
    for &(i, j, k) in triples {
        let (pos, neg) = (dot(&z[i], &z[j]), dot(&z[i], &z[k]));
        result[0] += if pos > neg {
            1.
        } else if pos < neg {
            0.
        } else {
            0.5
        };
        result[1] += pos;
        result[2] += neg;
        result[3] += (neg - pos).exp().ln_1p();
    }
    result.map(|v| v / triples.len() as f64)
}

fn train(
    edges: &BTreeSet<(usize, usize)>,
    keys: &[i64],
    d: usize,
    epochs: usize,
    seed: u64,
) -> Result<Vec<f64>, String> {
    let n = keys.len();
    if !(1..=4096).contains(&d) || epochs > 10000 || n.saturating_mul(d) > 32_000_000 {
        return Err("invalid graph training dimensions".into());
    }
    if edges.len().saturating_mul(d).saturating_mul(epochs + 2) > 500_000_000 {
        return Err("graph training budget exceeded".into());
    }
    let mut rng = Stream(seed);
    let mut triples = Vec::with_capacity(edges.len());
    let mut saturated = BTreeSet::new();
    for &(i, j) in edges {
        for (u, v) in [(i, j), (j, i)] {
            if saturated.contains(&u) {
                continue;
            }
            let offset = rng.next() % n;
            if let Some(w) = (0..n)
                .map(|m| (m + offset) % n)
                .find(|&w| w != u && !edges.contains(&canonical(u, w)))
            {
                triples.push((u, v, w));
            } else {
                saturated.insert(u);
            }
        }
    }
    if triples.is_empty() {
        return Err("no edges with valid non-neighbours".into());
    }
    let mut z: Vec<_> = keys
        .iter()
        .map(|key| {
            let mut r = Stream(*key as u64 ^ seed);
            let mut row: Vec<_> = (0..d)
                .map(|_| (r.next() as u32 as f64) / u32::MAX as f64 - 0.5)
                .collect();
            unit(&mut row);
            row
        })
        .collect();
    let mut result = vec![triples.len() as f64];
    result.extend(diagnostics(&z, &triples));
    for _ in 0..epochs {
        for i in (1..triples.len()).rev() {
            triples.swap(i, rng.next() % (i + 1));
        }
        for &(u, v, w) in &triples {
            let rate = 0.15 / (1. + (dot(&z[u], &z[v]) - dot(&z[u], &z[w])).exp());
            let [query, positive, negative] = z
                .get_disjoint_mut([u, v, w])
                .map_err(|_| "invalid training triple")?;
            for ((a, b), f) in query
                .iter_mut()
                .zip(positive.iter_mut())
                .zip(negative.iter_mut())
            {
                let gradient = rate * *a;
                *a += rate * (*b - *f);
                *b += gradient;
                *f -= gradient;
            }
            unit(query);
            unit(positive);
            unit(negative);
        }
    }
    result.extend(diagnostics(&z, &triples));
    result.extend(z.into_iter().flatten());
    Ok(result)
}

struct GraphResult {
    ids: LargeStringArray,
    digest: String,
    values: Vec<f64>,
}

fn links(
    batches: &[RecordBatch],
    dim: usize,
    epochs: usize,
    seed: u64,
) -> Result<GraphResult, String> {
    if !(1..=4096).contains(&dim) || epochs > 10_000 {
        return Err("invalid graph training dimensions".into());
    }
    let mut ids = BTreeMap::new();
    let mut rows = Vec::new();
    for batch in batches {
        for key in ["subject_id", "object_id"] {
            if batch
                .schema()
                .fields()
                .iter()
                .filter(|f| f.name() == key)
                .count()
                != 1
            {
                return Err(format!("expected exactly one {key} column"));
            }
        }
        let src = strings(
            batch
                .column_by_name("subject_id")
                .ok_or("missing subject_id")?,
        )?;
        let dst = strings(
            batch
                .column_by_name("object_id")
                .ok_or("missing object_id")?,
        )?;
        for (u, v) in src.into_iter().zip(dst) {
            if u.is_empty() || v.is_empty() {
                return Err("empty graph endpoint".into());
            }
            ids.insert(u, 0);
            ids.insert(v, 0);
            if ids.len().saturating_mul(dim) > 32_000_000 {
                return Err("invalid graph training dimensions".into());
            }
            if u != v {
                rows.push((u, v));
            }
        }
    }
    let mut keys = Vec::with_capacity(ids.len());
    for (name, index) in &mut ids {
        *index = keys.len();
        keys.push(graph::identity_key(name));
    }
    if keys.iter().collect::<BTreeSet<_>>().len() != keys.len() {
        return Err("identity key collision".into());
    }
    let edges: BTreeSet<_> = rows
        .into_iter()
        .map(|(u, v)| canonical(ids[u], ids[v]))
        .collect();
    let values = train(&edges, &keys, dim, epochs, seed)?;
    if values.iter().any(|v| !v.is_finite()) {
        return Err("non-finite graph model".into());
    }
    let mut h = Sha256::new();
    h.update(b"jcube-undirected-v1\0");
    h.update((ids.len() as u64).to_le_bytes());
    for name in ids.keys() {
        h.update((name.len() as u64).to_le_bytes());
        h.update(name.as_bytes());
    }
    for &(a, b) in &edges {
        h.update((a as u64).to_le_bytes());
        h.update((b as u64).to_le_bytes());
    }
    Ok(GraphResult {
        ids: LargeStringArray::from_iter_values(ids.into_keys()),
        digest: format!("{:x}", h.finalize()),
        values,
    })
}

pub fn fit_graph(
    batches: &[RecordBatch],
    dim: usize,
    epochs: usize,
    seed: u32,
) -> Result<RecordBatch, String> {
    let GraphResult {
        ids,
        digest,
        values,
    } = links(batches, dim, epochs, seed as u64)?;
    let receipt = format!(
        r#"{{"model":"jcube-rust-pairwise-v1","metrics_on":"training_pairs","dim":{dim},"epochs":{epochs},"seed":{seed},"graph_sha256":"{digest}","comparisons":{},"initial":{:?},"fitted":{:?},"backend":{{"engine":"rust-graph-v1","version":"{}"}}}}"#,
        values[0] as usize,
        &values[1..5],
        &values[5..9],
        env!("CARGO_PKG_VERSION")
    );
    let coordinates = Float32Array::from_iter_values(values.into_iter().skip(9).map(|x| x as f32));
    let vectors = FixedSizeListArray::try_new(
        Arc::new(Field::new("item", DataType::Float32, false)),
        dim as i32,
        Arc::new(coordinates),
        None,
    )
    .map_err(|e| e.to_string())?;
    let schema = Schema::new_with_metadata(
        vec![
            Field::new("node_id", DataType::LargeUtf8, false),
            Field::new("embedding", vectors.data_type().clone(), false),
        ],
        HashMap::from([("jcube.training".into(), receipt)]),
    );
    RecordBatch::try_new(Arc::new(schema), vec![Arc::new(ids), Arc::new(vectors)])
        .map_err(|e| e.to_string())
}

pub fn fit_graph_ipc(
    input: &[u8],
    dim: usize,
    epochs: usize,
    seed: u32,
) -> Result<RecordBatch, String> {
    let (_, batches) = read_ipc_batches(input)?;
    fit_graph(&batches, dim, epochs, seed)
}

fn keyed_output(input: &[u8], dim: usize, epochs: usize, seed: u32) -> Result<Vec<u8>, String> {
    let result = fit_graph_ipc(input, dim, epochs, seed)?;
    let mut buf = Vec::new();
    {
        let mut writer =
            arrow_ipc::writer::StreamWriter::try_new(&mut buf, result.schema().as_ref())
                .map_err(|e| e.to_string())?;
        writer.write(&result).map_err(|e| e.to_string())?;
        writer.finish().map_err(|e| e.to_string())?;
    }
    Ok(buf)
}

fn matrix(input: &[u8]) -> Result<Vec<Vec<f64>>, String> {
    let (schema, batches) = read_ipc_batches(input)?;
    let nested = if schema.fields().len() == 1 {
        match schema.field(0).data_type() {
            arrow_schema::DataType::FixedSizeList(_, width) => Some(*width as usize),
            _ => None,
        }
    } else {
        None
    };
    let width = nested.unwrap_or(schema.fields().len());
    if width == 0 || width > 4096 {
        return Err("invalid feature count".into());
    }
    let mut rows = Vec::new();
    for batch in batches {
        let start = rows.len();
        if start.saturating_add(batch.num_rows()).saturating_mul(width) > 32_000_000 {
            return Err("input matrix too large".into());
        }
        if nested.is_some() {
            let x = batch
                .column(0)
                .as_any()
                .downcast_ref::<FixedSizeListArray>()
                .ok_or("invalid list array")?;
            if x.null_count() != 0 || x.values().null_count() != 0 {
                return Err("null feature".into());
            }
            if let Some(data) = x.values().as_any().downcast_ref::<Float32Array>() {
                rows.extend(
                    data.values()
                        .chunks_exact(width)
                        .map(|r| r.iter().map(|v| f64::from(*v)).collect::<Vec<_>>()),
                );
            } else if let Some(data) = x.values().as_any().downcast_ref::<Float64Array>() {
                rows.extend(data.values().chunks_exact(width).map(|r| r.to_vec()));
            } else {
                return Err("expected floating point embeddings".into());
            }
            if rows.len() != start + batch.num_rows() {
                return Err("inconsistent embedding rows".into());
            }
            continue;
        }
        rows.resize_with(start + batch.num_rows(), || vec![0.; width]);
        for (j, col) in batch.columns().iter().enumerate() {
            if col.null_count() > 0 {
                return Err("null feature".into());
            }
            if let Some(x) = col.as_any().downcast_ref::<Float64Array>() {
                for (i, v) in x.values().iter().enumerate() {
                    rows[start + i][j] = *v;
                }
            } else if let Some(x) = col.as_any().downcast_ref::<Float32Array>() {
                for (i, v) in x.values().iter().enumerate() {
                    rows[start + i][j] = *v as f64;
                }
            } else {
                return Err("expected floating point features".into());
            }
        }
    }
    if rows.is_empty() || rows.iter().flatten().any(|x| !x.is_finite()) {
        return Err("need at least one finite row".into());
    }
    Ok(rows)
}

fn forecast(
    rows: &[Vec<f64>],
    lookback: usize,
    steps: usize,
    epochs: usize,
) -> Result<Vec<f64>, String> {
    let n = rows.len();
    if lookback == 0
        || lookback >= n
        || lookback > 4096
        || steps == 0
        || steps > 4096
        || epochs > 10_000
    {
        return Err("invalid prediction window, steps or epochs".into());
    }
    let d = rows[0].len();
    if (n - lookback)
        .saturating_mul(epochs)
        .saturating_add(steps)
        .saturating_mul(lookback)
        .saturating_mul(d)
        > 1_000_000_000
    {
        return Err("forecast budget exceeded".into());
    }
    let mut result = vec![0.; d * steps];
    for j in 0..d {
        let center = rows.iter().map(|r| r[j]).sum::<f64>() / n as f64;
        let scale = (rows.iter().map(|r| (r[j] - center).powi(2)).sum::<f64>() / n as f64)
            .sqrt()
            .max(1e-12);
        let mut series: Vec<_> = rows.iter().map(|r| (r[j] - center) / scale).collect();
        let mut weights = vec![0.; lookback];
        weights[lookback - 1] = 1.;
        for _ in 0..epochs {
            for win in series.windows(lookback + 1) {
                let x = &win[..lookback];
                let a = 0.25 * (win[lookback] - dot(&weights, x)) / (1. + dot(x, x));
                for (w, t) in weights.iter_mut().zip(x) {
                    *w += a * t;
                }
            }
        }
        for i in 0..steps {
            let pred = dot(&weights, &series[series.len() - lookback..]);
            series.push(pred);
            result[i * d + j] = pred * scale + center;
        }
    }
    Ok(result)
}

fn projection(rows: &[Vec<f64>], d: usize, seed: u64) -> Result<Vec<f64>, String> {
    if !(1..=4096).contains(&d) || d.saturating_mul(rows.len()) > 32_000_000 {
        return Err("invalid projection width".into());
    }
    let width = rows[0].len();
    if d.saturating_mul(width).saturating_mul(rows.len()) > 1_000_000_000 {
        return Err("projection budget exceeded".into());
    }
    let weights = graph::lcg_samples(true, d * width, seed as u32)?;
    let mut result = Vec::with_capacity(d * rows.len());
    for row in rows {
        let mut projected: Vec<_> = weights
            .chunks_exact(width)
            .map(|w| w.iter().zip(row).map(|(a, b)| *a as f64 * b).sum::<f64>())
            .collect();
        unit(&mut projected);
        result.extend(projected);
    }
    Ok(result)
}

fn spectrum(mut a: Vec<Vec<f64>>) -> Result<Vec<f64>, String> {
    let n = a.len();
    let scale = a
        .iter()
        .enumerate()
        .map(|(i, row)| row[i])
        .fold(0., f64::max);
    for _ in 0..64 {
        let mut converged = true;
        for p in 0..n {
            for q in p + 1..n {
                let x = a[p][q];
                if x.abs() <= scale * 1e-13 {
                    continue;
                }
                converged = false;
                let angle = (2. * x).atan2(a[q][q] - a[p][p]) * 0.5;
                let (s, c) = angle.sin_cos();
                let (pp, qq) = (a[p][p], a[q][q]);
                a[p][p] = c * c * pp + s * s * qq - 2. * s * c * x;
                a[q][q] = s * s * pp + c * c * qq + 2. * s * c * x;
                a[p][q] = 0.;
                a[q][p] = 0.;
                let [row_p, row_q] = a.get_disjoint_mut([p, q]).map_err(|_| "invalid rotation")?;
                for (k, (u, v)) in row_p.iter_mut().zip(row_q.iter_mut()).enumerate() {
                    if k != p && k != q {
                        (*u, *v) = (c * *u - s * *v, s * *u + c * *v);
                    }
                }
                for (k, row) in a.iter_mut().enumerate() {
                    if k != p && k != q {
                        let (u, v) = (row[p], row[q]);
                        row[p] = c * u - s * v;
                        row[q] = s * u + c * v;
                    }
                }
            }
        }
        if converged {
            return Ok((0..n).map(|i| a[i][i].max(0.)).collect());
        }
    }
    Err("covariance spectrum failed to converge".into())
}

fn geometry(mut rows: Vec<Vec<f64>>, directions: usize, seed: u32) -> Result<Vec<f64>, String> {
    let n = rows.len() as f64;
    let d = rows[0].len();
    if rows.len() < 2 || rows.len().saturating_mul(d).saturating_mul(d + directions) > 1_000_000_000
    {
        return Err("geometry requires at least two rows within the work budget".into());
    }
    if !(1..=1024).contains(&directions) || d > 256 {
        return Err("geometry requires 1..256 features and 1..1024 directions".into());
    }
    let norm = rows
        .iter()
        .map(|r| (dot(r, r) / d as f64 - 1.).powi(2))
        .sum::<f64>()
        / n;
    let centers: Vec<_> = (0..d)
        .map(|j| rows.iter().map(|r| r[j]).sum::<f64>() / n)
        .collect();
    for row in &mut rows {
        for (x, m) in row.iter_mut().zip(&centers) {
            *x -= m;
        }
    }
    let cov: Vec<Vec<_>> = (0..d)
        .map(|i| {
            (0..d)
                .map(|j| rows.iter().map(|r| r[i] * r[j]).sum::<f64>() / n)
                .collect()
        })
        .collect();
    let sd: Vec<_> = (0..d)
        .map(|i| (cov[i][i] * n / (n - 1.)).sqrt().max(1e-8))
        .collect();
    let eigen = spectrum(cov)?;
    let total = eigen.iter().sum::<f64>();
    let sac = 0.5
        * (dot(&centers, &centers) + total
            - eigen.iter().map(|x| (x + 1e-4).ln()).sum::<f64>()
            - d as f64);
    let erank = if total > 0. {
        (-eigen
            .iter()
            .map(|v| {
                let p = v / total;
                p * p.max(1e-12).ln()
            })
            .sum::<f64>())
        .exp()
    } else {
        0.
    };
    for row in &mut rows {
        for (x, m) in row.iter_mut().zip(&sd) {
            *x /= m;
        }
    }
    let mut ep = 0.;
    for v in graph::lcg_samples(true, d * directions, seed)?.chunks_exact(d) {
        let mut dir: Vec<_> = v.iter().map(|&x| x as f64).collect();
        unit(&mut dir);
        let proj: Vec<_> = rows.iter().map(|r| dot(r, &dir)).collect();
        for k in 1..=8 {
            let t = k as f64 * 0.625;
            let (mut im, mut re) = (0., 0.);
            for x in &proj {
                let (s, c) = (t * x).sin_cos();
                im += s;
                re += c;
            }
            let diff = (im / n).powi(2) + (re / n - (-0.5 * t * t).exp()).powi(2);
            ep += if k == 8 { 1. } else { 2. } * diff * (-t * t).exp() * 0.625 * n;
        }
    }
    Ok(vec![erank, norm, sac, ep / directions as f64])
}

/// # Safety
/// The caller owns a readable, immutable Arrow IPC allocation for the entire synchronous call.
/// Free the returned buffer exactly once with jcube_ipc_free_buffer.
#[no_mangle]
pub unsafe extern "C" fn jcube_learning_ipc(
    ptr: *const u8,
    len: usize,
    op: u32,
    a: u32,
    b: u32,
    c: u32,
) -> IpcBuffer {
    if ptr.is_null() || len == 0 || len > isize::MAX as usize {
        return IpcBuffer::err("invalid learning IPC buffer");
    }
    graph::ffi_result(|| {
        let data = unsafe { std::slice::from_raw_parts(ptr, len) };
        let values = match op {
            1 => links(&read_ipc_batches(data)?.1, a as usize, b as usize, c as u64)?.values,
            6 => return keyed_output(data, a as usize, b as usize, c),
            2 => forecast(&matrix(data)?, a as usize, b as usize, c as usize)?,
            3 => projection(&matrix(data)?, a as usize, c as u64)?,
            4 => geometry(matrix(data)?, a as usize, c)?,
            5 => super::tail_flow::calibrate(&matrix(data)?, a, c)?,
            _ => return Err("unknown learning operation".into()),
        };
        if values.iter().any(|x| !x.is_finite()) {
            return Err("non-finite learning output".into());
        }
        write_f64_vector_ipc_stream("values", values)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn endpoints(src: Vec<&str>, dst: Vec<&str>) -> RecordBatch {
        RecordBatch::try_from_iter([
            ("subject_id", Arc::new(StringArray::from(src)) as ArrayRef),
            ("object_id", Arc::new(StringArray::from(dst)) as ArrayRef),
        ])
        .unwrap()
    }

    #[test]
    fn keyed_native_artifact_is_stable_and_matches_legacy_coordinates() {
        let first = endpoints(vec!["δ", "b"], vec!["c", "a"]);
        let second = endpoints(vec!["a", "c", "b"], vec!["b", "δ", "a"]);
        let a = fit_graph(std::slice::from_ref(&first), 5, 3, 42).unwrap();
        let b = fit_graph(&[second, first.clone()], 5, 3, 42).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.schema().metadata(), b.schema().metadata());
        assert_eq!(strings(a.column(0)).unwrap(), ["a", "b", "c", "δ"]);
        let keyed = a
            .column(1)
            .as_any()
            .downcast_ref::<FixedSizeListArray>()
            .unwrap();
        let keys = ["a", "b", "c", "δ"].map(graph::identity_key);
        let raw = train(&BTreeSet::from([(0, 1), (2, 3)]), &keys, 5, 3, 42).unwrap();
        let expected = Float32Array::from_iter_values(raw[9..].iter().map(|x| *x as f32));
        assert_eq!(
            keyed.values().as_any().downcast_ref::<Float32Array>(),
            Some(&expected)
        );
        let mut input = Vec::new();
        {
            let mut out =
                arrow_ipc::writer::FileWriter::try_new(&mut input, &first.schema()).unwrap();
            out.write(&first).unwrap();
            out.finish().unwrap();
        }
        let data = keyed_output(&input, 5, 3, 42).unwrap();
        let (schema, batches) = read_ipc_batches(&data).unwrap();
        assert_eq!(schema.metadata(), a.schema().metadata());
        assert_eq!(batches, vec![a]);
        assert!(fit_graph_ipc(b"invalid input", 5, 3, 42).is_err());
    }

    #[test]
    fn same_configuration_changes_weights() {
        let edges = BTreeSet::from([(0, 1), (2, 3)]);
        let keys = [44, 32, 68, 73];
        let a = train(&edges, &keys, 16, 0, 9).unwrap();
        let b = train(&edges, &keys, 16, 8, 9).unwrap();
        assert_eq!(&a[..5], &b[..5]);
        assert_ne!(&a[9..], &b[9..]);
        assert!(b[8] < b[4]);
        assert_eq!(b, train(&edges, &keys, 16, 8, 9).unwrap());
        assert!(train(&BTreeSet::from([(0, 1)]), &keys[..2], 16, 1, 9).is_err());
    }
    #[test]
    fn isotropic_and_collapsed() {
        let a = geometry(
            vec![vec![1., 1.], vec![-1., 1.], vec![1., -1.], vec![-1., -1.]],
            8,
            42,
        )
        .unwrap();
        assert!((a[0] - 2.).abs() < 1e-12 && a[1] == 0.);
        assert_eq!(geometry(vec![vec![0.]; 3], 2, 1).unwrap()[0], 0.);
        assert!(
            (geometry(vec![vec![1., 2.], vec![2., 4.], vec![3., 6.]], 4, 10).unwrap()[0] - 1.)
                .abs()
                < 1e-9
        );
    }
    #[test]
    fn sequence() {
        let x = vec![vec![4., 1.], vec![4., -1.], vec![4., 1.], vec![4., -1.]];
        let v = forecast(&x, 1, 2, 40).unwrap();
        assert!((v[1] - 1.).abs() < 1e-4 && (v[3] + 1.).abs() < 1e-4);
        assert_eq!(v[0], 4.);
        assert_eq!(v[2], 4.);
        assert!(forecast(&x, 4, 2, 1).is_err());
        assert!(projection(&x, 0, 0).is_err());
    }
}
