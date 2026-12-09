"""Tests for Arrow-first zero-copy bridge, DuckDBConnector Arrow methods, and ArrowIpcSharedTensor views."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pytest

torch = pytest.importorskip("torch")

from event_jepa_cube import (  # noqa: E402
    ArrowBatchLoader,
    ArrowCSRSequence,
    ArrowIpcSharedTensor,
    DuckDBConnector,
    arrow_array_to_numpy,
    arrow_array_to_torch,
    encode_string_list_arrow,
    fixed_size_list_to_numpy,
    fixed_size_list_to_torch,
    list_array_to_csr_torch,
    numpy_to_fixed_size_list,
    query_arrow,
    read_arrow_ipc_mmap,
    stream_arrow,
    torch_to_fixed_size_list,
    transform_arrow_sql,
    write_arrow_ipc,
)
from examples.hyper_platonic_hospital import arrow_view_to_padded_tensors, load_dual_view_arrow  # noqa: E402
from examples.platonic_hospital_jepa import load_dual_view_admissions  # noqa: E402


def test_arrow_1d_and_2d_zero_copy_pointer_equality() -> None:
    arr = pa.array([1.5, 2.5, 3.5, 4.5], type=pa.float32())
    np_view = arrow_array_to_numpy(arr)
    t_view = arrow_array_to_torch(arr)
    assert arr.buffers()[1].address == np_view.ctypes.data == t_view.data_ptr()
    assert not np_view.flags.writeable

    t_writable = arrow_array_to_torch(arr, writable=True)
    assert t_writable.data_ptr() != arr.buffers()[1].address
    t_writable[0] = 99.0
    assert float(arr[0].as_py()) == 1.5

    mat = np.arange(12, dtype=np.float32).reshape(4, 3)
    fsl = numpy_to_fixed_size_list(mat)
    assert fsl.values.buffers()[1].address == mat.ctypes.data
    mat_back = fixed_size_list_to_numpy(fsl)
    t_back = fixed_size_list_to_torch(fsl)
    assert mat_back.shape == (4, 3)
    assert fsl.values.buffers()[1].address == mat_back.ctypes.data == t_back.data_ptr()

    src_t = torch.arange(10, dtype=torch.float64).reshape(2, 5)
    fsl_t = torch_to_fixed_size_list(src_t)
    assert fsl_t.values.buffers()[1].address == src_t.data_ptr()


def test_arrow_rejects_nulls_and_multi_chunk_when_disallowed() -> None:
    with_nulls = pa.array([1.0, None, 3.0], type=pa.float32())
    with pytest.raises(ValueError, match="nulls"):
        arrow_array_to_numpy(with_nulls)

    chunked = pa.chunked_array([pa.array([1, 2], type=pa.int64()), pa.array([3, 4], type=pa.int64())])
    with pytest.raises(ValueError, match="single-chunk"):
        arrow_array_to_numpy(chunked, allow_chunk_combine=False)
    combined = arrow_array_to_numpy(chunked, allow_chunk_combine=True)
    assert combined.tolist() == [1, 2, 3, 4]


def test_encode_string_list_and_csr_slice_padded() -> None:
    seqs = pa.array(
        [
            ["a", "b", "c"],
            ["d", "unseen"],
            ["a", "b", "c", "d", "a"],
        ],
        type=pa.list_(pa.string()),
    )
    vocab = ["a", "b", "c", "d"]
    encoded = encode_string_list_arrow(seqs, vocab, unknown_id=4)
    assert encoded.to_pylist() == [[0, 1, 2], [3, 4], [0, 1, 2, 3, 0]]

    csr = list_array_to_csr_torch(encoded)
    assert isinstance(csr, ArrowCSRSequence)
    assert csr.num_sequences == 3
    assert csr.lengths.tolist() == [3, 2, 5]
    assert encoded.values.buffers()[1].address == csr.values.data_ptr()

    # Tail slicing into max_len=4 with pad_value=4
    padded, kept = csr.slice_padded(max_len=4, pad_value=4, tail=True)
    assert kept.tolist() == [3, 2, 4]
    assert padded.tolist() == [
        [0, 1, 2, 4],
        [3, 4, 4, 4],
        [1, 2, 3, 0],
    ]

    # Sliced input ListArray works identically
    sliced_enc = encode_string_list_arrow(seqs.slice(1, 2), vocab, unknown_id=4)
    assert sliced_enc.to_pylist() == [[3, 4], [0, 1, 2, 3, 0]]


def test_duckdb_arrow_sql_mmap_ipc_and_batch_loader(tmp_path: Path) -> None:
    with duckdb.connect(":memory:") as con:
        tbl = query_arrow(
            con,
            "SELECT range::INT64 AS id, "
            "[range::FLOAT4, (range * 2)::FLOAT4]::FLOAT4[2] AS vec "
            "FROM range(10) WHERE range >= $lo",
            params={"lo": 2},
        )
        assert tbl.num_rows == 8
        assert tbl["id"].chunk(0).buffers()[1].address == arrow_array_to_torch(tbl["id"]).data_ptr()

        batches = list(stream_arrow(con, "SELECT range::INT32 AS x FROM range(7)", batch_size=3))
        assert [b.num_rows for b in batches] == [3, 3, 1]

    transformed = transform_arrow_sql(
        {"src": tbl},
        "SELECT id, vec FROM src WHERE id >= 6 ORDER BY id",
    )
    assert transformed["id"].to_pylist() == [6, 7, 8, 9]

    ipc_path = tmp_path / "data.arrow"
    write_arrow_ipc(transformed, ipc_path)
    mmap_tbl = read_arrow_ipc_mmap(ipc_path)
    assert mmap_tbl["id"].chunk(0).buffers()[1].address == arrow_array_to_torch(mmap_tbl["id"]).data_ptr()

    loader = ArrowBatchLoader(mmap_tbl, batch_size=2)
    loaded = list(loader)
    assert len(loaded) == 2
    assert loaded[0]["id"].tolist() == [6, 7]  # type: ignore[union-attr]
    assert loaded[1]["vec"].shape == (2, 2)  # type: ignore[union-attr]


def test_arrow_ipc_shared_tensor_writable_numpy_and_torch(tmp_path: Path) -> None:
    path = tmp_path / "weights.arrow"
    shared = ArrowIpcSharedTensor(path, shape=(3, 4), dtype="float32", create=True)
    np_view = shared.to_numpy()
    t_view = shared.to_torch()
    try:
        assert np_view.flags.writeable
        assert np_view.ctypes.data == t_view.data_ptr()

        t_view[1, 2] = 7.25
        assert np_view[1, 2] == pytest.approx(7.25)
        shared.flush()
        reloaded = shared.read_arrow().column("values").chunk(0).to_numpy(zero_copy_only=True).reshape(3, 4)
        assert reloaded[1, 2] == pytest.approx(7.25)
    finally:
        del t_view, np_view
        shared.unlink()


def test_duckdb_connector_arrow_methods() -> None:
    with DuckDBConnector() as conn:
        arrow_src = pa.table(
            {
                "sequence_id": ["s1", "s1", "s2"],
                "timestamp": [1.0, 3.0, 2.0],
                "embedding": [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
            }
        )
        conn.register_arrow("event_sequences", arrow_src)
        out = conn.load_sequences_arrow()
        assert out.num_rows == 3
        q_out = conn.query_arrow("SELECT sequence_id, count(*)::INT64 AS n FROM event_sequences GROUP BY 1 ORDER BY 1")
        assert q_out["n"].to_pylist() == [2, 1]
        stream_batches = list(
            conn.stream_arrow("SELECT timestamp FROM event_sequences ORDER BY timestamp", batch_size=2)
        )
        assert [b.num_rows for b in stream_batches] == [2, 1]


def test_arrow_hospital_loader_matches_legacy_on_synthetic_db(tmp_path: Path) -> None:
    db_path = tmp_path / "mini_hosp.db"
    admit = datetime(2024, 1, 10, 8, 0, 0)
    with duckdb.connect(str(db_path)) as con:
        con.execute(
            "CREATE TABLE agg_tb_capta_internacao_cain ("
            "source_db VARCHAR, id_cd_internacao BIGINT, id_cd_paciente BIGINT, "
            "in_situacao INT, dh_admissao_hosp TIMESTAMP, dh_finalizacao TIMESTAMP)"
        )
        con.execute(
            "INSERT INTO agg_tb_capta_internacao_cain VALUES ('GOHOSP-CNU', 101, 5001, 2, ?, ?)",
            [admit, admit + timedelta(days=10)],
        )
        # Create minimal tables required by load_dual_view_admissions / load_dual_view_arrow
        con.execute(
            "CREATE TABLE agg_tb_capta_evolucao_caev (source_db VARCHAR, id_cd_internacao BIGINT, "
            "id_cd_evolucao BIGINT, fl_evolucao VARCHAR, dh_evolucao TIMESTAMP, "
            "dh_cadastro TIMESTAMP, dh_atualizacao TIMESTAMP)"
        )
        con.execute(
            "INSERT INTO agg_tb_capta_evolucao_caev VALUES "
            "('GOHOSP-CNU', 101, 1, '1', ?, ?, ?), ('GOHOSP-CNU', 101, 2, '3', ?, ?, ?)",
            [
                admit + timedelta(hours=2),
                admit + timedelta(hours=2),
                admit + timedelta(hours=2),
                admit + timedelta(hours=10),
                admit + timedelta(hours=10),
                admit + timedelta(hours=10),
            ],
        )
        con.execute(
            "CREATE TABLE agg_tb_capta_hist_leitos_cahl (source_db VARCHAR, id_cd_internacao BIGINT, "
            "id_cd_localizacao BIGINT, id_cd_origem VARCHAR, dh_de TIMESTAMP, "
            "dh_cadastro TIMESTAMP, dh_atualizacao TIMESTAMP)"
        )
        con.execute(
            "CREATE TABLE agg_tb_capta_inter_cait (source_db VARCHAR, id_cd_internacao BIGINT, "
            "id_cd_capta_inter BIGINT, fl_tipo VARCHAR, dh_cadastro TIMESTAMP)"
        )
        con.execute(
            "CREATE TABLE agg_tb_capta_dados_cli_ccli (source_db VARCHAR, id_cd_internacao BIGINT, "
            "id_cd_dado_cli BIGINT, ds_codigo_proced VARCHAR, dh_procedimento TIMESTAMP, dh_cadastro TIMESTAMP)"
        )
        con.execute(
            "INSERT INTO agg_tb_capta_dados_cli_ccli VALUES "
            "('GOHOSP-CNU', 101, 11, '31309054', ?, ?), ('GOHOSP-CNU', 101, 12, '31005470', ?, ?)",
            [
                admit + timedelta(hours=5),
                admit + timedelta(hours=5),
                admit + timedelta(hours=20),
                admit + timedelta(hours=20),
            ],
        )
        con.execute(
            "CREATE TABLE agg_tb_capta_internacao_dispositivos_cidi (source_db VARCHAR, id_cd_internacao BIGINT, "
            "id_cd_capta_dispositivo BIGINT, id_cd_tipo_dispositivo VARCHAR, "
            "dh_inicio TIMESTAMP, dh_cadastro TIMESTAMP)"
        )
        con.execute(
            "CREATE TABLE agg_tb_capta_av_exame_caex (source_db VARCHAR, id_cd_internacao BIGINT, "
            "id_cd_avexame BIGINT, id_cd_tipo_exame VARCHAR, dt_realizacao TIMESTAMP, dh_cadastro TIMESTAMP)"
        )
        con.execute(
            "CREATE TABLE agg_tb_capta_av_especialista_caae (source_db VARCHAR, id_cd_internacao BIGINT, "
            "id_cd_avesp BIGINT, id_cd_especialidade VARCHAR, dt_realizacao TIMESTAMP, dh_cadastro TIMESTAMP)"
        )

    legacy = load_dual_view_admissions(db_path, "GOHOSP-CNU")
    tbl = load_dual_view_arrow(db_path, "GOHOSP-CNU", cache_dir=tmp_path)
    assert tbl.num_rows == len(legacy) == 1
    assert float(tbl["rem_days"][0].as_py()) == pytest.approx(legacy[0].remaining_days)

    vocab_a = {"evolution:1": 0, "evolution:3": 1}
    toks, dts, spans, lens = arrow_view_to_padded_tensors(tbl["va_tokens"], tbl["va_hours"], vocab_a, max_len=4)
    assert toks.tolist() == [[0, 1, 2, 2]]
    assert lens.tolist() == [2]
    assert dts[0, 1].item() == pytest.approx(8.0)
    assert spans[0].item() == pytest.approx(8.0 / 72.0)

    # Reload via mmap cache
    tbl_cached = load_dual_view_arrow(db_path, "GOHOSP-CNU", cache_dir=tmp_path)
    assert tbl_cached.num_rows == 1
