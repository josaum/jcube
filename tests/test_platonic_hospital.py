from pathlib import Path

import duckdb

from examples.platonic_hospital import SOURCE, load_cohort


def test_cohort_enforces_cutoff_lineage_unique_observations_and_patient_scope(tmp_path: Path) -> None:
    path = tmp_path / "hospital.duckdb"
    with duckdb.connect(str(path)) as con:
        con.execute(
            """
            CREATE TABLE agg_tb_capta_internacao_cain AS
            SELECT nr AS id_cd_internacao, CASE WHEN nr = 2 THEN 1 ELSE nr END AS id_cd_paciente,
                   DATE '2020-01-01' + nr::INT AS dh_admissao_hosp,
                   ?::VARCHAR AS source_db, 2 AS in_situacao
            FROM range(1, 6) AS i(nr)
            """,
            [SOURCE],
        )
        con.execute(
            """
            CREATE TABLE agg_tb_capta_evo_status_caes AS
            SELECT id_cd_internacao, source_db, dh_admissao_hosp + 10 AS dh_desospitalizacao
            FROM agg_tb_capta_internacao_cain
            """
        )
        con.execute(
            """
            CREATE TABLE agg_tb_capta_hist_leitos_cahl AS
            SELECT id_cd_internacao, source_db, id AS id_cd_localizacao,
                   CASE WHEN id_cd_internacao = 3 AND id = 1 THEN 1 ELSE NULL END AS id_cd_evolucao,
                   dh_admissao_hosp + id::INT AS dh_de, dh_admissao_hosp + id::INT AS dh_cadastro,
                   NULL::TIMESTAMP AS dh_atualizacao, id AS id_cd_origem,
                   NULL::VARCHAR AS fl_uso_drogavasoativa, NULL::VARCHAR AS fl_ventilacao_mec,
                   NULL::VARCHAR AS fl_uti_naoaplica, NULL::VARCHAR AS fl_instabilidade_clinic
            FROM agg_tb_capta_internacao_cain CROSS JOIN range(1, 3) AS obs(id)
            """
        )
        con.execute(
            """
            CREATE TABLE agg_tb_capta_evolucao_caev AS
            SELECT id_cd_internacao, source_db, id AS id_cd_evolucao,
                   dh_admissao_hosp + id::INT AS dh_evolucao, dh_admissao_hosp + id::INT AS dh_cadastro,
                   CASE WHEN (id_cd_internacao = 4 AND id = 2) OR id = 3 THEN dh_admissao_hosp + 7
                        ELSE NULL END AS dh_atualizacao,
                   id AS fl_evolucao, NULL::INT AS id_cd_classificacao_evo,
                   NULL::INT AS id_cd_tipo_grau_consciencia, NULL::INT AS fl_consciente,
                   NULL::INT AS fl_deambula, NULL::INT AS fl_afebril, NULL::INT AS fl_tem_medicamentos,
                   NULL::INT AS fl_tem_exames, NULL::INT AS fl_tem_av_especialista
            FROM agg_tb_capta_internacao_cain CROSS JOIN range(1, 4) AS obs(id)
            """
        )
        con.execute(
            """
            INSERT INTO agg_tb_capta_evolucao_caev
            SELECT * REPLACE (10 AS fl_evolucao) FROM agg_tb_capta_evolucao_caev
            WHERE id_cd_internacao = 5 AND id_cd_evolucao = 1
            """
        )
        con.execute(
            """
            INSERT INTO agg_tb_capta_evolucao_caev
            SELECT * REPLACE ('unrelated' AS source_db, NULL AS dh_atualizacao)
            FROM agg_tb_capta_evolucao_caev WHERE id_cd_internacao = 4 AND id_cd_evolucao = 3
            """
        )

    cohort = load_cohort(path)
    assert [day.isoformat() for day in cohort.days] == ["2020-01-02"]
    assert cohort.remaining.tolist() == [3.0]
    assert [record[0] for record in cohort.clinical[0]] == ["2", "1"]
    assert [record[0] for record in cohort.beds[0]] == ["2", "1"]
