"""Testes do modulo_cripto (sem internet)."""
import numpy as np
import pandas as pd
import pytest

import modulo_cripto as mc


def _precos_brutos():
    # Sexta, sábado, domingo, segunda: criptos todos os dias, bolsa e câmbio só nos dias úteis
    datas = pd.to_datetime(["2026-10-16", "2026-10-17", "2026-10-18", "2026-10-19"])
    return pd.DataFrame({
        "Bitcoin": [100.0, 110.0, 120.0, 130.0], "Ethereum": [10.0, 10.0, 10.0, 11.0], "Solana": [1.0, 1.0, 1.0, 1.0],
        "Ibovespa": [200.0, np.nan, np.nan, 210.0], "Nasdaq": [50.0, np.nan, np.nan, 55.0],
        "USDBRL": [5.0, np.nan, np.nan, 5.5],
    }, index=datas)


def test_alinhar_dias_uteis_leva_fim_de_semana_para_segunda():
    a = mc.alinhar_dias_uteis(_precos_brutos())
    assert list(a.index) == [pd.Timestamp("2026-10-16"), pd.Timestamp("2026-10-19")]
    assert a.loc["2026-10-19", "Bitcoin"] == 130.0
    assert not a.isna().any().any()


def test_converter_moeda():
    a = mc.alinhar_dias_uteis(_precos_brutos())
    brl = mc.converter_moeda(a, "BRL")
    assert brl.loc["2026-10-19", "Bitcoin"] == pytest.approx(130 * 5.5)
    assert brl.loc["2026-10-19", "Ibovespa"] == 210.0
    usd = mc.converter_moeda(a, "USD")
    assert usd.loc["2026-10-16", "Ibovespa"] == pytest.approx(40.0)
    assert usd.loc["2026-10-16", "Nasdaq"] == 50.0
    with pytest.raises(ValueError):
        mc.converter_moeda(a, "EUR")


def test_base_100_comeca_no_primeiro_dia_comum():
    p = pd.DataFrame({"Bitcoin": [1.0, 2.0, 4.0], "Solana": [np.nan, 10.0, 5.0]},
                     index=pd.bdate_range("2026-01-05", periods=3))
    b = mc.base_100(p)
    assert b.index[0] == pd.Timestamp("2026-01-06")
    assert b["Bitcoin"].tolist() == [100.0, 200.0] and b["Solana"].tolist() == [100.0, 50.0]


def test_metricas_e_correlacao():
    datas = pd.bdate_range("2025-01-01", periods=253)
    rng = np.random.default_rng(7)
    ibov = 100 * np.cumprod(1 + rng.normal(0, 0.01, 253))
    p = pd.DataFrame({"Ibovespa": ibov, "Bitcoin": ibov ** 2 / 100}, index=datas)
    m = mc.metricas(p, rf_anual_pct=10.0).set_index("Ativo")
    assert m.loc["Ibovespa", "Beta vs Ibovespa"] == pytest.approx(1.0)
    assert m.loc["Bitcoin", "Beta vs Ibovespa"] == pytest.approx(2.0, abs=0.1)
    assert m.loc["Bitcoin", "Retorno no Período (%)"] == pytest.approx(100 * ((ibov[-1] / ibov[0]) ** 2 - 1))
    assert m.loc["Bitcoin", "Queda Máxima (%)"] <= m.loc["Ibovespa", "Queda Máxima (%)"] <= 0
    assert mc.correlacoes(p).loc["Bitcoin", "Ibovespa"] > 0.99
    assert (mc.drawdowns(p) <= 0).all().all()


def test_relatorio_cripto_pdf():
    from relatorio_cripto import gerar_relatorio_cripto_pdf, leitura_automatica
    datas = pd.bdate_range("2025-10-01", periods=120)
    rng = np.random.default_rng(11)
    p = pd.DataFrame({a: 100 * np.cumprod(1 + rng.normal(0, s, 120))
                      for a, s in [("Bitcoin", 0.03), ("Ethereum", 0.04), ("Ibovespa", 0.01)]}, index=datas)
    pdf = gerar_relatorio_cripto_pdf(p, "R$", "6 meses", 10.5, log=True)
    assert pdf[:4] == b"%PDF" and len(pdf) > 30000
    frases = leitura_automatica(mc.metricas(p, 10.5), mc.correlacoes(p))
    assert any("Melhor desempenho" in f for f in frases) and any("Ibovespa" in f for f in frases)
