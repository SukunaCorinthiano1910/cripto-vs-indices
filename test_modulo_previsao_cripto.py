"""Testes dos modelos de previsão de criptomoedas (dados simulados, sem internet)."""
import numpy as np
import pandas as pd
import pytest

import modulo_previsao_cripto as mpc


def _serie(n=800, semente=0, sigma=0.03, mu=0.0):
    rng = np.random.default_rng(semente)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(mu, sigma, n))), index=pd.date_range("2023-01-01", periods=n))


def _garch_simulado(n=3000, omega=2e-5, alfa=0.1, beta=0.85, semente=1):
    rng = np.random.default_rng(semente)
    r, s2 = np.empty(n), omega / (1 - alfa - beta)
    for t in range(n):
        r[t] = np.sqrt(s2) * rng.standard_normal()
        s2 = omega + alfa * r[t] ** 2 + beta * s2
    return r


def test_garch_recupera_parametros():
    g = mpc.ajustar_garch(_garch_simulado())
    assert g["alfa"] == pytest.approx(0.1, abs=0.05)
    assert g["beta"] == pytest.approx(0.85, abs=0.07)
    assert g["persistencia"] < 1
    acumulada = mpc.variancia_acumulada_garch(g, 30)
    assert np.all(np.diff(acumulada) > 0) and len(acumulada) == 30


def test_previsoes_tem_quantis_ordenados_e_centro_correto():
    s = _serie()
    prev = mpc.prever(s.iloc[-366:], 30)
    assert list(prev) == mpc.MODELOS
    for df in prev.values():
        assert len(df) == 30
        assert (df["p05"] <= df["p25"]).all() and (df["p25"] <= df["p50"]).all() and (df["p75"] <= df["p95"]).all()
    p0 = float(s.iloc[-1])
    assert prev["Passeio aleatório"]["p50"].iloc[-1] == pytest.approx(p0)
    assert prev["GARCH(1,1)"]["p50"].iloc[-1] == pytest.approx(p0)
    # a incerteza cresce com o horizonte
    amplitude = prev["Passeio aleatório"]["p95"] - prev["Passeio aleatório"]["p05"]
    assert amplitude.is_monotonic_increasing


def test_gbm_segue_a_tendencia():
    s = _serie(mu=0.004, sigma=0.01)
    prev = mpc.prever(s.iloc[-366:], 30)
    assert prev["GBM (tendência)"]["p50"].iloc[-1] > float(s.iloc[-1])


def test_resumo_e_backtest():
    s = _serie()
    resumo = mpc.resumo_previsoes(mpc.prever(s.iloc[-366:], 14), float(s.iloc[-1]))
    assert set(resumo["Modelo"]) == set(mpc.MODELOS)
    bt = mpc.backtest(s, 14, n_origens=20, janela=365).set_index("Modelo")
    assert bt.loc["Passeio aleatório", "U de Theil"] == pytest.approx(1.0)
    assert (bt["Previsões"] == 20).all()
    # num passeio aleatório puro, as bandas de 90% devem cobrir boa parte dos casos
    assert bt.loc["Passeio aleatório", "Cobertura IC 90% (%)"] >= 60
    with pytest.raises(ValueError):
        mpc.backtest(s.iloc[:300], 14, janela=365)


def test_relatorio_pdf_com_previsoes():
    import io
    import pdfplumber
    from relatorio_cripto import gerar_relatorio_cripto_pdf
    s = _serie()
    treino = s.iloc[-366:]
    g = mpc.ajustar_garch(mpc.log_retornos(treino).values)
    item = {"ativo": "Bitcoin", "serie": s, "previsoes": mpc.prever(treino, 14, g), "garch": g,
            "backtest": mpc.backtest(s, 14, n_origens=15, janela=365), "h": 14, "janela": 365, "modelo": "GARCH(1,1)"}
    precos = pd.DataFrame({"Bitcoin": s.values, "Ibovespa": _serie(semente=4, sigma=0.01).values},
                          index=s.index).iloc[-200:]
    pdf = gerar_relatorio_cripto_pdf(precos, "R$", "6 meses", 10.5, previsoes=[item])
    texto = "\n".join(p.extract_text() or "" for p in pdfplumber.open(io.BytesIO(pdf)).pages)
    for trecho in ("Previsão com modelos estatísticos", "Previsão de Bitcoin para 14 dias",
                   "Backtest fora da amostra – Bitcoin", "U de Theil"):
        assert trecho in texto
    assert "Leitura:" in texto and mpc.leitura_backtest(item["backtest"], 14, 365)[:20] in texto.replace("\n", " ")


def test_ar1_e_diebold_mariano():
    rng = np.random.default_rng(12)
    # AR(1) verdadeiro com φ = 0,3: p-valor pequeno; passeio aleatório: p-valor grande
    r = np.zeros(1500)
    for t in range(1, 1500):
        r[t] = 0.3 * r[t - 1] + rng.normal(0, 0.02)
    precos = pd.Series(100 * np.exp(np.cumsum(r)), index=pd.date_range("2022-01-01", periods=1500))
    est = mpc.estatisticas_ar1(precos)
    assert est["phi"] == pytest.approx(0.3, abs=0.06) and est["p"] < 0.001
    assert mpc.estatisticas_ar1(_serie(n=1500, semente=21))["p"] > 0.01
    # erros bem menores que a referência: DM rejeita H0; erros iguais: indefinido
    base = rng.normal(0, 10, 60)
    assert mpc.diebold_mariano(base * 0.3, base, 2) < 0.01
    assert np.isnan(mpc.diebold_mariano(base, base, 2))
    bt = mpc.backtest(_serie(), 14, n_origens=20, janela=365).set_index("Modelo")
    assert np.isnan(bt.loc["Passeio aleatório", "p-valor DM"])
    assert bt["p-valor DM"].drop(["Passeio aleatório", "GARCH(1,1)"]).between(0, 1).all()
