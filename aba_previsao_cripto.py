"""Sub-aba "Previsão" da aba Cripto × Índices: modelos estatísticos para acompanhar e prever preços."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import modulo_cripto as mc
import modulo_previsao_cripto as mpc
from formatacao import brl, pct

# Cor fixa por modelo (paleta categórica de referência, slots 1-5)
CORES_MODELOS = {"Passeio aleatório": "#3987e5", "GBM (tendência)": "#d95926", "GARCH(1,1)": "#199e70",
                 "AR(1)": "#c98500", "Holt": "#d55181"}


@st.cache_data(ttl=1800, show_spinner=False)
def _serie(ativo: str, moeda: str) -> pd.Series:
    """Fechamentos diários de 3 anos (todos os dias, como negocia a cripto), na moeda escolhida."""
    precos = mc.baixar_precos("3y")
    serie = precos[ativo].dropna()
    if moeda == "R$":
        serie = serie * precos["USDBRL"].ffill().reindex(serie.index).ffill().bfill()
    return serie.rename(ativo)


@st.cache_data(ttl=1800, show_spinner=False)
def _backtest(ativo: str, moeda: str, h: int, janela: int) -> pd.DataFrame:
    return mpc.backtest(_serie(ativo, moeda), h, n_origens=40, janela=janela)


def _moeda(valor: float, moeda: str) -> str:
    return brl(valor) if moeda == "R$" else brl(valor).replace("R$", "US$")


def mostrar(moeda: str):
    st.markdown("### 🔮 Previsão com Modelos Estatísticos")
    st.caption("Passeio aleatório (referência), GBM com tendência, GARCH(1,1), AR(1) nos retornos e suavização de "
               "Holt, estimados com o histórico diário. As bandas mostram onde o preço deve ficar com 50% e 90% de "
               "probabilidade segundo o modelo. O backtest abaixo mede, fora da amostra, se algum modelo prevê melhor "
               "que o passeio aleatório.")
    c1, c2, c3, c4 = st.columns(4)
    ativo = c1.selectbox("Criptomoeda:", mc.CRIPTOS, key="prev_ativo")
    h = c2.selectbox("Horizonte (dias):", [7, 14, 30, 60, 90], index=2, key="prev_h")
    janela = c3.selectbox("Janela de estimação:", [180, 365, 730], index=1, key="prev_janela",
                          format_func=lambda d: {180: "6 meses", 365: "1 ano", 730: "2 anos"}[d])
    modelo = c4.selectbox("Modelo das bandas:", mpc.MODELOS, index=2, key="prev_modelo")

    with st.spinner("Estimando os modelos..."):
        try:
            serie = _serie(ativo, moeda)
        except Exception as erro:
            st.error(f"Não foi possível obter as cotações: {erro}")
            return
        treino = serie.iloc[-(janela + 1):]
        garch = mpc.ajustar_garch(mpc.log_retornos(treino).values)
        previsoes = mpc.prever(treino, h, garch)
    p0, ultimo = float(serie.iloc[-1]), serie.index[-1]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"{ativo} em {ultimo:%d/%m/%Y}", _moeda(p0, moeda))
    m2.metric("Volatilidade GARCH (amanhã)", pct(100 * (garch["variancia_proxima"] * mpc.DIAS_ANO) ** 0.5, 1) + " a.a.")
    m3.metric("Volatilidade de longo prazo", pct(100 * (garch["variancia_longo_prazo"] * mpc.DIAS_ANO) ** 0.5, 1) + " a.a.")
    m4.metric("Persistência (α + β)", f"{garch['persistencia']:.3f}".replace(".", ","),
              help="Quanto do choque de volatilidade de hoje continua amanhã; perto de 1 = choques duradouros")

    # Leque de previsão: histórico recente + bandas do modelo escolhido + medianas dos demais
    datas = pd.date_range(ultimo + pd.Timedelta(days=1), periods=h, freq="D")
    fan = previsoes[modelo].set_index(datas)
    hist = serie.iloc[-180:]
    cor = CORES_MODELOS[modelo]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index, y=hist.values, name="Histórico", mode="lines",
                             line=dict(color="#c3c2b7", width=1.8), hovertemplate="%{x|%d/%m/%Y}: %{y:,.2f}<extra></extra>"))
    for baixo, alto, opac, rotulo in (("p05", "p95", 0.18, "Intervalo de 90%"), ("p25", "p75", 0.35, "Intervalo de 50%")):
        fig.add_trace(go.Scatter(x=list(fan.index) + list(fan.index[::-1]),
                                 y=list(fan[alto]) + list(fan[baixo][::-1]), fill="toself", mode="lines",
                                 line=dict(width=0), fillcolor=_rgba(cor, opac), name=f"{rotulo} ({modelo})",
                                 hoverinfo="skip"))
    for nome, df in previsoes.items():
        fig.add_trace(go.Scatter(x=datas, y=df["p50"].values, mode="lines", name=f"Mediana: {nome}",
                                 line=dict(color=CORES_MODELOS[nome], width=2.6 if nome == modelo else 1.6,
                                           dash="solid" if nome == modelo else "dot"),
                                 hovertemplate=f"{nome}: %{{y:,.2f}}<extra></extra>"))
    fig.update_layout(title=f"{ativo}: últimos 180 dias e previsão para {h} dias, em {moeda}", height=560,
                      hovermode="x unified", font=dict(size=14), title_font=dict(size=19),
                      legend=dict(orientation="h", yanchor="top", y=-0.12, x=0), margin=dict(t=70, l=60, r=30, b=40),
                      yaxis_title=f"Preço ({moeda})")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.18)")
    st.plotly_chart(fig, use_container_width=True, key="prev_leque")

    resumo = mpc.resumo_previsoes(previsoes, p0)
    st.markdown(f"#### Previsão para {h} dias ({datas[-1]:%d/%m/%Y})")
    st.dataframe(resumo.style.format({
        "Preço Previsto (mediana)": lambda v: _moeda(v, moeda), "Mínimo 90%": lambda v: _moeda(v, moeda),
        "Máximo 90%": lambda v: _moeda(v, moeda), "Variação Prevista (%)": lambda v: pct(v, 2, sinal=True),
        "Amplitude do IC 90% (%)": lambda v: pct(v, 1)}), hide_index=True, use_container_width=True)

    vol = 100 * (garch["variancias"] * mpc.DIAS_ANO) ** 0.5
    indice_vol = mpc.log_retornos(treino).index
    fig_v = go.Figure(go.Scatter(x=indice_vol, y=vol, mode="lines", line=dict(color=CORES_MODELOS["GARCH(1,1)"], width=1.8),
                                 name="Volatilidade condicional", hovertemplate="%{x|%d/%m/%Y}: %{y:.1f}% a.a.<extra></extra>"))
    fig_v.add_hline(y=100 * (garch["variancia_longo_prazo"] * mpc.DIAS_ANO) ** 0.5,
                    line=dict(color="rgba(128,128,128,0.8)", dash="dot"), annotation_text="longo prazo")
    fig_v.update_layout(title="Volatilidade condicional estimada pelo GARCH(1,1), anualizada", height=380,
                        font=dict(size=14), title_font=dict(size=19), yaxis_title="% a.a.", showlegend=False,
                        margin=dict(t=70, l=60, r=30, b=40))
    st.plotly_chart(fig_v, use_container_width=True, key="prev_vol")
    st.caption(f"GARCH(1,1): ω = {garch['omega']:.2e}, α = {garch['alfa']:.3f}, β = {garch['beta']:.3f}. "
               "Picos de volatilidade tendem a voltar à média de longo prazo; quanto maior α + β, mais devagar.")

    ar1 = mpc.estatisticas_ar1(treino)
    st.markdown("#### 📊 Memória dos retornos: AR(1) com p-valor")
    st.latex(r"r_t = c + \phi\, r_{t-1} + e_t \qquad t = \frac{\hat{\phi}}{EP(\hat{\phi})} \qquad "
             r"p = 2\,P\left(T_{n-2} > |t|\right)")
    a1, a2, a3 = st.columns(3)
    a1.metric("φ (autocorrelação de 1 dia)", f"{ar1['phi']:.3f}".replace(".", ","))
    a2.metric("Estatística t", f"{ar1['t']:.2f}".replace(".", ","))
    a3.metric("p-valor (H₀: φ = 0)", "< 0,0001" if ar1["p"] < 1e-4 else f"{ar1['p']:.4f}".replace(".", ","))
    st.caption(("p < 0,05: o retorno de ontem ajuda a prever o de hoje (" +
                ("momento" if ar1["phi"] > 0 else "reversão") + " de curto prazo estatisticamente significativo)."
                if ar1["p"] < 0.05 else
                "p ≥ 0,05: não há evidência de que o retorno de ontem preveja o de hoje; os retornos se comportam "
                "como um passeio aleatório, e o AR(1) não deve superar o modelo ingênuo.")
               + f" {ar1['n']} retornos diários da janela de estimação.")

    st.markdown("#### 🧪 Backtest fora da amostra")
    with st.spinner("Testando os modelos em previsões passadas..."):
        try:
            bt = _backtest(ativo, moeda, h, janela)
        except ValueError as erro:
            st.info(str(erro))
            return
    st.dataframe(bt.style.format({
        "MAE (%)": lambda v: pct(v, 2), "RMSE (%)": lambda v: pct(v, 2),
        "U de Theil": lambda v: f"{v:.2f}".replace(".", ","),
        "p-valor DM": lambda v: "—" if pd.isna(v) else ("< 0,0001" if v < 1e-4 else f"{v:.4f}".replace(".", ",")),
        "Acerto de Direção (%)": lambda v: "—" if pd.isna(v) else pct(v, 1),
        "Cobertura IC 90% (%)": lambda v: pct(v, 1)}), hide_index=True, use_container_width=True)
    melhor = bt[bt["Modelo"] != "Passeio aleatório"].sort_values("U de Theil").iloc[0]
    if melhor["U de Theil"] < 0.97:
        leitura = (f"O melhor modelo foi o **{melhor['Modelo']}**, com erro {pct(100 * (1 - melhor['U de Theil']), 1)} "
                   "menor que o do passeio aleatório nas mesmas datas.")
    else:
        leitura = ("Nenhum modelo superou o passeio aleatório de forma relevante (U de Theil ≥ 0,97): o melhor palpite "
                   "para o preço continua sendo o preço de hoje, como prevê a hipótese de mercado eficiente. O valor "
                   "dos modelos está nas bandas e na volatilidade, para dimensionar risco e posição.")
    st.info(f"{int(bt['Previsões'].iloc[0])} previsões de {h} dias, cada uma estimada só com os "
            f"{janela} dias anteriores. {leitura} Cobertura perto de 90% indica bandas bem calibradas.")
    st.caption("p-valor DM (teste de Diebold-Mariano, H₀: o modelo e o passeio aleatório têm a mesma precisão): "
               "p < 0,05 indica diferença de erro estatisticamente significativa; com U < 1 o modelo é melhor, com "
               "U > 1, pior. GARCH tem o mesmo centro do passeio aleatório, por isso não é testado (—).")


def _rgba(hexa: str, alfa: float) -> str:
    h = hexa.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alfa})"


def dados_relatorio(ativos: list, moeda: str) -> tuple:
    """Previsões e backtest de cada cripto para o relatório em PDF, com o horizonte, a janela e o modelo
    escolhidos na sub-aba Previsão. Retorna (itens, (h, janela, modelo))."""
    h = st.session_state.get("prev_h", 30)
    janela = st.session_state.get("prev_janela", 365)
    modelo = st.session_state.get("prev_modelo", "GARCH(1,1)")
    itens = []
    for ativo in ativos:
        serie = _serie(ativo, moeda)
        treino = serie.iloc[-(janela + 1):]
        garch = mpc.ajustar_garch(mpc.log_retornos(treino).values)
        try:
            bt = _backtest(ativo, moeda, h, janela)
        except ValueError:
            bt = None
        itens.append({"ativo": ativo, "serie": serie, "previsoes": mpc.prever(treino, h, garch), "garch": garch,
                      "backtest": bt, "h": h, "janela": janela, "modelo": modelo})
    return itens, (h, janela, modelo)
