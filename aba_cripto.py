"""Aba "Cripto × Índices" do app: Bitcoin, Ethereum e Solana contra Ibovespa e Nasdaq."""
from __future__ import annotations

from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import aba_previsao_cripto
import modulo_cripto as mc
from formatacao import pct
from relatorio_cripto import gerar_relatorio_cripto_pdf


@st.cache_data(ttl=1800, show_spinner=False)
def _precos(periodo: str) -> pd.DataFrame:
    return mc.alinhar_dias_uteis(mc.baixar_precos(periodo))


def _layout(fig: go.Figure, titulo: str, eixo_y: str, altura: int = 520, log: bool = False):
    fig.update_layout(
        title=titulo, height=altura, hovermode="x unified", font=dict(size=14), title_font=dict(size=19),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title_text=""),
        margin=dict(t=90, l=60, r=30, b=50), yaxis_title=eixo_y, xaxis_title=None)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.18)", type="log" if log else "linear")


def mostrar():
    st.subheader("₿ Criptomoedas × Ibovespa e Nasdaq")
    st.caption("Bitcoin, Ethereum e Solana contra o Ibovespa e o Nasdaq Composite, todos na mesma moeda pelo "
               "câmbio do dia. Séries alinhadas nos dias úteis (o movimento do fim de semana das criptos entra na "
               "segunda-feira). Fonte: Yahoo Finance.")

    # Filtros em uma linha, acima dos gráficos
    c1, c2, c3, c4 = st.columns([1.2, 1, 1, 2.4])
    rotulo_periodo = c1.selectbox("Período:", list(mc.PERIODOS), index=list(mc.PERIODOS).index("1 ano"),
                                  key="cripto_periodo")
    moeda = c2.radio("Moeda:", ["R$", "US$"], horizontal=True, key="cripto_moeda")
    rf = c3.number_input("Rf p/ Sharpe (% a.a.)", value=10.5 if moeda == "R$" else 4.25, step=0.25,
                         key=f"cripto_rf_{moeda}", help="CDI/Selic em reais; T-Note em dólares")
    escolhidos = c4.multiselect("Ativos:", list(mc.ATIVOS), default=list(mc.ATIVOS), key="cripto_ativos")
    escala_log = st.toggle("Escala logarítmica", value=mc.PERIODOS[rotulo_periodo] in ("2y", "5y", "max"),
                           key="cripto_log", help="Em períodos longos as criptos sobem dezenas de vezes; a escala "
                                                  "logarítmica mostra variações percentuais iguais com a mesma altura.")
    if not escolhidos:
        st.info("Escolha ao menos um ativo.")
        return

    with st.spinner("Buscando cotações de criptomoedas, índices e câmbio..."):
        try:
            precos = _precos(mc.PERIODOS[rotulo_periodo])
            convertidos = mc.converter_moeda(precos, "BRL" if moeda == "R$" else "USD")
        except Exception as erro:
            st.error(f"Não foi possível obter as cotações: {erro}")
            return
    selecionados = convertidos[[a for a in escolhidos if a in convertidos]]
    try:
        base = mc.base_100(selecionados)
    except ValueError as erro:
        st.error(str(erro))
        return
    tabela = mc.metricas(selecionados.loc[base.index[0]:], rf)
    inicio, fim = base.index[0], base.index[-1]
    if rotulo_periodo == "Máximo" and "Solana" in escolhidos:
        st.caption(f"No período máximo a comparação começa em {inicio:%d/%m/%Y}, primeiro dia com cotação de todos "
                   "os ativos escolhidos (a Solana começou a ser negociada em abril de 2020).")

    sub_analise, sub_previsao, sub_pdf = st.tabs(["📈 Análise", "🔮 Previsão", "📄 Relatório em PDF"])
    with sub_analise:
        _analise(selecionados, base, tabela, inicio, fim, moeda, rf, escala_log)
    with sub_previsao:
        aba_previsao_cripto.mostrar(moeda)
    with sub_pdf:
        _relatorio(selecionados, moeda, rotulo_periodo, rf, escala_log, inicio, fim)


def _analise(selecionados, base, tabela, inicio, fim, moeda, rf, escala_log):
    # Números principais
    cols = st.columns(len(tabela))
    for col, (_, linha) in zip(cols, tabela.iterrows()):
        col.metric(f"{linha['Ativo']} · vol. {pct(linha['Volatilidade Anual (%)'], 0)} a.a.",
                   pct(linha["Retorno no Período (%)"], 1, sinal=True))

    # 1. Desempenho em base 100
    fig = go.Figure()
    for ativo in base.columns:
        fig.add_trace(go.Scatter(
            x=base.index, y=base[ativo], name=ativo, mode="lines",
            line=dict(color=mc.CORES[ativo], width=2.4 if ativo in mc.INDICES else 2),
            hovertemplate=f"{ativo}: %{{y:.1f}}<extra></extra>"))
    fig.add_hline(y=100, line=dict(color="rgba(128,128,128,0.6)", width=1, dash="dot"))
    _layout(fig, f"Desempenho em base 100, em {moeda} ({inicio:%d/%m/%Y} a {fim:%d/%m/%Y})", "Base 100",
            altura=580, log=escala_log)
    st.plotly_chart(fig, use_container_width=True, key="cripto_base100")
    st.caption("Todos partem de 100 no primeiro dia; 150 significa alta de 50% no período e 80, queda de 20%.")

    # 2. Quedas a partir do topo
    dd = mc.drawdowns(selecionados.loc[inicio:])
    fig_dd = go.Figure()
    for ativo in dd.columns:
        fig_dd.add_trace(go.Scatter(
            x=dd.index, y=dd[ativo], name=ativo, mode="lines", line=dict(color=mc.CORES[ativo], width=2),
            hovertemplate=f"{ativo}: %{{y:.1f}}%<extra></extra>"))
    _layout(fig_dd, "Queda a partir do topo anterior (drawdown)", "% abaixo da máxima", altura=430)
    st.plotly_chart(fig_dd, use_container_width=True, key="cripto_drawdown")

    # 3. Tabela de risco e retorno
    st.markdown("#### Risco e retorno no período")
    formato = {c: (lambda v: pct(v, 2)) for c in tabela.columns if c.endswith("(%)")}
    formato.update({"Sharpe": lambda v: f"{v:.2f}".replace(".", ","),
                    "Beta vs Ibovespa": lambda v: "—" if pd.isna(v) else f"{v:.2f}".replace(".", ",")})
    st.dataframe(tabela.style.format(formato), hide_index=True, use_container_width=True)
    st.caption(f"Retorno anualizado composto; volatilidade dos retornos diários × √252; Sharpe com Rf de "
               f"{pct(rf, 2)} a.a.; beta = Cov(ativo, Ibovespa) / Var(Ibovespa), em {moeda}.")

    # 4. Correlação dos retornos diários
    if len(selecionados.columns) >= 2:
        corr = mc.correlacoes(selecionados.loc[inicio:])
        fig_c = go.Figure(go.Heatmap(
            z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1,
            colorscale=[[0, "#3987e5"], [0.5, "#8a8985"], [1, "#d95926"]],
            text=[[f"{v:.2f}".replace(".", ",") for v in linha] for linha in corr.values],
            texttemplate="%{text}", textfont=dict(size=15),
            hovertemplate="%{y} × %{x}: %{text}<extra></extra>", xgap=2, ygap=2,
            colorbar=dict(title="Correlação")))
        fig_c.update_layout(title="Correlação dos retornos diários", height=470, font=dict(size=14),
                            title_font=dict(size=19), margin=dict(t=70, l=60, r=30, b=40))
        fig_c.update_yaxes(autorange="reversed")
        st.plotly_chart(fig_c, use_container_width=True, key="cripto_correlacao")
        st.caption("Perto de 1: andam juntos (pouca diversificação). Perto de 0: independentes. Negativa: "
                   "tendem a andar em sentidos opostos.")

    with st.expander("📋 Cotações usadas (convertidas)"):
        st.dataframe(selecionados.loc[inicio:].sort_index(ascending=False).style.format("{:,.2f}"),
                     use_container_width=True)


def _relatorio(selecionados, moeda, rotulo_periodo, rf, escala_log, inicio, fim):
    st.markdown("### 📄 Relatório em PDF")
    st.caption("Resumo com risco e retorno de cada ativo e leitura automática dos números, gráficos de base 100, "
               "drawdown, risco × retorno e correlação, e a previsão de cada criptomoeda (gráfico com bandas, "
               "tabela por modelo e backtest), com figuras numeradas e legendas. Usa o período, a moeda, a Rf e os "
               "ativos escolhidos no topo da aba, e o horizonte, a janela e o modelo da sub-aba Previsão.")
    criptos = [a for a in selecionados.columns if a in mc.CRIPTOS]
    config_prev = (st.session_state.get("prev_h", 30), st.session_state.get("prev_janela", 365),
                   st.session_state.get("prev_modelo", "GARCH(1,1)"))
    chave = (tuple(selecionados.columns), moeda, rotulo_periodo, rf, escala_log, str(fim), config_prev)
    st.write(f"**Configuração atual:** {', '.join(selecionados.columns)} · {rotulo_periodo} "
             f"({inicio:%d/%m/%Y} a {fim:%d/%m/%Y}) · {moeda} · Rf {pct(rf, 2)} a.a."
             + (" · escala logarítmica" if escala_log else "")
             + (f" · previsão de {config_prev[0]} dias, janela de {config_prev[1]} dias, bandas do {config_prev[2]}"
                if criptos else ""))
    if st.button("📝 Gerar relatório em PDF", key="cripto_gerar_pdf", type="primary"):
        with st.spinner("Montando gráficos e páginas do relatório..."):
            try:
                itens = aba_previsao_cripto.dados_relatorio(criptos, moeda)[0] if criptos else None
                st.session_state["cripto_pdf"] = (chave, gerar_relatorio_cripto_pdf(
                    selecionados, moeda, rotulo_periodo, rf, escala_log, previsoes=itens))
            except Exception as erro:
                st.error(f"Não foi possível gerar o relatório: {erro}")
    salvo = st.session_state.get("cripto_pdf")
    if salvo and salvo[0] == chave:
        st.success("Relatório pronto.")
        st.download_button("⬇️ Baixar relatório (PDF)", salvo[1], mime="application/pdf",
                           file_name=f"cripto_x_indices_{date.today():%Y-%m-%d}.pdf", key="cripto_baixar_pdf")
    elif salvo:
        st.info("Os filtros mudaram desde o último relatório; gere de novo para usar a configuração atual.")
