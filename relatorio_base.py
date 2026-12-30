"""Base dos relatórios em PDF: títulos, figuras e tabelas numeradas (fpdf2 + matplotlib)."""

from __future__ import annotations

import io
import os
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from fpdf import FPDF  # noqa: E402

PASTA_FONTES = "/usr/share/fonts/truetype/dejavu"
AVISO = ("Análise educacional baseada em dados históricos do Yahoo Finance; não constitui recomendação "
         "de investimento. Rentabilidade passada não garante rentabilidade futura.")


def pct(valor: float, casas: int = 2) -> str:
    return f"{valor:.{casas}f}%".replace(".", ",")


def num(valor: float, casas: int = 2) -> str:
    return f"{valor:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _png(fig) -> io.BytesIO:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


class _Relatorio(FPDF):
    def __init__(self, data_texto: str, titulo: str = "Relatório de Simulação de Carteira", rodape: str = AVISO):
        super().__init__(orientation="P", unit="mm", format="A4")
        self.data_texto = data_texto
        self.titulo = titulo
        self.rodape = rodape
        # As três variantes precisam existir (a itálica vem no pacote fonts-dejavu-extra); senão usa Helvetica
        self.unicode = all(os.path.exists(os.path.join(PASTA_FONTES, f))
                           for f in ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans-Oblique.ttf"))
        if self.unicode:
            self.add_font("DejaVu", "", os.path.join(PASTA_FONTES, "DejaVuSans.ttf"))
            self.add_font("DejaVu", "B", os.path.join(PASTA_FONTES, "DejaVuSans-Bold.ttf"))
            self.add_font("DejaVu", "I", os.path.join(PASTA_FONTES, "DejaVuSans-Oblique.ttf"))
            self.fonte = "DejaVu"
        else:
            self.fonte = "Helvetica"
        self.set_auto_page_break(auto=True, margin=18)
        self.set_margins(16, 16, 16)
        self.figura = 0
        self.tabela_n = 0

    def t(self, texto: str) -> str:
        """Sem a fonte DejaVu, troca símbolos fora do Latin-1."""
        if self.unicode:
            return texto
        return (texto.replace("β", "beta").replace("×", "x").replace("−", "-").replace("–", "-")
                .encode("latin-1", "replace").decode("latin-1"))

    def header(self):
        if self.page_no() == 1:
            return
        self.set_font(self.fonte, "I", 8)
        self.set_text_color(110)
        self.cell(0, 6, self.t(f"{self.titulo} · {self.data_texto}"), align="R")
        self.ln(8)
        self.set_text_color(0)

    def footer(self):
        self.set_y(-13)
        self.set_font(self.fonte, "I", 7.5)
        self.set_text_color(110)
        self.multi_cell(0, 3.6, self.t(f"{self.rodape}   Página {self.page_no()}"), align="C")
        self.set_text_color(0)

    def titulo_secao(self, texto: str, espaco_mm: float = 0):
        """`espaco_mm`: altura do conteúdo que deve ficar na mesma página do título."""
        if self.get_y() > 245 or self.get_y() + 16 + espaco_mm > self.h - 18:
            self.add_page()
        self.ln(3)
        self.set_font(self.fonte, "B", 14)
        self.set_text_color(25, 60, 120)
        self.cell(0, 9, self.t(texto), new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(25, 60, 120)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.set_text_color(0)
        self.ln(3)

    def paragrafo(self, texto: str, tamanho: float = 10.5):
        self.set_font(self.fonte, "", tamanho)
        self.multi_cell(0, 5.4, self.t(texto), new_x="LMARGIN", new_y="NEXT")
        self.ln(1.5)

    def legenda(self, prefixo: str, texto: str):
        self.set_font(self.fonte, "B", 9)
        self.set_text_color(60)
        largura = self.get_string_width(self.t(prefixo)) + 1.5
        y = self.get_y()
        self.cell(largura, 4.8, self.t(prefixo))
        self.set_font(self.fonte, "I", 9)
        self.set_xy(self.l_margin + largura, y)
        self.multi_cell(0, 4.8, self.t(texto), new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0)
        self.ln(4)

    def figura_com_legenda(self, imagem: io.BytesIO, titulo: str, explicacao: str, altura_mm: float = 92):
        if self.get_y() + altura_mm + 28 > self.h - 18:
            self.add_page()
        self.figura += 1
        self.image(imagem, x=self.l_margin, w=self.w - self.l_margin - self.r_margin, h=altura_mm,
                   keep_aspect_ratio=True)
        self.ln(1)
        self.legenda(f"Figura {self.figura} – {titulo}.", explicacao)

    def tabela(self, titulo: str, cabecalho: list, linhas: list, larguras: Optional[tuple] = None,
               fonte_dados: str = ""):
        if self.get_y() + 12 + 7 * (len(linhas) + 1) > self.h - 18:
            self.add_page()
        self.tabela_n += 1
        self.set_font(self.fonte, "B", 9)
        self.set_text_color(60)
        self.cell(0, 5, self.t(f"Tabela {self.tabela_n} – {titulo}"), new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0)
        self.set_font(self.fonte, "", 9)
        self.set_draw_color(190)
        with self.table(col_widths=larguras, text_align="CENTER", line_height=6.2,
                        headings_style=_estilo_cabecalho(self.fonte)) as tab:
            linha = tab.row()
            for c in cabecalho:
                linha.cell(self.t(c))
            for valores in linhas:
                linha = tab.row()
                for v in valores:
                    linha.cell(self.t(str(v)))
        if fonte_dados:
            self.set_font(self.fonte, "I", 8)
            self.set_text_color(110)
            self.cell(0, 5, self.t(f"Fonte: {fonte_dados}"), new_x="LMARGIN", new_y="NEXT")
            self.set_text_color(0)
        self.ln(3)


def _estilo_cabecalho(fonte: str):
    from fpdf.fonts import FontFace
    return FontFace(family=fonte, emphasis="BOLD", color=255, fill_color=(25, 60, 120))
