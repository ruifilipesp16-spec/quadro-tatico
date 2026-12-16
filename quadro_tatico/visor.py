"""Janela Pygame: quadro tático com replay, trajetos, forma da equipa,
controlo do espaço, mapa de calor, setas de passe, linha defensiva e,
quando os dados vêm de um vídeo, o vídeo por cima do quadro.

O desenho do campo está na classe Desenho, que não depende da janela:
a mesma classe serve para a janela e para exportar clipes."""

from __future__ import annotations

import bisect
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pygame

from . import analise
from .dados import COMPRIMENTO, FPS, LARGURA, Jogo

# Cores
FUNDO = (24, 16, 32)
FUNDO_TOPO = (78, 22, 62)
FUNDO_PAINEL = (36, 24, 46)
RELVA_A = (30, 72, 52)
RELVA_B = (27, 66, 48)
LINHAS = (205, 225, 210)
TEXTO = (240, 236, 245)
TEXTO_FRACO = (160, 150, 175)
AMARELO = (247, 214, 64)
CASA = (245, 245, 245)
FORA = (96, 160, 255)
COR_EQUIPA = [CASA, FORA]  # lista: muda para as cores das camisolas quando os dados vêm de vídeo
ESPACO_EQUIPA = ((214, 178, 84), (64, 118, 196))
NOME_EQUIPA = ("Casa", "Fora")

MODOS = ("Trajetos", "Forma da equipa", "Controlo do espaço", "Mapa de calor", "Estatísticas")
SEGUNDOS_TRAJETO = 3
SEGUNDOS_CALOR = 60
SEGUNDOS_PASSE = 4
MINUTOS_ESTATISTICAS = 5
VELOCIDADES = (0.25, 0.5, 1, 2, 4, 8, 16)

PAINEL_L = 330
TOPO = 70
RODAPE = 90
MARGEM = 30


def _tempo(seg: float) -> str:
    seg = max(seg, 0)
    return f"{int(seg // 60):02d}:{seg % 60:04.1f}"


def _fonte(tamanho: int, negrito: bool = True, mono: bool = False) -> pygame.font.Font:
    nomes = "dejavusansmono,consolas,monospace" if mono else "dejavusans,segoeui,arial"
    return pygame.font.SysFont(nomes, tamanho, bold=negrito)


def _rampa_calor() -> np.ndarray:
    paragens = np.array([0.0, 0.15, 0.4, 0.7, 1.0])
    cores = np.array([
        [20, 10, 40, 0],
        [90, 30, 150, 140],
        [200, 50, 120, 200],
        [250, 140, 40, 235],
        [255, 240, 120, 255],
    ], dtype=float)
    x = np.linspace(0, 1, 256)
    return np.stack([np.interp(x, paragens, cores[:, c]) for c in range(4)], axis=1).astype(np.uint8)


def usar_cores(jogo: Jogo) -> None:
    """Usa as cores das camisolas, clareando as muito escuras para se verem na relva."""
    if not jogo.cores:
        COR_EQUIPA[:] = [CASA, FORA]
        return
    novas = []
    for c in jogo.cores:
        c = np.array(c, dtype=float)
        lum = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
        if lum < 110:
            c = c + (255 - c) * (110 - lum) / 145
        novas.append(tuple(int(v) for v in np.clip(c, 0, 255)))
    if np.abs(np.array(novas[0]) - np.array(novas[1])).sum() < 60:
        novas = [CASA, FORA]
    COR_EQUIPA[:] = novas


def para_bytes(sup: pygame.Surface) -> bytes:
    conv = getattr(pygame.image, "tobytes", None) or pygame.image.tostring
    return conv(sup, "RGB")


@dataclass
class Estado:
    imagem: float = 0.0
    modo: int = 0
    selecionado: int | None = None
    passes: bool = True
    linha_def: bool = False
    video: bool = True
    analisada: int = 0   # equipa que estou a analisar


class LeitorVideo:
    """Lê imagens do vídeo original pelo tempo, de forma eficiente quando se avança."""

    def __init__(self, caminho: str):
        import cv2
        self.cv2 = cv2
        self.caminho = caminho
        self.cap = cv2.VideoCapture(caminho)
        if not self.cap.isOpened():
            raise RuntimeError(f"Não consegui abrir o vídeo {caminho}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.largura = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.altura = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.ultimo = -1
        self.imagem = None
        self.cache: dict[tuple[int, tuple[int, int]], pygame.Surface] = {}

    def obter(self, t: float, tamanho: tuple[int, int]) -> pygame.Surface | None:
        i = int(round(t * self.fps))
        i = min(max(i, 0), self.n - 1)
        if i != self.ultimo:
            if self.ultimo < i <= self.ultimo + 8:
                for _ in range(i - self.ultimo - 1):
                    self.cap.grab()
            else:
                self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, i)
            ok, img = self.cap.read()
            if not ok:
                return None
            self.ultimo = i
            self.imagem = img
            self.cache.clear()
        chave = (i, tamanho)
        if chave not in self.cache:
            img = self.cv2.resize(self.imagem, tamanho, interpolation=self.cv2.INTER_AREA)
            img = self.cv2.cvtColor(img, self.cv2.COLOR_BGR2RGB)
            self.cache = {chave: pygame.image.frombuffer(img.tobytes(), tamanho, "RGB").copy()}
        return self.cache[chave]


class Desenho:
    """Desenha o campo e tudo o que está em cima dele, numa escala (píxeis por metro)."""

    def __init__(self, jogo: Jogo, est: analise.Estatisticas, k: float):
        self.jogo = jogo
        self.est = est
        self.k = k
        usar_cores(jogo)
        self.eventos = analise.eventos_jogo(jogo, est)
        self.f_tab = None
        self._analisada = 0
        self.tamanho = (int(COMPRIMENTO * k), int(LARGURA * k))
        self.fundo = self._desenhar_campo()
        self.controlo = analise.ControloEspaco(resolucao=0.5)
        self.rampa = _rampa_calor()
        self.f_numero = _fonte(max(12, int(k * 1.8)))
        self.fins_passe = [p[1] for p in est.passes]
        # Valores calculados no último desenho, para o painel.
        self.pct_espaco = 50.0
        self.area = [0.0, 0.0]
        self.linhas: list = [None, None]

    def p(self, x: float, y: float) -> tuple[int, int]:
        return int(x * self.k), int(y * self.k)

    def _desenhar_campo(self) -> pygame.Surface:
        k = self.k
        s = pygame.Surface(self.tamanho)
        faixas = 14
        for i in range(faixas):
            r = pygame.Rect(int(i * self.tamanho[0] / faixas), 0,
                            int(self.tamanho[0] / faixas) + 1, self.tamanho[1])
            s.fill(RELVA_A if i % 2 == 0 else RELVA_B, r)

        p = self.p
        w = max(1, int(k / 6))
        pygame.draw.rect(s, LINHAS, s.get_rect(), w)
        pygame.draw.line(s, LINHAS, p(52.5, 0), p(52.5, 68), w)
        pygame.draw.circle(s, LINHAS, p(52.5, 34), int(9.15 * k), w)
        pygame.draw.circle(s, LINHAS, p(52.5, 34), max(2, int(k / 3)))
        for lado in (0, 1):
            x0 = 0 if lado == 0 else 105
            sinal = 1 if lado == 0 else -1
            area = pygame.Rect(0, 0, int(16.5 * k), int(40.32 * k))
            area.centery = int(34 * k)
            pequena = pygame.Rect(0, 0, int(5.5 * k), int(18.32 * k))
            pequena.centery = int(34 * k)
            if lado == 0:
                area.left = pequena.left = 0
            else:
                area.right = pequena.right = s.get_width()
            pygame.draw.rect(s, LINHAS, area, w)
            pygame.draw.rect(s, LINHAS, pequena, w)
            pygame.draw.circle(s, LINHAS, p(x0 + sinal * 11, 34), max(2, int(k / 3)))
            arco = pygame.Rect(0, 0, int(18.3 * k), int(18.3 * k))
            arco.center = p(x0 + sinal * 11, 34)
            ang = np.arccos(5.5 / 9.15)
            if lado == 0:
                pygame.draw.arc(s, LINHAS, arco, -ang, ang, w)
            else:
                pygame.draw.arc(s, LINHAS, arco, np.pi - ang, np.pi + ang, w)
        return s

    # ---------- camadas ----------
    def _camada_espaco(self, f: int) -> pygame.Surface:
        dona, self.pct_espaco = self.controlo.calcular(self.jogo.pos[f], self.jogo.equipa)
        rgb = np.array(ESPACO_EQUIPA, dtype=np.uint8)[dona]
        sup = pygame.surfarray.make_surface(rgb)
        sup = pygame.transform.scale(sup, self.tamanho)
        sup.set_alpha(120)
        return sup

    def _camada_calor(self, f: int, selecionado: int | None) -> pygame.Surface:
        ini = max(0, f - SEGUNDOS_CALOR * FPS)
        if selecionado is not None:
            pts = self.jogo.pos[ini:f + 1:2, selecionado]
            suave = 1.5
        else:
            pts = self.jogo.pos[ini:f + 1:5][:, self.jogo.equipa == self._analisada].reshape(-1, 2)
            suave = 1.2
        h = analise.mapa_calor(pts, resolucao=0.5, suavizar=suave)
        h = np.sqrt(h)
        cores = self.rampa[(h * 255).astype(np.uint8)]
        sup = pygame.Surface(h.shape, pygame.SRCALPHA)
        pygame.surfarray.blit_array(sup, cores[:, :, :3])
        alfa = pygame.surfarray.pixels_alpha(sup)
        alfa[:] = cores[:, :, 3]
        del alfa
        return pygame.transform.smoothscale(sup, self.tamanho)

    def _trajetos(self, camada: pygame.Surface, f: int, selecionado: int | None) -> None:
        ini = max(0, f - SEGUNDOS_TRAJETO * FPS)
        pos = self.jogo.pos[ini:f + 1:2]
        for j in range(pos.shape[1]):
            pts = pos[:, j]
            pts = pts[~np.isnan(pts).any(axis=1)]
            if len(pts) < 2:
                continue
            cor = AMARELO if j == selecionado else COR_EQUIPA[self.jogo.equipa[j]]
            coords = [(float(x) * self.k, float(y) * self.k) for x, y in pts]
            n = len(coords)
            for i in range(1, n):
                alfa = int(30 + 170 * i / n)
                pygame.draw.line(camada, (*cor, alfa), coords[i - 1], coords[i], 2)

    def _formas(self, camada: pygame.Surface | None, f: int) -> None:
        for e in (0, 1):
            sel = (self.jogo.equipa == e) & ~self.jogo.guarda_redes
            vertices, self.area[e] = analise.forma_equipa(self.jogo.pos[f, sel])
            if vertices is None or camada is None:
                continue
            pts = [(float(x) * self.k, float(y) * self.k) for x, y in vertices]
            pygame.draw.polygon(camada, (*COR_EQUIPA[e], 40), pts)
            pygame.draw.polygon(camada, (*COR_EQUIPA[e], 230), pts, 2)

    def _ponto_passe(self, f: int, jogador: int) -> np.ndarray:
        b = self.jogo.bola[f]
        return b if not np.isnan(b[0]) else self.jogo.pos[f, jogador]

    def _setas_passe(self, camada: pygame.Surface, f: int) -> None:
        fim = bisect.bisect_right(self.fins_passe, f)
        ini = bisect.bisect_left(self.fins_passe, f - SEGUNDOS_PASSE * FPS)
        for inicio_f, fim_f, de, para in self.est.passes[ini:fim]:
            if fim_f - inicio_f > 5 * FPS:
                continue  # a bola esteve parada ou fora de jogo; não é um passe a desenhar
            a = self._ponto_passe(inicio_f, de)
            b = self._ponto_passe(fim_f, para)
            if np.isnan(a).any() or np.isnan(b).any():
                continue
            idade = (f - fim_f) / (SEGUNDOS_PASSE * FPS)
            alfa = int(255 * (1 - idade) ** 0.7)
            cor = (*COR_EQUIPA[self.jogo.equipa[de]], alfa)
            pa = np.array(self.p(*a), dtype=float)
            pb = np.array(self.p(*b), dtype=float)
            v = pb - pa
            comp = np.linalg.norm(v)
            if comp < 4:
                continue
            u = v / comp
            ponta = max(8.0, self.k * 1.4)
            base = pb - u * ponta
            normal = np.array([-u[1], u[0]])
            esp = max(2, int(self.k / 4))
            pygame.draw.line(camada, cor, pa.tolist(), base.tolist(), esp)
            pygame.draw.polygon(camada, cor, [pb.tolist(), (base + normal * ponta * 0.5).tolist(),
                                              (base - normal * ponta * 0.5).tolist()])

    def _linhas_defensivas(self, camada: pygame.Surface) -> None:
        for e, linha in enumerate(self.linhas):
            if linha is None:
                continue
            px = int(linha[0] * self.k)
            cor = (*COR_EQUIPA[e], 210)
            traco = max(6, int(self.k))
            for y in range(0, self.tamanho[1], traco * 2):
                pygame.draw.line(camada, cor, (px, y), (px, min(y + traco, self.tamanho[1])), 2)

    # ---------- campo completo ----------
    def campo(self, est: Estado) -> pygame.Surface:
        f = int(est.imagem)
        jogo = self.jogo
        self._analisada = est.analisada
        if est.modo == 4:
            # Calcular na mesma forma e linhas para o painel, e desenhar a tabela.
            self._formas(None, f)
            self.linhas = analise.linhas_defensivas(jogo.pos[f], jogo.equipa, jogo.guarda_redes)
            return self.tabela(est, self.tamanho)
        sup = self.fundo.copy()

        if est.modo == 2:
            sup.blit(self._camada_espaco(f), (0, 0))
        elif est.modo == 3:
            sup.blit(self._camada_calor(f, est.selecionado), (0, 0))

        camada = pygame.Surface(self.tamanho, pygame.SRCALPHA)
        if est.modo == 0:
            self._trajetos(camada, f, est.selecionado)
        self._formas(camada if est.modo == 1 else None, f)
        self.linhas = analise.linhas_defensivas(jogo.pos[f], jogo.equipa, jogo.guarda_redes)
        if est.linha_def:
            self._linhas_defensivas(camada)
        if est.passes:
            self._setas_passe(camada, f)
        sup.blit(camada, (0, 0))

        raio = max(4, int(self.k * 0.75))
        dono = int(self.est.dono[f])
        for j in range(jogo.pos.shape[1]):
            x, y = jogo.pos[f, j]
            if np.isnan(x):
                continue
            c = self.p(x, y)
            pygame.draw.circle(sup, (10, 10, 10), (c[0] + 1, c[1] + 2), raio)
            pygame.draw.circle(sup, COR_EQUIPA[jogo.equipa[j]], c, raio)
            if j == dono:
                pygame.draw.circle(sup, AMARELO, c, raio + 3, 2)
            if j == est.selecionado:
                pygame.draw.circle(sup, AMARELO, c, raio + 6, 3)
                pygame.draw.line(sup, AMARELO, (c[0], c[1] - raio - 6), (c[0], c[1] - raio - 22), 2)
                t = self.f_numero.render(jogo.numero[j], True, AMARELO)
                sup.blit(t, t.get_rect(midbottom=(c[0], c[1] - raio - 22)))

        bx, by = jogo.bola[f]
        if not np.isnan(bx):
            c = self.p(bx, by)
            pygame.draw.circle(sup, AMARELO, c, raio + 4, 3)
            pygame.draw.circle(sup, AMARELO, c, max(2, raio // 2))
        return sup

    def tabela(self, est: Estado, tamanho: tuple[int, int]) -> pygame.Surface:
        """Estatísticas do jogo desde o início até ao momento atual, por equipa."""
        f = int(est.imagem)
        jogo = self.jogo
        w, h = tamanho
        sup = pygame.Surface(tamanho)
        sup.fill((30, 21, 40))
        r = analise.resumo_jogo(self.eventos, self.est, f)

        def pct(v, tot):
            return f"{v} ({v / tot * 100:.0f}%)" if tot else str(v)

        def num(v, casas=0):
            return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{casas}f}"

        at = r["ataques"]
        linhas: list[tuple[str, ...]] = [
            ("#", "ATAQUE"),
            ("Posse de bola", f"{r['posse'][0]:.0f}%", f"{r['posse'][1]:.0f}%"),
            ("Passes", str(r["passes"][0]), str(r["passes"][1])),
            ("Média de passes por jogada", num(r["media_passes"][0], 1), num(r["media_passes"][1], 1)),
            ("Remates", str(r["remates"][0]), str(r["remates"][1])),
            ("Remates à baliza", str(r["remates_baliza"][0]), str(r["remates_baliza"][1])),
            ("Ataques (entradas no último terço)", str(at[0]), str(at[1])),
        ]
        for l, nome in enumerate(("Ataques pela esquerda", "Ataques pelo centro", "Ataques pela direita")):
            linhas.append(("  " + nome, pct(r["ataques_lado"][0][l], at[0]), pct(r["ataques_lado"][1][l], at[1])))
        linhas += [
            ("#", "DEFESA"),
            ("Recuperações de bola", str(r["recuperacoes"][0]), str(r["recuperacoes"][1])),
            ("Remates sofridos", str(r["remates"][1]), str(r["remates"][0])),
            ("Remates sofridos à baliza", str(r["remates_baliza"][1]), str(r["remates_baliza"][0])),
            ("Linha defensiva média (m da baliza)", num(r["linha_def"][0]), num(r["linha_def"][1])),
            ("Área média da equipa (m²)", num(r["area"][0]), num(r["area"][1])),
            ("#", "FÍSICO"),
            ("Distância percorrida (km)", num(r["distancia"][0], 1), num(r["distancia"][1], 1)),
        ]
        n_secoes = sum(1 for l in linhas if l[0] == "#")
        unidades = 0.5 + 1.4 + 1.1 + (len(linhas) - n_secoes) + n_secoes * 1.25 + 0.4
        alt = max(14, int(h / unidades))
        # Letra pelo espaço vertical, mas sem passar a largura da coluna dos nomes.
        tam = max(10, int(alt * 0.56))
        mais_longo = max((l[0] for l in linhas if l[0] != "#"), key=len)
        while tam > 10 and _fonte(tam, negrito=False).size(mais_longo)[0] > w * 0.55:
            tam -= 1
        if self.f_tab is None or self.f_tab[0] != tam:
            self.f_tab = (tam, _fonte(tam, negrito=False), _fonte(tam), _fonte(int(tam * 1.15)))
        _, f_n, f_b, f_t = self.f_tab
        x_nome = int(w * 0.04)
        x_col = [int(w * 0.60), int(w * 0.80)]
        y = int(alt * 0.5)
        sup.blit(f_t.render(f"Estatísticas do jogo  ·  até {_tempo(jogo.tempo[f])}", True, AMARELO), (x_nome, y))
        y += int(alt * 1.4)
        # Cabeçalho com os nomes; a equipa analisada fica destacada.
        larg_col = int(w * 0.2)
        for e in (0, 1):
            rc = pygame.Rect(x_col[e] - int(w * 0.02), y - int(alt * 0.2), larg_col, int(alt * 1.0))
            if e == est.analisada:
                pygame.draw.rect(sup, AMARELO, rc, 2, border_radius=6)
            pygame.draw.circle(sup, COR_EQUIPA[e], (x_col[e] + 5, y + alt // 3), max(4, tam // 3))
            nome = jogo.nome(e)
            fonte_nome = f_b if f_b.size(nome)[0] <= larg_col - 24 else f_n
            while fonte_nome.size(nome)[0] > larg_col - 24 and len(nome) > 3:
                nome = nome[:-2] + "…"
            sup.blit(fonte_nome.render(nome, True, COR_EQUIPA[e]), (x_col[e] + 16, y))
        y += int(alt * 1.1)
        for linha in linhas:
            if linha[0] == "#":
                y += int(alt * 0.25)
                sup.blit(f_b.render(linha[1], True, AMARELO), (x_nome, y))
                pygame.draw.line(sup, (80, 62, 95), (x_nome, y + alt - 3), (w - x_nome, y + alt - 3))
                y += alt
                continue
            sup.blit(f_n.render(linha[0], True, TEXTO), (x_nome, y))
            for e in (0, 1):
                cor = TEXTO if e != est.analisada else AMARELO
                sup.blit((f_b if e == est.analisada else f_n).render(linha[1 + e], True, cor), (x_col[e], y))
            y += alt
        return sup

    def distancia_linha(self, e: int) -> float | None:
        linha = self.linhas[e]
        if linha is None:
            return None
        x, lado = linha
        return x if lado == "esq" else COMPRIMENTO - x


class Visor:
    def __init__(self, jogo: Jogo, est: analise.Estatisticas, escala: float | None = None):
        pygame.display.init()
        pygame.font.init()
        pygame.display.set_caption("Quadro Tático")
        self.jogo = jogo
        self.est = est
        self.estado = Estado()
        self.video = LeitorVideo(jogo.video) if jogo.video else None
        prop_video = self.video.altura / self.video.largura if self.video else 0.0

        if escala is None:
            info = pygame.display.Info()
            if info.current_w > 0 and info.current_h > 0:
                livre_w = info.current_w - PAINEL_L - 2 * MARGEM - 40
                livre_h = info.current_h - TOPO - RODAPE - 2 * MARGEM - 80
                escala = min(livre_w / COMPRIMENTO, livre_h / (LARGURA + COMPRIMENTO * prop_video))
                escala = float(np.clip(escala, 4, 12))
            else:
                escala = 10.0
        self.desenho = Desenho(jogo, est, escala)
        largura_campo = self.desenho.tamanho[0]
        self.zona_video = pygame.Rect(MARGEM, TOPO, largura_campo, int(largura_campo * prop_video))
        topo_campo = (self.zona_video.bottom + 12) if self.video else TOPO + MARGEM // 2
        self.campo = pygame.Rect(MARGEM, topo_campo, *self.desenho.tamanho)
        largura = self.campo.right + MARGEM + PAINEL_L
        altura = self.campo.bottom + RODAPE
        self.ecra = pygame.display.set_mode((largura, altura))

        self.a_tocar = True
        self.vel_idx = VELOCIDADES.index(1)
        self.a_arrastar = False

        self.f_titulo = _fonte(26)
        self.f_normal = _fonte(18)
        self.f_pequena = _fonte(14, negrito=False)
        self.f_mono = _fonte(16, mono=True)

        self.barra = pygame.Rect(self.campo.left + 170, self.campo.bottom + 45,
                                 self.campo.width - 170 - 110, 6)
        self.botoes: list[tuple[pygame.Rect, str]] = []

    # ---------- desenho ----------
    def desenhar(self) -> None:
        f = int(self.estado.imagem)
        self.ecra.fill(FUNDO)
        if self.estado.modo == 4:
            # Estatísticas: a tabela ocupa o lugar do vídeo e do campo.
            zona = self.zona_video.union(self.campo) if self.video else self.campo
            self.desenho.campo(self.estado)
            self.ecra.blit(self.desenho.tabela(self.estado, zona.size), zona)
        else:
            if self.video and self.estado.video:
                img = self.video.obter(float(self.jogo.tempo[f]), self.zona_video.size)
                if img is not None:
                    self.ecra.blit(img, self.zona_video)
            self.ecra.blit(self.desenho.campo(self.estado), self.campo)
        self._desenhar_topo(f)
        self._desenhar_painel(f)
        self._desenhar_rodape(f)

    def _desenhar_topo(self, f: int) -> None:
        t = self.f_titulo.render(MODOS[self.estado.modo], True, AMARELO)
        self.ecra.blit(t, (MARGEM, 20))
        if self.jogo.video:
            info = f"{self.jogo.titulo or 'Vídeo'}   {_tempo(self.jogo.tempo[f])}"
        else:
            info = f"{int(self.jogo.periodo[f])}.ª parte   {_tempo(self.jogo.tempo[f])}"
        t = self.f_normal.render(info, True, TEXTO)
        self.ecra.blit(t, t.get_rect(topright=(self.campo.right, 26)))

    def _linha_stat(self, y: int, nome: str, a: str, b: str) -> int:
        x0 = self.campo.right + MARGEM
        self.ecra.blit(self.f_normal.render(nome, True, TEXTO), (x0, y))
        for i, val in enumerate((a, b)):
            xx = x0 + 160 + i * 72
            pygame.draw.circle(self.ecra, COR_EQUIPA[i], (xx, y + 11), 5)
            self.ecra.blit(self.f_normal.render(val, True, COR_EQUIPA[i]), (xx + 10, y))
        return y + 34

    def _botao(self, r: pygame.Rect, texto: str, ativo: bool, chave: str) -> None:
        pygame.draw.rect(self.ecra, AMARELO if ativo else (60, 45, 75), r, border_radius=6)
        t = self.f_pequena.render(texto, True, (20, 15, 25) if ativo else TEXTO)
        self.ecra.blit(t, (r.x + 10, r.centery - t.get_height() // 2))
        self.botoes.append((r, chave))

    def _desenhar_painel(self, f: int) -> None:
        x0 = self.campo.right + MARGEM
        topo = self.zona_video.top if self.video else self.campo.top
        painel = pygame.Rect(self.campo.right + 15, topo, PAINEL_L - 15, self.campo.bottom - topo)
        pygame.draw.rect(self.ecra, FUNDO_PAINEL, painel, border_radius=10)
        d = self.desenho
        est = self.estado

        y = painel.top + 12
        self.botoes = []
        a = est.analisada
        rb = pygame.Rect(x0, y, painel.width - 30, 32)
        pygame.draw.rect(self.ecra, (60, 45, 75), rb, border_radius=6)
        pygame.draw.rect(self.ecra, AMARELO, rb, 2, border_radius=6)
        pygame.draw.circle(self.ecra, COR_EQUIPA[a], (rb.x + 14, rb.centery), 6)
        texto = f"A analisar: {self.jogo.nome(a)}"
        while self.f_normal.size(texto)[0] > rb.width - 70 and len(texto) > 14:
            texto = texto[:-2] + "…"
        self.ecra.blit(self.f_normal.render(texto, True, TEXTO), (rb.x + 26, rb.y + 6))
        self.ecra.blit(self.f_pequena.render("T", True, AMARELO), (rb.right - 20, rb.y + 8))
        self.botoes.append((rb, "equipa"))
        y += 46
        self.ecra.blit(self.f_normal.render("Estimativas", True, TEXTO), (x0, y))
        y += 26
        self.ecra.blit(self.f_pequena.render(f"posse e passes: últimos {MINUTOS_ESTATISTICAS} min",
                                             True, TEXTO_FRACO), (x0, y))
        y += 30
        r = analise.resumo_janela(self.est, f - MINUTOS_ESTATISTICAS * 60 * FPS, f)
        y = self._linha_stat(y, "Posse", f"{r['posse'][0]:.0f}%", f"{r['posse'][1]:.0f}%")
        y = self._linha_stat(y, "Passes", str(r["passes"][0]), str(r["passes"][1]))
        y = self._linha_stat(y, "Área (m²)", f"{d.area[0]:.0f}", f"{d.area[1]:.0f}")
        if est.linha_def:
            dl = [d.distancia_linha(e) for e in (0, 1)]
            y = self._linha_stat(y, "Linha def.", *[("—" if v is None else f"{v:.0f} m") for v in dl])
        if est.modo == 2:
            y = self._linha_stat(y, "Espaço", f"{d.pct_espaco:.0f}%", f"{100 - d.pct_espaco:.0f}%")

        y += 6
        pygame.draw.line(self.ecra, (70, 55, 85), (x0, y), (painel.right - 15, y))
        y += 14
        if est.selecionado is not None:
            j = est.selecionado
            v = self.est.velocidade[f, j]
            nome = f"Jogador {self.jogo.numero[j]} ({NOME_EQUIPA[self.jogo.equipa[j]]})"
            self.ecra.blit(self.f_normal.render(nome, True, AMARELO), (x0, y))
            y += 30
            vel = "—" if np.isnan(v) else f"{v:.0f} km/h"
            self.ecra.blit(self.f_normal.render("Velocidade", True, TEXTO), (x0, y))
            self.ecra.blit(self.f_normal.render(vel, True, AMARELO), (x0 + 160, y))
            y += 28
            dist = self.est.distancia_acum[f + 1, j] / 1000
            self.ecra.blit(self.f_normal.render("Distância", True, TEXTO), (x0, y))
            self.ecra.blit(self.f_normal.render(f"{dist:.2f} km", True, AMARELO), (x0 + 160, y))
        else:
            for linha in ("Clica num jogador para ver", "a velocidade e a distância."):
                self.ecra.blit(self.f_pequena.render(linha, True, TEXTO_FRACO), (x0, y))
                y += 20

        # Botões
        largura_b = painel.width - 30
        extras = [("P Passes", est.passes, "passes"), ("L Linha def.", est.linha_def, "linha")]
        if self.video:
            extras.append(("V Vídeo", est.video, "video"))
        y = painel.bottom - len(MODOS) * 34 - 34 - 76
        for i, nome in enumerate(MODOS):
            self._botao(pygame.Rect(x0, y, largura_b, 28), f"{i + 1}  {nome}", i == est.modo, f"modo{i}")
            y += 34
        lb = (largura_b - 6 * (len(extras) - 1)) // len(extras)
        for i, (texto, ativo, chave) in enumerate(extras):
            self._botao(pygame.Rect(x0 + i * (lb + 6), y, lb, 28), texto, ativo, chave)
        y += 40
        for linha in ("Espaço: pausa   ←/→: 5 s   Shift: 30 s",
                      "↑/↓: velocidade   S: captura",
                      "E: exportar 15 s   T: mudar de equipa"):
            self.ecra.blit(self.f_pequena.render(linha, True, TEXTO_FRACO), (x0, y))
            y += 19

    def _desenhar_rodape(self, f: int) -> None:
        y = self.barra.centery
        self.ecra.blit(self.f_normal.render("REPLAY", True, TEXTO), (self.campo.left, y - 11))
        vel = VELOCIDADES[self.vel_idx]
        estado = "▶" if self.a_tocar else "❚❚"
        t = self.f_pequena.render(f"{estado} {vel:g}x", True, TEXTO_FRACO)
        self.ecra.blit(t, (self.campo.left + 85, y - 8))
        pygame.draw.rect(self.ecra, (80, 70, 95), self.barra, border_radius=3)
        frac = f / max(1, self.jogo.n_imagens - 1)
        feito = self.barra.copy()
        feito.width = int(self.barra.width * frac)
        pygame.draw.rect(self.ecra, AMARELO, feito, border_radius=3)
        pygame.draw.circle(self.ecra, AMARELO, (feito.right, y), 8)
        t = self.f_mono.render(_tempo(self.jogo.tempo[f]), True, TEXTO)
        self.ecra.blit(t, (self.barra.right + 20, y - 9))

    # ---------- interação ----------
    def saltar_para(self, f: float) -> None:
        self.estado.imagem = float(np.clip(f, 0, self.jogo.n_imagens - 1))

    def _alternar(self, chave: str) -> None:
        est = self.estado
        if chave.startswith("modo"):
            est.modo = int(chave[4:])
        elif chave == "passes":
            est.passes = not est.passes
        elif chave == "linha":
            est.linha_def = not est.linha_def
        elif chave == "video" and self.video:
            est.video = not est.video
        elif chave == "equipa":
            est.analisada = 1 - est.analisada

    def _clique(self, pos: tuple[int, int]) -> None:
        for r_b, chave in self.botoes:
            if r_b.collidepoint(pos):
                self._alternar(chave)
                return
        if self.barra.inflate(0, 24).collidepoint(pos):
            self.a_arrastar = True
            self._arrastar(pos)
            return
        if self.campo.collidepoint(pos):
            f = int(self.estado.imagem)
            x = (pos[0] - self.campo.left) / self.desenho.k
            y = (pos[1] - self.campo.top) / self.desenho.k
            d = np.linalg.norm(self.jogo.pos[f] - np.array([x, y]), axis=1)
            d = np.where(np.isnan(d), np.inf, d)
            j = int(np.argmin(d))
            self.estado.selecionado = j if d[j] < 2.5 else None

    def _arrastar(self, pos: tuple[int, int]) -> None:
        frac = (pos[0] - self.barra.left) / self.barra.width
        self.saltar_para(np.clip(frac, 0, 1) * (self.jogo.n_imagens - 1))

    def captura(self, caminho: Path | None = None) -> Path:
        if caminho is None:
            pasta = Path("capturas")
            pasta.mkdir(exist_ok=True)
            caminho = pasta / f"quadro_{int(self.estado.imagem):06d}_{self.estado.modo + 1}.png"
        pygame.image.save(self.ecra, str(caminho))
        return caminho

    def _exportar_daqui(self, segundos: float = 15) -> None:
        from .exportar import exportar_clipe
        pasta = Path("clipes")
        pasta.mkdir(exist_ok=True)
        f = int(self.estado.imagem)
        caminho = pasta / f"clipe_{f:06d}_{self.estado.modo + 1}.mp4"
        aviso = self.f_titulo.render(f"A exportar {segundos:g} s para {caminho}...", True, AMARELO)
        caixa = pygame.Surface((aviso.get_width() + 40, aviso.get_height() + 30))
        caixa.fill(FUNDO_PAINEL)
        caixa.blit(aviso, (20, 15))
        self.ecra.blit(caixa, caixa.get_rect(center=self.campo.center))
        pygame.display.flip()
        exportar_clipe(self.jogo, self.est, Estado(**vars(self.estado)), segundos, caminho)
        print(f"Clipe guardado em {caminho}")

    def correr(self) -> None:
        relogio = pygame.time.Clock()
        teclas_extra = {pygame.K_p: "passes", pygame.K_l: "linha", pygame.K_v: "video", pygame.K_t: "equipa"}
        while True:
            dt = relogio.tick(60) / 1000
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    pygame.quit()
                    return
                if ev.type == pygame.KEYDOWN:
                    shift = ev.mod & pygame.KMOD_SHIFT
                    salto = (30 if shift else 5) * FPS
                    if ev.key in (pygame.K_ESCAPE, pygame.K_q):
                        pygame.quit()
                        return
                    elif ev.key == pygame.K_SPACE:
                        self.a_tocar = not self.a_tocar
                    elif ev.key == pygame.K_RIGHT:
                        self.saltar_para(self.estado.imagem + salto)
                    elif ev.key == pygame.K_LEFT:
                        self.saltar_para(self.estado.imagem - salto)
                    elif ev.key == pygame.K_UP:
                        self.vel_idx = min(self.vel_idx + 1, len(VELOCIDADES) - 1)
                    elif ev.key == pygame.K_DOWN:
                        self.vel_idx = max(self.vel_idx - 1, 0)
                    elif ev.key == pygame.K_s:
                        print(f"Captura guardada em {self.captura()}")
                    elif ev.key == pygame.K_e:
                        self._exportar_daqui()
                        relogio.tick()
                    elif ev.key in teclas_extra:
                        self._alternar(teclas_extra[ev.key])
                    elif pygame.K_1 <= ev.key <= pygame.K_5:
                        self.estado.modo = ev.key - pygame.K_1
                if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                    self._clique(ev.pos)
                if ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
                    self.a_arrastar = False
                if ev.type == pygame.MOUSEMOTION and self.a_arrastar:
                    self._arrastar(ev.pos)
            if self.a_tocar and not self.a_arrastar:
                self.saltar_para(self.estado.imagem + dt * FPS * VELOCIDADES[self.vel_idx])
                if self.estado.imagem >= self.jogo.n_imagens - 1:
                    self.a_tocar = False
            self.desenhar()
            pygame.display.flip()


def sem_janela() -> None:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
