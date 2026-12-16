"""Janela Pygame: quadro tático com replay, trajetos, forma da equipa,
controlo do espaço, mapa de calor e estatísticas."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pygame

from . import analise
from .dados import COMPRIMENTO, FPS, LARGURA, Jogo

# Cores
FUNDO = (24, 16, 32)
FUNDO_PAINEL = (36, 24, 46)
RELVA_A = (30, 72, 52)
RELVA_B = (27, 66, 48)
LINHAS = (205, 225, 210)
TEXTO = (240, 236, 245)
TEXTO_FRACO = (160, 150, 175)
AMARELO = (247, 214, 64)
CASA = (245, 245, 245)
FORA = (96, 160, 255)
COR_EQUIPA = (CASA, FORA)
ESPACO_EQUIPA = ((214, 178, 84), (64, 118, 196))
NOME_EQUIPA = ("Casa", "Fora")

MODOS = ("Trajetos", "Forma da equipa", "Controlo do espaço", "Mapa de calor")
SEGUNDOS_TRAJETO = 3
SEGUNDOS_CALOR = 60
MINUTOS_ESTATISTICAS = 5
VELOCIDADES = (0.25, 0.5, 1, 2, 4, 8, 16)

PAINEL_L = 330
TOPO = 70
RODAPE = 90
MARGEM = 30


def _tempo(seg: float) -> str:
    seg = max(seg, 0)
    return f"{int(seg // 60):02d}:{seg % 60:04.1f}"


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


class Visor:
    def __init__(self, jogo: Jogo, est: analise.Estatisticas, escala: float | None = None):
        pygame.display.init()
        pygame.font.init()
        pygame.display.set_caption("Quadro Tático")
        if escala is None:
            info = pygame.display.Info()
            if info.current_w > 0 and info.current_h > 0:
                escala = min((info.current_w - PAINEL_L - 2 * MARGEM - 40) / COMPRIMENTO,
                             (info.current_h - TOPO - RODAPE - 2 * MARGEM - 80) / LARGURA)
                escala = float(np.clip(escala, 6, 12))
            else:
                escala = 10.0
        self.k = escala
        self.campo = pygame.Rect(MARGEM, TOPO + MARGEM // 2, int(COMPRIMENTO * escala), int(LARGURA * escala))
        largura = self.campo.right + MARGEM + PAINEL_L
        altura = self.campo.bottom + RODAPE
        self.ecra = pygame.display.set_mode((largura, altura))

        self.jogo = jogo
        self.est = est
        self.imagem = 0.0
        self.a_tocar = True
        self.vel_idx = VELOCIDADES.index(1)
        self.modo = 0
        self.selecionado: int | None = None
        self.a_arrastar = False
        self.controlo = analise.ControloEspaco(resolucao=0.5)
        self.rampa = _rampa_calor()
        self.pct_espaco = 50.0
        self.area = [0.0, 0.0]

        self.f_titulo = pygame.font.SysFont("dejavusans,arial", 26, bold=True)
        self.f_normal = pygame.font.SysFont("dejavusans,arial", 18, bold=True)
        self.f_pequena = pygame.font.SysFont("dejavusans,arial", 14)
        self.f_mono = pygame.font.SysFont("dejavusansmono,consolas,monospace", 16)

        self.fundo_campo = self._desenhar_campo()
        self.barra = pygame.Rect(self.campo.left + 170, self.campo.bottom + 45,
                                 self.campo.width - 170 - 110, 6)
        self.botoes: list[tuple[pygame.Rect, int]] = []

    # ---------- conversões ----------
    def px(self, x: float, y: float) -> tuple[int, int]:
        return int(self.campo.left + x * self.k), int(self.campo.top + y * self.k)

    # ---------- campo ----------
    def _desenhar_campo(self) -> pygame.Surface:
        k = self.k
        s = pygame.Surface(self.campo.size)
        faixas = 14
        for i in range(faixas):
            r = pygame.Rect(int(i * self.campo.width / faixas), 0,
                            int(self.campo.width / faixas) + 1, self.campo.height)
            s.fill(RELVA_A if i % 2 == 0 else RELVA_B, r)

        def p(x, y):
            return int(x * k), int(y * k)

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
            baliza = pygame.Rect(0, 0, int(1.5 * k), int(7.32 * k))
            baliza.centery = int(34 * k)
            if lado == 0:
                area.left = pequena.left = 0
                baliza.right = 0
            else:
                area.right = pequena.right = baliza.left = s.get_width()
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
        sup = pygame.transform.scale(sup, self.campo.size)
        sup.set_alpha(120)
        return sup

    def _camada_calor(self, f: int) -> pygame.Surface:
        ini = max(0, f - SEGUNDOS_CALOR * FPS)
        if self.selecionado is not None:
            pts = self.jogo.pos[ini:f + 1:2, self.selecionado]
            suave = 1.5
        else:
            pts = self.jogo.pos[ini:f + 1:5].reshape(-1, 2)
            suave = 1.2
        h = analise.mapa_calor(pts, resolucao=0.5, suavizar=suave)
        h = np.sqrt(h)
        cores = self.rampa[(h * 255).astype(np.uint8)]
        sup = pygame.Surface(h.shape, pygame.SRCALPHA)
        pygame.surfarray.blit_array(sup, cores[:, :, :3])
        alfa = pygame.surfarray.pixels_alpha(sup)
        alfa[:] = cores[:, :, 3]
        del alfa
        return pygame.transform.smoothscale(sup, self.campo.size)

    def _desenhar_trajetos(self, camada: pygame.Surface, f: int) -> None:
        ini = max(0, f - SEGUNDOS_TRAJETO * FPS)
        pos = self.jogo.pos[ini:f + 1:2]
        for j in range(pos.shape[1]):
            pts = pos[:, j]
            pts = pts[~np.isnan(pts).any(axis=1)]
            if len(pts) < 2:
                continue
            cor = AMARELO if j == self.selecionado else COR_EQUIPA[self.jogo.equipa[j]]
            coords = [(float(x) * self.k, float(y) * self.k) for x, y in pts]
            n = len(coords)
            for i in range(1, n):
                alfa = int(30 + 170 * i / n)
                pygame.draw.line(camada, (*cor, alfa), coords[i - 1], coords[i], 2)

    def _desenhar_formas(self, camada: pygame.Surface, f: int) -> None:
        for e in (0, 1):
            sel = (self.jogo.equipa == e) & ~self.jogo.guarda_redes
            vertices, self.area[e] = analise.forma_equipa(self.jogo.pos[f, sel])
            if vertices is None:
                continue
            pts = [(float(x) * self.k, float(y) * self.k) for x, y in vertices]
            pygame.draw.polygon(camada, (*COR_EQUIPA[e], 40), pts)
            pygame.draw.polygon(camada, (*COR_EQUIPA[e], 230), pts, 2)

    # ---------- desenho principal ----------
    def desenhar(self) -> None:
        f = int(self.imagem)
        jogo = self.jogo
        self.ecra.fill(FUNDO)
        self.ecra.blit(self.fundo_campo, self.campo)

        if self.modo == 2:
            self.ecra.blit(self._camada_espaco(f), self.campo)
        elif self.modo == 3:
            self.ecra.blit(self._camada_calor(f), self.campo)

        camada = pygame.Surface(self.campo.size, pygame.SRCALPHA)
        if self.modo == 0:
            self._desenhar_trajetos(camada, f)
        elif self.modo == 1:
            self._desenhar_formas(camada, f)
        if self.modo != 1:
            for e in (0, 1):
                sel = (self.jogo.equipa == e) & ~self.jogo.guarda_redes
                _, self.area[e] = analise.forma_equipa(self.jogo.pos[f, sel])
        self.ecra.blit(camada, self.campo)

        # Jogadores
        raio = max(4, int(self.k * 0.75))
        dono = int(self.est.dono[f])
        for j in range(jogo.pos.shape[1]):
            x, y = jogo.pos[f, j]
            if np.isnan(x):
                continue
            c = self.px(x, y)
            pygame.draw.circle(self.ecra, (10, 10, 10), (c[0] + 1, c[1] + 2), raio)
            pygame.draw.circle(self.ecra, COR_EQUIPA[jogo.equipa[j]], c, raio)
            if j == dono:
                pygame.draw.circle(self.ecra, AMARELO, c, raio + 3, 2)
            if j == self.selecionado:
                pygame.draw.circle(self.ecra, AMARELO, c, raio + 6, 3)
                pygame.draw.line(self.ecra, AMARELO, (c[0], c[1] - raio - 6), (c[0], c[1] - raio - 22), 2)
                t = self.f_normal.render(jogo.numero[j], True, AMARELO)
                self.ecra.blit(t, t.get_rect(midbottom=(c[0], c[1] - raio - 22)))

        # Bola
        bx, by = jogo.bola[f]
        if not np.isnan(bx):
            c = self.px(bx, by)
            pygame.draw.circle(self.ecra, AMARELO, c, raio + 4, 3)
            pygame.draw.circle(self.ecra, AMARELO, c, max(2, raio // 2))

        self._desenhar_topo(f)
        self._desenhar_painel(f)
        self._desenhar_rodape(f)

    def _desenhar_topo(self, f: int) -> None:
        t = self.f_titulo.render(MODOS[self.modo], True, AMARELO)
        self.ecra.blit(t, (MARGEM, 20))
        periodo = int(self.jogo.periodo[f])
        info = f"{periodo}.ª parte   {_tempo(self.jogo.tempo[f])}"
        t = self.f_normal.render(info, True, TEXTO)
        self.ecra.blit(t, t.get_rect(topright=(self.campo.right, 26)))

    def _linha_stat(self, y: int, nome: str, a: str, b: str, cor_nome=TEXTO) -> int:
        x0 = self.campo.right + MARGEM
        self.ecra.blit(self.f_normal.render(nome, True, cor_nome), (x0, y))
        for i, val in enumerate((a, b)):
            xx = x0 + 160 + i * 72
            pygame.draw.circle(self.ecra, COR_EQUIPA[i], (xx, y + 11), 5)
            self.ecra.blit(self.f_normal.render(val, True, COR_EQUIPA[i]), (xx + 10, y))
        return y + 34

    def _desenhar_painel(self, f: int) -> None:
        x0 = self.campo.right + MARGEM
        painel = pygame.Rect(self.campo.right + 15, self.campo.top, PAINEL_L - 15, self.campo.height)
        pygame.draw.rect(self.ecra, FUNDO_PAINEL, painel, border_radius=10)

        y = painel.top + 16
        self.ecra.blit(self.f_normal.render("Estimativas", True, TEXTO), (x0, y))
        y += 26
        self.ecra.blit(self.f_pequena.render(f"últimos {MINUTOS_ESTATISTICAS} minutos", True, TEXTO_FRACO), (x0, y))
        y += 30
        r = analise.resumo_janela(self.est, f - MINUTOS_ESTATISTICAS * 60 * FPS, f)
        y = self._linha_stat(y, "Posse", f"{r['posse'][0]:.0f}%", f"{r['posse'][1]:.0f}%")
        y = self._linha_stat(y, "Passes", str(r["passes"][0]), str(r["passes"][1]))
        y = self._linha_stat(y, "Área (m²)", f"{self.area[0]:.0f}", f"{self.area[1]:.0f}")
        if self.modo == 2:
            y = self._linha_stat(y, "Espaço", f"{self.pct_espaco:.0f}%", f"{100 - self.pct_espaco:.0f}%")

        y += 10
        pygame.draw.line(self.ecra, (70, 55, 85), (x0, y), (painel.right - 15, y))
        y += 16
        if self.selecionado is not None:
            j = self.selecionado
            v = self.est.velocidade[f, j]
            nome = f"Jogador {self.jogo.numero[j]} ({NOME_EQUIPA[self.jogo.equipa[j]]})"
            self.ecra.blit(self.f_normal.render(nome, True, AMARELO), (x0, y))
            y += 32
            vel = "—" if np.isnan(v) else f"{v:.0f} km/h"
            self.ecra.blit(self.f_normal.render("Velocidade", True, TEXTO), (x0, y))
            self.ecra.blit(self.f_normal.render(vel, True, AMARELO), (x0 + 175, y))
            y += 30
            dist = self.est.distancia_acum[f + 1, j] / 1000
            self.ecra.blit(self.f_normal.render("Distância", True, TEXTO), (x0, y))
            self.ecra.blit(self.f_normal.render(f"{dist:.2f} km", True, AMARELO), (x0 + 175, y))
            y += 30
        else:
            for linha in ("Clica num jogador para ver", "a velocidade e a distância."):
                self.ecra.blit(self.f_pequena.render(linha, True, TEXTO_FRACO), (x0, y))
                y += 20
            y += 18

        # Botões de modo
        y = painel.bottom - 4 * 36 - 120
        self.botoes = []
        for i, nome in enumerate(MODOS):
            r_b = pygame.Rect(x0, y, painel.width - 30, 30)
            ativo = i == self.modo
            pygame.draw.rect(self.ecra, AMARELO if ativo else (60, 45, 75), r_b, border_radius=6)
            t = self.f_pequena.render(f"{i + 1}  {nome}", True, (20, 15, 25) if ativo else TEXTO)
            self.ecra.blit(t, (r_b.x + 10, r_b.centery - t.get_height() // 2))
            self.botoes.append((r_b, i))
            y += 36
        y += 8
        for linha in ("Espaço: pausa   ←/→: 5 s   Shift: 30 s",
                      "↑/↓: velocidade   S: captura",
                      "Clica na barra para saltar"):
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
        self.imagem = float(np.clip(f, 0, self.jogo.n_imagens - 1))

    def _clique(self, pos: tuple[int, int]) -> None:
        for r_b, i in self.botoes:
            if r_b.collidepoint(pos):
                self.modo = i
                return
        zona_barra = self.barra.inflate(0, 24)
        if zona_barra.collidepoint(pos):
            self.a_arrastar = True
            self._arrastar(pos)
            return
        if self.campo.collidepoint(pos):
            f = int(self.imagem)
            x = (pos[0] - self.campo.left) / self.k
            y = (pos[1] - self.campo.top) / self.k
            d = np.linalg.norm(self.jogo.pos[f] - np.array([x, y]), axis=1)
            d = np.where(np.isnan(d), np.inf, d)
            j = int(np.argmin(d))
            self.selecionado = j if d[j] < 2.5 else None

    def _arrastar(self, pos: tuple[int, int]) -> None:
        frac = (pos[0] - self.barra.left) / self.barra.width
        self.saltar_para(np.clip(frac, 0, 1) * (self.jogo.n_imagens - 1))

    def captura(self, caminho: Path | None = None) -> Path:
        if caminho is None:
            pasta = Path("capturas")
            pasta.mkdir(exist_ok=True)
            caminho = pasta / f"quadro_{int(self.imagem):06d}_{self.modo + 1}.png"
        pygame.image.save(self.ecra, str(caminho))
        return caminho

    def correr(self) -> None:
        relogio = pygame.time.Clock()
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
                        self.saltar_para(self.imagem + salto)
                    elif ev.key == pygame.K_LEFT:
                        self.saltar_para(self.imagem - salto)
                    elif ev.key == pygame.K_UP:
                        self.vel_idx = min(self.vel_idx + 1, len(VELOCIDADES) - 1)
                    elif ev.key == pygame.K_DOWN:
                        self.vel_idx = max(self.vel_idx - 1, 0)
                    elif ev.key == pygame.K_s:
                        print(f"Captura guardada em {self.captura()}")
                    elif pygame.K_1 <= ev.key <= pygame.K_4:
                        self.modo = ev.key - pygame.K_1
                if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                    self._clique(ev.pos)
                if ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
                    self.a_arrastar = False
                if ev.type == pygame.MOUSEMOTION and self.a_arrastar:
                    self._arrastar(ev.pos)
            if self.a_tocar and not self.a_arrastar:
                self.saltar_para(self.imagem + dt * FPS * VELOCIDADES[self.vel_idx])
                if self.imagem >= self.jogo.n_imagens - 1:
                    self.a_tocar = False
            self.desenhar()
            pygame.display.flip()


def sem_janela() -> None:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
