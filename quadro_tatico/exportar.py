"""Exportar um clipe em vídeo, na vertical (1080 x 1920), pronto para Reels.

Em cima: o título da vista e, se houver, o vídeo original. No meio: o quadro.
Em baixo: as estimativas e a barra de tempo.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pygame

from . import analise
from .dados import FPS, Jogo
from .visor import (AMARELO, COR_EQUIPA, FUNDO, FUNDO_TOPO, MINUTOS_ESTATISTICAS, MODOS, TEXTO,
                    TEXTO_FRACO, Desenho, Estado, LeitorVideo, _fonte, _tempo, para_bytes)

LARGURA_R, ALTURA_R = 1080, 1920


class Reel:
    def __init__(self, jogo: Jogo, est: analise.Estatisticas):
        pygame.display.init()
        pygame.font.init()
        self.jogo = jogo
        self.est = est
        self.desenho = Desenho(jogo, est, (LARGURA_R - 60) / 105)
        self.video = LeitorVideo(jogo.video) if jogo.video else None
        self.f_titulo = _fonte(78)
        self.f_grande = _fonte(44)
        self.f_media = _fonte(34)
        self.f_mono = _fonte(30, mono=True)
        self.passo = 78
        self.fundo = pygame.Surface((LARGURA_R, ALTURA_R))
        for y in range(ALTURA_R):
            t = min(1.0, y / 900)
            cor = [int(FUNDO_TOPO[c] * (1 - t) + FUNDO[c] * t) for c in range(3)]
            pygame.draw.line(self.fundo, cor, (0, y), (LARGURA_R, y))

    def _stat(self, sup, y, nome, a, b, cor_nome=TEXTO):
        sup.blit(self.f_grande.render(nome, True, cor_nome), (90, y))
        for i, val in enumerate((a, b)):
            x = 600 + i * 210
            pygame.draw.circle(sup, COR_EQUIPA[i], (x, y + 26), 11)
            sup.blit(self.f_grande.render(val, True, COR_EQUIPA[i]), (x + 24, y))
        return y + self.passo

    def imagem(self, estado: Estado, inicio: int, fim: int) -> pygame.Surface:
        f = int(estado.imagem)
        sup = self.fundo.copy()
        com_video = bool(self.video and estado.video)
        t = self.f_titulo.render(MODOS[estado.modo], True, AMARELO)
        sup.blit(t, t.get_rect(center=(LARGURA_R // 2, 110 if com_video else 150)))

        if com_video:
            # Vídeo e quadro ocupam quase tudo: espaços mais curtos.
            y, espaco, self.passo = 190, 28, 62
            alt = min(int(LARGURA_R * self.video.altura / self.video.largura), 680)
            img = self.video.obter(float(self.jogo.tempo[f]), (LARGURA_R, alt))
            if img is not None:
                sup.blit(img, (0, y))
            y += alt + espaco
        else:
            y, espaco, self.passo = (600 if estado.modo != 4 else 260), 50, 78

        if estado.modo == 4:
            # Estatísticas: a tabela ocupa o resto do ecrã.
            self.desenho.campo(estado)
            sup.blit(self.desenho.tabela(estado, (LARGURA_R - 60, ALTURA_R - y - 170)), (30, y))
            return self._barra(sup, f, inicio, fim)

        campo = self.desenho.campo(estado)
        sup.blit(campo, (30, y))
        y += campo.get_height() + espaco
        pygame.draw.line(sup, (90, 70, 100), (90, y), (LARGURA_R - 90, y), 2)
        y += espaco

        r = analise.resumo_janela(self.est, f - MINUTOS_ESTATISTICAS * 60 * FPS, f)
        y = self._stat(sup, y, "Posse", f"{r['posse'][0]:.0f}%", f"{r['posse'][1]:.0f}%")
        y = self._stat(sup, y, "Passes", str(r["passes"][0]), str(r["passes"][1]))
        d = self.desenho
        if estado.modo == 2:
            y = self._stat(sup, y, "Espaço", f"{d.pct_espaco:.0f}%", f"{100 - d.pct_espaco:.0f}%")
        elif estado.linha_def:
            dl = [d.distancia_linha(e) for e in (0, 1)]
            y = self._stat(sup, y, "Linha def.", *[("—" if v is None else f"{v:.0f} m") for v in dl])
        else:
            y = self._stat(sup, y, "Área (m²)", f"{d.area[0]:.0f}", f"{d.area[1]:.0f}")
        if estado.selecionado is not None:
            v = self.est.velocidade[f, estado.selecionado]
            sup.blit(self.f_grande.render("Velocidade", True, AMARELO), (90, y))
            vel = "—" if np.isnan(v) else f"{v:.0f} km/h"
            sup.blit(self.f_grande.render(vel, True, AMARELO), (600, y))

        return self._barra(sup, f, inicio, fim)

    def _barra(self, sup, f, inicio, fim):
        yb = ALTURA_R - 70
        sup.blit(self.f_media.render("REPLAY", True, TEXTO), (60, yb - 20))
        barra = pygame.Rect(260, yb - 3, 520, 6)
        pygame.draw.rect(sup, (90, 80, 105), barra, border_radius=3)
        frac = (f - inicio) / max(1, fim - inicio)
        feito = barra.copy()
        feito.width = int(barra.width * frac)
        pygame.draw.rect(sup, AMARELO, feito, border_radius=3)
        pygame.draw.circle(sup, AMARELO, (feito.right, yb), 11)
        sup.blit(self.f_mono.render(_tempo(self.jogo.tempo[f]), True, TEXTO_FRACO), (820, yb - 17))
        return sup


def exportar_clipe(jogo: Jogo, est: analise.Estatisticas, estado: Estado, segundos: float,
                   caminho: Path, velocidade: float = 1.0) -> Path:
    import imageio_ffmpeg

    reel = Reel(jogo, est)
    inicio = int(estado.imagem)
    fim = min(jogo.n_imagens - 1, inicio + int(segundos * FPS * velocidade))
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    escritor = imageio_ffmpeg.write_frames(str(caminho), (LARGURA_R, ALTURA_R), fps=FPS,
                                           codec="libx264", quality=8, macro_block_size=1,
                                           pix_fmt_out="yuv420p")
    escritor.send(None)
    passo = velocidade
    f = float(inicio)
    total = int((fim - inicio) / passo) + 1
    for i in range(total):
        estado.imagem = f
        escritor.send(para_bytes(reel.imagem(estado, inicio, fim)))
        f = min(f + passo, fim)
        if i % 50 == 0:
            print(f"  {i}/{total} imagens", end="\r")
    escritor.close()
    print(" " * 30, end="\r")
    return caminho
