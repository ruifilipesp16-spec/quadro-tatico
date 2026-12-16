"""Calibrador: dizer ao programa onde está o campo numa imagem do vídeo.

Clicas num ponto do vídeo (por exemplo o canto da grande área) e depois no
mesmo ponto no campo desenhado à direita. Com 4 ou mais pares o programa
desenha as linhas do campo por cima do vídeo, para confirmares que batem certo.

Se o vídeo tiver cortes de câmara, calibra uma imagem de cada plano.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pygame

from ..visor import AMARELO, FUNDO, FUNDO_PAINEL, LINHAS, RELVA_A, TEXTO, TEXTO_FRACO, _fonte
from . import campo_ref
from .camara import homografia_pontos

VERMELHO = (240, 80, 80)
VERDE_OK = (90, 220, 120)
K_CAMPO = 4.2


class Calibrador:
    def __init__(self, video: Path, inicio: float = 0.0):
        self.video = Path(video)
        self.ficheiro = self.video.with_suffix(".calib.json")
        self.cap = cv2.VideoCapture(str(self.video))
        if not self.cap.isOpened():
            raise SystemExit(f"Não consegui abrir o vídeo {self.video}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.vw = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.vh = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self.pares: dict[int, list[list[float]]] = {}
        if self.ficheiro.exists():
            dados = json.loads(self.ficheiro.read_text(encoding="utf-8"))
            self.pares = {int(k): v for k, v in dados.get("pontos", {}).items()}
            print(f"Calibração existente carregada de {self.ficheiro}")
        self.imagem = int(round(inicio * self.fps)) if not self.pares or inicio else min(self.pares)
        self.pend_img: tuple[float, float] | None = None
        self.pend_campo: tuple[str, float, float] | None = None
        self.alterado = False

        pygame.display.init()
        pygame.font.init()
        pygame.display.set_caption("Calibrar campo - Quadro Tático")
        info = pygame.display.Info()
        largura_max = (info.current_w or 1600) - 520
        altura_max = (info.current_h or 900) - 350
        self.e = min(largura_max / self.vw, altura_max / self.vh, 1.0)
        self.zona_video = pygame.Rect(20, 60, int(self.vw * self.e), int(self.vh * self.e))
        self.zona_campo = pygame.Rect(self.zona_video.right + 30, 60, int(105 * K_CAMPO), int(68 * K_CAMPO))
        largura = self.zona_campo.right + 20
        altura = max(self.zona_video.bottom + 190, self.zona_campo.bottom + 310) + 50
        self.ecra = pygame.display.set_mode((largura, altura))
        self.f_titulo = _fonte(22)
        self.f_normal = _fonte(16)
        self.f_pequena = _fonte(13, negrito=False)
        self.campo_fundo = self._desenhar_campo()
        self.frame_cache: tuple[int, np.ndarray, pygame.Surface] | None = None

    # ---------- dados ----------
    def _ler(self, i: int):
        if self.frame_cache and self.frame_cache[0] == i:
            return self.frame_cache[1], self.frame_cache[2]
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, img = self.cap.read()
        if not ok:
            img = np.zeros((self.vh, self.vw, 3), np.uint8)
        rgb = cv2.cvtColor(cv2.resize(img, self.zona_video.size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        sup = pygame.image.frombuffer(rgb.tobytes(), self.zona_video.size, "RGB").copy()
        self.frame_cache = (i, img, sup)
        return img, sup

    def guardar(self) -> None:
        pontos = {str(k): v for k, v in sorted(self.pares.items()) if v}
        self.ficheiro.write_text(json.dumps({"video": self.video.name, "pontos": pontos}, indent=1),
                                 encoding="utf-8")
        self.alterado = False
        print(f"Calibração guardada em {self.ficheiro} ({len(pontos)} imagens calibradas)")

    def _em_linha(self) -> bool:
        """True se os pontos do campo estão quase todos numa linha (calibração impossível)."""
        pares = self.pares.get(self.imagem, [])
        if len(pares) < 3:
            return False
        p = np.array(pares, dtype=float)[:, 2:]
        sv = np.linalg.svd(p - p.mean(axis=0), compute_uv=False)
        return sv[1] < 0.15 * sv[0]

    def _homografia(self) -> np.ndarray | None:
        pares = self.pares.get(self.imagem, [])
        if len(pares) < 4 or self._em_linha():
            return None
        p = np.array(pares, dtype=float)
        return homografia_pontos(p[:, :2], p[:, 2:])

    # ---------- desenho ----------
    def _desenhar_campo(self) -> pygame.Surface:
        s = pygame.Surface(self.zona_campo.size)
        s.fill(RELVA_A)
        for linha in campo_ref.linhas():
            pygame.draw.lines(s, LINHAS, False, [(x * K_CAMPO, y * K_CAMPO) for x, y in linha], 1)
        return s

    def _para_ecra(self, u: float, v: float) -> tuple[int, int]:
        return int(self.zona_video.x + u * self.e), int(self.zona_video.y + v * self.e)

    def desenhar(self) -> None:
        self.ecra.fill(FUNDO)
        img, sup = self._ler(self.imagem)
        self.ecra.blit(sup, self.zona_video)
        pares = self.pares.get(self.imagem, [])

        H = self._homografia()
        erro = None
        if H is not None:
            try:
                Hi = np.linalg.inv(H)
                camada = pygame.Surface(self.ecra.get_size(), pygame.SRCALPHA)
                for linha in campo_ref.linhas():
                    p = cv2.perspectiveTransform(linha.reshape(-1, 1, 2).astype(np.float64), Hi).reshape(-1, 2)
                    pts = [self._para_ecra(u, v) for u, v in p]
                    pygame.draw.lines(camada, (*AMARELO, 200), False, pts, 2)
                self.ecra.set_clip(self.zona_video)
                self.ecra.blit(camada, (0, 0))
                self.ecra.set_clip(None)
                p = np.array(pares, dtype=float)
                proj = cv2.perspectiveTransform(p[:, 2:].reshape(-1, 1, 2), Hi).reshape(-1, 2)
                erro = float(np.median(np.linalg.norm(proj - p[:, :2], axis=1)))
            except np.linalg.LinAlgError:
                pass

        for i, (u, v, x, y) in enumerate(pares):
            c = self._para_ecra(u, v)
            pygame.draw.circle(self.ecra, VERDE_OK, c, 6, 2)
            self.ecra.blit(self.f_pequena.render(str(i + 1), True, VERDE_OK), (c[0] + 7, c[1] - 16))
        if self.pend_img:
            c = self._para_ecra(*self.pend_img)
            pygame.draw.line(self.ecra, VERMELHO, (c[0] - 9, c[1]), (c[0] + 9, c[1]), 2)
            pygame.draw.line(self.ecra, VERMELHO, (c[0], c[1] - 9), (c[0], c[1] + 9), 2)

        # Campo de referência
        self.ecra.blit(self.campo_fundo, self.zona_campo)
        rato = pygame.mouse.get_pos()
        sobre = self._ponto_campo(rato)
        usados = {(x, y) for _, _, x, y in pares}
        for nome, x, y in campo_ref.PONTOS:
            c = (int(self.zona_campo.x + x * K_CAMPO), int(self.zona_campo.y + y * K_CAMPO))
            cor = VERDE_OK if (x, y) in usados else AMARELO
            if self.pend_campo and self.pend_campo[1:] == (x, y):
                cor = VERMELHO
            pygame.draw.circle(self.ecra, cor, c, 4 if sobre and sobre[0] == nome else 3)
        if sobre:
            t = self.f_normal.render(sobre[0], True, TEXTO)
            self.ecra.blit(t, (self.zona_campo.x, self.zona_campo.bottom + 6))

        # Lupa à volta do rato, para clicar com precisão
        if self.zona_video.collidepoint(rato):
            u = (rato[0] - self.zona_video.x) / self.e
            v = (rato[1] - self.zona_video.y) / self.e
            r = 30
            x0, y0 = int(max(0, min(self.vw - 2 * r, u - r))), int(max(0, min(self.vh - 2 * r, v - r)))
            recorte = cv2.cvtColor(img[y0:y0 + 2 * r, x0:x0 + 2 * r], cv2.COLOR_BGR2RGB)
            if recorte.size:
                lupa = pygame.image.frombuffer(np.ascontiguousarray(recorte).tobytes(),
                                               (recorte.shape[1], recorte.shape[0]), "RGB")
                lupa = pygame.transform.scale(lupa, (180, 180))
                pos_lupa = (self.zona_video.x, self.zona_video.bottom + 6)
                self.ecra.blit(lupa, pos_lupa)
                cx = pos_lupa[0] + (u - x0) * 3
                cy = pos_lupa[1] + (v - y0) * 3
                pygame.draw.line(self.ecra, VERMELHO, (cx - 8, cy), (cx + 8, cy), 1)
                pygame.draw.line(self.ecra, VERMELHO, (cx, cy - 8), (cx, cy + 8), 1)
                pygame.draw.rect(self.ecra, TEXTO_FRACO, (*pos_lupa, 180, 180), 1)

        # Textos
        seg = self.imagem / self.fps
        titulo = f"Calibrar: {self.video.name}   imagem {self.imagem}  ({int(seg // 60):02d}:{seg % 60:05.2f})"
        self.ecra.blit(self.f_titulo.render(titulo, True, AMARELO), (20, 18))
        x0, y = self.zona_campo.x, self.zona_campo.bottom + 34
        estado = f"{len(pares)} pares nesta imagem"
        if self._em_linha():
            estado = "Pontos quase em linha: junta um fora dela"
        elif len(pares) < 4:
            estado += f" (faltam {4 - len(pares)})"
        elif erro is not None:
            estado += f", erro {erro:.1f} px"
        cor = VERMELHO if self._em_linha() else (VERDE_OK if H is not None else TEXTO)
        self.ecra.blit(self.f_normal.render(estado, True, cor), (x0, y))
        y += 26
        calibradas = sorted(k for k, v in self.pares.items() if len(v) >= 4)
        self.ecra.blit(self.f_pequena.render(f"Imagens calibradas: {len(calibradas)}", True, TEXTO_FRACO), (x0, y))
        y += 30
        ajuda = [
            "1. Clica num ponto do vídeo",
            "2. Clica no mesmo ponto no campo (ou ao contrário)",
            "Mínimo 4 pontos, bem espalhados.",
            "As linhas amarelas têm de bater",
            "nas linhas do relvado.",
            "Jogo inteiro: calibra 2 ou 3 imagens da câmara",
            "principal (lado esquerdo, meio e lado direito).",
            "←/→: 1 s   Shift: 10 s   ,/.: 1 imagem",
            "Backspace: apagar o último par",
            "Delete: limpar esta imagem",
            "S: guardar   Esc: guardar e continuar",
        ]
        for linha in ajuda:
            self.ecra.blit(self.f_pequena.render(linha, True, TEXTO_FRACO), (x0, y))
            y += 18

        # Barra de tempo com as imagens calibradas
        barra = pygame.Rect(20, self.ecra.get_height() - 36, self.ecra.get_width() - 40, 6)
        pygame.draw.rect(self.ecra, FUNDO_PAINEL, barra.inflate(0, 8), border_radius=4)
        for k in calibradas:
            x = barra.x + barra.width * k / max(1, self.n - 1)
            pygame.draw.line(self.ecra, VERDE_OK, (x, barra.y - 6), (x, barra.bottom + 6), 3)
        x = barra.x + barra.width * self.imagem / max(1, self.n - 1)
        pygame.draw.circle(self.ecra, AMARELO, (int(x), barra.centery), 8)
        self.barra = barra

    # ---------- interação ----------
    def _ponto_campo(self, pos):
        if not self.zona_campo.inflate(16, 16).collidepoint(pos):
            return None
        x = (pos[0] - self.zona_campo.x) / K_CAMPO
        y = (pos[1] - self.zona_campo.y) / K_CAMPO
        melhor = min(campo_ref.PONTOS, key=lambda p: (p[1] - x) ** 2 + (p[2] - y) ** 2)
        if np.hypot(melhor[1] - x, melhor[2] - y) * K_CAMPO <= 12:
            return melhor
        return None

    def _juntar(self) -> None:
        if self.pend_img and self.pend_campo:
            u, v = self.pend_img
            _, x, y = self.pend_campo
            lista = self.pares.setdefault(self.imagem, [])
            lista[:] = [p for p in lista if (p[2], p[3]) != (x, y)]
            lista.append([round(u, 2), round(v, 2), float(x), float(y)])
            self.pend_img = self.pend_campo = None
            self.alterado = True

    def _clique(self, pos) -> None:
        if self.zona_video.collidepoint(pos):
            self.pend_img = ((pos[0] - self.zona_video.x) / self.e, (pos[1] - self.zona_video.y) / self.e)
            self._juntar()
            return
        p = self._ponto_campo(pos)
        if p:
            self.pend_campo = p
            self._juntar()
            return
        if self.barra.inflate(0, 24).collidepoint(pos):
            frac = (pos[0] - self.barra.x) / self.barra.width
            self._ir(int(frac * (self.n - 1)))

    def _ir(self, i: int) -> None:
        self.imagem = int(np.clip(i, 0, self.n - 1))
        self.pend_img = self.pend_campo = None

    def correr(self) -> None:
        relogio = pygame.time.Clock()
        while True:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                    if self.alterado:
                        self.guardar()
                    pygame.quit()
                    return
                if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                    self._clique(ev.pos)
                if ev.type == pygame.KEYDOWN:
                    shift = ev.mod & pygame.KMOD_SHIFT
                    passo = int(self.fps * (10 if shift else 1))
                    if ev.key == pygame.K_RIGHT:
                        self._ir(self.imagem + passo)
                    elif ev.key == pygame.K_LEFT:
                        self._ir(self.imagem - passo)
                    elif ev.key == pygame.K_PERIOD:
                        self._ir(self.imagem + 1)
                    elif ev.key == pygame.K_COMMA:
                        self._ir(self.imagem - 1)
                    elif ev.key == pygame.K_BACKSPACE:
                        if self.pend_img or self.pend_campo:
                            self.pend_img = self.pend_campo = None
                        elif self.pares.get(self.imagem):
                            self.pares[self.imagem].pop()
                            self.alterado = True
                    elif ev.key == pygame.K_DELETE:
                        self.pares.pop(self.imagem, None)
                        self.alterado = True
                    elif ev.key == pygame.K_s:
                        self.guardar()
            self.desenhar()
            pygame.display.flip()
            relogio.tick(30)
