"""Cálculos sobre as posições: velocidades, posse, passes, forma da equipa,
controlo do espaço e mapas de calor.

Tudo isto são estimativas feitas só a partir das posições, como no vídeo:
a posse é de quem está mais perto da bola, e um passe é a bola mudar de um
jogador para outro da mesma equipa.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter1d
from scipy.spatial import ConvexHull, QhullError, cKDTree

from .dados import COMPRIMENTO, FPS, LARGURA, Jogo

DISTANCIA_POSSE = 1.5     # metros entre o jogador e a bola para contar como posse
IMAGENS_ESTAVEIS = 3      # imagens seguidas com o mesmo dono antes de aceitar a mudança
VELOCIDADE_MAX = 40.0     # km/h; acima disto é erro de tracking


@dataclass
class Estatisticas:
    velocidade: np.ndarray      # (F, J) km/h
    dono: np.ndarray            # (F,) índice do jogador com a bola, -1 se ninguém
    posse_acum: np.ndarray      # (F+1, 2) imagens de posse acumuladas por equipa
    passes_acum: np.ndarray     # (F+1, 2) passes acumulados por equipa
    passes: list[tuple[int, int, int, int]]  # (imagem da saída, imagem da receção, de, para)
    distancia_acum: np.ndarray  # (F+1, J) metros percorridos


def calcular(jogo: Jogo) -> Estatisticas:
    pos = jogo.pos.astype(np.float64)
    dt = 1.0 / FPS

    # Velocidade: diferença entre imagens, suavizada em 0,3 s.
    passo = np.diff(pos, axis=0, prepend=pos[:1])
    dist = np.linalg.norm(passo, axis=2)
    dist[np.diff(jogo.periodo, prepend=jogo.periodo[0]) != 0] = 0
    valido = ~np.isnan(dist)
    soma = uniform_filter1d(np.where(valido, dist, 0), size=7, axis=0)
    conta = uniform_filter1d(valido.astype(float), size=7, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        vel = soma / conta / dt * 3.6
    vel[~valido] = np.nan
    vel[vel > VELOCIDADE_MAX] = np.nan

    d_limpa = np.where(valido & (dist / dt * 3.6 < VELOCIDADE_MAX), dist, 0)
    distancia_acum = np.vstack([np.zeros((1, pos.shape[1])), np.cumsum(d_limpa, axis=0)])

    # Quem está mais perto da bola em cada imagem.
    ao_bola = np.linalg.norm(pos - jogo.bola[:, None, :], axis=2)
    ao_bola = np.where(np.isnan(ao_bola), np.inf, ao_bola)
    mais_perto = np.argmin(ao_bola, axis=1)
    perto = ao_bola[np.arange(len(mais_perto)), mais_perto] < DISTANCIA_POSSE
    sem_bola = np.isnan(jogo.bola[:, 0])

    n = jogo.n_imagens
    dono = np.full(n, -1, dtype=np.int16)
    posse = np.zeros((n + 1, 2), dtype=np.int32)
    passes_acum = np.zeros((n + 1, 2), dtype=np.int32)
    passes: list[tuple[int, int, int, int]] = []
    ultimo_toque = -1

    atual = -1
    candidato, contagem = -1, 0
    equipa = jogo.equipa
    for i in range(n):
        if sem_bola[i] or (i and jogo.periodo[i] != jogo.periodo[i - 1]):
            atual, candidato, contagem = -1, -1, 0
        elif perto[i]:
            j = int(mais_perto[i])
            if j == atual:
                ultimo_toque = i
            if j == candidato:
                contagem += 1
            else:
                candidato, contagem = j, 1
            if contagem >= IMAGENS_ESTAVEIS and j != atual:
                if atual >= 0 and equipa[atual] == equipa[j]:
                    passes.append((ultimo_toque, i - IMAGENS_ESTAVEIS + 1, atual, j))
                    passes_acum[i + 1, equipa[j]] += 1
                atual = j
                ultimo_toque = i
        dono[i] = atual
        if atual >= 0:
            posse[i + 1, equipa[atual]] += 1

    return Estatisticas(
        velocidade=vel.astype(np.float32),
        dono=dono,
        posse_acum=np.cumsum(posse, axis=0),
        passes_acum=np.cumsum(passes_acum, axis=0),
        passes=passes,
        distancia_acum=distancia_acum.astype(np.float32),
    )


def resumo_janela(est: Estatisticas, inicio: int, fim: int) -> dict:
    """Posse e passes entre duas imagens (fim incluído)."""
    inicio = max(inicio, 0)
    posse = est.posse_acum[fim + 1] - est.posse_acum[inicio]
    total = posse.sum()
    pct = posse / total * 100 if total else np.array([50.0, 50.0])
    passes = est.passes_acum[fim + 1] - est.passes_acum[inicio]
    return {"posse": pct, "passes": passes}


def forma_equipa(pontos: np.ndarray) -> tuple[np.ndarray | None, float]:
    """Contorno (casco convexo) dos jogadores de campo e a área em m²."""
    pontos = pontos[~np.isnan(pontos).any(axis=1)]
    if len(pontos) < 3:
        return None, 0.0
    try:
        casco = ConvexHull(pontos)
    except QhullError:
        return None, 0.0
    return pontos[casco.vertices], float(casco.volume)


class ControloEspaco:
    """Cada ponto do campo fica com a equipa do jogador mais perto (diagrama de Voronoi)."""

    def __init__(self, resolucao: float = 0.5):
        xs = np.arange(resolucao / 2, COMPRIMENTO, resolucao)
        ys = np.arange(resolucao / 2, LARGURA, resolucao)
        self.forma = (len(xs), len(ys))
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        self.grelha = np.stack([gx.ravel(), gy.ravel()], axis=1)

    def calcular(self, pos: np.ndarray, equipa: np.ndarray) -> tuple[np.ndarray, float]:
        ok = ~np.isnan(pos).any(axis=1)
        p, e = pos[ok], equipa[ok]
        if len(p) == 0 or len(set(e.tolist())) < 2:
            return np.zeros(self.forma, dtype=np.int8), 50.0
        _, mais_perto = cKDTree(p).query(self.grelha)
        dona = e[mais_perto].reshape(self.forma)
        return dona, float((dona == 0).mean() * 100)


def mapa_calor(pos: np.ndarray, resolucao: float = 0.5, suavizar: float = 2.0) -> np.ndarray:
    """Densidade das posições (N, 2) normalizada para 0..1."""
    pos = pos[~np.isnan(pos).any(axis=1)]
    nx, ny = int(COMPRIMENTO / resolucao), int(LARGURA / resolucao)
    if len(pos) == 0:
        return np.zeros((nx, ny))
    h, _, _ = np.histogram2d(pos[:, 0], pos[:, 1], bins=(nx, ny),
                             range=((0, COMPRIMENTO), (0, LARGURA)))
    h = gaussian_filter(h, suavizar / resolucao)
    m = h.max()
    return h / m if m > 0 else h


def linhas_defensivas(pos: np.ndarray, equipa: np.ndarray, guarda_redes: np.ndarray):
    """Para cada equipa: (x da linha defensiva, lado que defende 'esq'/'dir').

    A linha é o jogador de campo mais recuado. O lado que cada equipa defende
    vem da posição média: quem está mais à esquerda defende a baliza da esquerda.
    """
    medias = []
    for e in (0, 1):
        p = pos[(equipa == e) & ~guarda_redes]
        p = p[~np.isnan(p).any(axis=1)]
        medias.append(p[:, 0].mean() if len(p) else np.nan)
    res = []
    for e in (0, 1):
        p = pos[(equipa == e) & ~guarda_redes]
        p = p[~np.isnan(p).any(axis=1)]
        if len(p) == 0 or np.isnan(medias).any():
            res.append(None)
            continue
        esquerda = medias[e] < medias[1 - e]
        x = float(p[:, 0].min() if esquerda else p[:, 0].max())
        res.append((x, "esq" if esquerda else "dir"))
    return res
