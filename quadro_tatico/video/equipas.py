"""Separar as duas equipas pela cor da camisola.

Para cada jogador recorta-se a zona do tronco, tiram-se os píxeis de relva e
fica a cor média (no espaço Lab, onde distâncias se parecem com diferenças
de cor que vemos). Depois agrupam-se os jogadores em duas cores. Quem fica
longe das duas (árbitros, muitas vezes os guarda-redes) não entra no quadro.
"""

from __future__ import annotations

import cv2
import numpy as np


def cor_camisola(imagem: np.ndarray, caixa) -> np.ndarray | None:
    x1, y1, x2, y2 = (int(round(v)) for v in caixa)
    h, w = y2 - y1, x2 - x1
    if h < 12 or w < 5:
        return None
    a, b = y1 + int(0.18 * h), y1 + int(0.5 * h)
    c, d = x1 + int(0.25 * w), x2 - int(0.25 * w)
    H, W = imagem.shape[:2]
    a, b, c, d = max(a, 0), min(b, H), max(c, 0), min(d, W)
    if b - a < 3 or d - c < 2:
        return None
    recorte = imagem[a:b, c:d]
    hsv = cv2.cvtColor(recorte, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    relva = (hsv[:, 0] >= 35) & (hsv[:, 0] <= 85) & (hsv[:, 1] > 50) & (hsv[:, 2] > 40)
    lab = cv2.cvtColor(recorte, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    lab = lab[~relva]
    if len(lab) < 6:
        return None
    return np.median(lab, axis=0)


def _kmeans2(x: np.ndarray, pesos: np.ndarray, iteracoes: int = 50, tentativas: int = 10, semente: int = 0):
    rng = np.random.default_rng(semente)
    melhor = None
    for _ in range(tentativas):
        i = rng.choice(len(x), p=pesos / pesos.sum())
        d = ((x - x[i]) ** 2).sum(axis=1)
        j = rng.choice(len(x), p=(d * pesos) / (d * pesos).sum()) if d.sum() > 0 else (i + 1) % len(x)
        centros = x[[i, j]].astype(float)
        for _ in range(iteracoes):
            dist = ((x[:, None, :] - centros[None]) ** 2).sum(axis=2)
            grupo = dist.argmin(axis=1)
            novos = np.array([np.average(x[grupo == k], axis=0, weights=pesos[grupo == k])
                              if (grupo == k).any() else centros[k] for k in (0, 1)])
            if np.allclose(novos, centros):
                break
            centros = novos
        custo = (dist.min(axis=1) * pesos).sum()
        if melhor is None or custo < melhor[0]:
            melhor = (custo, centros, grupo)
    return melhor[1], melhor[2]


def lab_para_rgb(lab: np.ndarray) -> tuple[int, int, int]:
    px = np.clip(np.array(lab, dtype=np.float32), 0, 255).astype(np.uint8).reshape(1, 1, 3)
    b, g, r = cv2.cvtColor(px, cv2.COLOR_LAB2BGR)[0, 0]
    return int(r), int(g), int(b)


def agrupar(cores_por_jogador: dict[int, list[np.ndarray]], min_aparicoes: int = 5):
    """Devolve ({id: equipa 0/1}, [cor RGB equipa 0, cor RGB equipa 1]).

    Jogadores com poucas aparições ou de cor diferente das duas equipas ficam de fora.
    """
    ids = [i for i, c in cores_por_jogador.items() if len(c) >= min_aparicoes]
    if len(ids) < 4:
        return {}, None
    x = np.array([np.median(cores_por_jogador[i], axis=0) for i in ids])
    pesos = np.array([len(cores_por_jogador[i]) for i in ids], dtype=float)
    centros, grupo = _kmeans2(x, pesos)
    dist = np.sqrt(((x - centros[grupo]) ** 2).sum(axis=1))
    equipa = {}
    for k in (0, 1):
        d = dist[grupo == k]
        if len(d) == 0:
            continue
        limite = max(3.0 * np.median(d), 18.0)
        for i, g, di in zip(ids, grupo, dist):
            if g == k and di <= limite:
                equipa[i] = int(k)
    # A equipa 0 é a de camisola mais clara.
    if centros[0][0] < centros[1][0]:
        equipa = {i: 1 - e for i, e in equipa.items()}
        centros = centros[::-1]
    return equipa, [lab_para_rgb(c) for c in centros]
