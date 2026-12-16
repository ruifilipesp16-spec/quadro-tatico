"""Pontos e linhas de referência de um campo de 105 x 68 m.

Coordenadas em metros, com (0, 0) no canto superior esquerdo do quadro,
x ao longo do comprimento e y ao longo da largura (para baixo).
"""

from __future__ import annotations

import numpy as np

C, L = 105.0, 68.0
AREA_X, AREA_Y = 16.5, (L - 40.32) / 2
PEQ_X, PEQ_Y = 5.5, (L - 18.32) / 2
RAIO = 9.15
PENALTI = 11.0


def _espelho(nome: str, x: float, y: float) -> list[tuple[str, float, float]]:
    return [(f"{nome} esq.", x, y), (f"{nome} dir.", C - x, y)]


PONTOS: list[tuple[str, float, float]] = [
    ("Canto sup. esq.", 0, 0), ("Canto inf. esq.", 0, L),
    ("Canto sup. dir.", C, 0), ("Canto inf. dir.", C, L),
    ("Meio-campo sup.", C / 2, 0), ("Meio-campo inf.", C / 2, L),
    ("Centro", C / 2, L / 2),
    ("Círculo sup.", C / 2, L / 2 - RAIO), ("Círculo inf.", C / 2, L / 2 + RAIO),
    ("Círculo esq.", C / 2 - RAIO, L / 2), ("Círculo dir.", C / 2 + RAIO, L / 2),
]
for _nome, _x, _y in [
    ("Área sup. linha fundo", 0, AREA_Y), ("Área inf. linha fundo", 0, L - AREA_Y),
    ("Área sup. canto", AREA_X, AREA_Y), ("Área inf. canto", AREA_X, L - AREA_Y),
    ("Peq. área sup. linha fundo", 0, PEQ_Y), ("Peq. área inf. linha fundo", 0, L - PEQ_Y),
    ("Peq. área sup. canto", PEQ_X, PEQ_Y), ("Peq. área inf. canto", PEQ_X, L - PEQ_Y),
    ("Marca de penálti", PENALTI, L / 2),
    ("Meia-lua sup.", AREA_X, L / 2 - np.sqrt(RAIO**2 - (AREA_X - PENALTI) ** 2)),
    ("Meia-lua inf.", AREA_X, L / 2 + np.sqrt(RAIO**2 - (AREA_X - PENALTI) ** 2)),
]:
    PONTOS += _espelho(_nome, _x, _y)


def _circulo(cx, cy, r, a0=0.0, a1=2 * np.pi, n=48):
    a = np.linspace(a0, a1, n)
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], axis=1)


def linhas() -> list[np.ndarray]:
    """Linhas do campo como polilinhas (para desenhar o campo projetado no vídeo)."""
    ls = [
        np.array([[0, 0], [C, 0], [C, L], [0, L], [0, 0]]),
        np.array([[C / 2, 0], [C / 2, L]]),
        _circulo(C / 2, L / 2, RAIO),
    ]
    ang = np.arccos((AREA_X - PENALTI) / RAIO)
    for lado in (0, 1):
        def m(p):
            p = np.asarray(p, dtype=float)
            if lado:
                p = p.copy()
                p[:, 0] = C - p[:, 0]
            return p
        ls.append(m([[0, AREA_Y], [AREA_X, AREA_Y], [AREA_X, L - AREA_Y], [0, L - AREA_Y]]))
        ls.append(m([[0, PEQ_Y], [PEQ_X, PEQ_Y], [PEQ_X, L - PEQ_Y], [0, L - PEQ_Y]]))
        ls.append(m(_circulo(PENALTI, L / 2, RAIO, -ang, ang, 20)))
    return ls
