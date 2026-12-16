"""Seguir o movimento da câmara e passar píxeis do vídeo para metros no campo.

Numa transmissão a câmara está num ponto fixo e só roda e faz zoom. Nesse caso,
duas imagens seguidas relacionam-se por uma homografia, que se estima com pontos
característicos (ORB) fora dos jogadores. Partindo de uma imagem calibrada à mão,
encadeiam-se essas homografias para saber onde está o campo em todas as imagens.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

LARGURA_ANALISE = 960     # as imagens são reduzidas a esta largura para estimar o movimento
MIN_INLIERS = 40          # menos do que isto: corte de câmara ou imagem impossível de seguir


class SeguidorCamara:
    """Segue a câmara comparando cada imagem com uma imagem de referência.

    Comparar sempre com a imagem anterior acumula erro a cada passo. Aqui cada
    imagem é comparada com a referência atual, que só muda quando já há poucos
    pontos em comum; assim o erro só se acumula nessas mudanças.

    proxima() devolve G (leva píxeis desta imagem para os píxeis da primeira
    imagem do plano atual) ou None quando começa um plano novo (corte de câmara,
    ou a primeira imagem).
    """

    def __init__(self, largura_video: int):
        self.s = min(1.0, LARGURA_ANALISE / largura_video)
        self.S = np.diag([self.s, self.s, 1.0])
        self.Si = np.linalg.inv(self.S)
        self.orb = cv2.ORB_create(nfeatures=3000, fastThreshold=10)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.ref = None          # (kp, desc, G da referência, inliers iniciais)
        self.anterior = None     # (kp, desc, G) da imagem anterior

    def _preparar(self, imagem: np.ndarray, caixas: np.ndarray):
        cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
        if self.s < 1:
            cinza = cv2.resize(cinza, None, fx=self.s, fy=self.s, interpolation=cv2.INTER_AREA)
        mascara = np.full(cinza.shape, 255, np.uint8)
        for x1, y1, x2, y2 in caixas:
            m = 0.15 * (x2 - x1)
            cv2.rectangle(mascara, (int((x1 - m) * self.s), int((y1 - m) * self.s)),
                          (int((x2 + m) * self.s), int((y2 + m) * self.s)), 0, -1)
        return self.orb.detectAndCompute(cinza, mascara)

    def _comparar(self, kp, desc, kp2, desc2):
        if desc is None or desc2 is None or len(kp) < 8 or len(kp2) < 8:
            return None, 0
        # Teste de rácio de Lowe: só pares claramente melhores do que a segunda opção.
        knn = self.matcher.knnMatch(desc, desc2, k=2)
        pares = [m for m, *resto in knn if resto and m.distance < 0.8 * resto[0].distance]
        if len(pares) < MIN_INLIERS:
            return None, len(pares)
        a = np.float32([kp[m.queryIdx].pt for m in pares])
        b = np.float32([kp2[m.trainIdx].pt for m in pares])
        H, inl = cv2.findHomography(a, b, cv2.USAC_MAGSAC, 1.5, maxIters=5000, confidence=0.999)
        n = int(inl.sum()) if inl is not None else 0
        if H is None or n < MIN_INLIERS:
            return None, n
        return self.Si @ H @ self.S, n

    def proxima(self, imagem: np.ndarray, caixas: np.ndarray) -> np.ndarray | None:
        kp, desc = self._preparar(imagem, caixas)
        if self.ref is None:
            G = np.eye(3)
            self.ref = (kp, desc, G, None)
            self.anterior = (kp, desc, G)
            return None
        H, n = self._comparar(kp, desc, self.ref[0], self.ref[1])
        if H is not None:
            if self.ref[3] is None:
                self.ref = (*self.ref[:3], n)
            G = self.ref[2] @ H
            G = G / G[2, 2]
            if n < max(MIN_INLIERS * 2, 0.35 * self.ref[3]):
                # Já há poucos pontos em comum: esta imagem passa a ser a referência.
                self.ref = (kp, desc, G, None)
            self.anterior = (kp, desc, G)
            return G
        # Perdeu a referência: tentar com a imagem anterior antes de dar como corte.
        H, n = self._comparar(kp, desc, self.anterior[0], self.anterior[1])
        if H is not None:
            G = self.anterior[2] @ H
            G = G / G[2, 2]
            self.ref = (kp, desc, G, None)
            self.anterior = (kp, desc, G)
            return G
        G = np.eye(3)
        self.ref = (kp, desc, G, None)
        self.anterior = (kp, desc, G)
        return None


def ler_calibracao(caminho: Path) -> dict[int, np.ndarray]:
    """Lê o ficheiro do calibrador: {imagem: H} com H a levar píxeis para metros."""
    dados = json.loads(Path(caminho).read_text(encoding="utf-8"))
    res = {}
    for imagem, pares in dados["pontos"].items():
        pares = np.asarray(pares, dtype=np.float64)
        if len(pares) < 4:
            continue
        H = homografia_pontos(pares[:, :2], pares[:, 2:])
        if H is not None:
            res[int(imagem)] = H
    return res


def homografia_pontos(img: np.ndarray, campo: np.ndarray) -> np.ndarray | None:
    img = np.asarray(img, np.float64)
    campo = np.asarray(campo, np.float64)
    if len(img) < 4:
        return None
    metodo = cv2.RANSAC if len(img) > 5 else 0
    H, _ = cv2.findHomography(img, campo, metodo, 1.0)
    return H


def encadear(globais: list[np.ndarray | None], calibradas: dict[int, np.ndarray]) -> np.ndarray:
    """Homografia píxel -> metros para cada imagem.

    globais[t] leva a imagem t à primeira imagem do seu plano (None quando
    começa um plano novo). Cada imagem usa a calibração mais próxima dentro do
    mesmo plano. Imagens de planos sem calibração ficam a NaN.
    """
    n = len(globais)
    res = np.full((n, 3, 3), np.nan)
    G = [np.eye(3) if g is None else g for g in globais]
    inicios = [t for t in range(n) if globais[t] is None] + [n]
    if not inicios or inicios[0] != 0:
        inicios = [0] + inicios
    for a, b in zip(inicios[:-1], inicios[1:]):
        cal = sorted(c for c in calibradas if a <= c < b)
        if not cal:
            continue
        # Cada calibração passa para o "espaço" da primeira imagem do plano.
        base = {c: calibradas[c] @ np.linalg.inv(G[c]) for c in cal}
        for t in range(a, b):
            c = min(cal, key=lambda c: abs(c - t))
            H = base[c] @ G[t]
            res[t] = H / H[2, 2]
    return res


def projetar(H: np.ndarray, pontos: np.ndarray) -> np.ndarray:
    """Aplica a homografia H a pontos (N, 2)."""
    if len(pontos) == 0 or np.isnan(H).any():
        return np.full((len(pontos), 2), np.nan)
    p = cv2.perspectiveTransform(np.asarray(pontos, np.float64).reshape(-1, 1, 2), H)
    return p.reshape(-1, 2)


class BibliotecaCalibracoes:
    """As imagens calibradas à mão, prontas para recalibrar planos novos sozinho.

    A câmara principal de uma transmissão está sempre no mesmo sítio: qualquer
    imagem dela relaciona-se com uma imagem calibrada por uma homografia, desde
    que mostrem uma parte do campo em comum. Depois de um corte, a imagem nova
    é comparada com as calibradas; se houver pontos suficientes em comum, fica
    calibrada. Grandes planos e outras câmaras não batem com nenhuma e ficam de fora.
    """

    MIN_PONTOS = 60

    def __init__(self, video: str, calibradas: dict[int, np.ndarray], largura_video: int):
        self.aux = SeguidorCamara(largura_video)
        self.entradas = []
        cap = cv2.VideoCapture(str(video))
        for imagem, H in sorted(calibradas.items()):
            cap.set(cv2.CAP_PROP_POS_FRAMES, imagem)
            ok, img = cap.read()
            if not ok:
                continue
            kp, desc = self.aux._preparar(img, np.zeros((0, 4)))
            if desc is not None:
                self.entradas.append((imagem, kp, desc, H))
        cap.release()

    def calibrar(self, img: np.ndarray, caixas: np.ndarray) -> np.ndarray | None:
        """Homografia píxel -> metros para esta imagem, ou None se não bater com nenhuma."""
        if not self.entradas:
            return None
        kp, desc = self.aux._preparar(img, caixas)
        melhor = None
        for _, kp2, desc2, H_cal in self.entradas:
            H, n = self.aux._comparar(kp, desc, kp2, desc2)
            if H is not None and n >= self.MIN_PONTOS and (melhor is None or n > melhor[0]):
                melhor = (n, H_cal @ H)
        if melhor is None:
            return None
        H = melhor[1]
        return H / H[2, 2]
