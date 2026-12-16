"""Detetar e seguir jogadores e bola com YOLO (ultralytics) + ByteTrack."""

from __future__ import annotations

import numpy as np

PESSOA = 0
BOLA = 32  # "sports ball" no conjunto COCO


class DetetorYOLO:
    """Devolve, para cada imagem:
    - pessoas: array (n, 6) com [id, x1, y1, x2, y2, confiança]
    - bola: (x, y, confiança) ou None
    """

    def __init__(self, modelo: str = "yolo11s.pt", tamanho: int = 1280, confianca: float = 0.15):
        from ultralytics import YOLO
        self.modelo = YOLO(modelo)
        self.tamanho = tamanho
        self.confianca = confianca
        nomes = self.modelo.names
        # Modelos treinados só para futebol têm outras classes: procurar pelos nomes.
        self.cls_pessoa = {i for i, n in nomes.items() if n.lower() in ("person", "player", "goalkeeper", "referee")}
        self.cls_bola = {i for i, n in nomes.items() if n.lower() in ("sports ball", "ball", "football")}
        if not self.cls_pessoa:
            self.cls_pessoa = {PESSOA}
        if not self.cls_bola:
            self.cls_bola = {BOLA}

    def __call__(self, imagem: np.ndarray):
        r = self.modelo.track(imagem, persist=True, tracker="bytetrack.yaml", imgsz=self.tamanho,
                              conf=self.confianca, classes=sorted(self.cls_pessoa | self.cls_bola),
                              verbose=False)[0]
        caixas = r.boxes
        if caixas is None or len(caixas) == 0:
            return np.zeros((0, 6)), None
        xyxy = caixas.xyxy.cpu().numpy()
        cls = caixas.cls.cpu().numpy().astype(int)
        conf = caixas.conf.cpu().numpy()
        ids = caixas.id.cpu().numpy().astype(int) if caixas.id is not None else np.full(len(cls), -1)

        e_pessoa = np.isin(cls, list(self.cls_pessoa)) & (ids >= 0) & (conf >= 0.3)
        pessoas = np.column_stack([ids[e_pessoa], xyxy[e_pessoa], conf[e_pessoa]])

        bola = None
        e_bola = np.isin(cls, list(self.cls_bola))
        if e_bola.any():
            i = np.flatnonzero(e_bola)[np.argmax(conf[e_bola])]
            x1, y1, x2, y2 = xyxy[i]
            bola = ((x1 + x2) / 2, (y1 + y2) / 2, float(conf[i]))
        return pessoas, bola
