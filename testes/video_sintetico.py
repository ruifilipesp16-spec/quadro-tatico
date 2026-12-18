"""Teste do processamento de vídeo com um vídeo sintético.

Gera um vídeo "de transmissão" a partir das posições reais de um jogo da
Metrica: uma câmara fixa na bancada que roda para seguir a bola e faz zoom,
jogadores desenhados como bonecos com a cor da camisola, um árbitro e a bola.
Como as posições verdadeiras são conhecidas, dá para medir o erro em metros
de todo o processamento (seguimento da câmara, projeção, equipas, reamostragem).

A deteção usa um detetor "perfeito" com algum ruído e falhas, porque o YOLO
não reconhece bonecos desenhados. O YOLO testa-se à parte.

Correr a partir da pasta do projeto:
    python -m testes.video_sintetico
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

from quadro_tatico import dados
from quadro_tatico.video import campo_ref, processar

PX_M = 20                       # resolução da imagem do plano do campo
X0, Y0 = -15.0, -40.0           # canto do plano desenhado (metros)
PLANO_W, PLANO_H = 135, 125     # tamanho do plano desenhado (metros)
W, H = 1280, 720
CAMARA = np.array([52.5, 68 + 38.0, 24.0])  # na bancada, do lado de baixo do quadro
COR_CASA = (235, 235, 235)      # BGR
COR_FORA = (40, 40, 200)
COR_GR = (40, 220, 220)
COR_ARBITRO = (20, 20, 20)
# Público: a primeira pessoa veste a cor da equipa da casa, para ver que não entra na equipa
COR_PUBLICO = [(235, 235, 235), (40, 120, 220), (90, 60, 160), (60, 160, 60), (30, 30, 200)]
PUBLICO = [(20, -8), (35, -9), (52, -7), (70, -8), (88, -10), (60, -12)]


def _plano() -> np.ndarray:
    rng = np.random.default_rng(1)
    img = rng.integers(40, 120, (PLANO_H * PX_M, PLANO_W * PX_M, 3), dtype=np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 2)
    # Painéis de publicidade e bancada com textura
    for _ in range(400):
        x = rng.integers(0, PLANO_W * PX_M - 200)
        y = rng.integers(0, int((0 - Y0 - 3) * PX_M))
        cv2.rectangle(img, (x, y), (x + rng.integers(40, 200), y + rng.integers(20, 80)),
                      tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
    for i in range(0, PLANO_W * PX_M, 260):
        cv2.putText(img, "PUB", (i, int((-2 - Y0) * PX_M)), cv2.FONT_HERSHEY_SIMPLEX, 3,
                    tuple(int(v) for v in rng.integers(0, 255, 3)), 8)
    # Relva com faixas e ruído
    x0, y0 = int((-4 - X0) * PX_M), int((-4 - Y0) * PX_M)
    x1, y1 = int((109 - X0) * PX_M), int((72 - Y0) * PX_M)
    relva = np.zeros((y1 - y0, x1 - x0, 3), np.float32)
    relva[:] = (50, 120, 45)
    faixa = 105 / 14 * PX_M
    for i in range(int((x1 - x0) / faixa) + 1):
        if i % 2:
            relva[:, int(i * faixa):int((i + 1) * faixa)] *= 0.88
    relva += rng.normal(0, 9, relva.shape)
    img[y0:y1, x0:x1] = np.clip(relva, 0, 255).astype(np.uint8)
    for linha in campo_ref.linhas():
        pts = ((linha - [X0, Y0]) * PX_M).astype(np.int32)
        cv2.polylines(img, [pts], False, (240, 240, 240), 3, cv2.LINE_AA)
    return img


def _camara(alvo: np.ndarray, focal: float):
    f = alvo - CAMARA
    f /= np.linalg.norm(f)
    direita = np.cross(f, [0, 0, 1.0])
    direita /= np.linalg.norm(direita)
    if direita[0] < 0:
        direita = -direita
    baixo = np.cross(f, direita)
    if baixo[2] > 0:
        baixo = -baixo
    R = np.stack([direita, baixo, f])
    K = np.array([[focal, 0, W / 2], [0, focal, H / 2], [0, 0, 1]])
    P = K @ np.hstack([R, (-R @ CAMARA)[:, None]])
    return P


def _proj(P, xyz):
    p = P @ np.append(xyz, 1.0)
    return p[:2] / p[2], p[2]


def gerar(pasta: Path, minuto: float = 12.0, segundos: float = 12.0, corte: tuple | None = None):
    """corte=(a, b): entre as imagens a e b mostra outra câmara (um grande plano sem campo)."""
    jogo = dados.carregar(1)
    f0 = int(np.searchsorted(jogo.tempo, minuto * 60))
    n = int(segundos * dados.FPS)
    pos = jogo.pos[f0:f0 + n].astype(float)
    bola = jogo.bola[f0:f0 + n].astype(float)
    # Árbitro: perto da bola, com atraso
    arb = np.copy(bola)
    arb = np.where(np.isnan(arb), np.nanmean(bola, axis=0), arb)
    arb = cv2.blur(arb.reshape(-1, 1, 2), (1, 51)).reshape(-1, 2) + [-6, 7]

    plano = _plano()
    A = np.array([[1 / PX_M, 0, X0], [0, 1 / PX_M, Y0], [0, 0, 1]])  # píxel do plano -> metros
    alvo_x = np.convolve(np.nan_to_num(bola[:, 0], nan=52.5), np.ones(25) / 25, mode="same")
    alvo_x[:12] = alvo_x[12]
    alvo_x[-12:] = alvo_x[-13]

    caminho = pasta / "sintetico.mp4"
    escritor = cv2.VideoWriter(str(caminho), cv2.VideoWriter_fourcc(*"mp4v"), dados.FPS, (W, H))
    verdade = {"pos": [], "caixas": [], "bola": [], "H": []}
    cores = [COR_CASA if e == 0 else COR_FORA for e in jogo.equipa]
    for j in np.flatnonzero(jogo.guarda_redes):
        cores[j] = COR_GR
    rng_corte = np.random.default_rng(5)
    outra = cv2.GaussianBlur(rng_corte.integers(0, 255, (H, W, 3), dtype=np.uint8), (0, 0), 6)
    for k in range(n):
        if corte and corte[0] <= k < corte[1]:
            img = np.roll(outra, 3 * (k - corte[0]), axis=1)   # grande plano a mexer
            escritor.write(img)
            verdade["pos"].append(np.full_like(pos[k], np.nan).tolist())
            verdade["caixas"].append([])
            verdade["bola"].append(None)
            verdade["H"].append(None)
            continue
        focal = 1500 + 250 * np.sin(k / n * np.pi)   # zoom que vai e volta
        P = _camara(np.array([alvo_x[k], 30.0, 0.0]), focal)
        Hc = P[:, [0, 1, 3]]                          # metros (z=0) -> píxeis
        img = cv2.warpPerspective(plano, Hc @ A, (W, H), flags=cv2.INTER_LINEAR)
        caixas = []
        # Desenhar de trás para a frente (y menor está mais longe)
        figuras = [(j, pos[k, j]) for j in range(pos.shape[1]) if not np.isnan(pos[k, j, 0])]
        figuras.append((99, arb[k]))
        # Público na bancada do outro lado e um treinador junto à linha do lado da câmara
        for i, (px, py) in enumerate(PUBLICO):
            figuras.append((200 + i, np.array([px + 0.5 * np.sin(k / 20 + i), py])))
        figuras.append((210, np.array([45 + 6 * np.sin(k / 60), 70.5])))
        figuras.sort(key=lambda t: t[1][1])
        for j, (x, y) in figuras:
            pe, _ = _proj(P, np.array([x, y, 0]))
            cabeca, _ = _proj(P, np.array([x, y, 1.8]))
            alt = pe[1] - cabeca[1]
            larg = 0.33 * alt
            x1, x2 = pe[0] - larg / 2, pe[0] + larg / 2
            if x2 < 0 or x1 > W or pe[1] < 0 or cabeca[1] > H:
                continue
            cor = COR_ARBITRO if j == 99 else COR_PUBLICO[j % len(COR_PUBLICO)] if j >= 200 else cores[j]
            yb = int(cabeca[1] + 0.45 * alt)
            cv2.rectangle(img, (int(x1), int(cabeca[1] + 0.15 * alt)), (int(x2), yb), cor, -1)
            cv2.rectangle(img, (int(x1 + larg * 0.1), yb), (int(x2 - larg * 0.1), int(pe[1])), (30, 30, 30), -1)
            cv2.circle(img, (int(pe[0]), int(cabeca[1] + 0.08 * alt)), max(2, int(0.08 * alt)), (140, 170, 210), -1)
            caixas.append([j + 1 if j < 99 else j, x1, cabeca[1], x2, pe[1]])
        b = None
        if not np.isnan(bola[k, 0]):
            pb, _ = _proj(P, np.array([*bola[k], 0.11]))
            r = max(2, int(0.11 * focal / 60))
            if 0 <= pb[0] < W and 0 <= pb[1] < H:
                cv2.circle(img, (int(pb[0]), int(pb[1])), r, (250, 250, 250), -1)
                b = [float(pb[0]), float(pb[1])]
        escritor.write(img)
        verdade["pos"].append(pos[k].tolist())
        verdade["caixas"].append(caixas)
        verdade["bola"].append(b)
        verdade["H"].append(Hc.tolist())
    escritor.release()

    # Calibração da imagem 0, como se alguém clicasse (com 1,5 px de erro)
    rng = np.random.default_rng(2)
    Hc0 = np.array(verdade["H"][0])
    pares = []
    for _, x, y in campo_ref.PONTOS:
        p = Hc0 @ [x, y, 1]
        u, v = p[:2] / p[2]
        if 20 < u < W - 20 and 20 < v < H - 20:
            pares.append([u + rng.normal(0, 1.5), v + rng.normal(0, 1.5), x, y])
    (pasta / "sintetico.calib.json").write_text(json.dumps({"video": "sintetico.mp4", "pontos": {"0": pares}}))
    (pasta / "verdade.json").write_text(json.dumps(verdade))
    return caminho, jogo.equipa, len(pares)


class DetetorPerfeito:
    """Usa as caixas verdadeiras, com 1,5 px de ruído e 5% de falhas."""

    def __init__(self, verdade):
        self.caixas = verdade["caixas"]
        self.bola = verdade["bola"]
        self.k = 0
        self.rng = np.random.default_rng(3)

    def __call__(self, imagem):
        cx = self.caixas[self.k]
        b = self.bola[self.k]
        self.k += 1
        pessoas = [[c[0], *(np.array(c[1:]) + self.rng.normal(0, 1.5, 4)), 0.9]
                   for c in cx if self.rng.random() > 0.05]
        bola = (b[0], b[1], 0.8) if b is not None and self.rng.random() > 0.2 else None
        return np.array(pessoas).reshape(-1, 6), bola


def main() -> int:
    pasta = Path(tempfile.mkdtemp())
    print(f"A gerar o vídeo sintético em {pasta}...")
    cortes = "--cortes" in sys.argv
    if cortes:
        sys.argv.remove("--cortes")
    pasta = Path(sys.argv[1]) if len(sys.argv) > 1 else pasta
    pasta.mkdir(parents=True, exist_ok=True)
    corte = (110, 150) if cortes else None
    if corte:
        print(f"Com um corte para outra câmara entre as imagens {corte[0]} e {corte[1]}.")
    video, equipa_real, n_pontos = gerar(pasta, corte=corte)
    print(f"Calibração com {n_pontos} pontos na imagem 0.")
    verdade = json.loads((pasta / "verdade.json").read_text())
    saida = processar.processar(video, pasta / "sintetico.calib.json", detetor=DetetorPerfeito(verdade))

    jogo = dados.carregar_ficheiro(saida)
    real = np.array(verdade["pos"])
    erros, certas, total = [], 0, 0
    publico_dentro = False
    for j, num in enumerate(jogo.numero):
        col = int(num) - 1
        if col == 98:
            print("ERRO: o árbitro entrou numa equipa")
            continue
        if col >= 199:
            print(f"ERRO: uma pessoa fora do campo ({col + 1}) entrou numa equipa")
            publico_dentro = True
            continue
        total += 1
        certas += int((jogo.equipa[j] == 0) == (equipa_real[col] == 0))
        with np.errstate(invalid="ignore"):
            d = np.linalg.norm(jogo.pos[:, j] - real[:len(jogo.tempo), col], axis=1)
        erros.append(d[~np.isnan(d)])
    erros = np.concatenate(erros)
    print(f"Jogadores no quadro: {total} (equipas certas: {certas}/{total})")
    print(f"Erro de posição: mediana {np.median(erros):.2f} m, 95% abaixo de {np.percentile(erros, 95):.2f} m")
    if corte:
        depois = np.isfinite(jogo.pos[corte[1] + 5:, :, 0]).any(axis=1).mean()
        durante = np.isfinite(jogo.pos[corte[0] + 15:corte[1] - 15, :, 0]).any(axis=1).mean()
        print(f"Depois do corte, imagens com jogadores: {depois * 100:.0f}% (devia ser ~100%)")
        print(f"Durante o corte, imagens com jogadores: {durante * 100:.0f}% (devia ser 0%)")
        ok_corte = depois > 0.95 and durante < 0.05
    else:
        ok_corte = True
    print(f"Cores das equipas: {jogo.cores}")
    ok = ok_corte and not publico_dentro and np.median(erros) < 1.0 and certas >= total - 1 and total >= 18
    print("RESULTADO:", "OK" if ok else "FALHOU")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
