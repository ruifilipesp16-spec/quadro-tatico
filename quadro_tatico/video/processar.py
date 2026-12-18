"""Do vídeo aos dados do quadro.

1. Uma passagem pelo vídeo: deteta jogadores e bola, segue-os de imagem para
   imagem, guarda a cor das camisolas e estima o movimento da câmara.
2. Encadeia o movimento da câmara a partir das imagens calibradas para saber
   onde está o campo em cada imagem, e passa os pés de cada jogador para metros.
3. Separa as equipas pela cor, limpa e suaviza as posições e passa tudo para
   25 imagens por segundo (o mesmo ritmo dos dados de exemplo).
4. Grava o ficheiro .npz para o quadro e um vídeo anotado, com uma elipse
   por baixo de cada jogador, a velocidade e a bola.
"""

from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import uniform_filter1d

from .. import analise
from ..dados import FPS, Jogo, guardar_ficheiro
from . import camara, equipas

MARGEM_FORA = 3.0  # metros fora do campo ainda aceites numa imagem (lançamentos, cantos)
MARGEM_JOGADOR = 1.0     # para contar como jogador, tem de estar quase sempre dentro do campo
DENTRO_MIN = 0.7         # fração mínima das aparições dentro do campo (com MARGEM_JOGADOR)


def _suavizar(x: np.ndarray, tamanho: int) -> np.ndarray:
    """Média móvel ao longo do eixo 0 que ignora NaN e mantém os NaN onde estavam."""
    if tamanho <= 1:
        return x
    ok = ~np.isnan(x)
    soma = uniform_filter1d(np.where(ok, x, 0.0), tamanho, axis=0, mode="nearest")
    conta = uniform_filter1d(ok.astype(float), tamanho, axis=0, mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        res = soma / conta
    res[~ok] = np.nan
    return res


def _reamostrar(tv: np.ndarray, valores: np.ndarray, t: np.ndarray, lacuna_max: float) -> np.ndarray:
    """Interpola pontos (N, 2) dos tempos tv para os tempos t, sem atravessar lacunas grandes."""
    res = np.full((len(t), 2), np.nan)
    ok = ~np.isnan(valores).any(axis=1)
    if ok.sum() < 2:
        return res
    tv_ok, v_ok = tv[ok], valores[ok]
    depois = np.searchsorted(tv_ok, t)
    antes = depois - 1
    dentro = (antes >= 0) & (depois < len(tv_ok))
    lacuna = np.full(len(t), np.inf)
    lacuna[dentro] = tv_ok[depois[dentro]] - tv_ok[antes[dentro]]
    usar = dentro & (lacuna <= lacuna_max)
    for c in range(2):
        res[usar, c] = np.interp(t[usar], tv_ok, v_ok[:, c])
    return res


def _detetar_partes(t: np.ndarray, pos: np.ndarray, equipa: np.ndarray) -> np.ndarray:
    """1.ª e 2.ª parte: as equipas trocam de campo ao intervalo.

    Compara, minuto a minuto, a posição média das duas equipas. Se a ordem
    se inverter de forma duradoura (pelo menos 10 minutos), começa a 2.ª parte.
    """
    periodo = np.ones(len(t), dtype=np.int8)
    if t[-1] < 30 * 60:
        return periodo
    minutos = (t // 60).astype(int)
    sinais = []
    for m in range(minutos.max() + 1):
        sel = minutos == m
        with np.errstate(all="ignore"):
            d = np.nanmean(pos[sel][:, equipa == 0, 0]) - np.nanmean(pos[sel][:, equipa == 1, 0])
        sinais.append(np.sign(d) if not np.isnan(d) else 0)
    sinais = np.array(sinais)
    validos = np.flatnonzero(sinais != 0)
    if len(validos) < 20:
        return periodo
    primeiro = sinais[validos[0]]
    for i, m in enumerate(validos):
        seguintes = sinais[validos[i:i + 10]]
        if len(seguintes) >= 10 and (seguintes == -primeiro).mean() >= 0.8:
            periodo[minutos >= m] = 2
            break
    return periodo


def _escritor_video(caminho: Path, largura: int, altura: int, fps: float):
    import imageio_ffmpeg
    w = imageio_ffmpeg.write_frames(str(caminho), (largura, altura), fps=fps, codec="libx264",
                                    quality=7, macro_block_size=2, pix_fmt_out="yuv420p")
    w.send(None)
    return w


def processar(video: Path, calibracao: Path, saida: Path | None = None, detetor=None,
              inicio: float = 0.0, fim: float | None = None, anotar: bool = True,
              passo: int = 1, progresso=None, nomes: list[str] | None = None,
              por_segundo: float | None = None, tamanho: int = 1280) -> Path:
    """Processa o vídeo e grava o ficheiro para o quadro.

    passo: analisar só uma em cada `passo` imagens (2 = metade do tempo).
    por_segundo: em alternativa a passo, quantas imagens analisar por segundo de vídeo.
    tamanho: largura da imagem dada ao detetor (1920 vê melhor os jogadores longe, mais lento).
    progresso: função opcional progresso(fração 0..1, texto), para mostrar o avanço.
    """
    video = Path(video)
    saida = Path(saida) if saida else video.with_suffix(".npz")
    passo = max(1, int(passo))

    def avisar(fracao, texto):
        if progresso:
            progresso(fracao, texto)

    if detetor is None:
        from .detetar import DetetorYOLO
        avisar(0.0, "A carregar o modelo de deteção...")
        detetor = DetetorYOLO(tamanho=tamanho, aviso=lambda t: avisar(0.0, t))

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Não consegui abrir o vídeo {video}")
    fps_v = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_v = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    largura = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    altura = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if por_segundo:
        passo = max(1, int(round(fps_v / por_segundo)))
    dispositivo = getattr(detetor, "dispositivo", "")
    if dispositivo:
        print(f"A detetar com: {dispositivo}")
    i0 = int(round(inicio * fps_v))
    i1 = total_v if fim is None else min(total_v, int(round(fim * fps_v)))

    todas_calibradas = camara.ler_calibracao(calibracao)
    if not todas_calibradas:
        raise SystemExit("A calibração não tem nenhuma imagem com 4 pontos ou mais. "
                         "Corre primeiro: python -m quadro_tatico.video calibrar " + str(video))
    biblioteca = camara.BibliotecaCalibracoes(str(video), todas_calibradas, largura)

    # ---------- 1. passagem pelo vídeo ----------
    a_analisar = list(range(i0, i1, passo))
    print(f"A analisar {len(a_analisar)} imagens de {video.name} "
          f"({largura}x{altura}, {fps_v:.0f} imagens/s{', 1 em cada ' + str(passo) if passo > 1 else ''})...")
    cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
    seguidor = camara.SeguidorCamara(largura)
    globais: list[np.ndarray | None] = []
    deteccoes: list[tuple[np.ndarray, tuple | None]] = []
    calibradas: dict[int, np.ndarray] = {}
    cores = defaultdict(list)
    plano_calibrado = False
    ultima_tentativa = -10**9
    tentar_cada = max(1, int(round(fps_v / passo / 2)))   # tentar recalibrar a cada meio segundo
    auto = 0
    t_ini = time.time()
    atual = i0
    for k, imagem in enumerate(a_analisar):
        while atual < imagem:
            cap.grab()
            atual += 1
        ok, img = cap.read()
        atual += 1
        if not ok:
            break
        pessoas, bola = detetor(img)
        caixas = pessoas[:, 1:5] if len(pessoas) else np.zeros((0, 4))
        g = seguidor.proxima(img, caixas)
        globais.append(g)
        deteccoes.append((pessoas, bola))
        if g is None:                       # plano novo (início ou corte de câmara)
            plano_calibrado = False
            ultima_tentativa = -10**9
        if imagem in todas_calibradas:
            calibradas[k] = todas_calibradas[imagem]
            plano_calibrado = True
        elif not plano_calibrado and k - ultima_tentativa >= tentar_cada:
            ultima_tentativa = k
            H = biblioteca.calibrar(img, caixas)
            if H is not None:
                calibradas[k] = H
                plano_calibrado = True
                auto += 1
        if k % max(1, 2 // passo) == 0:
            for p in pessoas:
                c = equipas.cor_camisola(img, p[1:5])
                if c is not None:
                    cores[int(p[0])].append(c)
        if k % 25 == 0 and k:
            passou = time.time() - t_ini
            falta = passou / k * (len(a_analisar) - k)
            texto = f"{k}/{len(a_analisar)} imagens, " + (f"faltam cerca de {falta / 60:.0f} min" if falta >= 60 else "falta menos de 1 min")
            print("  " + texto, end="\r")
            avisar(0.9 * k / len(a_analisar), texto + (f"  ·  {dispositivo}" if dispositivo else ""))
    cap.release()
    n_v = len(deteccoes)
    print(" " * 60, end="\r")

    # ---------- 2. câmara ----------
    homografias = camara.encadear(globais, calibradas)
    cobertas = int((~np.isnan(homografias[:, 0, 0])).sum())
    planos = sum(1 for h in globais if h is None)
    print(f"Câmara: {planos} planos, {auto} calibrados sozinhos; campo conhecido em "
          f"{cobertas} de {n_v} imagens ({cobertas / max(n_v, 1) * 100:.0f}%).")
    if cobertas == 0:
        raise SystemExit("Nenhuma imagem ficou calibrada. Calibra uma imagem da câmara principal "
                         "dentro do troço que estás a processar.")
    avisar(0.92, "A juntar as posições...")

    # ---------- 3. equipas e posições ----------
    # Só quem está quase sempre dentro do campo é jogador: público, treinadores e
    # suplentes junto à linha ficam de fora (e não baralham as cores das equipas).
    dentro, vistos = defaultdict(int), defaultdict(int)
    for k, (pessoas, _) in enumerate(deteccoes):
        H = homografias[k]
        if len(pessoas) == 0 or np.isnan(H).any():
            continue
        pes = np.column_stack([(pessoas[:, 1] + pessoas[:, 3]) / 2, pessoas[:, 4]])
        xy = camara.projetar(H, pes)
        ok = ((xy[:, 0] >= -MARGEM_JOGADOR) & (xy[:, 0] <= 105 + MARGEM_JOGADOR) &
              (xy[:, 1] >= -MARGEM_JOGADOR) & (xy[:, 1] <= 68 + MARGEM_JOGADOR))
        for i, d in zip(pessoas[:, 0].astype(int), ok):
            vistos[i] += 1
            dentro[i] += int(d)
    no_campo = {i for i in vistos if dentro[i] >= DENTRO_MIN * vistos[i]}
    fora_campo = len(set(cores) - no_campo)
    equipa_de, cores_rgb = equipas.agrupar({i: c for i, c in cores.items() if i in no_campo})
    if fora_campo:
        print(f"Fora do campo (público, bancos): {fora_campo} pessoas ignoradas.")
    if not equipa_de:
        raise SystemExit("Não consegui separar as equipas: há poucos jogadores detetados.")
    primeira = {}
    for k, (pessoas, _) in enumerate(deteccoes):
        for p in pessoas:
            primeira.setdefault(int(p[0]), k)
    ids = sorted(equipa_de, key=lambda i: (equipa_de[i], primeira.get(i, 0)))
    coluna = {i: j for j, i in enumerate(ids)}
    print(f"Equipas: {sum(1 for i in ids if equipa_de[i] == 0)} e "
          f"{sum(1 for i in ids if equipa_de[i] == 1)} jogadores seguidos "
          f"({len(no_campo) - len(ids)} postos de parte: árbitros, guarda-redes ou deteções curtas).")

    pos_v = np.full((n_v, len(ids), 2), np.nan)
    bola_v = np.full((n_v, 2), np.nan)
    for k, (pessoas, bola) in enumerate(deteccoes):
        H = homografias[k]
        if np.isnan(H).any():
            continue
        sel = [p for p in pessoas if int(p[0]) in coluna]
        if sel:
            pes = np.array([[(p[1] + p[3]) / 2, p[4]] for p in sel])
            m = camara.projetar(H, pes)
            for p, xy in zip(sel, m):
                pos_v[k, coluna[int(p[0])]] = xy
        if bola is not None:
            bola_v[k] = camara.projetar(H, np.array([bola[:2]]))[0]
    fora = ((pos_v[..., 0] < -MARGEM_FORA) | (pos_v[..., 0] > 105 + MARGEM_FORA) |
            (pos_v[..., 1] < -MARGEM_FORA) | (pos_v[..., 1] > 68 + MARGEM_FORA))
    pos_v[fora] = np.nan
    fora_b = ((bola_v[:, 0] < -MARGEM_FORA) | (bola_v[:, 0] > 105 + MARGEM_FORA) |
              (bola_v[:, 1] < -MARGEM_FORA) | (bola_v[:, 1] > 68 + MARGEM_FORA))
    bola_v[fora_b] = np.nan

    # Passar para 25 imagens por segundo e suavizar.
    tv = np.arange(n_v) * passo / fps_v
    t = np.arange(0, tv[-1] + 1e-9, 1 / FPS)
    lacuna = max(0.5, 1.5 * passo / fps_v)
    pos = np.stack([_reamostrar(tv, pos_v[:, j], t, lacuna) for j in range(len(ids))], axis=1)
    pos = _suavizar(pos, 7)
    bola = _suavizar(_reamostrar(tv, bola_v, t, 1.0), 3)

    jogo = Jogo(
        periodo=_detetar_partes(t, pos, np.array([equipa_de[i] for i in ids])),
        tempo=t,
        pos=pos.astype(np.float32),
        bola=bola.astype(np.float32),
        equipa=np.array([equipa_de[i] for i in ids], dtype=np.int8),
        numero=[str(i) for i in ids],
        guarda_redes=np.zeros(len(ids), dtype=bool),
        titulo=video.stem,
        cores=cores_rgb,
        nomes=nomes,
    )

    # ---------- 4. vídeo anotado e ficheiro ----------
    if anotar:
        anotado = saida.with_name(saida.stem + "_anotado.mp4")
        print(f"A gravar o vídeo anotado em {anotado}...")
        avisar(0.94, "A gravar o vídeo anotado...")
        est = analise.calcular(jogo)
        _anotar(video, anotado, i0, deteccoes, coluna, jogo, est, fps_v, largura, altura, passo)
        jogo.video = anotado.name
    else:
        jogo.video = None
    guardar_ficheiro(jogo, saida)
    print(f"Dados guardados em {saida}")
    avisar(1.0, "Pronto")
    return saida


def _anotar(video: Path, destino: Path, i0: int, deteccoes, coluna, jogo: Jogo,
            est: analise.Estatisticas, fps_v: float, largura: int, altura: int, passo: int = 1) -> None:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
    escritor = _escritor_video(destino, largura, altura, fps_v / passo)
    cores_bgr = [tuple(int(v) for v in c[::-1]) for c in (jogo.cores or [(245, 245, 245), (96, 160, 255)])]
    amarelo = (64, 214, 247)
    escala = altura / 720
    for k, (pessoas, bola) in enumerate(deteccoes):
        if k:
            for _ in range(passo - 1):
                cap.grab()
        ok, img = cap.read()
        if not ok:
            break
        f = min(int(round(k * passo / fps_v * FPS)), jogo.n_imagens - 1)
        for p in pessoas:
            j = coluna.get(int(p[0]))
            if j is None:
                continue
            x1, y1, x2, y2 = p[1:5]
            cx, w = (x1 + x2) / 2, x2 - x1
            cor = cores_bgr[jogo.equipa[j]]
            cv2.ellipse(img, (int(cx), int(y2)), (max(4, int(w * 0.6)), max(2, int(w * 0.2))),
                        0, -30, 210, cor, max(1, int(2 * escala)), cv2.LINE_AA)
            v = est.velocidade[f, j]
            if not np.isnan(v):
                texto = f"{v:.0f} km/h"
                cv2.putText(img, texto, (int(cx - 22 * escala), int(y1 - 6 * escala)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45 * escala, (255, 255, 255),
                            max(1, int(1.2 * escala)), cv2.LINE_AA)
        if bola is not None:
            cv2.circle(img, (int(bola[0]), int(bola[1])), int(11 * escala), amarelo,
                       max(2, int(2.5 * escala)), cv2.LINE_AA)
        escritor.send(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).tobytes())
    escritor.close()
    cap.release()
