"""Descarregar e ler os dados de tracking de exemplo da Metrica Sports.

Os ficheiros CSV têm uma linha por imagem (25 por segundo) com a posição de
cada jogador e da bola. As coordenadas vêm de 0 a 1; aqui passam a metros
num campo de 105 x 68, com (0, 0) no canto superior esquerdo.
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

COMPRIMENTO = 105.0
LARGURA = 68.0
FPS = 25

URL_BASE = "https://raw.githubusercontent.com/metrica-sports/sample-data/master/data"
PASTA_DADOS = Path(__file__).resolve().parent.parent / "data"


@dataclass
class Jogo:
    periodo: np.ndarray      # (F,) 1 ou 2
    tempo: np.ndarray        # (F,) segundos desde o início do jogo
    pos: np.ndarray          # (F, J, 2) metros, NaN quando o jogador não está em campo
    bola: np.ndarray         # (F, 2) metros, NaN quando não há bola detetada
    equipa: np.ndarray       # (J,) 0 = casa, 1 = fora
    numero: list[str]        # (J,) número da camisola
    guarda_redes: np.ndarray # (J,) True para o guarda-redes
    video: str | None = None # vídeo original, quando os dados vêm de um vídeo
    titulo: str = ""
    cores: list | None = None  # cores RGB das duas equipas (das camisolas, quando vêm de vídeo)
    nomes: list | None = None  # nomes das duas equipas

    def nome(self, e: int) -> str:
        if self.nomes and len(self.nomes) == 2 and self.nomes[e]:
            return self.nomes[e]
        if self.video or self.cores:
            return ("Equipa clara", "Equipa escura")[e]
        return ("Casa", "Fora")[e]

    @property
    def n_imagens(self) -> int:
        return len(self.tempo)


def _nome_ficheiro(jogo: int, lado: str) -> str:
    return f"Sample_Game_{jogo}_RawTrackingData_{lado}_Team.csv"


def descarregar(jogo: int = 1) -> None:
    PASTA_DADOS.mkdir(parents=True, exist_ok=True)
    for lado in ("Home", "Away"):
        nome = _nome_ficheiro(jogo, lado)
        destino = PASTA_DADOS / nome
        if destino.exists():
            continue
        url = f"{URL_BASE}/Sample_Game_{jogo}/{nome}"
        print(f"A descarregar {nome} (cerca de 30 MB)...")
        tmp = destino.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(destino)


def _ler_csv(caminho: Path):
    with open(caminho, encoding="utf-8") as f:
        f.readline()
        numeros = f.readline().strip().split(",")
        cabecalho = f.readline().strip().split(",")
    valores = np.loadtxt(caminho, delimiter=",", skiprows=3, dtype=np.float64)
    # Colunas: Period, Frame, Time, depois pares (x, y) por jogador, e por fim a bola.
    nomes = [c for c in cabecalho[3:] if c and c != "Ball"]
    nums = [n for n in numeros[3:] if n]
    xy = valores[:, 3:3 + 2 * len(nomes)].reshape(len(valores), len(nomes), 2)
    bola = valores[:, -2:]
    return valores[:, 0].astype(np.int8), valores[:, 2], xy, bola, nums


def carregar(jogo: int = 1) -> Jogo:
    cache = PASTA_DADOS / f"jogo{jogo}.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=False)
        return Jogo(d["periodo"], d["tempo"], d["pos"], d["bola"], d["equipa"],
                    list(d["numero"]), d["guarda_redes"])

    descarregar(jogo)
    print("A ler os dados (só na primeira vez, demora uns segundos)...")
    periodo, tempo, casa, bola, nums_casa = _ler_csv(PASTA_DADOS / _nome_ficheiro(jogo, "Home"))
    _, _, fora, _, nums_fora = _ler_csv(PASTA_DADOS / _nome_ficheiro(jogo, "Away"))

    escala = np.array([COMPRIMENTO, LARGURA])
    pos = np.concatenate([casa, fora], axis=1) * escala
    bola = bola * escala
    equipa = np.array([0] * casa.shape[1] + [1] * fora.shape[1], dtype=np.int8)
    numero = nums_casa + nums_fora
    # Na Metrica o primeiro jogador de cada equipa é o guarda-redes.
    gr = np.zeros(len(numero), dtype=bool)
    gr[0] = True
    gr[casa.shape[1]] = True

    np.savez(cache, periodo=periodo, tempo=tempo, pos=pos.astype(np.float32),
             bola=bola.astype(np.float32), equipa=equipa, numero=np.array(numero),
             guarda_redes=gr)
    return carregar(jogo)


def guardar_ficheiro(jogo: Jogo, caminho: Path) -> None:
    np.savez(caminho, periodo=jogo.periodo, tempo=jogo.tempo, pos=jogo.pos.astype(np.float32),
             bola=jogo.bola.astype(np.float32), equipa=jogo.equipa, numero=np.array(jogo.numero),
             guarda_redes=jogo.guarda_redes, video=np.array(jogo.video or ""),
             titulo=np.array(jogo.titulo),
             cores=np.array(jogo.cores if jogo.cores else np.zeros((0, 3)), dtype=np.int16),
             nomes=np.array(jogo.nomes if jogo.nomes else ["", ""]))


def carregar_ficheiro(caminho: Path) -> Jogo:
    """Lê um ficheiro .npz gerado a partir de um vídeo (python -m quadro_tatico.video)."""
    caminho = Path(caminho)
    d = np.load(caminho, allow_pickle=False)
    video = str(d["video"]) if "video" in d else ""
    if video and not Path(video).is_absolute():
        video = str((caminho.parent / video).resolve())
    if video and not Path(video).exists():
        print(f"Aviso: não encontrei o vídeo {video}; mostro só o quadro.")
        video = ""
    return Jogo(d["periodo"], d["tempo"], d["pos"], d["bola"], d["equipa"],
                [str(n) for n in d["numero"]], d["guarda_redes"],
                video=video or None, titulo=str(d["titulo"]) if "titulo" in d else "",
                cores=[tuple(int(v) for v in c) for c in d["cores"]] if "cores" in d and len(d["cores"]) == 2 else None,
                nomes=[str(x) for x in d["nomes"]] if "nomes" in d else None)
