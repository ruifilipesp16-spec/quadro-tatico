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
    equipa: np.ndarray | None = None  # (J,) equipa de cada jogador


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
        equipa=jogo.equipa,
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


# ---------------------------------------------------------------------------
# Estatísticas do jogo: jogadas, remates, ataques por lado, recuperações,
# linha defensiva e área média. Tudo a partir das posições.
# ---------------------------------------------------------------------------

TOQUE_DV = 6.0          # m/s de mudança brusca na velocidade da bola = alguém tocou-lhe
REMATE_VMIN = 30.0      # km/h mínimos da bola depois do toque
REMATE_DMAX = 32.0      # metros máximos até à linha de golo
REMATE_ABERTURA = 8.0   # metros para fora dos postes que ainda contam como remate
REMATE_LARGURA_ZONA = 20.0  # metros para cada lado do centro da baliza de onde se remata
POSTE = 3.66            # meia largura da baliza
JOGADA_MIN = 1.0        # segundos mínimos de uma jogada para entrar na média de passes
ULTIMO_TERCO = 35.0     # metros a partir da linha de golo
TROCA_MIN = 1.0         # segundos mínimos de posse para contar como troca de posse
LADOS = ("esquerda", "centro", "direita")


def ataca_para_direita(jogo: Jogo) -> dict[tuple[int, int], bool]:
    """Para cada (parte, equipa): True se ataca a baliza da direita (x = 105)."""
    res = {}
    for per in np.unique(jogo.periodo):
        m = jogo.periodo == per
        medias = []
        for e in (0, 1):
            sel = jogo.equipa == e
            if (sel & jogo.guarda_redes).any():
                sel = sel & jogo.guarda_redes
            with np.errstate(all="ignore"):
                medias.append(np.nanmean(jogo.pos[m][:, sel, 0]))
        for e in (0, 1):
            res[(int(per), e)] = bool(medias[e] < medias[1 - e]) if not np.isnan(medias).any() else e == 0
    return res


@dataclass
class EventosJogo:
    jogadas: list[tuple[int, int, int, int]]          # (início, fim, equipa, passes)
    ataques: list[tuple[int, int, int]]               # (imagem, equipa, lado 0/1/2)
    remates: list[tuple[int, int, bool]]              # (imagem, equipa, à baliza)
    recuperacoes: list[tuple[int, int]]               # (imagem, equipa que ganhou a bola)
    amostras: np.ndarray                              # imagens amostradas (1 por segundo)
    linha_def: np.ndarray                             # (A, 2) metros da linha defensiva à própria baliza
    area: np.ndarray                                  # (A, 2) área da equipa em m²


def _toques_bola(bola: np.ndarray) -> tuple[list[int], np.ndarray]:
    vb = np.gradient(bola, axis=0) * FPS
    vb0 = np.nan_to_num(vb)
    n = len(bola)
    soma = np.vstack([np.zeros((1, 2)), np.cumsum(vb0, axis=0)])
    i = np.arange(n)
    depois = (soma[np.minimum(i + 4, n)] - soma[i]) / np.maximum(np.minimum(i + 4, n) - i, 1)[:, None]
    antes = (soma[i] - soma[np.maximum(i - 4, 0)]) / np.maximum(i - np.maximum(i - 4, 0), 1)[:, None]
    dv = np.linalg.norm(depois - antes, axis=1)
    toques: list[int] = []
    for k in np.flatnonzero(dv > TOQUE_DV):
        if toques and k - toques[-1] < 8:
            if dv[k] > dv[toques[-1]]:
                toques[-1] = int(k)
            continue
        toques.append(int(k))
    return toques, depois


def _remates(jogo: Jogo, direita: dict) -> list[tuple[int, int, bool]]:
    bola = jogo.bola.astype(float)
    pos = jogo.pos.astype(float)
    n = len(bola)
    toques, vel = _toques_bola(bola)
    gr = {e: np.flatnonzero((jogo.equipa == e) & jogo.guarda_redes) for e in (0, 1)}
    res = []
    ultimo = -100
    for i in toques:
        if i < 5 or i > n - 60 or i - ultimo < 25:
            continue
        v = vel[i]
        if np.linalg.norm(v) * 3.6 < REMATE_VMIN or np.isnan(bola[i, 0]):
            continue
        d = np.linalg.norm(pos[i] - bola[i], axis=1)
        d = np.where(np.isnan(d), np.inf, d)
        p = int(np.argmin(d))
        if d[p] > 3.0:
            continue
        e = int(jogo.equipa[p])
        gx = 105.0 if direita[(int(jogo.periodo[i]), e)] else 0.0
        bx, by = bola[i]
        if abs(gx - bx) > REMATE_DMAX or (gx - bx) * v[0] <= 0:
            continue
        if abs(by - 34) > REMATE_LARGURA_ZONA:
            continue   # muito encostado à linha lateral: é um cruzamento, não um remate
        y_baliza = by + v[1] * (gx - bx) / v[0]
        if abs(y_baliza - 34) > POSTE + REMATE_ABERTURA:
            continue
        # Quem toca a seguir? Um colega quer dizer passe ou cruzamento.
        toque = None
        for m in range(i + 4, min(n, i + 60)):
            dm = np.linalg.norm(pos[m] - bola[m], axis=1)
            dm = np.where(np.isnan(dm), np.inf, dm)
            q = int(np.argmin(dm))
            if q != p and dm[q] < 1.2:
                toque = q
                break
        if toque is not None and jogo.equipa[toque] == e:
            continue
        futuro = bola[i:i + 60, 0]
        chega = np.nanmin(np.abs(futuro - gx)) if np.isfinite(futuro).any() else 99.0
        gr_adv = toque is not None and toque in gr[1 - e]
        a_baliza = abs(y_baliza - 34) <= POSTE + 1.0 and (chega < 2.0 or gr_adv)
        if toque is not None and not gr_adv and chega > 2.0:
            a_baliza = False   # bloqueado por um defesa
        res.append((i, e, bool(a_baliza)))
        ultimo = i
    return res


def _corridas(a: np.ndarray) -> list[list[int]]:
    mudancas = np.flatnonzero(np.diff(a)) + 1
    inicios = np.concatenate([[0], mudancas])
    fins = np.concatenate([mudancas - 1, [len(a) - 1]])
    return [[int(i), int(f), int(a[i])] for i, f in zip(inicios, fins)]


def _filtrar_trocas(eq: np.ndarray, minimo: int) -> np.ndarray:
    a = eq.copy()
    for _ in range(3):
        rr = _corridas(a)
        for k in range(1, len(rr) - 1):
            i, f, t = rr[k]
            antes, depois = rr[k - 1][2], rr[k + 1][2]
            if t >= 0 and f - i + 1 < minimo and antes == depois and antes >= 0 and antes != t:
                a[i:f + 1] = antes
    return a


def eventos_jogo(jogo: Jogo, est: Estatisticas) -> EventosJogo:
    direita = ataca_para_direita(jogo)
    dono = est.dono
    eq_dono = np.where(dono >= 0, jogo.equipa[np.maximum(dono, 0)], -1)
    fins_passe = np.array([p[1] for p in est.passes], dtype=int)
    eq_passe = np.array([jogo.equipa[p[2]] for p in est.passes], dtype=int)

    # Trocas de posse de menos de 1 s no meio de uma jogada da outra equipa são
    # ruído (a bola passa perto de um adversário): ficam com a equipa que tinha a bola.
    eq_dono = _filtrar_trocas(eq_dono, int(TROCA_MIN * FPS))

    jogadas, ataques, recuperacoes = [], [], []
    n = len(eq_dono)
    i = 0
    anterior = -1
    while i < n:
        e = eq_dono[i]
        k = i
        while k + 1 < n and eq_dono[k + 1] == e:
            k += 1
        if e >= 0:
            sel = (fins_passe >= i) & (fins_passe <= k) & (eq_passe == e)
            jogadas.append((i, k, int(e), int(sel.sum())))
            if anterior == 1 - e:
                recuperacoes.append((i, int(e)))
            # Entrada no último terço: primeira imagem da jogada com a bola lá.
            bx = jogo.bola[i:k + 1, 0]
            gx = 105.0 if direita[(int(jogo.periodo[i]), int(e))] else 0.0
            dentro = np.flatnonzero(np.abs(gx - bx) < ULTIMO_TERCO)
            comecou_dentro = len(dentro) and dentro[0] == 0
            if len(dentro) and not comecou_dentro:
                f = i + int(dentro[0])
                y = float(jogo.bola[f, 1])
                lado = 0 if y < 68 / 3 else (1 if y < 2 * 68 / 3 else 2)
                if gx == 0.0:
                    lado = 2 - lado   # a atacar para a esquerda, a esquerda do jogador é o fundo do quadro
                ataques.append((f, int(e), lado))
        anterior = e
        i = k + 1

    amostras = np.arange(0, n, FPS)
    linha = np.full((len(amostras), 2), np.nan)
    area = np.full((len(amostras), 2), np.nan)
    for a, f in enumerate(amostras):
        ld = linhas_defensivas(jogo.pos[f], jogo.equipa, jogo.guarda_redes)
        for e in (0, 1):
            if ld[e] is not None:
                x, lado = ld[e]
                linha[a, e] = x if lado == "esq" else COMPRIMENTO - x
            sel = (jogo.equipa == e) & ~jogo.guarda_redes
            _, area[a, e] = forma_equipa(jogo.pos[f, sel])
    area[area == 0] = np.nan

    return EventosJogo(jogadas, ataques, _remates(jogo, direita), recuperacoes, amostras, linha, area)


def resumo_jogo(ev: EventosJogo, est: Estatisticas, ate: int, desde: int = 0) -> dict:
    """Estatísticas das duas equipas entre duas imagens."""
    r = resumo_janela(est, desde, ate)
    res = {"posse": r["posse"], "passes": r["passes"]}

    def conta(lista, cond=lambda x: True):
        c = np.zeros(2, dtype=int)
        for item in lista:
            if desde <= item[0] <= ate and cond(item):
                c[item[1]] += 1
        return c

    media = np.zeros(2)
    for e in (0, 1):
        jg = [p for i, f, eq, p in ev.jogadas
              if eq == e and desde <= i and f <= ate and (f - i + 1) >= JOGADA_MIN * FPS]
        media[e] = np.mean(jg) if jg else 0.0
    res["media_passes"] = media
    res["n_jogadas"] = np.array([sum(1 for i, f, eq, _ in ev.jogadas if eq == e and desde <= i <= ate)
                                 for e in (0, 1)])
    jg_eq = [(i, eq) for i, f, eq, _ in ev.jogadas]
    res["remates"] = conta(ev.remates)
    res["remates_baliza"] = conta(ev.remates, lambda x: x[2])
    res["ataques"] = conta(ev.ataques)
    res["ataques_lado"] = np.array([conta(ev.ataques, lambda x, l=l: x[2] == l) for l in range(3)]).T  # (2, 3)
    res["recuperacoes"] = conta(ev.recuperacoes)
    sel = (ev.amostras >= desde) & (ev.amostras <= ate)
    with np.errstate(all="ignore"):
        res["linha_def"] = np.nanmean(ev.linha_def[sel], axis=0) if sel.any() else np.full(2, np.nan)
        res["area"] = np.nanmean(ev.area[sel], axis=0) if sel.any() else np.full(2, np.nan)
    dist = est.distancia_acum[ate + 1] - est.distancia_acum[desde]
    # Distância só dos jogadores de cada equipa
    res["distancia"] = np.array([dist[est.equipa == e].sum() / 1000 for e in (0, 1)])
    return res
