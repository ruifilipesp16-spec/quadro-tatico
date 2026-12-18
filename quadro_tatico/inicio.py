"""Menu inicial: tudo com o rato, sem terminal.

  python -m quadro_tatico.inicio      (ou duplo clique em "Quadro Tatico.bat")

Jogos de exemplo, analisar um vídeo (escolher o ficheiro, calibrar, processar
com barra de progresso e abrir o quadro) ou abrir uma análise já guardada.
"""

from __future__ import annotations

import os
import threading
import time
import traceback
from pathlib import Path

import pygame

from .visor import AMARELO, FUNDO, FUNDO_PAINEL, FUNDO_TOPO, TEXTO, TEXTO_FRACO, _fonte

LARGURA, ALTURA = 760, 560
VERMELHO = (235, 90, 90)


# ---------- janelas do Windows para escolher ficheiros ----------

def _escolher_ficheiro(titulo: str, tipos: list[tuple[str, str]]) -> Path | None:
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError:
        return None
    raiz = tk.Tk()
    raiz.withdraw()
    raiz.attributes("-topmost", True)
    caminho = filedialog.askopenfilename(title=titulo, filetypes=tipos + [("Todos os ficheiros", "*.*")])
    raiz.destroy()
    return Path(caminho) if caminho else None


VIDEOS = [("Vídeos", "*.mp4 *.mov *.mkv *.avi *.m4v *.webm")]
ANALISES = [("Análises do quadro tático", "*.npz")]


# ---------- elementos simples ----------

class Botao:
    def __init__(self, rect, texto, valor, destaque=False, ativo=False):
        self.rect = pygame.Rect(rect)
        self.texto = texto
        self.valor = valor
        self.destaque = destaque
        self.ativo = ativo

    def desenhar(self, ecra, fonte, rato):
        por_cima = self.rect.collidepoint(rato)
        if self.ativo:
            fundo, cor = AMARELO, FUNDO
        else:
            fundo = (70, 50, 88) if por_cima else FUNDO_PAINEL
            cor = AMARELO if self.destaque else TEXTO
        pygame.draw.rect(ecra, fundo, self.rect, border_radius=10)
        pygame.draw.rect(ecra, AMARELO if (self.destaque or por_cima) else (80, 64, 96), self.rect, 2,
                         border_radius=10)
        t = fonte.render(self.texto, True, cor)
        ecra.blit(t, t.get_rect(center=self.rect.center))


class Campo:
    """Caixa de texto de uma linha."""

    def __init__(self, rect, texto=""):
        self.rect = pygame.Rect(rect)
        self.texto = texto
        self.focado = False

    def desenhar(self, ecra, fonte):
        pygame.draw.rect(ecra, (20, 14, 28), self.rect, border_radius=8)
        pygame.draw.rect(ecra, AMARELO if self.focado else (80, 64, 96), self.rect, 2, border_radius=8)
        mostrar = self.texto + ("|" if self.focado and int(time.time() * 2) % 2 else "")
        ecra.blit(fonte.render(mostrar, True, TEXTO), (self.rect.x + 12, self.rect.y + 9))


class Janela:
    def __init__(self):
        pygame.display.init()
        pygame.font.init()
        pygame.display.set_caption("Quadro Tático")
        self.ecra = pygame.display.set_mode((LARGURA, ALTURA))
        self.f_grande = _fonte(30)
        self.f_media = _fonte(18)
        self.f_normal = _fonte(15, negrito=False)
        self.relogio = pygame.time.Clock()

    def fundo(self, titulo: str, subtitulo: str = ""):
        self.ecra.fill(FUNDO)
        pygame.draw.rect(self.ecra, FUNDO_TOPO, (0, 0, LARGURA, 92))
        self.ecra.blit(self.f_grande.render(titulo, True, TEXTO), (36, 18))
        if subtitulo:
            self.ecra.blit(self.f_normal.render(subtitulo, True, TEXTO_FRACO), (38, 60))

    def texto(self, linhas, y, cor=TEXTO_FRACO, x=36, fonte=None):
        fonte = fonte or self.f_normal
        for linha in linhas:
            self.ecra.blit(fonte.render(linha, True, cor), (x, y))
            y += fonte.get_linesize() + 2
        return y

    def esperar_clique(self, botoes, desenhar_resto=None, campos=()):
        """Mostra o ecrã até se clicar num botão. Devolve o valor do botão (None ao fechar)."""
        pygame.key.start_text_input()
        while True:
            rato = pygame.mouse.get_pos()
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    return None
                if ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
                    return "voltar"
                if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                    for c in campos:
                        c.focado = c.rect.collidepoint(ev.pos)
                    for b in botoes:
                        if b.rect.collidepoint(ev.pos):
                            return b.valor
                focado = next((c for c in campos if c.focado), None)
                if focado and ev.type == pygame.TEXTINPUT and len(focado.texto) < 28:
                    focado.texto += ev.text
                if focado and ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_BACKSPACE:
                        focado.texto = focado.texto[:-1]
                    elif ev.key == pygame.K_TAB and campos:
                        i = list(campos).index(focado)
                        focado.focado = False
                        campos[(i + 1) % len(campos)].focado = True
            if desenhar_resto:
                desenhar_resto()
            for c in campos:
                c.desenhar(self.ecra, self.f_media)
            for b in botoes:
                b.desenhar(self.ecra, self.f_media, rato)
            pygame.display.flip()
            self.relogio.tick(30)

    def mensagem(self, titulo, linhas, cor=TEXTO):
        ok = Botao((LARGURA // 2 - 90, ALTURA - 90, 180, 50), "OK", "ok", destaque=True)

        def resto():
            self.fundo(titulo)
            self.texto(linhas, 130, cor)
        self.esperar_clique([ok], resto)

    def confirmar_saida(self, texto: str) -> None:
        """Pergunta se quer mesmo sair; se sim, fecha o programa de imediato."""
        ficar = Botao((LARGURA // 2 - 230, ALTURA - 100, 220, 52), "Continuar", "ficar")
        sair = Botao((LARGURA // 2 + 10, ALTURA - 100, 220, 52), "Sair", "sair", destaque=True)

        def resto():
            self.fundo("Sair do Quadro Tático?")
            self.texto(_partir(texto), 140, TEXTO)
        if self.esperar_clique([ficar, sair], resto) in ("sair", None):
            pygame.quit()
            os._exit(0)

    def em_fundo(self, titulo: str, texto: str, funcao):
        """Corre funcao() sem bloquear a janela (o ✕ continua a funcionar)."""
        res = {}

        def tarefa():
            try:
                res["valor"] = funcao()
            except BaseException as e:   # noqa: BLE001 - passar o erro para quem chamou
                res["erro"] = e
        fio = threading.Thread(target=tarefa, daemon=True)
        fio.start()
        inicio = time.time()
        while fio.is_alive():
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    self.confirmar_saida("Ainda está a carregar. Se saíres agora, o que estava "
                                         "a fazer perde-se.")
            self.fundo(titulo)
            pontos = "." * (1 + int(time.time() - inicio) % 3)
            self.texto([texto + pontos], 140, TEXTO)
            pygame.display.flip()
            self.relogio.tick(10)
        if "erro" in res:
            raise res["erro"]
        return res.get("valor")


# ---------- ecrãs ----------

def menu(j: Janela):
    x, w = 120, LARGURA - 240
    botoes = [
        Botao((x, 130, w, 64), "Analisar um vídeo…", "video", destaque=True),
        Botao((x, 210, w, 56), "Abrir uma análise guardada…", "analise"),
        Botao((x, 300, w // 2 - 8, 50), "Jogo de exemplo 1", ("exemplo", 1)),
        Botao((x + w // 2 + 8, 300, w // 2 - 8, 50), "Jogo de exemplo 2", ("exemplo", 2)),
        Botao((x, 390, w, 46), "Sair", None),
    ]

    def resto():
        j.fundo("Quadro Tático", "Replay tático de futebol a partir de vídeo ou de dados de tracking")
        j.texto(["Exemplos: jogos completos com dados reais da Metrica Sports."], 360, x=x)
        j.texto(["Dica: no quadro, carrega em 5 para ver as estatísticas e em T para mudar de equipa."],
                ALTURA - 50, x=36)
    escolha = j.esperar_clique(botoes, resto)
    return None if escolha == "voltar" else escolha


def opcoes_video(j: Janela, video: Path, calibradas: int):
    clara = Campo((340, 108, 380, 42))
    escura = Campo((340, 160, 380, 42))
    estado = {"por_segundo": 5, "analisar": 0, "precisa": True}
    import cv2
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    segundos = total / fps
    duracao = f"{int(segundos // 60)} min {int(segundos % 60):02d} s"

    def imagens(por_segundo):
        passo = 1 if por_segundo is None else max(1, int(round(fps / por_segundo)))
        return (total + passo - 1) // passo

    def botoes():
        b = [Botao((340 + i * 128, 222, 120, 42), t, ("por_segundo", p), ativo=estado["por_segundo"] == p)
             for i, (t, p) in enumerate((("5 / seg.", 5), ("10 / seg.", 10), ("Todas", None)))]
        b += [Botao((340 + i * 192, 300, 184, 42), t, ("precisa", e), ativo=estado["precisa"] == e)
              for i, (t, e) in enumerate((("Normal", False), ("Precisa", True)))]
        b += [Botao((340 + i * 192, 366, 184, 42), t, ("analisar", e), ativo=estado["analisar"] == e)
              for i, (t, e) in enumerate((("Camisola clara", 0), ("Camisola escura", 1)))]
        b += [Botao((36, ALTURA - 80, 200, 52), "Voltar", "voltar"),
              Botao((256, ALTURA - 80, 200, 52), "Calibrar de novo", "calibrar"),
              Botao((LARGURA - 256, ALTURA - 80, 220, 52), "Começar", "comecar", destaque=True)]
        return b

    def resto():
        j.fundo("Analisar vídeo", f"{video.name}  ·  {calibradas} " + ("imagem calibrada" if calibradas == 1 else "imagens calibradas"))
        j.texto(["Nome da equipa", "de camisola clara"], 108, TEXTO)
        j.texto(["Nome da equipa", "de camisola escura"], 160, TEXTO)
        j.texto(["Imagens a analisar", "(menos = mais rápido)"], 222, TEXTO)
        j.texto([f"Vídeo de {duracao}: vai analisar "
                 f"{imagens(estado['por_segundo'])} de {total} imagens"], 268, x=340)
        j.texto(["Deteção", "(Precisa: jogadores longe)"], 302, TEXTO)
        j.texto(["Equipa a analisar"], 378, TEXTO)
        j.texto(["Precisa vê muito melhor os jogadores pequenos e em contraluz, mas demora",
                 "cerca de 2,5 vezes mais. 5 imagens por segundo chegam para a tática."], 424)

    while True:
        escolha = j.esperar_clique(botoes(), resto, campos=[clara, escura])
        if isinstance(escolha, tuple):
            estado[escolha[0]] = escolha[1]
            continue
        if escolha == "comecar":
            nomes = [clara.texto.strip(), escura.texto.strip()]
            return {"por_segundo": estado["por_segundo"], "analisar": estado["analisar"],
                    "tamanho": 1920 if estado["precisa"] else 1280,
                    "nomes": nomes if any(nomes) else None}
        return escolha   # "voltar", "calibrar" ou None


def processar_com_barra(j: Janela, video: Path, calib: Path, opcoes: dict) -> Path | None:
    progresso = {"f": 0.0, "texto": "A preparar...", "fim": None, "erro": None}

    def tarefa():
        try:
            from .video.processar import processar
            progresso["fim"] = processar(video, calib, por_segundo=opcoes["por_segundo"], nomes=opcoes["nomes"],
                                         tamanho=opcoes.get("tamanho", 1280),
                                         progresso=lambda f, t: progresso.update(f=f, texto=t))
        except SystemExit as e:
            progresso["erro"] = str(e)
        except BaseException as e:   # noqa: BLE001 - mostrar qualquer erro na janela
            traceback.print_exc()
            progresso["erro"] = f"{type(e).__name__}: {e}"

    fio = threading.Thread(target=tarefa, daemon=True)
    fio.start()
    inicio = time.time()
    cancelar = Botao((LARGURA // 2 - 110, ALTURA - 90, 220, 52), "Cancelar e sair", "cancelar")
    while fio.is_alive():
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1
                                          and cancelar.rect.collidepoint(ev.pos)):
                j.confirmar_saida("A análise ainda não acabou. Se saíres agora, o que já foi "
                                  "processado perde-se (o vídeo e a calibração ficam guardados).")
        j.fundo("A analisar o vídeo", video.name)
        barra = pygame.Rect(60, 200, LARGURA - 120, 28)
        pygame.draw.rect(j.ecra, FUNDO_PAINEL, barra, border_radius=14)
        cheio = barra.copy()
        cheio.width = max(28, int(barra.width * progresso["f"]))
        pygame.draw.rect(j.ecra, AMARELO, cheio, border_radius=14)
        j.texto([f"{progresso['f'] * 100:.0f}%   ·   {progresso['texto']}"], 250, TEXTO, x=60)
        passou = int(time.time() - inicio)
        j.texto([f"Tempo decorrido: {passou // 60} min {passou % 60:02d} s",
                 "",
                 "Na primeira vez descarrega e prepara o modelo de deteção (1 a 2 min).",
                 "Sem placa gráfica NVIDIA, um jogo inteiro pode demorar horas:",
                 "podes deixar o computador a trabalhar e voltar mais tarde."], 300, x=60)
        cancelar.desenhar(j.ecra, j.f_media, pygame.mouse.get_pos())
        pygame.display.flip()
        j.relogio.tick(10)
    if progresso["erro"]:
        j.mensagem("Não foi possível analisar", _partir(progresso["erro"]), VERMELHO)
        return None
    return progresso["fim"]


def _partir(texto: str, largura: int = 80) -> list[str]:
    linhas = []
    for paragrafo in texto.splitlines():
        while len(paragrafo) > largura:
            corte = paragrafo.rfind(" ", 0, largura)
            corte = corte if corte > 0 else largura
            linhas.append(paragrafo[:corte])
            paragrafo = paragrafo[corte:].lstrip()
        linhas.append(paragrafo)
    return linhas


def _calibradas(calib: Path) -> int:
    if not calib.exists():
        return 0
    from .video.camara import ler_calibracao
    try:
        return len(ler_calibracao(calib))
    except Exception:   # noqa: BLE001 - ficheiro estragado conta como sem calibração
        return 0


def _verificar_video() -> str | None:
    """Mensagem de erro se faltarem as bibliotecas de vídeo."""
    try:
        import cv2  # noqa: F401
        import ultralytics  # noqa: F401
    except ImportError:
        return ("Faltam as bibliotecas de vídeo.\n\nFecha esta janela e faz duplo clique em "
                "\"instalar.bat\" na pasta do programa (só é preciso uma vez).")
    return None


def abrir_quadro(j: Janela, jogo, analisada: int = 0) -> None:
    from . import analise, visor
    est = j.em_fundo("A preparar o quadro", "A calcular velocidades, posse, passes e estatísticas",
                     lambda: analise.calcular(jogo))
    v = visor.Visor(jogo, est)
    v.estado.analisada = analisada
    v.correr()


def analisar_video(j: Janela) -> None:
    erro = _verificar_video()
    if erro:
        j.mensagem("Falta instalar", _partir(erro), VERMELHO)
        return
    video = _escolher_ficheiro("Escolhe o vídeo do jogo", VIDEOS)
    if video is None:
        return
    calib = video.with_suffix(".calib.json")
    while True:
        n = _calibradas(calib)
        if n == 0:
            j.mensagem("Primeiro: calibrar o campo", [
                "Vai abrir o calibrador. Numa imagem da câmara principal:",
                "  1. clica num ponto do relvado no vídeo (um canto, a marca de penálti...)",
                "  2. clica no mesmo ponto no desenho do campo",
                "Repete até ter 4 pontos ou mais, bem espalhados.",
                "",
                "Para um jogo inteiro, calibra 2 ou 3 imagens: com a câmara virada",
                "para a esquerda, para o meio e para a direita.",
                "",
                "Quando as linhas amarelas baterem nas do relvado, carrega em Esc.",
            ], TEXTO)
            _calibrar(video)
            j = Janela()
            if _calibradas(calib) == 0:
                j.mensagem("Sem calibração", ["Não ficou nenhuma imagem com 4 pontos ou mais.",
                                              "Sem isso não dá para passar o vídeo para o campo."], VERMELHO)
                return
            continue
        opcoes = opcoes_video(j, video, n)
        if opcoes is None or opcoes == "voltar":
            return
        if opcoes == "calibrar":
            _calibrar(video)
            j.__init__()
            continue
        saida = processar_com_barra(j, video, calib, opcoes)
        if saida is None:
            return
        from .dados import carregar_ficheiro
        jogo = j.em_fundo("A abrir", "A ler a análise", lambda: carregar_ficheiro(saida))
        abrir_quadro(j, jogo, opcoes["analisar"])
        return


def _calibrar(video: Path) -> None:
    from .video.calibrar import Calibrador
    Calibrador(video).correr()


def main() -> None:
    while True:
        j = Janela()
        escolha = menu(j)
        if escolha is None:
            pygame.quit()
            return
        try:
            if escolha == "video":
                analisar_video(j)
            elif escolha == "analise":
                caminho = _escolher_ficheiro("Escolhe uma análise guardada", ANALISES)
                if caminho:
                    from .dados import carregar_ficheiro
                    jogo = j.em_fundo("A abrir", "A ler a análise", lambda: carregar_ficheiro(caminho))
                    abrir_quadro(j, jogo)
            elif isinstance(escolha, tuple):
                from .dados import carregar
                jogo = j.em_fundo("A carregar", "Na primeira vez descarrega cerca de 65 MB de dados",
                                  lambda: carregar(escolha[1]))
                abrir_quadro(j, jogo)
        except Exception as e:   # noqa: BLE001 - mostrar o erro em vez de fechar
            traceback.print_exc()
            Janela().mensagem("Algo correu mal", _partir(f"{type(e).__name__}: {e}"), VERMELHO)


if __name__ == "__main__":
    main()
