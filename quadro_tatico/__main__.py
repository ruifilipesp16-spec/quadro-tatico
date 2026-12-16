"""Arranque: python -m quadro_tatico [opções]

Exemplos:
  python -m quadro_tatico                          jogo de exemplo 1
  python -m quadro_tatico --ficheiro lance.npz     dados gerados a partir de um vídeo
  python -m quadro_tatico --minuto 12 --exportar clipe.mp4 --duracao 15
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser(description="Quadro tático: replay 2D a partir de dados de tracking")
    p.add_argument("--jogo", type=int, default=1, choices=(1, 2), help="jogo de exemplo da Metrica (1 ou 2)")
    p.add_argument("--ficheiro", type=Path, default=None,
                   help="ficheiro .npz gerado a partir de um vídeo (python -m quadro_tatico.video)")
    p.add_argument("--minuto", type=float, default=0, help="minuto onde começar")
    p.add_argument("--escala", type=float, default=None, help="píxeis por metro (por omissão ajusta ao ecrã)")
    p.add_argument("--modo", type=int, default=1, choices=(1, 2, 3, 4, 5),
                   help="1 trajetos, 2 forma da equipa, 3 controlo do espaço, 4 mapa de calor, 5 estatísticas")
    p.add_argument("--nomes", type=str, default=None, help='nomes das equipas, por exemplo "Petizes,Adversário"')
    p.add_argument("--equipa", type=int, default=1, choices=(1, 2), help="equipa a analisar (1 ou 2)")
    p.add_argument("--jogador", type=str, default=None, help="número da camisola a selecionar")
    p.add_argument("--linha", action="store_true", help="mostrar a linha defensiva")
    p.add_argument("--sem-passes", action="store_true", help="esconder as setas de passe")
    p.add_argument("--captura", type=Path, default=None, help="guardar uma imagem da janela e sair")
    p.add_argument("--exportar", type=Path, default=None,
                   help="exportar um clipe vertical (1080x1920) em .mp4 e sair")
    p.add_argument("--duracao", type=float, default=15, help="segundos do clipe exportado")
    args = p.parse_args()

    from . import visor
    if args.captura or args.exportar:
        visor.sem_janela()

    from . import analise, dados
    jogo = dados.carregar_ficheiro(args.ficheiro) if args.ficheiro else dados.carregar(args.jogo)
    if args.nomes:
        partes = [x.strip() for x in args.nomes.split(",")]
        if len(partes) == 2:
            jogo.nomes = partes
    print("A calcular velocidades, posse e passes...")
    est = analise.calcular(jogo)

    estado = visor.Estado(
        imagem=float(np.clip(np.searchsorted(jogo.tempo, args.minuto * 60), 0, jogo.n_imagens - 1)),
        modo=args.modo - 1,
        passes=not args.sem_passes,
        linha_def=args.linha,
        analisada=args.equipa - 1,
    )
    if args.jogador is not None:
        if args.jogador in jogo.numero:
            estado.selecionado = jogo.numero.index(args.jogador)
        else:
            print(f"Não encontrei o jogador {args.jogador}.")

    if args.exportar:
        from .exportar import exportar_clipe
        print(f"A exportar {args.duracao:g} s...")
        exportar_clipe(jogo, est, estado, args.duracao, args.exportar)
        print(f"Clipe guardado em {args.exportar}")
        return

    v = visor.Visor(jogo, est, escala=args.escala or (10.0 if args.captura else None))
    v.estado = estado
    if args.captura:
        v.desenhar()
        v.captura(args.captura)
        print(f"Imagem guardada em {args.captura}")
        return
    v.correr()


if __name__ == "__main__":
    main()
