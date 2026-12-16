"""Arranque: python -m quadro_tatico [--jogo 1|2] [--minuto M] [--escala K]

Com --captura FICHEIRO gera só uma imagem (sem abrir janela), útil para testar.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser(description="Quadro tático com dados de tracking da Metrica Sports")
    p.add_argument("--jogo", type=int, default=1, choices=(1, 2), help="jogo de exemplo (1 ou 2)")
    p.add_argument("--minuto", type=float, default=0, help="minuto onde começar")
    p.add_argument("--escala", type=float, default=None, help="píxeis por metro (por omissão ajusta ao ecrã)")
    p.add_argument("--modo", type=int, default=1, choices=(1, 2, 3, 4),
                   help="1 trajetos, 2 forma da equipa, 3 controlo do espaço, 4 mapa de calor")
    p.add_argument("--jogador", type=str, default=None, help="número da camisola a selecionar")
    p.add_argument("--captura", type=Path, default=None, help="guardar uma imagem e sair")
    args = p.parse_args()

    from . import visor
    if args.captura:
        visor.sem_janela()

    from . import analise, dados
    jogo = dados.carregar(args.jogo)
    print("A calcular velocidades, posse e passes...")
    est = analise.calcular(jogo)

    v = visor.Visor(jogo, est, escala=args.escala or (10.0 if args.captura else None))
    v.saltar_para(int(np.searchsorted(jogo.tempo, args.minuto * 60)))
    v.modo = args.modo - 1
    if args.jogador is not None and args.jogador in jogo.numero:
        v.selecionado = jogo.numero.index(args.jogador)

    if args.captura:
        v.desenhar()
        v.captura(args.captura)
        print(f"Imagem guardada em {args.captura}")
        return
    v.correr()


if __name__ == "__main__":
    main()
