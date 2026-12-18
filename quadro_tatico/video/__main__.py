"""Do vídeo ao quadro tático.

  python -m quadro_tatico.video calibrar VIDEO
  python -m quadro_tatico.video processar VIDEO [--inicio S] [--fim S] [--passo N] [--abrir]

Ou, sem terminal: python -m quadro_tatico.inicio (ou duplo clique em "Quadro Tatico.bat").
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m quadro_tatico.video",
                                description="Gerar dados para o quadro tático a partir de um vídeo")
    sub = p.add_subparsers(dest="comando", required=True)

    c = sub.add_parser("calibrar", help="marcar pontos do campo numa imagem do vídeo")
    c.add_argument("video", type=Path)
    c.add_argument("--inicio", type=float, default=0.0, help="segundo onde abrir o vídeo")

    r = sub.add_parser("processar", help="detetar jogadores e bola e gerar o ficheiro para o quadro")
    r.add_argument("video", type=Path)
    r.add_argument("--calibracao", type=Path, default=None,
                   help="ficheiro do calibrador (por omissão: VIDEO.calib.json)")
    r.add_argument("--saida", type=Path, default=None, help="ficheiro .npz (por omissão: VIDEO.npz)")
    r.add_argument("--inicio", type=float, default=0.0, help="segundo onde começar")
    r.add_argument("--fim", type=float, default=None, help="segundo onde acabar")
    r.add_argument("--modelo", default="yolo11s.pt",
                   help="modelo YOLO (yolo11n.pt é mais rápido, yolo11m.pt mais preciso, "
                        "ou um modelo treinado para futebol)")
    r.add_argument("--tamanho", type=int, default=1280, help="tamanho da imagem para o YOLO (1920 vê muito melhor os jogadores longe, cerca de 2,5x mais lento)")
    r.add_argument("--passo", type=int, default=1,
                   help="analisar só uma em cada N imagens (2 ou 3 para um jogo inteiro: muito mais rápido)")
    r.add_argument("--por-segundo", type=float, default=None,
                   help="imagens a analisar por segundo de vídeo (5 chega para a tática; substitui --passo)")
    r.add_argument("--nomes", type=str, default=None,
                   help='nomes das equipas: primeiro a de camisola mais clara, por exemplo "Petizes,Adversário"')
    r.add_argument("--sem-anotado", action="store_true", help="não gravar o vídeo anotado")
    r.add_argument("--abrir", action="store_true", help="abrir o quadro no fim")
    args = p.parse_args()

    if not args.video.exists():
        raise SystemExit(f"Não encontrei o vídeo {args.video}")

    if args.comando == "calibrar":
        from .calibrar import Calibrador
        Calibrador(args.video, args.inicio).correr()
        print("\nPróximo passo:\n  python -m quadro_tatico.video processar "
              f"\"{args.video}\" --abrir")
        return

    from .detetar import DetetorYOLO
    from .processar import processar
    calib = args.calibracao or args.video.with_suffix(".calib.json")
    if not calib.exists():
        raise SystemExit(f"Não encontrei a calibração {calib}. Corre primeiro:\n"
                         f"  python -m quadro_tatico.video calibrar \"{args.video}\"")
    print(f"A carregar o modelo {args.modelo} (na primeira vez descarrega-o)...")
    detetor = DetetorYOLO(args.modelo, args.tamanho)
    saida = processar(args.video, calib, args.saida, detetor, args.inicio, args.fim,
                      anotar=not args.sem_anotado, passo=args.passo, por_segundo=args.por_segundo,
                      nomes=[x.strip() for x in args.nomes.split(",")][:2] if args.nomes else None)
    print(f"\nPara abrir no quadro:\n  python -m quadro_tatico --ficheiro \"{saida}\"")
    if args.abrir:
        import sys
        sys.argv = [sys.argv[0], "--ficheiro", str(saida)]
        from ..__main__ import main as abrir
        abrir()


if __name__ == "__main__":
    main()
