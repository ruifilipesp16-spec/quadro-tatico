# Quadro Tático

Replay de um jogo de futebol num quadro tático 2D, feito em Python com Pygame.
Mostra os trajetos dos jogadores, a forma de cada equipa, o controlo do espaço,
mapas de calor e estimativas de posse, passes, velocidade e distância.

Usa os dados de tracking de exemplo da [Metrica Sports](https://github.com/metrica-sports/sample-data):
jogos completos com a posição de todos os jogadores e da bola, 25 vezes por segundo.

## Instalar e correr

Precisas de Python 3.10 ou mais recente.

```bash
pip install -r requirements.txt
python -m quadro_tatico
```

Na primeira vez descarrega cerca de 65 MB de dados para a pasta `data/` e guarda
uma versão mais rápida de ler. Das vezes seguintes arranca em poucos segundos.

Opções úteis:

```bash
python -m quadro_tatico --jogo 2            # o segundo jogo de exemplo
python -m quadro_tatico --minuto 47         # começar ao minuto 47
python -m quadro_tatico --modo 3            # começar no controlo do espaço
python -m quadro_tatico --jogador 9         # começar com o jogador 9 selecionado
python -m quadro_tatico --escala 8          # janela mais pequena (píxeis por metro)
```

## Controlos

| Tecla / rato | O que faz |
|---|---|
| `1` a `4` (ou os botões) | Trajetos, forma da equipa, controlo do espaço, mapa de calor |
| Espaço | Pausa / continuar |
| `←` / `→` | Andar 5 s para trás / para a frente (com Shift, 30 s) |
| `↑` / `↓` | Mais rápido / mais lento (0,25x a 16x) |
| Clique num jogador | Seleciona-o: mostra número, velocidade, distância e o seu mapa de calor |
| Clique no campo vazio | Tira a seleção |
| Clique ou arrastar na barra | Saltar para outro momento |
| `S` | Guarda uma captura em `capturas/` |
| `Esc` | Sair |

## O que cada vista mostra

- **Trajetos:** o caminho de cada jogador nos últimos 3 segundos.
- **Forma da equipa:** o contorno à volta dos jogadores de campo de cada equipa
  (sem os guarda-redes) e a área que ocupam, em m².
- **Controlo do espaço:** cada ponto do campo fica com a cor da equipa que tem
  o jogador mais perto (diagrama de Voronoi). Mostra a percentagem do campo de cada equipa.
- **Mapa de calor:** onde os jogadores estiveram no último minuto. Com um jogador
  selecionado, mostra só o dele.

## Como são feitas as estimativas

Tudo é calculado só a partir das posições, por isso são estimativas:

- **Velocidade:** distância entre imagens seguidas, suavizada em 0,3 s.
- **Posse:** a bola é do jogador que estiver a menos de 1,5 m dela durante pelo
  menos 3 imagens seguidas. A posse fica com ele até outro jogador a ganhar.
- **Passe:** a posse muda de um jogador para outro da mesma equipa.
- A posse e os passes no painel são dos últimos 5 minutos.

No jogo 1 esta regra conta 806 passes. Os eventos anotados à mão pela Metrica
têm 799, por isso a estimativa anda perto.

## Ficheiros

- `quadro_tatico/dados.py`: descarrega e lê os dados, passa as coordenadas para metros.
- `quadro_tatico/analise.py`: velocidades, posse, passes, forma, controlo do espaço, mapas de calor.
- `quadro_tatico/visor.py`: a janela Pygame.
- `quadro_tatico/__main__.py`: arranque e opções.

## Próximo passo

Gerar estes mesmos dados a partir de um vídeo: detetar jogadores e bola,
separar as equipas pela cor e passar as posições do ecrã para o campo.

## Créditos

Dados de tracking: Metrica Sports, sample data
(https://github.com/metrica-sports/sample-data).
