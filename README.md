# Quadro Tático

Replay de um jogo de futebol num quadro tático 2D, feito em Python com Pygame.
Mostra os trajetos dos jogadores, a forma de cada equipa, o controlo do espaço,
mapas de calor, setas de passe, a linha defensiva e estimativas de posse, passes,
velocidade e distância. Exporta clipes verticais prontos para Reels.

Funciona com duas fontes de dados:

- **Jogos de exemplo da [Metrica Sports](https://github.com/metrica-sports/sample-data):**
  jogos completos com a posição de todos os jogadores e da bola, 25 vezes por segundo.
- **Um vídeo teu:** o programa deteta jogadores e bola, separa as equipas pela cor
  da camisola e passa tudo para o quadro, com o vídeo anotado por cima.

## Sem terminal (Windows)

1. Instala o Python a partir de https://www.python.org/downloads/ e marca
   **"Add python.exe to PATH"** no primeiro ecrã do instalador.
2. Na pasta do programa, faz duplo clique em **`instalar.bat`** (só da primeira vez;
   descarrega cerca de 1 GB).
3. Faz duplo clique em **`Quadro Tatico.bat`**. Abre-se um menu com:
   - **Analisar um vídeo…**: escolhes o ficheiro na janela normal do Windows,
     calibras o campo, escolhes os nomes das equipas e qual analisar, e o
     programa processa o vídeo com uma barra de progresso. No fim abre o quadro.
   - **Abrir uma análise guardada…**: um ficheiro `.npz` de um vídeo já processado.
   - **Jogos de exemplo 1 e 2**.

O resto deste README explica o mesmo pela linha de comandos.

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
python -m quadro_tatico --linha             # mostrar a linha defensiva
python -m quadro_tatico --modo 5 --equipa 2 # estatísticas, a analisar a equipa 2
python -m quadro_tatico --nomes "Petizes,Adversário"   # nomes das equipas
python -m quadro_tatico --escala 8          # janela mais pequena (píxeis por metro)
python -m quadro_tatico --minuto 12 --exportar clipe.mp4 --duracao 15   # só exportar
```

## Controlos

| Tecla / rato | O que faz |
|---|---|
| `1` a `5` (ou os botões) | Trajetos, forma da equipa, controlo do espaço, mapa de calor, estatísticas |
| `T` (ou o botão "A analisar") | Trocar a equipa que estás a analisar |
| `P` | Mostrar / esconder as setas dos passes |
| `L` | Mostrar / esconder a linha defensiva de cada equipa |
| `V` | Mostrar / esconder o vídeo (quando os dados vêm de um vídeo) |
| `E` | Exportar 15 s a partir daqui, em vídeo vertical, para a pasta `clipes/` |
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
- **Setas de passe:** os passes dos últimos 4 segundos, a desvanecer.
- **Linha defensiva:** uma linha tracejada no jogador de campo mais recuado de cada
  equipa, e a distância dessa linha à própria baliza.
- **Estatísticas:** tabela das duas equipas desde o início do jogo até ao momento
  atual, com a equipa analisada destacada a amarelo:
  - *Ataque:* posse, passes, média de passes por jogada, remates e remates à baliza,
    ataques ao último terço e por onde (esquerda, centro, direita).
  - *Defesa:* recuperações de bola, altura média da linha defensiva, área ocupada.
  - *Físico:* distância percorrida pela equipa.

## Analisar um vídeo teu

### Que vídeo serve

- Uma câmara alta, de lado, que mostra uma boa parte do campo (como numa
  transmissão ou filmado da bancada). Pode rodar e fazer zoom.
- Pode ser um clipe ou o jogo inteiro (ver abaixo).
- Repetições, grandes planos e outras câmaras são ignorados sozinhos: só conta a
  câmara principal.
- Usa vídeos teus ou com licença. Jogos transmitidos na TV e vídeos de outras
  pessoas têm direitos de autor.
- O programa trabalha com ficheiros de vídeo (`.mp4`, `.mov`...), não com links.

### Instalar (só uma vez)

```bash
pip install -r requirements-video.txt
```

Instala o YOLO (deteção de pessoas) e o PyTorch, cerca de 1 GB.

### 1. Calibrar: dizer onde está o campo

```bash
python -m quadro_tatico.video calibrar "C:\caminho\para\lance.mp4"
```

Abre-se uma janela com o vídeo à esquerda e um campo desenhado à direita.
Clica num ponto do vídeo, por exemplo o canto da grande área, e depois no mesmo
ponto no campo. Repete para pelo menos 4 pontos bem espalhados: cantos das áreas,
marca de penálti, meio-campo, centro. Não podem estar todos na mesma linha.
A lupa ajuda a clicar com precisão.

Com 4 pontos ou mais aparecem linhas amarelas por cima do vídeo: têm de bater nas
linhas do relvado. Se não baterem, apaga o último par (Backspace) e tenta outro.
`Esc` guarda e sai. A calibração fica em `lance.calib.json`, ao lado do vídeo.

### 2. Processar

```bash
python -m quadro_tatico.video processar "C:\caminho\para\lance.mp4" --abrir
```

Na primeira vez descarrega o modelo YOLO (uns 20 MB) e, sem placa gráfica NVIDIA,
converte-o para OpenVINO, que no processador é cerca de 2 vezes mais rápido
(1 a 2 minutos, só da primeira vez). Mesmo assim, conta com 0,1 a 0,5 segundos
por imagem analisada. Um vídeo de 7 minutos a 30 imagens/s tem 12 600 imagens:
analisar todas demora horas. Para a tática chegam **5 imagens por segundo**
(2 100 imagens nesse vídeo), que é o que o menu usa por omissão:

```bash
... processar lance.mp4 --por-segundo 5           # 5 imagens por segundo de vídeo
... processar lance.mp4 --inicio 5 --fim 25        # só do segundo 5 ao 25
... processar lance.mp4 --modelo yolo11n.pt        # modelo mais leve, menos preciso
... processar lance.mp4 --tamanho 960              # imagens mais pequenas para o YOLO
... processar lance.mp4 --tamanho 1920             # "Precisa" no menu: vê os jogadores longe
```

No fim ficam ao lado do vídeo:

- `lance.npz`: os dados para o quadro.
- `lance_anotado.mp4`: o vídeo com uma elipse por baixo de cada jogador, a velocidade e a bola.

### Jogo inteiro

1. No calibrador, calibra **2 ou 3 imagens da câmara principal**: uma com a câmara
   virada para a esquerda, outra para o meio, outra para a direita.
2. Depois de cada corte (repetição, grande plano), o programa compara a imagem
   nova com essas calibrações e, se for a câmara principal, recalibra-se sozinho.
3. Para ir mais depressa, analisa só uma em cada 2 ou 3 imagens:

```bash
python -m quadro_tatico.video processar jogo.mp4 --por-segundo 5 --nomes "Petizes,Adversário"
```

O intervalo deteta-se sozinho: quando as equipas trocam de campo, começa a 2.ª parte.
Mesmo assim, sem placa gráfica NVIDIA, um jogo de 90 minutos a 5 imagens por
segundo pode levar algumas horas. Os nomes vão pela ordem: primeiro a equipa de camisola mais clara.

Para voltar a abrir mais tarde:

```bash
python -m quadro_tatico --ficheiro "C:\caminho\para\lance.npz"
```

### Como funciona

1. **Deteção e seguimento:** o YOLO encontra pessoas e a bola em cada imagem e o
   ByteTrack dá a cada jogador um número que se mantém de imagem para imagem.
2. **Movimento da câmara:** cada imagem é comparada com uma imagem de referência
   (pontos ORB fora dos jogadores e homografia com MAGSAC). Partindo da imagem que
   calibraste, sabe-se onde está o campo em todas as outras.
3. **Para metros:** o ponto entre os pés de cada jogador passa para coordenadas do campo.
4. **Equipas:** a cor do tronco de cada jogador, sem os píxeis de relva, agrupada
   em duas cores. Quem não encaixa em nenhuma (árbitros e, muitas vezes, os
   guarda-redes) fica de fora. O quadro usa as cores das camisolas.
5. **Limpeza:** posições fora do campo são descartadas, lacunas curtas são
   preenchidas, tudo é suavizado e passa para 25 imagens por segundo.

### Limitações

- Só entram os jogadores que a câmara vê. A posse, a forma da equipa e o controlo
  do espaço são do que aparece na imagem.
- A bola no ar fica mal colocada (o programa assume que está no relvado), e a bola
  pequena ou tapada às vezes não é detetada.
- Os guarda-redes e o árbitro costumam ficar de fora, por terem outra cor.
- Quem está quase sempre fora do campo (público, treinadores, suplentes a
  aquecer) é ignorado, mesmo que vista a cor de uma das equipas.
- Filmado ao nível do relvado, os jogadores do lado de lá ficam pequenos e tapados.
  A deteção "Precisa" (imagem a 1920 em vez de 1280) apanha muito mais desses
  jogadores, também em contraluz: num teste com jogadores de 30 píxeis de altura
  passou de 14 para 41 em 72 (em contraluz, de 3 para 20). Realçar o contraste da
  imagem (CLAHE) piorou a deteção nos testes, por isso não é usado.
- Quando dois jogadores se cruzam, o número de um pode passar para o outro.
- Os números no quadro são os do seguimento, não os das camisolas.

### Teste com vídeo sintético

`python -m testes.video_sintetico` gera um vídeo com câmara a rodar e a fazer zoom
a partir de 12 s de um jogo da Metrica, processa-o e compara com as posições
verdadeiras. Resultado atual: erro de posição mediano de 0,11 m (95% abaixo de
0,3 m) e todas as equipas certas. Com `--cortes`, junta 1,6 s de outra câmara a
meio: o programa ignora esse troço e recalibra-se sozinho depois dele (erro
mediano de 0,29 m). Este teste usa as caixas verdadeiras dos
jogadores em vez do YOLO, por isso mede o resto do processamento, não a deteção.

## Como são feitas as estimativas

Tudo é calculado só a partir das posições, por isso são estimativas:

- **Velocidade:** distância entre imagens seguidas, suavizada em 0,3 s.
- **Posse:** a bola é do jogador que estiver a menos de 1,5 m dela durante pelo
  menos 3 imagens seguidas. A posse fica com ele até outro jogador a ganhar.
- **Passe:** a posse muda de um jogador para outro da mesma equipa.
- A posse e os passes no painel são dos últimos 5 minutos.

No jogo 1 esta regra conta 806 passes. Os eventos anotados à mão pela Metrica
têm 799, por isso a estimativa anda perto.

Na tabela de estatísticas:

- **Jogada:** uma sequência de posse da mesma equipa. A média de passes por jogada
  é o total de passes a dividir pelo número de jogadas.
- **Remate:** a bola é chutada com força (mais de 30 km/h) a menos de 32 m da
  baliza adversária e na direção dela. É **à baliza** se a trajetória passar entre
  os postes. No jogo 1 dá 14 remates (7 à baliza) e 8 (4); os eventos da Metrica
  têm 18 (7) e 6 (3). É a estatística menos fiável.
- **Ataque:** a equipa entra no último terço com a bola. O lado é onde entrou.
- **Recuperação:** a equipa ganha a bola ao adversário (sem contar perdas de
  menos de 1 s).
- **Linha defensiva:** distância média do jogador de campo mais recuado à própria baliza.

## Ficheiros

- `quadro_tatico/dados.py`: descarrega e lê os dados, passa as coordenadas para metros.
- `quadro_tatico/analise.py`: velocidades, posse, passes, forma, controlo do espaço,
  mapas de calor, linha defensiva.
- `quadro_tatico/visor.py`: a janela Pygame e o desenho do campo.
- `quadro_tatico/exportar.py`: clipes verticais 1080x1920.
- `quadro_tatico/__main__.py`: arranque e opções.
- `quadro_tatico/inicio.py`: o menu inicial (o que abre `Quadro Tatico.bat`).
- `quadro_tatico/video/`: do vídeo aos dados (calibrar, detetar, câmara, equipas, processar).
- `testes/video_sintetico.py`: teste do processamento de vídeo.

## Créditos

Dados de tracking: Metrica Sports, sample data
(https://github.com/metrica-sports/sample-data).
Deteção: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (licença AGPL-3.0).
