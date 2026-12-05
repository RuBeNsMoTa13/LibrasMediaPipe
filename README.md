---
title: Libras em Tempo Real
emoji: 🤟
colorFrom: yellow
colorTo: purple
sdk: static
app_file: web/index.html
pinned: false
---

<!-- O bloco acima é a configuração do Hugging Face Space e precisa ficar no topo deste arquivo. O texto abaixo é o mesmo de .github/README.md, que é o README que o GitHub mostra. Ao mudar um, mude o outro. -->

# Reconhecimento do Alfabeto Manual de Libras em Tempo Real 

> **Trabalho de Conclusão de Curso (TCC) em Ciência de Dados e Inteligência Artificial**  
> Reconhecimento em tempo real das letras do alfabeto manual da Língua Brasileira de Sinais (LIBRAS) pela webcam, usando o Google MediaPipe para encontrar a mão e quatro classificadores para dizer qual letra ela está fazendo.

> ✅ **TCC defendido e aprovado em 4 de dezembro de 2026.** Este repositório fica como registro do trabalho entregue e não recebe mais atualizações.

| | |
| :--- | :--- |
| 🎓 **TCC completo (PDF)** | [TCC_Rubens_Mota_Reconhecimento_Alfabeto_Libras_2026.pdf](tcc-docs/TCC_Rubens_Mota_Reconhecimento_Alfabeto_Libras_2026.pdf) |
| 🖥️ **Apresentação da defesa** | [PowerPoint (.pptx)](tcc-docs/Apresentacao_TCC_Rubens_Mota_Libras_2026.pptx) · [PDF](tcc-docs/Apresentacao_TCC_Rubens_Mota_Libras_2026.pdf) |
| 🎬 **Vídeo de demonstração** | [demonstracao_app.mp4](tcc-docs/demonstracao_app.mp4) (2 min, velocidade normal) |
| 🌐 **Testar no navegador** | <https://rubensmota13-librasmediapipe.static.hf.space> |

---

## 🎬 Demonstração

O vídeo completo, em velocidade normal, mostra o aplicativo desktop com o modelo `.task` escrevendo as frases "oi", "tudo bem", "eu amo você" e "bom dia", com o histórico de frases, o corretor automático e a voz. No fim, as letras F e T são testadas trocando de modelo (tecla M).


https://github.com/user-attachments/assets/4f34362c-51cf-4ace-a8a1-a149486eb0b5


---

## 📌 Sumário
* [Demonstração](#-demonstração)
* [Visão Geral](#-visão-geral)
* [Ambientes de Execução](#-ambientes-de-execução)
* [Pipeline de Inteligência Artificial](#-pipeline-de-inteligência-artificial)
* [Estrutura do Repositório](#-estrutura-do-repositório)
* [Instalação e Pré-requisitos](#-instalação-e-pré-requisitos)
* [Como Executar](#-como-executar)
* [Resultados e Benchmarks](#-resultados-e-benchmarks)
* [Trabalhos Futuros](#-trabalhos-futuros)
* [Documentação Técnica Completa](#-documentação-técnica-completa)
* [Autoria e Informações Acadêmicas](#-autoria-e-informações-acadêmicas)

---

## 📖 Visão Geral

O **LibrasMediaPipe** é um projeto de acessibilidade que reconhece, pela webcam, as letras estáticas do alfabeto manual de LIBRAS. São 21 letras: `A, B, C, D, E, F, G, I, L, M, N, O, P, Q, R, S, T, U, V, W, Y`. Ficam de fora H, J, K, X e Z, que em LIBRAS são feitas com movimento e não cabem numa foto parada.

A ideia central é não analisar a foto inteira, pixel por pixel. Primeiro o **Google MediaPipe** encontra a mão na imagem e marca 21 pontos nela (as pontas e as juntas dos dedos e o pulso). Esses pontos são chamados de *landmarks*. Depois, uma rede pequena transforma esses pontos em um "resumo" de 128 números que descreve o formato da mão, e um classificador decide qual letra é. Trabalhar com pontos e resumos, em vez de fotos inteiras, deixa o reconhecimento leve o bastante para rodar em tempo real num computador comum, sem placa de vídeo dedicada.

As letras reconhecidas vão sendo juntadas numa palavra (soletração) e o programa pode falar essa palavra em voz alta.

---

## 🔄 Ambientes de Execução

O projeto tem duas versões do aplicativo, com os mesmos recursos de soletração e voz:

```
                      +------------------------------------------+
                      |            LibrasMediaPipe               |
                      +------------------------------------------+
                                    /              \
                                   /                \
          [Desktop, no computador] /                  \ [Web, no navegador]
       +---------------------------+                  +---------------------------+
       | src/desktop/detectar_...  |                  |     web/index.html        |
       |  - Python + OpenCV        |                  |  - MediaPipe JavaScript   |
       |  - 4 classificadores      |                  |  - Só o .task             |
       |    (.task, SNN, RF, SVM)  |                  |  - Roda no navegador      |
       |  - Voz com pyttsx3        |                  |  - Voz com Web Speech API |
       |  - Precisa instalar       |                  |  - Sem instalar nada      |
       +---------------------------+                  +---------------------------+
```

1. **Aplicativo desktop (`src/desktop/detectar_libras.py`):**
   * Abre a webcam do computador com o OpenCV e mostra a letra reconhecida sobre o vídeo.
   * **Troca de classificador ao vivo:** a tecla `M` alterna entre o MediaPipe `.task`, a SNN, o Random Forest e o SVM, e o rodapé do vídeo mostra qual classificador está em uso. Também é possível escolher na hora de abrir, com `--modelo task|snn|rf|svm`.
   * **Soletração:** as letras reconhecidas são juntadas numa palavra. A mesma letra não é repetida enquanto a mão continua fazendo o mesmo sinal; para repetir uma letra, tire a mão da câmera e mostre a letra de novo. Entre uma letra registrada e a seguinte, é preciso passar pelo menos 0,7 s. Uma letra só entra na legenda depois de ficar 1 s seguida acima do limiar; enquanto isso, a barra do cartão do sinal, no canto de cima, vai enchendo, e a letra aparece em azul no fim da frase. Há teclas e botões para inserir espaço e apagar.
   * **Voz:** a palavra soletrada é falada pelo `pyttsx3`, que usa a voz instalada no sistema operacional. No modo manual a fala acontece ao teclar `Enter`; no modo automático (tecla `V`), depois de 5 s sem letras novas.
   * **Limiar de confiança:** o programa só aceita uma letra quando o classificador tem pelo menos 50% de certeza. Esse valor sobe e desce de 5 em 5% com as teclas `+` e `-`.

2. **Aplicativo web no navegador (`web/index.html`):**
   * Roda o mesmo `gesture_recognizer.task` direto no navegador, com a biblioteca `@mediapipe/tasks-vision` (WebAssembly e WebGL). Não existe servidor que faça o reconhecimento: o vídeo nunca sai do computador do usuário.
   * Tem a mesma soletração (1 s com a letra estável, com barra de progresso, e 0,7 s entre letras), o mesmo limiar ajustável (padrão 50%) e voz em português pela Web Speech API do navegador. Usa apenas o classificador `.task`.
   * Funciona no celular: com a câmera ligada, o vídeo ocupa a tela inteira, em pé ou deitado, e se ajusta quando o aparelho gira. O X no canto para a câmera.
   * Está publicado como Space estático no Hugging Face: <https://rubensmota13-librasmediapipe.static.hf.space>.

> A versão web anterior, feita em Gradio (publicada primeiro com o SDK Gradio do Hugging Face e, a partir de 26/05/2026, num contêiner Docker), enviava cada quadro do vídeo para um servidor e por isso tinha cerca de 1,5 s de atraso; ela foi removida e substituída pela versão no navegador, explicada em [docs/ambientes/versao-web-navegador.md](docs/ambientes/versao-web-navegador.md).

---

## 🧠 Pipeline de Inteligência Artificial

O caminho de cada quadro da webcam, do vídeo até a voz, é este:

```
  Quadro da webcam (espelhado, como num espelho)
        |
        v
  MediaPipe encontra a mão
  (21 pontos na imagem + 21 pontos 3D em metros + mão direita ou esquerda)
        |
        v
  Rede gesture_embedder (vem dentro do .task)
  transforma os pontos num resumo de 128 números
        |
        +--> (a) cabeça do próprio .task, treinada no Colab ----+
        |                                                       |
        +--> (b) Random Forest, SVM ou SNN, treinados aqui -----+
                                                                |
                                                                v
                                          Letra + grau de certeza (confiança)
                                                                |
                                                                v
                              Limiar de confiança -> soletração -> voz
```

No desenho, a **cabeça** do `.task` é a parte final desse modelo: ela recebe o resumo de 128 números e escolhe a letra. Os outros três classificadores fazem o mesmo papel, mas foram treinados neste repositório.

### 1. Captura e detecção da mão
O quadro da webcam é espelhado na horizontal (`cv2.flip`), para a imagem se comportar como um espelho, e convertido de BGR para RGB, o formato de cores que o MediaPipe espera. O MediaPipe então devolve três informações sobre a mão:
* **21 pontos na imagem:** a posição de cada ponto na tela.
* **21 pontos 3D em metros:** a mesma mão, medida em metros a partir do centro dela, o que não depende de onde ela está na tela.
* **Lado da mão:** se é a mão direita ou a esquerda.

### 2. O resumo de 128 números
Dentro do arquivo `models/gesture_recognizer.task` existe uma rede do Google chamada `gesture_embedder`. Ela recebe as três informações acima e devolve uma lista de 128 números que descreve o formato da mão. Dá para pensar nesse resumo como uma "impressão digital" do gesto: a mesma letra feita por mãos diferentes tende a gerar resumos parecidos. A própria rede cuida da posição e do tamanho da mão, por isso o projeto, hoje, não faz nenhuma normalização manual dos pontos (como centralizar no pulso).

O arquivo [`src/classificadores/resumo.py`](src/classificadores/resumo.py) tira essa rede de dentro do `.task` e a roda sozinha. Assim, os quatro classificadores partem exatamente da mesma informação. Foi conferido que, passando esse resumo pela cabeça que vem no `.task`, o resultado é idêntico ao do próprio MediaPipe.

Entre 4 e 5 de outubro de 2026, as versões de Random Forest, SVM e SNN usadas no app recebiam os pontos da mão centralizados no pulso, tanto no treino quanto no app. Depois essa normalização foi trocada pelo resumo de 128 números. (O Random Forest e o SVM da Tabela 1 do TCC, de junho, eram outros: usavam as coordenadas cruas da tela, sem normalização.) A troca para o resumo não resolveu o principal limite da avaliação: ao vivo, com uma mão que não está no dataset, os modelos ainda confundem letras parecidas, como U e R (veja [Resultados e Benchmarks](#-resultados-e-benchmarks)).

### 3. Os quatro classificadores
Todos recebem o resumo de 128 números e devolvem uma das 21 letras com um grau de certeza.

| Classificador | O que é | Configuração usada |
| :--- | :--- | :--- |
| **MediaPipe `.task`** | Classificador do MediaPipe, treinado no Google Colab com o MediaPipe Model Maker. | Cabeça pequena, sem camadas escondidas: uma etapa que padroniza os 128 números (BatchNorm), uma que zera os valores negativos (ReLU) e uma camada densa que dá uma nota a cada uma das 22 saídas (as 21 letras e "none", que significa "nenhum gesto"). Treinado no Google Colab com [`notebooks/treinar_task_model_maker.ipynb`](notebooks/treinar_task_model_maker.ipynb) (MediaPipe Model Maker 0.2.1.4, num Python 3.10 criado dentro do Colab), só com a pasta `train` do Kaggle (34.714 fotos, mais uma cópia espelhada de cada uma), com 10% separados para validação; a pasta `test` fica só para testar. As configurações e a perda e a acurácia de cada época ficam em [`results/treinos/task.json`](results/treinos/task.json). O notebook do treino original (10 épocas, lotes de 2, `train` e `test` misturados) está em [`notebooks/historico/`](notebooks/historico/Libras_gesture_recognizer.ipynb). |
| **Random Forest (RF)** | Conjunto de árvores de decisão que votam na letra. | 100 árvores; o resto é o padrão do scikit-learn. |
| **Support Vector Machine (SVM)** | Separa as letras traçando fronteiras entre os grupos de resumos. | Padronização (`StandardScaler`) + kernel RBF, `C=1`, `gamma='scale'`, `probability=True`. |
| **Spiking Neural Network (SNN)** | Rede neural inspirada no cérebro, cujos neurônios trocam "pulsos" (*spikes*) ao longo do tempo. | snnTorch. Entrada com os 128 números do resumo, duas camadas escondidas de 128 neurônios LIF e uma camada de saída com 21 neurônios LIF (um por letra), com decaimento 0,9; 25 passos de tempo; otimizador Adam (taxa 0,002); 50 épocas; lotes de 64; perda `mse_count_loss`, que pede que o neurônio da letra certa dispare em 80% dos passos e os outros em 10%. |

RF, SVM e SNN são treinados por [`src/treino/treinar_modelos.py`](src/treino/treinar_modelos.py) com cada mão do treino duplicada em versão espelhada, para reconhecer tanto a mão direita quanto a esquerda. O script anota o treino em [`results/treinos/classificadores.json`](results/treinos/classificadores.json): data, configurações, perda da SNN a cada época, métricas e versões das bibliotecas.

### 4. Depois da classificação
* **Limiar de confiança:** letras com certeza abaixo do limiar (padrão 50%) são ignoradas.
* **Soletração:** a mesma letra não entra duas vezes seguidas enquanto a mão continua no mesmo sinal; para repetir, é preciso tirar a mão da câmera. Entre uma letra registrada e a seguinte, é preciso passar pelo menos 0,7 s. Uma letra só entra na legenda depois de ficar 1 s seguida acima do limiar; enquanto isso, a barra do cartão do sinal, no canto de cima, vai enchendo.
* **Voz:** a palavra é falada ao teclar `Enter` ou, no modo automático, depois de 5 s sem letras novas.

---

## 📁 Estrutura do Repositório

```
LibrasMediaPipe/
├── tcc-docs/                           # Tudo o que foi entregue no TCC
│   ├── TCC_Rubens_Mota_Reconhecimento_Alfabeto_Libras_2026.pdf  # Texto completo do TCC
│   ├── Apresentacao_TCC_Rubens_Mota_Libras_2026.pptx  # Slides da defesa (PowerPoint)
│   ├── Apresentacao_TCC_Rubens_Mota_Libras_2026.pdf   # Os mesmos slides em PDF
│   └── demonstracao_app.mp4            # Vídeo de demonstração do app (velocidade normal)
├── README.md                           # Mesmo texto deste README, com o cabeçalho que configura o Space do Hugging Face
├── .github/README.md                   # O README que o GitHub mostra
├── GEMINI.md                           # Diretrizes do projeto para o assistente Gemini
├── requirements.txt                    # Todas as dependências Python do projeto
├── .gitattributes                      # Coloca o .task no Git LFS
├── .gitignore                          # Arquivos que o git ignora (caches, ambientes)
├── .agents/rules/workspace-rules.md    # Regras do workspace para assistentes de IA
│
├── models/                             # Modelos prontos para uso
│   ├── gesture_recognizer.task         # MediaPipe .task (treinado no Colab, fica no Git LFS)
│   ├── rf_libras.pkl                   # Random Forest (gerado por treinar_modelos.py)
│   ├── svm_libras.pkl                  # SVM (gerado por treinar_modelos.py)
│   └── snn_libras.pt                   # SNN (gerado por treinar_modelos.py)
│
├── notebooks/
│   ├── treinar_task_model_maker.ipynb  # Treina o .task no Colab (Model Maker num Python 3.10)
│   └── historico/                      # Notebook do treino original do .task
│
├── results/
│   ├── figures/                        # Gráficos (lista em "Resultados e Benchmarks")
│   ├── treinos/                        # Registro de cada treino (task.json, classificadores.json)
│   └── tables/                         # Cache resumo_libras_kaggle.npz (criado ao rodar, ignorado pelo git)
│
├── web/
│   ├── index.html                      # App no navegador (MediaPipe JS, soletração, corretor e voz)
│   ├── palavras_pt.txt                 # Palavras do português usadas pelo corretor
│   └── pares_pt.txt                    # Pares comuns de palavras usados pelo corretor
│
├── src/
│   ├── classificadores/                # Peças usadas pelo app e pelos scripts
│   │   ├── resumo.py                   # Tira a rede do .task, gera o resumo de 128 números e o cache
│   │   ├── classicos.py                # Carrega Random Forest e SVM salvos
│   │   └── snn.py                      # Arquitetura da SNN, salvar e carregar
│   ├── desktop/
│   │   ├── detectar_libras.py          # App da webcam (OpenCV, soletração, voz, tecla M)
│   │   ├── hud.py                      # Desenho da interface (HUD) e dos ícones
│   │   └── corretor.py                 # Corretor ortográfico das palavras soletradas
│   ├── treino/
│   │   └── treinar_modelos.py          # Treina RF, SVM e SNN e salva em models/
│   └── avaliacao/
│       ├── graficos_modelos.py         # Métricas e gráficos de comparação dos 4 modelos
│       ├── matriz_confusao_task.py     # Matriz de confusão do .task (Figura 18 do TCC)
│       ├── curvas_treino_task.py       # Curvas do treino do .task, lidas de results/treinos/task.json
│       ├── grafico_resumo.py           # Resumo de 128 números de M, N e B (Figura 14 do TCC)
│       └── grafico_tsne.py             # t-SNE dos resumos de 128 números (Figura 20 do TCC)
│
└── docs/                               # Documentação técnica do TCC
    ├── README.md                       # Índice da documentação
    ├── todo.md                         # Lista de tarefas (backlog)
    ├── ambientes/
    │   └── versao-web-navegador.md     # Como a versão web foi refeita no navegador
    └── avaliacao/
        └── metodologia-e-limitacoes.md # Como os modelos foram avaliados e o que os números significam
```

---

## 💻 Instalação e Pré-requisitos

### Pré-requisitos:
* Python 3.10, 3.11 ou 3.12 instalado.
* [Git LFS](https://git-lfs.com) instalado. O modelo `models/gesture_recognizer.task` fica guardado no Git LFS; sem ele, o git baixa só um "ponteiro" de poucos bytes no lugar do modelo e nada funciona.
* Webcam conectada (para os aplicativos em tempo real).

### Passo a Passo:

1. **Clone o repositório e baixe o modelo do Git LFS:**
   ```bash
   git lfs install
   git clone https://github.com/RuBeNsMoTa13/LibrasMediaPipe.git
   cd LibrasMediaPipe
   git lfs pull
   ```

2. **Crie e ative um ambiente virtual:**
   ```powershell
   # Windows (PowerShell)
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   ```bash
   # Linux / macOS
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Instale as dependências:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
   O `requirements.txt` tem tudo o que o projeto usa: o app desktop (`mediapipe`, `opencv-python`, `numpy`, `pillow`, `pyttsx3`), o resumo de 128 números (`ai-edge-litert`), os classificadores (`scikit-learn`, `torch`, `snntorch`) e os gráficos (`matplotlib`, `seaborn`). O `torch` é um download grande.

---

## 🚀 Como Executar

Todos os comandos são rodados a partir da pasta raiz do repositório.

### 1. Aplicativo desktop (recomendado para apresentações)
```powershell
python src/desktop/detectar_libras.py
```
Abre a webcam, mostra a letra reconhecida e a palavra soletrada, e fala a palavra. Começa com o MediaPipe `.task`. Para já abrir com outro classificador:
```powershell
python src/desktop/detectar_libras.py --modelo snn
```
As opções são `task`, `snn`, `rf` e `svm`. SNN, Random Forest e SVM usam os arquivos de `models/`; se algum deles não existir, o app avisa e usa o `.task`.

| Tecla | O que faz |
| :--- | :--- |
| `M` | Troca o classificador (.task, SNN, RF, SVM) |
| `Enter` | Fala a frase, guarda no histórico e limpa o texto |
| `V` | Alterna a voz entre manual (`Enter`) e automática (após 5 s sem letras) |
| `+` / `=` e `-` / `_` | Aumenta ou diminui o limiar de confiança em 5% |
| `Espaço` | Insere um espaço entre palavras |
| `D` / `Backspace` | Apaga o último caractere |
| `C` | Limpa o texto acumulado |
| `Tab` ou `1` / `2` / `3` | Aceita a correção que o corretor automático sugeriu (`Tab` e `1` pegam a primeira) |
| `A` | Liga ou desliga o corretor automático |
| `T` | Mostra ou esconde o histórico de frases faladas |
| `F` | Tela cheia |
| `H` / `Esc` | Abre e fecha o manual de atalhos |
| `q` (minúsculo) | Fecha o aplicativo (com Caps Lock ligado ou com Shift, a tecla não funciona) |

**Interface (HUD).** A webcam ocupa a janela toda e os controles ficam pequenos e semitransparentes por cima, para não esconder a mão:
* no canto de cima à esquerda, o cartão do sinal, com a letra, a confiança, o OK (ou "abaixo do limiar") e a barra de 1 s;
* no canto de cima à direita, os botões do histórico, do manual de atalhos (`?`) e da tela cheia;
* logo abaixo deles, o histórico das frases faladas, a mais nova em cima, cada uma com a hora e um botão de alto-falante para ouvir de novo; ele mostra 5 frases e rola com a roda do mouse;
* embaixo, a frase sendo escrita, com os botões de espaço, apagar, limpar e Falar;
* no rodapé, o modelo, o limiar (com os botões `−` e `+`), o modo de voz, o corretor e o FPS.

**Corretor automático.** Quando uma palavra termina (espaço), o app procura a palavra do português mais parecida numa lista de 30 mil palavras (`web/palavras_pt.txt`, tirada do FrequencyWords, licença CC BY-SA 4.0). Se a palavra escrita não existe, aparecem até 3 sugestões acima da frase, por exemplo `csaa → casa`, e ela só é trocada se a pessoa escolher uma (`Tab` para a primeira, `1`, `2`, `3` ou clique). A palavra anterior também conta: uma lista de pares comuns em conversa (`web/pares_pt.txt`, como "tudo bem" e "bom dia") faz "tudo bmel" sugerir "bem" antes de "mel". `Esc` ou o X ignoram a sugestão, e a tecla `A` (ou a etiqueta do rodapé) desliga o corretor. A comparação ignora acentos (`nao` → `não`) e considera que H, J, K, X e Z não podem ser soletrados, por isso `faer` sugere `fazer`. No modo de voz automático, a última palavra normalmente fica sem espaço: depois dos 5 s sem novos sinais, o app confere essa palavra antes de falar. Se houver sugestão, ele espera a pessoa aceitar (`Tab`, `1`, `2`, `3` ou clique) ou ignorar (`Esc`) e fala a frase logo em seguida; enquanto uma sugestão da última palavra estiver na tela, a frase não é falada. O código fica em `src/desktop/corretor.py` e é o mesmo na versão web.

Todos os botões funcionam com o mouse. O desenho fica em `src/desktop/hud.py` e é o mesmo da versão web.

### 2. Aplicativo web no navegador
Online, sem instalar nada: <https://rubensmota13-librasmediapipe.static.hf.space>

Para rodar no próprio computador, sirva a pasta raiz do repositório (o navegador só libera a câmera em HTTPS ou em `localhost`):
```powershell
python -m http.server
```
Depois abra [http://localhost:8000/web/](http://localhost:8000/web/). A página carrega o `models/gesture_recognizer.task` local, por isso o `git lfs pull` precisa ter sido feito. O HUD e os atalhos de teclado são os mesmos do desktop, exceto o `M` (no navegador só existe o `.task`) e o `q`, que no navegador só desliga a câmera.

### 3. Treino dos classificadores
```powershell
python src/treino/treinar_modelos.py
```
* As fotos são o dataset [williansoliveira/libras](https://www.kaggle.com/datasets/williansoliveira/libras) do Kaggle (46.262 fotos 64x64, pastas `train/<letra>` e `test/<letra>`), que não fica no GitHub. Na primeira vez, o `kagglehub` baixa o dataset sozinho; para usar uma cópia que já está no computador, defina a variável `LIBRAS_DADOS` com a pasta que contém `train/` e `test/`.
* Na primeira vez, passa todas as fotos de treino e de teste pelo `.task`, guarda os pontos de cada mão em `results/tables/resumo_libras_kaggle.npz` e reaproveita esse arquivo nas vezes seguintes (apague-o para extrair de novo). Fotos em que o MediaPipe não acha a mão ficam de fora.
* Treina a SNN, o Random Forest e o SVM sobre o resumo de 128 números.
* Imprime acurácia, precisão, recall e F1 dos quatro modelos numa tabela separada por tabulação, pronta para colar no Word. A linha do `.task` é medida nas mesmas fotos com mão que os outros três.
* Salva (e substitui) `models/snn_libras.pt`, `models/rf_libras.pkl` e `models/svm_libras.pkl`, usados pelo app desktop.

### 4. Avaliação e gráficos

* **Comparação dos quatro modelos:**
  ```powershell
  python src/avaliacao/graficos_modelos.py
  ```
  Treina de novo RF, SVM e SNN com a mesma receita do treino (sem mexer nos arquivos de `models/`), imprime a tabela de métricas e salva nove gráficos em `results/figures/`: as matrizes de confusão de RF, SVM e SNN, as duas curvas da SNN, a comparação de métricas, o F1 por letra, a distribuição das fotos e a detecção de mãos por letra.

* **Matriz de confusão do `.task` (Figura 18 do TCC):**
  ```powershell
  python src/avaliacao/matriz_confusao_task.py
  ```
  Passa as 11.548 fotos de teste pelo `.task`. Quando o MediaPipe não acha a mão, a resposta conta como erro, com o nome "Nenhum". Imprime o relatório de classificação por letra e salva `results/figures/matriz_confusao_task.png`.

* **Curvas do treino do `.task` (Figuras 16 e 17 do TCC):**
  ```powershell
  python src/avaliacao/curvas_treino_task.py
  ```
  Não treina nada: desenha a acurácia e a perda das 100 épocas do treino feito no Colab com o Model Maker (`notebooks/treinar_task_model_maker.ipynb`), a partir de `results/treinos/task.json`. Salva `results/figures/task_curva_acuracia.png` e `results/figures/task_curva_perda.png`.

---

## 📊 Resultados e Benchmarks

Os quatro modelos são treinados com a pasta `train` da base completa do Kaggle (34.714 fotos) e avaliados nas mesmas fotos: as **11.402** fotos da pasta `test` (de um total de 11.548) em que o MediaPipe encontrou a mão. Nenhuma delas entra no treino de algum modelo. Os valores são impressos por `treinar_modelos.py` e por `graficos_modelos.py`. Precisão, recall e F1 são calculados letra por letra e depois resumidos numa média ponderada pelo número de fotos de cada letra.

| Modelo | Acurácia | Precisão Ponderada | Recall Ponderado | F1 Ponderado |
| :--- | :---: | :---: | :---: | :---: |
| **MediaPipe Tasks (`gesture_recognizer.task`)** | 0,992 | 0,993 | 0,992 | 0,992 |
| **Random Forest (100 árvores)** | 0,997 | 0,997 | 0,997 | 0,997 |
| **Support Vector Machine (SVM - RBF)** | 0,991 | 0,992 | 0,991 | 0,991 |
| **Spiking Neural Network (SNN - LIF)** | 0,989 | 0,989 | 0,989 | 0,989 |

Contando também as 146 fotos sem mão como erro (todas as 11.548 fotos, em `matriz_confusao_task.py`), o `.task` fica com acurácia de 0,980.

O `.task` foi treinado de novo em 26/11/2026 com o MediaPipe Model Maker 0.2.1.4 no Colab (Python 3.10), só com a pasta `train`, por 100 épocas e com lotes de 32 fotos ([`notebooks/treinar_task_model_maker.ipynb`](notebooks/treinar_task_model_maker.ipynb)). O treino de 2025, com a configuração padrão (10 épocas e lotes de 2), acertava só 0,891 e estava subtreinado.

> **Atenção ao ler esses números:** eles medem o desempenho com as **mesmas mãos** que aparecem no treino, não com um usuário novo.
> * O dataset já chegou dividido em treino e teste; nenhum script do projeto faz essa divisão, e não existe a informação de qual pessoa ou vídeo gerou cada foto.
> * Há pelo menos 4 a 5 mãos diferentes nas fotos, e as mesmas mãos aparecem no treino e no teste. As fotos de teste são um pouco mais diferentes das de treino do que seriam se tivessem sido sorteadas do mesmo conjunto, mas um método que só procura a mão de treino com os pontos (landmarks) mais parecidos (vizinho mais próximo, 1-NN) ainda acerta 99,8% do teste.
> * Para estimar o acerto com uma pessoa nova, as fotos com mão foram separadas em 6 grupos de gravações parecidas (cor da mão e do fundo), e os quatro modelos foram treinados sem cada grupo e testados nele (Tabela 4 do TCC; no `.task`, foi treinada de novo só a parte final). No grupo mais difícil, o 6, o acerto caiu para 84,1% (`.task`), 89,9% (Random Forest), 81,8% (SVM) e 86,4% (SNN). A média simples dos 6 grupos foi de 95,3%, 96,3%, 95,0% e 95,6%, contra 99,4% a 99,9% quando a mesma quantidade de fotos é sorteada. Os grupos não são exatamente pessoas.
> * Num teste com a mão do autor, que não está na base, escrevendo "oi", "tudo bem", "eu amo você" e "bom dia" no aplicativo com o `.task`, 24 das 27 letras que entraram no texto estavam certas (89%); os erros foram E lido como C e A lido como S.
> * Ao vivo, com uma mão que não está no dataset, os modelos ainda confundem letras parecidas; o caso relatado é U e R. No teste, essa confusão quase não aparece para RF, SVM e SNN (um único caso, no SVM), o que é mais um sinal de que o teste é fácil demais para eles. Trocar os pontos da mão pelo resumo de 128 números não resolveu esse problema.
>
> A explicação completa, os próximos testes recomendados (como um teste com uma mão que nunca foi usada no treino) e as diferenças entre o texto do TCC e o que o código faz estão em [docs/avaliacao/metodologia-e-limitacoes.md](docs/avaliacao/metodologia-e-limitacoes.md).

### Gráficos gerados

Todos ficam em [`results/figures/`](results/figures).

| Gráfico | O que mostra | Script |
| :--- | :--- | :--- |
| `task_curva_acuracia.png` / `task_curva_perda.png` | Acurácia e perda por época do treino do `.task` no Colab (Figuras 16 e 17 do TCC) | `curvas_treino_task.py` |
| `matriz_confusao_task.png` | Matriz de confusão do `.task` em todas as fotos de teste, com "Nenhum" para foto sem mão (Figura 18 do TCC) | `matriz_confusao_task.py` |
| `resumo_128.png` | Resumo de 128 números de uma foto de M e comparação entre M, N e B (Figura 14 do TCC) | `grafico_resumo.py` |
| `matriz_confusao_rf.png` | Matriz de confusão do Random Forest | `graficos_modelos.py` |
| `matriz_confusao_svm.png` | Matriz de confusão do SVM | `graficos_modelos.py` |
| `matriz_confusao_snn.png` | Matriz de confusão da SNN | `graficos_modelos.py` |
| `snn_curva_perda.png` | Perda da SNN a cada época | `graficos_modelos.py` |
| `snn_curva_acuracia.png` | Acurácia da SNN no treino e no teste a cada época | `graficos_modelos.py` |
| `comparacao_modelos.png` | Acurácia, precisão, recall e F1 dos quatro modelos lado a lado | `graficos_modelos.py` |
| `f1_por_letra.png` | F1 de cada letra em cada modelo (mapa de calor) | `graficos_modelos.py` |
| `distribuicao_amostras.png` | Quantidade de fotos por letra no treino e no teste | `graficos_modelos.py` |
| `deteccao_maos_por_letra.png` | Porcentagem das fotos de teste em que o MediaPipe encontrou a mão | `graficos_modelos.py` |
| `tsne_letras.png` | Resumos de 128 números de todas as fotos com mão projetados em 2D pelo t-SNE; à direita, só as letras parecidas (M, N, T, F, U, R, V) | `grafico_tsne.py` |

---

## 🔭 Trabalhos Futuros

As ideias abaixo vieram do próprio TCC e da banca na defesa (4/12/2026). Elas **não foram implementadas** neste repositório; ficam como ponto de partida para um projeto novo.

**Ideias da banca para a escrita**
* **Espaço automático por gesto:** hoje o espaço entre palavras é dado pelo teclado ou pelo botão. A sugestão é dar o espaço com um gesto do rosto, por exemplo piscar o olho com força (o MediaPipe também marca pontos do rosto e consegue medir quando o olho fecha).
* **Corretor que não depende do espaço:** hoje o corretor automático só confere a palavra quando a pessoa dá espaço. A ideia é ele ir conferindo enquanto a palavra está sendo soletrada.
* **Sugerir a palavra durante a soletração:** como o teclado do celular faz, o aplicativo mostraria as palavras mais prováveis a partir das primeiras letras, e a pessoa escolheria uma sem precisar soletrar até o fim.

**Ideias do TCC para o reconhecimento**
* **Letras com movimento (H, J, K, X, Z e Ç):** usar uma sequência de quadros do vídeo, e não uma foto parada, com redes que entendem ordem no tempo, como **LSTM** ou **Transformer**. O MediaPipe continua sendo usado para achar os pontos da mão em cada quadro.
* **Palavras e frases em Libras:** depois das letras com movimento, gravar vídeos de sinais de palavras e treinar o mesmo tipo de modelo. O Transformer costuma precisar de mais dados do que a LSTM.
* **Mão encontrada onde não tem mão:** às vezes o próprio MediaPipe marca os 21 pontos em outra parte do corpo, como o rosto (aparece no vídeo de demonstração, por volta de 1 min 15 s). O erro vem do detector de mãos do MediaPipe, não dos classificadores. Caminhos para reduzir: subir a confiança mínima de detecção da mão, ignorar a "mão" que cair em cima do rosto (usando o detector de rosto do próprio MediaPipe) ou treinar uma classe "não é mão" com esses casos.
* **Pessoas fora do treino:** a maior queda de acerto aparece com mãos que o modelo nunca viu (Tabela 4 do TCC), então gravar mais pessoas, com peles, fundos e luzes diferentes, é o que mais deve ajudar.

---

## 📚 Documentação Técnica Completa

O texto completo do TCC está na pasta `tcc-docs/` ([PDF](tcc-docs/TCC_Rubens_Mota_Reconhecimento_Alfabeto_Libras_2026.pdf)). A pasta `docs/` guarda as notas técnicas escritas durante o projeto:

* 📖 **[Índice da documentação técnica](docs/README.md)**
* 🔬 **[Metodologia e limitações da avaliação](docs/avaliacao/metodologia-e-limitacoes.md)**
* 🌐 **[Versão web no navegador: por que a versão antiga lagava e por que a nova funciona](docs/ambientes/versao-web-navegador.md)**
* 📋 **[Lista de tarefas do TCC (backlog)](docs/todo.md)**
* 🏛️ **[Diretrizes do projeto (GEMINI.md)](GEMINI.md)**

---

## 👨‍💻 Autoria e Informações Acadêmicas

* **Curso:** Bacharelado em Ciência de Dados e Inteligência Artificial
* **Título:** Reconhecimento do Alfabeto Manual de Libras em Tempo Real com MediaPipe e Aprendizado por Transferência ([PDF](tcc-docs/TCC_Rubens_Mota_Reconhecimento_Alfabeto_Libras_2026.pdf))
* **Instituição:** Universidade de Sorocaba (UNISO), 2026
* **Orientador:** Prof. Dr. Denicezar Angelo Baldo
* **Autor:** Rubens Gustavo Vieira Mota
