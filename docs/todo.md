<!--
Data/Hora: 2026-11-29 05:20 (UTC-3)
Branch: claude/project-thread-o1zhx7
Commit: 90f3b8a
Status: Atualizado (versão final do TCC)
-->

# Backlog Oficial de Tarefas (TODO) - LibrasMediaPipe

Este documento registra o andamento do projeto de TCC em Ciência de Dados e IA. Cada item marcado com `[x]` já foi feito e cada item com `[ ]` ainda está pendente. Os caminhos citados são relativos à raiz do repositório (a pasta principal do projeto), e os links abrem o arquivo correspondente.

---

## 1. Visão Computacional e Modelagem de Machine Learning

- [x] Extração dos 21 pontos da mão (landmarks) com o Google MediaPipe. Para cada mão, o MediaPipe entrega a posição dos 21 pontos na imagem, os mesmos 21 pontos em 3D (em metros) e se a mão é direita ou esquerda.
- [x] Treinamento do modelo `models/gesture_recognizer.task` com as 21 letras estáticas do alfabeto manual de LIBRAS (A, B, C, D, E, F, G, I, L, M, N, O, P, Q, R, S, T, U, V, W, Y), mais a classe "none" (nenhuma letra). O treino é feito no Google Colab com o MediaPipe Model Maker, pelo notebook [`notebooks/treinar_task_model_maker.ipynb`](../notebooks/treinar_task_model_maker.ipynb), que roda o Model Maker num Python 3.10 criado dentro do Colab. O notebook do treino original está em [`notebooks/historico/`](../notebooks/historico/Libras_gesture_recognizer.ipynb).
- [x] Script de comparação com Random Forest e Support Vector Machine (SVM) em `src/evaluation/comparar_modelos.py`, que gerou a Tabela 1 do TCC. **Substituído** por [`src/treino/treinar_modelos.py`](../src/treino/treinar_modelos.py) e removido do repositório. O script antigo usava as 63 coordenadas cruas da tela e um SVM sem padronização dos dados (sem `StandardScaler`).
- [x] Treino de Random Forest, SVM e de uma Spiking Neural Network (SNN) em [`src/treino/treinar_modelos.py`](../src/treino/treinar_modelos.py). Os três modelos classificam o mesmo resumo de 128 números da mão, treinam também com cada mão espelhada e são salvos em `models/` (`rf_libras.pkl`, `svm_libras.pkl` e `snn_libras.pt`). O script imprime a tabela, pronta para colar no Word, com as quatro linhas: os três modelos e o próprio `.task`, medido nas mesmas fotos de teste em que o MediaPipe encontrou a mão.
- [x] Normalização dos pontos da mão: passou a ser feita pela rede `gesture_embedder`, que vem dentro do `.task` e transforma os pontos da mão em um resumo de 128 números ([`src/classificadores/resumo.py`](../src/classificadores/resumo.py)). Random Forest, SVM e SNN usam esse resumo. Antes dele havia uma normalização escrita à mão (centralizar os pontos no pulso e dividir pelo tamanho da mão), que no fim ficava em `src/classificadores/landmarks.py`. Ela foi usada pelas primeiras versões de Random Forest, SVM e SNN, no treino e no app desktop, entre 4 e 5 de outubro de 2026. Depois foi trocada pelo resumo de 128 números, ficou sem uso e foi removida. Ela nunca foi usada no script que gerou a Tabela 1 do TCC (`src/evaluation/comparar_modelos.py`), que usava as coordenadas cruas da tela.
- [x] Matriz de confusão e relatório de classificação (`classification_report`) do `.task` em [`src/avaliacao/matriz_confusao_task.py`](../src/avaliacao/matriz_confusao_task.py) (antigo `src/evaluation/gerar_metricas.py`). Usa todas as 11.548 fotos de teste da base completa e conta como erro ("Nenhum") as 146 em que o MediaPipe não encontra a mão. Gera `results/figures/matriz_confusao_task.png`.
- [x] Curvas de perda e acurácia por época do treino do `.task` em [`src/avaliacao/curvas_treino_task.py`](../src/avaliacao/curvas_treino_task.py) (antigo `src/evaluation/graficos.py`). O script desenha o histórico anotado em `results/treinos/task.json`. Gera as Figuras 16 e 17 do TCC (`results/figures/task_curva_acuracia.png` e `results/figures/task_curva_perda.png`).
- [x] Gráficos de comparação dos quatro modelos em [`src/avaliacao/graficos_modelos.py`](../src/avaliacao/graficos_modelos.py): matrizes de confusão de RF, SVM e SNN, curvas da SNN, métricas lado a lado, F1 por letra, quantidade de fotos por letra e taxa de detecção da mão por letra.
- [x] Documentar a justificativa teórica para a ausência de letras dinâmicas (H, J, K, X, Z e Ç) e sugerir abordagens temporais (LSTM) como trabalhos futuros: feito no TCC (seções 3.2 e 3.5 e Conclusão).

---

## 2. Aplicação Desktop Local (`src/desktop/detectar_libras.py`)

Código: [`src/desktop/detectar_libras.py`](../src/desktop/detectar_libras.py). Para rodar: `python src/desktop/detectar_libras.py [--modelo task|snn|rf|svm]`.

- [x] Captura de vídeo em tempo real com OpenCV, com a imagem espelhada (`cv2.flip`) para funcionar como um espelho.
- [x] Escolha do classificador: `--modelo task|snn|rf|svm` na linha de comando (padrão `task`) e tecla `M` para trocar durante o uso. Só entram na troca os modelos que estão salvos em `models/`.
- [x] Filtro de limiar de confiança mínima com ajuste em tempo real pelo teclado (`CONFIDENCE_THRESHOLD = 0.50`, ajustável com `+` e `-` em passos de 5%, entre 20% e 95%).
- [x] Buffer acumulador de caracteres (montagem de palavras) com intervalo mínimo entre letras (`LETTER_DELAY_SECONDS = 0.7`). Ao tirar a mão da câmera, ou ao fazer a posição neutra "none" (classe que só o `.task` tem), a última letra vista é esquecida, o que permite repetir a mesma letra.
- [x] Tratamento de tokens especiais e atalhos manuais de edição: espaço (`Espaço`), apagar a última letra (`Backspace` / `D`) e limpar a legenda (`C`). O aplicativo fecha com a tecla `q` minúscula; com Caps Lock ligado ou com Shift, ela não fecha o app.
- [x] Feedback visual colorido no overlay: verde para sinal com confiança igual ou acima do limiar, laranja para sinal abaixo do limiar e cinza quando não há gesto.
- [x] Síntese de voz assíncrona com `pyttsx3`, com fala manual pela tecla `Enter` e alternância pela tecla `V` para o modo automático, que fala e limpa a legenda depois de 5 segundos sem nova letra (`LEGEND_CLEAR_SECONDS = 5`).
- [x] Pop-up do manual de atalhos aberto pela tecla `H` (e fechado com `H` ou `ESC`) na própria janela de vídeo. Enquanto ele está aberto, as letras não entram na legenda, mas a câmera e o reconhecimento continuam rodando.
- [x] Interface desktop com janela redimensionável (`cv2.WINDOW_NORMAL`) e tentativa de captura em HD (1280x720). O primeiro HUD, em bandejas (barra superior e inferior), foi substituído pelo HUD novo de 28/11/2026, descrito abaixo.
- [x] HUD novo (28/11/2026), igual no desktop e na web: webcam em tela cheia e controles pequenos e semitransparentes por cima (cartão do sinal, frase com botões, rodapé com modelo, limiar e voz), botões clicáveis com o mouse, histórico das frases faladas com botão para ouvir de novo (tecla `T` mostra ou esconde) e tela cheia (`F`).
- [x] HUD nítido na resolução real da janela, ícones redesenhados com traço fino e versão web que se ajusta ao celular em pé (PR #20, 29/11/2026).
- [x] Com a voz automática ligada, a última palavra passa pelo corretor antes de ser falada; a sugestão espera `Tab`/`1`/`2`/`3` ou `Esc` (PR #21, 29/11/2026).
- [x] Corretor automático para as palavras soletradas (28/11/2026): ao dar espaço, sugere até 3 palavras do português parecidas (levando em conta a palavra anterior), que só entram se a pessoa escolher (`Tab`, `1`, `2`, `3` ou clique); a tecla `A` liga e desliga.
- [x] Tipografia TrueType (`Segoe UI` / `Arial`) com suporte a caracteres acentuados da língua portuguesa e paleta de cores de alto contraste para visibilidade a distância. As fontes são procuradas na pasta de fontes do Windows; em outro sistema, o app usa a fonte padrão do OpenCV, que não mostra acentos.

---

## 3. Aplicação Web no Navegador (`web/index.html`)

Código: [`web/index.html`](../web/index.html). Publicada no Space estático do Hugging Face: <https://rubensmota13-librasmediapipe.static.hf.space>. Para testar no computador, rode `python -m http.server` na raiz do repositório e abra <http://localhost:8000/web/>. A história completa da troca está em [`docs/ambientes/versao-web-navegador.md`](ambientes/versao-web-navegador.md).

- [x] Versão web refeita como um único arquivo HTML e JavaScript, usando a biblioteca JavaScript do MediaPipe (`@mediapipe/tasks-vision` 1.0.1) e o mesmo `gesture_recognizer.task`, sem conversão.
- [x] Inferência no próprio navegador (*client-side*): o modelo roda no computador de quem acessa, com a placa de vídeo (GPU, via WebGL) ou, se ela não estiver disponível, com o processador (CPU).
- [x] Nenhum frame da webcam é enviado a servidor: o vídeo nunca sai do computador do usuário. Ao abrir a página, o navegador baixa a biblioteca do MediaPipe (do jsDelivr, um serviço que distribui bibliotecas de código pela internet) e o arquivo do modelo. Depois disso, o reconhecimento roda sem enviar imagens para lugar nenhum.
- [x] Voz pela Web Speech API do navegador, em português do Brasil, no lugar do `pyttsx3` (que roda só no computador local).
- [x] Mesmos recursos de soletração do desktop: limiar de confiança ajustável (padrão 50%, de 20% a 95%), intervalo mínimo de 0,7 s entre letras, botões de espaço, apagar e limpar, fala manual (`Enter`), modo de voz automático (`V`) e manual de atalhos (`H`).
- [x] Space do Hugging Face trocado de Docker para estático: o cabeçalho do `README.md` usa `sdk: static` e `app_file: web/index.html`.
- [x] **Versão Gradio removida.** A primeira versão web (`src/web/app.py`, com interface Gradio rodando no servidor) e o `Dockerfile` foram apagados do repositório, e `gradio` e `huggingface-hub` saíram do `requirements.txt`. Os itens antigos de combate ao lag dessa versão (enviar menos dados pela rede, avaliar WebRTC, levar a voz para o navegador e ajustar a resolução no painel do Gradio) foram resolvidos pela mudança para o navegador ou deixaram de fazer sentido.
- Observação: a versão web usa apenas o `.task`. Random Forest, SVM e SNN existem só no app desktop.

---

## 4. Documentação e Monografia do TCC

- [x] Criação do [`GEMINI.md`](../GEMINI.md) na raiz do projeto.
- [x] Reorganização arquitetural do repositório em camadas funcionais (`src/`, `models/`, `data/`, `results/`).
- [x] Criação do índice de documentação em [`docs/README.md`](README.md).
- [x] Documento comparando o ambiente local com o Hugging Face Spaces (`docs/ambientes/local-vs-huggingface.md`), escrito para diagnosticar o lag da versão Gradio. Foi removido junto com essa versão; o resumo do diagnóstico ficou em [`docs/ambientes/versao-web-navegador.md`](ambientes/versao-web-navegador.md).
- [x] Documento da versão web no navegador em [`docs/ambientes/versao-web-navegador.md`](ambientes/versao-web-navegador.md).
- [x] **Limpeza e reorganização do repositório (6 de outubro de 2026):**
  - Apagados os arquivos que nada usava: a versão Gradio (`src/web/app.py` e `Dockerfile`), o script antigo `src/evaluation/comparar_modelos.py`, a normalização sem uso `src/classificadores/landmarks.py`, o cache `__pycache__/app.cpython-312.pyc`, o `data/libras/.gitattributes` e o documento `docs/ambientes/local-vs-huggingface.md`.
  - A pasta `src/evaluation` foi dividida em [`src/treino/`](../src/treino/) (treino dos modelos) e [`src/avaliacao/`](../src/avaliacao/) (gráficos e métricas), com nomes que dizem o que cada script faz: `testar_snn.py` virou `src/treino/treinar_modelos.py`, `gerar_metricas.py` virou `src/avaliacao/matriz_confusao_task.py`, `graficos.py` virou `src/avaliacao/curvas_treino_task.py` e `graficos_modelos.py` foi para `src/avaliacao/` com o mesmo nome.
  - Gráficos do `.task` renomeados em `results/figures/`: `grafico_acuracia.png` virou `task_curva_acuracia.png`, `grafico_perda.png` virou `task_curva_perda.png` e `matriz_de_confusao.png` virou `matriz_confusao_task.png`.
- [x] Documento de metodologia e limitações da avaliação em [`docs/avaliacao/metodologia-e-limitacoes.md`](avaliacao/metodologia-e-limitacoes.md).
- [x] Capítulo de Metodologia e Resultados comparativos escrito no Word (Modelo CDI) com os números de `src/evaluation/comparar_modelos.py`, já removido (Tabela 1 do TCC, versão de 18/09). Esse script foi **substituído** por [`src/treino/treinar_modelos.py`](../src/treino/treinar_modelos.py); a atualização do texto e da tabela está na seção 5.
- [x] Limitações de hardware: decidido (21/10/2026) não citar processador, memória nem FPS no TCC; o texto diz que o protótipo roda num computador comum, sem placa de vídeo dedicada, e cita os cerca de 15 quadros por segundo da versão web medidos no Chromium.
- [x] **Limpeza para a versão final (29/11/2026):** removidos `notebooks/treinar_no_colab.ipynb` (instalava o Model Maker no Python atual do Colab, onde ele não funciona mais) e `notebooks/treinar_task_sem_modelmaker.ipynb` (treino em Keras que não entrou no TCC). O `.task` do TCC vem de [`notebooks/treinar_task_model_maker.ipynb`](../notebooks/treinar_task_model_maker.ipynb).

---

## 5. Vazamento na avaliação e como corrigir

"Vazamento" aqui quer dizer que o teste não é tão novo para o modelo quanto parece. O dataset do Kaggle já vem dividido em `train/` e `test/`, nenhum script do projeto faz essa divisão e as fotos não dizem de qual pessoa ou vídeo vieram. Há pelo menos 4 a 5 mãos diferentes, e as mesmas mãos aparecem no treino e no teste. Um classificador que só copia a letra da mão de treino mais parecida (vizinho mais próximo, 1-NN) acerta 99,8% do teste. Por isso as acurácias atuais (Random Forest 0,997, `.task` 0,992, SVM 0,991 e SNN 0,989, nas 11.402 fotos de teste em que o MediaPipe achou a mão) medem o desempenho com as mesmas mãos do treino, não com um usuário novo. Na validação por grupo de gravações parecidas, deixar um grupo fora do treino derrubou o acerto do SVM nesse grupo para 82% em 1 dos 6 grupos e para 95,5% em outro, com confusões como P e N, N e M, C e O, F e T. Os detalhes estão em [`docs/avaliacao/metodologia-e-limitacoes.md`](avaliacao/metodologia-e-limitacoes.md).

- [x] Os quatro modelos são medidos nas mesmas fotos de teste (as 11.402 de 11.548 em que o MediaPipe encontrou a mão), em [`src/treino/treinar_modelos.py`](../src/treino/treinar_modelos.py) e [`src/avaliacao/graficos_modelos.py`](../src/avaliacao/graficos_modelos.py).
- [x] **Treinar com a base completa:** em 27/11/2026, RF, SVM, SNN e `.task` passaram a usar as 46.262 fotos do Kaggle, no lugar da amostra de 10% usada até outubro.
- [x] **Treinar o `.task` de novo guardando o notebook no repositório:** feito em 26/11/2026 com [`notebooks/treinar_task_model_maker.ipynb`](../notebooks/treinar_task_model_maker.ipynb) (Model Maker, lotes de 32, 100 épocas, só a pasta `train`). O histórico está em [`results/treinos/task.json`](../results/treinos/task.json).
- [x] **Alinhar o texto do TCC ao código:** feito nas versões de novembro do TCC (resumo de 128 números, base dividida pelo próprio dataset, mesmas mãos no treino e no teste).
- [x] **Teste com o autor no aplicativo (29/11/2026):** numa gravação de tela, o autor escreveu "oi", "tudo bem", "eu amo você" e "bom dia" com o `.task`. Das 27 letras que entraram no texto, 24 estavam certas (89%); os erros foram E lido como C (2 vezes) e A lido como S. Está na Tabela 4 do TCC. É uma pessoa só e poucas letras, então não substitui o item abaixo.
- [ ] **Teste com mão nova:** Rubens grava cerca de 30 fotos por letra da própria mão, com fundos e iluminação variados, numa pasta `data/usuario_novo/` que nunca entra no treino nem na escolha de ajustes dos modelos. O resultado passa a ter duas colunas: "teste do dataset (mesmas mãos)" e "usuário novo".
- [ ] **Validação por grupo no repositório:** trazer a análise de grupos para um script em `src/avaliacao/` (`GroupKFold`), mostrando a média e o pior grupo.
- [ ] **Validação separada do teste para RF, SVM e SNN:** escolher por ela, e nunca pelo teste, a função de perda, o número de épocas e o parâmetro `C` do SVM. Hoje a função de perda da SNN foi escolhida olhando a acurácia no teste, e `src/avaliacao/graficos_modelos.py` mede o teste a cada época.
