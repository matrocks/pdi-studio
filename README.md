# PDI Studio

Aplicativo desktop para experimentar **processamento digital de imagens** e ferramentas de apoio à **inspeção visual e preparação de imagens**. Desenvolvido em Python para o trabalho final de Tópicos Especiais em Informática/PDI do curso de Engenharia de Controle e Automação do IFAM, em Manaus.

![Janela do PDI Studio com a imagem sintética de inspeção carregada](docs/assets/interface.png)

Abra uma imagem, aplique operações em sequência e salve o resultado em PNG ou JPEG. **Resetar** volta aos pixels e às dimensões originais. A prévia acompanha o tamanho da janela e a gravação usa as dimensões da imagem processada.

## Processamentos disponíveis

| Menu | Operações |
|---|---|
| Ajustes | Binarização, brilho e contraste, transformação gama, transformação logarítmica e zoom |
| Cores e histograma | Conversão para cinza, visualização e decomposição RGB/HSV, histograma e equalização |
| Filtros | Passa-baixa e passa-alta espaciais, passa-baixa e passa-alta em frequência e Canny |
| Operações | AND e OR entre duas imagens de mesmas dimensões e canais, abertura e fechamento |

## Executar no Linux Mint

Os comandos usam Bash e Python 3.12 e partem da raiz do repositório.

```bash
sudo apt update
sudo apt install python3-venv python3-tk
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
PYTHONPATH=src python -m pdi
```

O ambiente foi validado no Linux Mint 22.2. Tkinter cuida da interface, Pillow da leitura e da prévia, OpenCV e NumPy dos processamentos e Matplotlib dos histogramas.

## Executar no Windows 11

Use Python 3.12 de 64 bits com suporte a Tcl/Tk e abra o PowerShell na raiz do repositório.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m pdi
```

Para executar os scripts abaixo no PowerShell, mantenha `PYTHONPATH` definido e use `.\.venv\Scripts\python.exe` seguido do caminho do script e de seus argumentos em uma única linha. A validação com interface gráfica foi feita no Linux Mint.

## Figuras para o relatório

```bash
PYTHONPATH=src python scripts/generate_report_images.py docs/examples/exemplo-inspecao.png
```

O comando gera 26 PNGs em `saidas/relatorio/`, numerados conforme os 12 itens do trabalho. AND e OR recebem um espelho horizontal da imagem como segunda entrada. Abertura e fechamento recebem a máscara da binarização. Para repetir uma exportação, indique uma pasta nova ou vazia com `--output-dir`.

## Segmentação por cor e caixas YOLO

O baseline aplica um intervalo HSV, abertura e fechamento. `findContours` extrai os contornos externos, e `boundingRect` calcula as caixas. A faixa pode atravessar o zero do matiz, como no exemplo abaixo. A classe é informada pelo usuário, e a seleção depende das cores e da iluminação da imagem.

| Entrada sintética de inspeção | Caixas geradas pelo baseline |
|---|---|
| ![Dois objetos vermelhos em uma placa sintética](docs/examples/exemplo-inspecao.png) | ![A mesma placa com uma caixa verde ao redor de cada objeto vermelho](docs/assets/segmentacao.png) |

```bash
PYTHONPATH=src python scripts/vision_tools.py segmentar docs/examples/exemplo-inspecao.png \
    --hsv-lower 170 120 80 --hsv-upper 10 255 255 --min-area 100
```

O exemplo exporta duas caixas em `saidas/segmentacao/`. A pasta contém `mascara.png`, `caixas.png`, a imagem usada no cálculo em `images/` e o `.txt` de mesmo nome em `labels/`. Cada linha contém `classe x_centro y_centro largura altura`, com as quatro coordenadas normalizadas pelas dimensões da imagem. Use `--class-id` para escolher o índice da classe, que começa em zero. [Formato YOLO para caixas delimitadoras](https://docs.ultralytics.com/datasets/detect/)

## Controle de qualidade em lote

```bash
PYTHONPATH=src python scripts/vision_tools.py qualidade docs/examples \
    --dark-threshold 60 --blur-threshold 100
```

`saidas/qualidade/qualidade.csv` traz uma linha por imagem da pasta e de suas subpastas. O brilho médio é a média das intensidades em cinza, o contraste é o desvio padrão e a nitidez é estimada pela variância do Laplaciano. As colunas `escura` e `borrada` recebem `1` para métricas abaixo do respectivo limiar e `0` nos demais casos. Arquivos ilegíveis recebem uma mensagem na coluna `erro`.

Os limiares são pontos de partida para triagem. Uma superfície uniforme pode ter baixa variância do Laplaciano mesmo quando está em foco. Para essas duas ferramentas de linha de comando, imagens com transparência são compostas sobre branco antes da análise.

## Implementação e testes

- [`src/pdi/core/`](src/pdi/core) reúne os algoritmos que recebem arrays em cinza ou BGR de 8 bits.
- [`src/pdi/gui/`](src/pdi/gui) reúne a interface, os diálogos de parâmetros e a visualização dos resultados.
- [`scripts/`](scripts) contém os fluxos de exportação de figuras, caixas e métricas.
- [`tests/`](tests) cobre valores de pixels, casos de erro, o fluxo de salvar e resetar e os arquivos exportados.

A equalização transforma intensidades pela distribuição acumulada do histograma. Em imagens coloridas, ela atua no canal Y em YCrCb. Os filtros em frequência calculam a FFT 2D, centralizam o espectro, aplicam uma máscara circular em ciclos por pixel e reconstruem o resultado com a transformada inversa.

```bash
python -m pytest
```

No PowerShell, use `\.\.venv\Scripts\python.exe -m pytest`.

Execute a suíte completa no terminal da sessão gráfica para incluir os testes de Tkinter. Os scripts de exportação também funcionam em terminais sem sessão gráfica.
