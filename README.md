# 🔬 Skin Lesion Symmetry Analyzer (Melanoma ABCDE)

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![OpenCV](https://img.shields.io/badge/opencv-%23white.svg?style=flat&logo=opencv&logoColor=white)
![Status](https://img.shields.io/badge/status-completed-success.svg)

Este projeto é parte de um Trabalho de Conclusão de Curso (TCC) focado na detecção de Melanoma utilizando a **regra ABCDE**. Este repositório isola o algoritmo responsável pela análise do **Critério A (Assimetria)** através de técnicas clássicas de Visão Computacional, sem o uso de Deep Learning.

## 🧠 Como Funciona?

O algoritmo processa a imagem dermatoscópica em várias etapas:
1. **Remoção de Pelos (Digital Hair Removal):** Aplicação de filtros morfológicos (Black Hat) e algoritmos de *Inpainting* (Telea) para remover ruídos causados por pelos.
2. **Segmentação:** Utilização do método de **Level Sets** inicializado pelo método de Otsu para separar com precisão a lesão da pele saudável.
3. **Cálculo de Assimetria:** O centro de massa da lesão é calculado através de momentos espaciais. A lesão é dividida em eixos (vertical e horizontal), sobreposta e comparada para gerar um *score* matemático de assimetria.

## 🚀 Visualização

![Exemplo de visualização do analisador](example.png)


## 💻 Como rodar na sua máquina

### Pré-requisitos
Clone o repositório e instale as dependências:
```bash
git clone [https://github.com/Rafaelcarvalho320/melanoma-symmetry-analyzer.git](https://github.com/Rafaelcarvalho320/melanoma-symmetry-analyzer.git)
cd melanoma-symmetry-analyzer
pip install -r requirements.txt
