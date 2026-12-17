# Construção Automatizada de Matrizes de Acesso

Projeto Integrador da Especialização em Ciência de Dados — Universidade Tecnológica Federal do Paraná (UTFPR).

**Autor:** Guilherme Ruaro

## Objetivo

Avaliar técnicas de aprendizado de máquina supervisionado para recomendar permissões a partir de atributos organizacionais e construir uma matriz de acesso candidata à revisão humana.

O estudo compara um método de referência baseado em frequência com três classificadores: Árvore de Decisão, Random Forest e K-Nearest Neighbors (KNN). O problema é tratado como classificação multirrótulo, pois cada identidade pode possuir diversas permissões simultaneamente.

## Bases de dados

- **Base pública real:** Amazon Access Samples, disponibilizada pelo UCI Machine Learning Repository. A amostra reduzida utilizada neste projeto contém 12.057 identidades anonimizadas, nove atributos organizacionais e 50 grupos de permissões selecionados exclusivamente a partir do treinamento.
- **Base sintética:** 6.000 identidades fictícias, com atributos organizacionais e 50 permissões definidas por uma política de referência. São avaliados cenários de treinamento com e sem ruído nos rótulos.

A base pública foi adaptada para o experimento e distribuída com atribuição conforme a licença CC BY 4.0. O arquivo `dados/amazon_metadados.json` registra a origem e os metadados da amostra.

## Estrutura do repositório

```text
.
├── experimento.py
├── Projeto_Integrador.ipynb
├── requirements.txt
├── dados/
│   ├── amazon_reduzida.csv
│   ├── amazon_metadados.json
│   └── sintetico_referencia.csv
└── resultados/
    ├── metricas.csv
    ├── matriz_recomendada_real.csv
    ├── modelo_selecionado.csv
    ├── comparacao_permissoes.csv
    ├── escores_teste_real.csv
    ├── ambiente.json
    └── gráficos dos experimentos (.png)
```

## Como executar

O experimento foi desenvolvido em Python 3.12, com as versões das dependências registradas no arquivo `requirements.txt`.

Clone o repositório ou baixe os arquivos pelo GitHub, preservando a estrutura das pastas. Abra um terminal na raiz do projeto e execute:

```bash
python -m pip install -r requirements.txt
python experimento.py
```

A execução utiliza a amostra pública reduzida já incluída, gera a base sintética, treina e avalia os classificadores e salva os resultados na pasta `resultados/`. Os arquivos de saída existentes serão atualizados.

Para executar a versão interativa:

```bash
python -m pip install jupyterlab
python -m jupyter lab
```

Abra `Projeto_Integrador.ipynb` e execute as células em sequência, utilizando o mesmo ambiente Python. O notebook utiliza as funções do arquivo `experimento.py`.

## Resultados

Resultados de F1 micro no conjunto de teste da base real:

| Método | F1 micro |
| --- | ---: |
| Frequência por perfil | 0,382 |
| Árvore de Decisão | 0,624 |
| Random Forest | 0,569 |
| KNN | 0,616 |

A Árvore de Decisão apresentou o maior F1 micro no teste observado, enquanto o KNN foi selecionado pelo desempenho no conjunto de validação. A matriz resultante apresenta 1.098 perfis organizacionais distintos e 50 colunas de permissões candidatas, além dos atributos de perfil e do suporte observado.

Na base sintética com ruído no treinamento, o Random Forest alcançou F1 micro de aproximadamente 0,991.

Os resultados não representam uma autorização automática de acesso. A concordância com permissões históricas não comprova sua legitimidade, e os resultados sintéticos dependem das regras utilizadas na simulação. A matriz deve ser submetida à revisão humana antes de qualquer aplicação prática.

## Referências

- Montanez, K. (2011). *Amazon Access Samples*. UCI Machine Learning Repository. [DOI: 10.24432/C5JW2K](https://doi.org/10.24432/C5JW2K).
- NIST. *Guide to Attribute Based Access Control (ABAC) Definition and Considerations*. [DOI: 10.6028/NIST.SP.800-162](https://doi.org/10.6028/NIST.SP.800-162).
- Gumma et al. (2022). [DOI: 10.5220/0011272400003283](https://doi.org/10.5220/0011272400003283).
- Quan et al. (2023). [DOI: 10.31577/cai_2023_3_615](https://doi.org/10.31577/cai_2023_3_615).
- Bamberger e Fernández (2024). [DOI: 10.1007/978-3-031-65522-7_38](https://doi.org/10.1007/978-3-031-65522-7_38).
- Guo et al. (2025). [DOI: 10.1016/j.cose.2024.104211](https://doi.org/10.1016/j.cose.2024.104211).
- Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python*. [JMLR](https://jmlr.org/papers/v12/pedregosa11a.html).

Base original: [Amazon Access Samples — UCI](https://archive.ics.uci.edu/dataset/216/amazon+access+samples). Licença dos dados públicos: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
