# Reprodução do ambiente e dos experimentos

Este documento descreve como preparar o ambiente e executar a aplicação de restauração regional de documentos.

## 1. Preparação do ambiente

Recomenda-se utilizar Python 3.11 de 64 bits. A criação de um ambiente virtual evita conflitos com bibliotecas já instaladas no sistema.

```bash
python -m venv .venv
```

Ativação:

- Windows PowerShell: `.venv\\Scripts\\Activate.ps1`
- Linux: `source .venv/bin/activate`

Instalação:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 2. Organização dos arquivos

Mantenha os arquivos abaixo na mesma pasta:

```text
repositorio_ocr_regional/
├── README.md
├── REPRODUCAO.md
├── requirements.txt
├── restauracao_regional_ocr.py
├── modeloPOC.keras
├── modelo_detector_degradacoes.keras
└── modelo_seletor_tratamento.keras
```

## 3. Execução da aplicação

Na pasta do projeto, com o ambiente virtual ativado:

```bash
streamlit run restauracao_regional_ocr.py
```

A aplicação será disponibilizada no endereço local informado pelo Streamlit.

## 4. Geração do dataset

A aplicação contém uma aba para geração de dataset. O fluxo previsto na interface é:

1. Enviar os documentos-base aceitos pela aplicação.
2. Enviar os arquivos de referência/ground truth correspondentes, quando disponíveis e solicitados pela interface.
3. Configurar a quantidade de variantes degradadas, a intensidade e a semente aleatória.
4. Executar a geração e salvar o conjunto produzido.

O dataset persistido pela aplicação utiliza o nome `dataset_sintetico_treino.zip` e é gravado na pasta do código. O arquivo contém os dados gerados e metadados necessários ao carregamento pelo próprio aplicativo.

A geração deve ser repetida somente quando se desejar criar um novo conjunto ou quando houver alteração no procedimento de degradação. Guarde uma cópia do dataset utilizado em cada experimento para permitir a rastreabilidade.

## 5. Treinamento e avaliação

A aba de treinamento utiliza o dataset persistido para preparar os dados, treinar os modelos e registrar informações da execução. A aplicação utiliza os seguintes arquivos de modelo:

- `modeloPOC.keras`: restauração;
- `modelo_detector_degradacoes.keras`: detecção de degradações;
- `modelo_seletor_tratamento.keras`: seleção do tratamento.

A interface também oferece um fluxo de execução dos testes sem repetir o treinamento, desde que o dataset persistido e os três modelos necessários estejam presentes e sejam compatíveis entre si.

Para reproduzir uma avaliação, mantenha juntos o dataset, os modelos resultantes e os arquivos de resumo/metadados produzidos pela execução. Registre também a versão do código e das dependências utilizadas.

## 6. Processamento de um documento

Na aba de restauração, envie uma imagem ou PDF pela interface e execute o processamento. Quando disponível, pode ser informada uma transcrição de referência para calcular métricas de reconhecimento, como CER e WER.

Os resultados dependem da qualidade do documento, da resolução, dos modelos carregados e da disponibilidade dos componentes de OCR. A comparação deve preservar o documento original e tratar as imagens processadas como versões derivadas.

## 7. Verificação básica

Antes de iniciar um experimento:

- confirme que os três arquivos `.keras` estão na pasta do código;
- confirme que o dataset utilizado está disponível quando a operação exigir treinamento ou avaliação;
- confirme que os arquivos-base e seus *ground truths* correspondem entre si;
- mantenha a mesma divisão treino/teste e a mesma semente ao comparar configurações;
- registre mensagens de erro e consulte `debug_poc_ocr.log` quando houver falha.
