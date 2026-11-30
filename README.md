# Restauração regional de documentos para OCR

Aplicação experimental desenvolvida como prova de conceito para análise e restauração de documentos digitalizados com degradações. A interface é construída com Streamlit e reúne funcionalidades de geração de dados sintéticos, treinamento/avaliação de modelos e processamento de documentos enviados pelo usuário.

## Conteúdo desta pasta

- `restauracao_regional_ocr.py`: código principal da aplicação.
- `modeloPOC.keras`: modelo CNN de restauração.
- `modelo_detector_degradacoes.keras`: modelo de detecção de degradações.
- `modelo_seletor_tratamento.keras`: modelo seletor de tratamento.
- `requirements.txt`: dependências Python.
- `REPRODUCAO.md`: instruções de instalação, execução e reprodução dos experimentos.

Os arquivos de imagens-base e o dataset não estão incluídos nesta versão do repositório. Eles poderão ser adicionados posteriormente.

## Requisitos

- Python 3.11, 64 bits (ambiente recomendado).
- Sistema operacional Windows ou Linux.
- Memória RAM suficiente para carregar imagens e modelos. O consumo varia conforme a resolução e a quantidade de documentos processados.
- Conexão com a internet na primeira instalação das dependências e, quando aplicável, na primeira inicialização dos componentes que baixam pesos auxiliares.

## Instalação rápida

No terminal, dentro desta pasta:

```bash
python -m venv .venv
```

Ative o ambiente virtual:

**Windows (PowerShell):**
```powershell
.venv\Scripts\Activate.ps1
```

**Linux:**
```bash
source .venv/bin/activate
```

Instale as dependências:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Inicie a aplicação:

```bash
streamlit run restauracao_regional_ocr.py
```

O Streamlit exibirá no terminal o endereço local para abrir a interface no navegador.

## Observações importantes

- Os três arquivos `.keras` devem permanecer na mesma pasta do arquivo Python, pois a aplicação procura os modelos nesse diretório.
- A aplicação cria arquivos auxiliares e resultados na pasta de execução, incluindo o dataset persistido `dataset_sintetico_treino.zip` e o log `debug_poc_ocr.log`.

Consulte `REPRODUCAO.md` para o procedimento detalhado.
