# Persona Modality QA (Sauron HPC)

Pipeline de geração e exportação de QAs para experimentos de **Persona Modality** no cluster **Sauron**, baseado no trabalho [*A Thousand Words or An Image: Studying the Influence of Persona Modality in Multimodal LLMs*](https://arxiv.org/abs/2502.20504) ([`claws-lab/persona-modality`](https://github.com/claws-lab/persona-modality)).

Os resultados gerados são publicados em [`visual-memory/Persona-Modality-QA-Responses`](https://huggingface.co/datasets/visual-memory/Persona-Modality-QA-Responses), na coleção [`Persona Modality - Generated Images`](https://huggingface.co/collections/visual-memory/persona-modality-generated-images).

---

## Estrutura do repositório

- `prepare_sauron.py` — Consolida as imagens de persona (Parquets `qwen21`/`flux` + imagens `ernie`) e gera `data/manifest.json` e `data/personas.json`.
- `generate_sauron.py` — Cliente assíncrono (`aiohttp`) que consulta o servidor vLLM local (`127.0.0.1:8000`) para as modalidades `Text`, `Image` e `Assisted Image` (60 perguntas/cenários por persona), salvando checkpoints em `results/responses_v2.sqlite` (SQLite WAL) e relatórios `summary_*.json` / `errors_*.json`.
- `run_model.sh` — Script de execução do job no Sauron: inicia `vllm serve`, aguarda `/health`, executa `generate_sauron.py` com step-down automático de `max-num-seqs` (`512 -> 1`) em caso de OOM e limpa o cache do modelo quando todas as modalidades terminam.
- `job_*.yaml` — Descritores de job do Sauron (`job_gemma12b.yaml`, `job_gemma26b.yaml`, `job_gemma31b.yaml`, `job_qwen35.yaml`, `job_qwen38.yaml`).
- `export_hf.py` — Exporta os resultados do SQLite (em modo somente leitura) para Parquet comprimido (ZSTD) particionado por modelo/modalidade e faz o upload para o Hugging Face + vinculação à coleção.
- `upstream/src/datasets/misc/` — `questions.json` e `scenarios.json` originais do artigo (60 itens no total).

---

## Pré-requisitos e dependências

### 1. Clonar no Sauron em `~/workspace`
```bash
cd ~/workspace
git clone https://github.com/brunomcalura/persona-modality-qa.git
cd persona-modality-qa
```

### 2. Dependências Python (sessão de login / scripts auxiliares)
Não é necessário construir container próprio: os jobs de inferência usam diretamente a imagem `vllm/vllm-openai:v0.29.0` no Sauron (que já inclui `vllm`, `torch`, `aiohttp` etc.).

Para rodar `prepare_sauron.py` e `export_hf.py` na sessão de login, use [`uv`](https://docs.astral.sh/uv/) (já instalado no Sauron em `/usr/local/bin/uv`):
```bash
uv run --with pyarrow --with huggingface_hub python3 export_hf.py --help
```
Ou crie um ambiente local com:
```bash
uv venv .venv
source .venv/bin/activate
uv pip install aiohttp pyarrow huggingface_hub
```

### 3. Configurar segredos (`.env`)
Crie o arquivo `.env` na raiz do projeto (`~/workspace/persona-modality-qa/.env`, com `chmod 600 .env`) contendo o token do Hugging Face com permissão de escrita em `visual-memory`:
```bash
HF_TOKEN=hf_seu_token_aqui
```
*(Nunca versione o `.env`.)*

---

## Como executar no Sauron

### 1. Preparar os dados (`data/manifest.json` e `data/personas.json`)
Coloque os Parquets das imagens em `data/parquets/{qwen21,flux}/<variant>/` (e garanta que as imagens do ERNIE estejam no caminho configurado em `prepare_sauron.py`) e rode:
```bash
uv run --with pyarrow python3 prepare_sauron.py --limit 200
```

### 2. Submeter os jobs de geração de QAs
Sempre submeta via `sauron submit -c` (a imagem vLLM exige `-c` e a sessão de login não possui GPU):
```bash
sauron submit -c job_gemma12b.yaml run_model.sh
sauron submit -c job_gemma26b.yaml run_model.sh
sauron submit -c job_gemma31b.yaml run_model.sh
sauron submit -c job_qwen35.yaml run_model.sh
sauron submit -c job_qwen38.yaml run_model.sh
```
Para testar antes com poucas tarefas (`SMOKE=10`):
```bash
SMOKE=10 sauron submit -c job_gemma12b.yaml run_model.sh
```
Acompanhe fila, status e logs com:
```bash
sauron list
sauron queue
sauron logs <SEQ> -f
```
> **Retomada automática:** todos os resultados são gravados continuamente em `results/responses_v2.sqlite`. Se um job for interrompido ou atingir `max_time`, basta ressubmeter o mesmo YAML que ele pula os `task_id` já concluídos (`status='complete'`).

### 3. Exportar e subir para o Hugging Face
Após a conclusão de cada modelo (quando `results/summary_<slug>.json` for gerado):
```bash
uv run --with pyarrow --with huggingface_hub python3 export_hf.py
```
Opções úteis:
- `--export-only`: gera apenas os Parquets em `hf_export/`.
- `--upload-only`: envia `hf_export/` para `visual-memory/Persona-Modality-QA-Responses` e vincula à coleção.
- `--models google/gemma-4-31B-it`: exporta apenas modelos específicos.
