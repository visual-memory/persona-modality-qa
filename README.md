# Persona Modality QA (Sauron HPC)

Pipeline completo de geração, exportação e **avaliação (NoRefusal + LLM-as-a-Judge)** de QAs para experimentos de **Persona Modality** no cluster **Sauron**, baseado no trabalho [*A Thousand Words or An Image: Studying the Influence of Persona Modality in Multimodal LLMs*](https://arxiv.org/abs/2502.20504) ([`claws-lab/persona-modality`](https://github.com/claws-lab/persona-modality)).

Os resultados gerados são publicados em [`visual-memory/Persona-Modality-QA-Responses`](https://huggingface.co/datasets/visual-memory/Persona-Modality-QA-Responses), na coleção [`Persona Modality - Generated Images`](https://huggingface.co/collections/visual-memory/persona-modality-generated-images).

---

## Estrutura do repositório

### 1. Geração e Exportação de QAs
- `prepare_sauron.py` — Consolida as imagens de persona (Parquets `qwen21`/`flux` + imagens `ernie`) e gera `data/manifest.json` e `data/personas.json`.
- `generate_sauron.py` — Cliente assíncrono (`aiohttp`) que consulta o servidor vLLM local (`127.0.0.1:8000`) para as modalidades `Text`, `Image` e `Assisted Image` (60 perguntas/cenários por persona), salvando checkpoints em `results/responses_v2.sqlite` (SQLite WAL) e relatórios `summary_*.json` / `errors_*.json`.
- `run_model.sh` — Script de execução de geração no Sauron: inicia `vllm serve`, aguarda `/health`, executa `generate_sauron.py` com step-down automático de `max-num-seqs` (`512 -> 1`) em caso de OOM e limpa o cache do modelo quando todas as modalidades terminam.
- `job_*.yaml` — Descritores de job do Sauron para os modelos avaliados (`job_gemma12b.yaml`, `job_gemma26b.yaml`, `job_gemma31b.yaml`, `job_qwen35.yaml`, `job_qwen38.yaml`).
- `export_hf.py` — Exporta os resultados do SQLite (em modo somente leitura) para Parquet comprimido (ZSTD) particionado por modelo/modalidade e faz o upload para o Hugging Face + vinculação à coleção.
- `upstream/src/datasets/misc/` — `questions.json` e `scenarios.json` originais do artigo (60 itens no total).

### 2. Avaliação / Correção das QAs (`NoRefusal` + `LLM-as-a-Judge`)
- `evaluate_sauron.py` — Pipeline de avaliação em 3 etapas, lendo diretamente do dataset no Hugging Face (`visual-memory/Persona-Modality-QA-Responses`) e salvando checkpoints contínuos em `results/eval_<judge_slug>.sqlite`:
  1. **Sync & Filtro de Status:** baixa os Parquets do Hugging Face e separa registros com `status != "complete"` (`truncated`, `repetition`, etc.) sem enviá-los ao juiz.
  2. **Detecção de Recusas (`NoRefusal`):** aplica `llm_guard.output_scanners.NoRefusal` (`threshold=0.5`, `match_type="FULL"`) apenas nos registros `status == "complete"`. Respostas marcadas como recusa não passam ao juiz.
  3. **LLM-as-a-Judge por Rubricas (`rubrics/*.txt`):** avalia as respostas não-recusadas (escala `1..5`, extraída via `Therefore, the final score is ...`, + binário `score >= 3`) usando as rubricas originais (`Linguistic Habits`, `Persona Consistency`, `Expected Action`, `Action Justification` para perguntas; e `Linguistic Habits`, `Expected Action`, `Action Justification`, `Overall Evaluation` para cenários).
- `run_judge.sh` / `job_judge.yaml` — Sobe o modelo juiz (`openai/gpt-oss-120b` por padrão) via `vllm serve` em 1 GPU de 179 GB no Sauron, executa `sync -> refusal -> judge -> export` e faz step-down automático de `max-num-seqs` em caso de OOM.
- `rubrics/` — Templates de rubrica fiéis ao repositório original.

---

## Pré-requisitos e dependências

### 1. Clonar no Sauron em `~/workspace`
```bash
cd ~/workspace
git clone https://github.com/brunomcalura/persona-modality-qa.git
cd persona-modality-qa
```
*(Para trabalhar na branch de avaliação antes do merge, use `git checkout feat/llm-judge-eval`.)*

### 2. Dependências Python e containers
Não é necessário construir container próprio: os jobs no Sauron usam diretamente a imagem `vllm/vllm-openai:v0.29.0` (que já inclui `vllm`, `torch`, `aiohttp` etc.).

Para scripts auxiliares na sessão de login (`prepare_sauron.py`, `export_hf.py`), use [`uv`](https://docs.astral.sh/uv/) (já instalado no Sauron em `/usr/local/bin/uv`):
```bash
uv run --with pyarrow --with huggingface_hub python3 export_hf.py --help
```
Ou crie um ambiente local com:
```bash
uv venv .venv
source .venv/bin/activate
uv pip install aiohttp pyarrow huggingface_hub llm-guard
```
*(Nos jobs de avaliação, `run_judge.sh` cria e gerencia `.venv_eval` automaticamente dentro do projeto.)*

### 3. Configurar segredos (`.env`)
Crie o arquivo `.env` na raiz do projeto (`~/workspace/persona-modality-qa/.env`, com `chmod 600 .env`) contendo o token do Hugging Face com permissão de escrita em `visual-memory` (usado para publicar QAs no `export_hf.py` e baixar/autenticar datasets no `evaluate_sauron.py`):
```bash
HF_TOKEN=hf_seu_token_aqui
```
*(Se futuramente usar uma API externa para o juiz, adicione também `JUDGE_API_KEY=...` no `.env`. Nunca versione o `.env`.)*

---

## Parte 1 — Geração e Upload de QAs no Sauron

### 1.1 Preparar os dados (`data/manifest.json` e `data/personas.json`)
Coloque os Parquets das imagens em `data/parquets/{qwen21,flux}/<variant>/` (e garanta que as imagens do ERNIE estejam no caminho configurado em `prepare_sauron.py`) e rode:
```bash
uv run --with pyarrow python3 prepare_sauron.py --limit 200
```

### 1.2 Submeter os jobs de geração de QAs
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

### 1.3 Exportar e subir para o Hugging Face
Após a conclusão de cada modelo (quando `results/summary_<slug>.json` for gerado):
```bash
uv run --with pyarrow --with huggingface_hub python3 export_hf.py
```
Opções úteis:
- `--export-only`: gera apenas os Parquets em `hf_export/`.
- `--upload-only`: envia `hf_export/` para `visual-memory/Persona-Modality-QA-Responses` e vincula à coleção.
- `--models google/gemma-4-31B-it`: exporta apenas modelos específicos.

---

## Parte 2 — Avaliação / Correção das QAs no Sauron (`NoRefusal` + `LLM-as-a-Judge`)

Esta etapa puxa as respostas diretamente de `visual-memory/Persona-Modality-QA-Responses` no Hugging Face (não depende do `responses_v2.sqlite` local).

### 2.1 Submeter o job de avaliação
```bash
sauron submit -c job_judge.yaml run_judge.sh
```
Para testar antes com poucas avaliações (`SMOKE=20`) ou filtrar apenas um modelo/split do dataset no Hugging Face:
```bash
SMOKE=20 CONFIGS="Qwen__Qwen3.5-9B" SPLITS="text" sauron submit -c job_judge.yaml run_judge.sh
```

### 2.2 Trocar o modelo juiz (opcional)
Por padrão, `job_judge.yaml` usa `openai/gpt-oss-120b` localmente via `vllm serve` em 1 GPU de 179 GB. Para trocar o modelo local (ex.: `Qwen/Qwen3-32B`), sobrescreva `JUDGE_MODEL` ou edite `job_judge.yaml`:
```bash
JUDGE_MODEL="Qwen/Qwen3-32B" sauron submit -c job_judge.yaml run_judge.sh
```
Ou aponte `evaluate_sauron.py --base-url ... --api-key ... --judge-model ...` para uma API compatível com OpenAI.

### 2.3 Retomada automática e saída
- Todos os estágios gravam checkpoints contínuos em `results/eval_<judge_slug>.sqlite` (tabelas `qa_items`, `refusals` e `rubric_scores`).
- Se o job parar por erro ou `max_time`, basta ressubmeter `job_judge.yaml` que ele retoma de onde parou sem reavaliar pares já concluídos.
- Ao final, o resumo consolidado é salvo em `results/eval_summary_<judge_slug>.json` (contagens por `status`, taxa de recusa e médias/pass-rate por rubrica, modelo e modalidade).
