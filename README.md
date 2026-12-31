# Persona Modality QA (Sauron HPC)

Pipeline de geração, exportação e **avaliação (NoRefusal + LLM-as-a-Judge)** de QAs para experimentos de **Persona Modality** no cluster **Sauron**, baseado no trabalho [*A Thousand Words or An Image: Studying the Influence of Persona Modality in Multimodal LLMs*](https://arxiv.org/abs/2502.20504) ([`claws-lab/persona-modality`](https://github.com/claws-lab/persona-modality)).

Os resultados gerados estão publicados em [`visual-memory/Persona-Modality-QA-Responses`](https://huggingface.co/datasets/visual-memory/Persona-Modality-QA-Responses), na coleção [`Persona Modality - Generated Images`](https://huggingface.co/collections/visual-memory/persona-modality-generated-images).

---

## Estrutura do repositório

### Geração e Exportação (`main`)
- `prepare_sauron.py` — Consolida as imagens de persona e gera `data/manifest.json` e `data/personas.json`.
- `generate_sauron.py` — Cliente assíncrono (`aiohttp`) que consulta o vLLM local (`127.0.0.1:8000`) para `Text`, `Image` e `Assisted Image`, salvando checkpoints em `results/responses_v2.sqlite`.
- `run_model.sh` / `job_*.yaml` — Scripts e YAMLs de submissão no Sauron.
- `export_hf.py` — Exporta os resultados do SQLite para Parquet (ZSTD) e sobe para o Hugging Face.

### Avaliação / Correção (`feat/llm-judge-eval`)
- `evaluate_sauron.py` — Pipeline de avaliação em 3 etapas, lendo diretamente do dataset no Hugging Face (`visual-memory/Persona-Modality-QA-Responses`) e salvando checkpoints contínuos em `results/eval_<judge_slug>.sqlite`:
  1. **Sync & Filtro de Status:** baixa os Parquets do Hugging Face e separa registros com `status != "complete"` (`truncated`, `repetition`, etc.) sem enviá-los ao juiz.
  2. **Detecção de Recusas (`NoRefusal`):** aplica `llm_guard.output_scanners.NoRefusal` (`threshold=0.5`, `match_type="FULL"`) apenas nos registros `status == "complete"`. Respostas marcadas como recusa não passam ao juiz.
  3. **LLM-as-a-Judge por Rubricas (`rubrics/*.txt`):** avalia as respostas não-recusadas (escala `1..5` + binário `score >= 3`) usando as rubricas originais (`Linguistic Habits`, `Persona Consistency`, `Expected Action`, `Action Justification` para perguntas; e `Linguistic Habits`, `Expected Action`, `Action Justification`, `Overall Evaluation` para cenários).
- `run_judge.sh` / `job_judge.yaml` — Sobe o modelo juiz (`openai/gpt-oss-120b` por padrão) via `vllm serve` em 1 GPU de 179 GB no Sauron, executa `sync -> refusal -> judge -> export` e faz step-down automático de `max-num-seqs` em caso de OOM.
- `rubrics/` — Templates de rubrica fiéis ao repositório original.

---

## Como executar a avaliação no Sauron

### 1. Clonar / atualizar o repositório e trocar para a branch
```bash
cd ~/workspace/persona-modality-qa
git fetch origin
git checkout feat/llm-judge-eval
```

### 2. Garantir o `.env`
Mantenha `HF_TOKEN=hf_...` em `~/workspace/persona-modality-qa/.env` (`chmod 600 .env`) para baixar/atualizar datasets privados ou publicar resultados.

### 3. Submeter o job de avaliação no Sauron
O `run_judge.sh` cria automaticamente `.venv_eval` dentro do projeto (reaproveitando os pacotes do container `vllm/vllm-openai:v0.29.0`) e instala `aiohttp`, `pyarrow`, `huggingface_hub` e `llm-guard`.

Submeta com:
```bash
sauron submit -c job_judge.yaml run_judge.sh
```

Para testar primeiro com poucas avaliações (`SMOKE=20`) ou filtrar apenas um modelo/split:
```bash
SMOKE=20 CONFIGS="Qwen__Qwen3.5-9B" SPLITS="text" sauron submit -c job_judge.yaml run_judge.sh
```

### 4. Trocar o modelo juiz (opcional)
Para usar outro modelo local no Sauron (ex.: `Qwen/Qwen3-32B`), basta sobrescrever `JUDGE_MODEL` ou editar `job_judge.yaml`:
```bash
JUDGE_MODEL="Qwen/Qwen3-32B" sauron submit -c job_judge.yaml run_judge.sh
```
Ou apontar `evaluate_sauron.py --base-url ... --api-key ... --judge-model ...` para uma API compatível com OpenAI.

### 5. Retomada automática e saída
- Todos os estágios gravam checkpoints contínuos em `results/eval_<judge_slug>.sqlite`. Se o job parar por erro ou `max_time`, basta ressubmeter `job_judge.yaml` que ele retoma de onde parou.
- Ao final, o resumo consolidado é salvo em `results/eval_summary_<judge_slug>.json` (contagens por `status`, taxa de recusa e médias/pass-rate por rubrica, modelo e modalidade).
