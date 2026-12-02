# Guesstimation Tree Prototype

Prototype for the bachelor thesis *Thinking in Trees: Designing and Evaluating an LLM-Based Interaction Concept for Human Guesstimation*.

The prototype asks a large language model to answer a guesstimation question as a decomposition tree in JSON. It computes the estimate from the tree, runs the model many times on the same question, groups the runs into summary trees, and lets a user change any assumption and see the effect on the estimate immediately.

## Files

| File | Content |
|---|---|
| `app.py` | Streamlit interface: batches of runs, statistics, summary trees, leaf adjustment, user study log |
| `tree_logic.py` | Prompts, model calls, JSON parsing and repair, tree computation, outlier filter |
| `requirements.txt` | Python packages |

## Models

| Model | Access | Prompt |
|---|---|---|
| Claude Haiku 4.5 (`claude-haiku-4-5`) | Anthropic API | base prompt |
| Llama 3.3 70B (`llama3.3:70b`) | Ollama | base prompt |
| DeepSeek-R1 70B (`deepseek-r1:70b`) | Ollama | adapted |
| Mistral Large 123B (`mistral-large:123b`) | Ollama | adapted |
| Qwen2 72B (`qwen2:72b`) | Ollama | adapted |

The prompts are defined in `tree_logic.py`.

## Setup

Requires Python 3.10 or newer.

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Create a file `.env` in the project folder with your Anthropic API key:

```
ANTHROPIC_API_KEY=your-key-here
```

The key is needed for Claude Haiku 4.5 and also for grouping the runs into summary trees (Claude Haiku 4.5 and Claude Sonnet 4.5), so it is required for every model.


### Open-weight models (optional)

The open-weight models are served by [Ollama](https://ollama.com). For the thesis, they ran on GPU nodes of the Lichtenberg cluster at TU Darmstadt and were reached through an SSH tunnel. Any Ollama server with the models above works. If it runs on another computer, set its address before starting the app:

```bash
export OLLAMA_HOST=http://your-server:11434   # address of your Ollama server
```

## Run

```bash
streamlit run app.py
```

Choose a model and the number of runs in the sidebar, enter a question, and press **Run**.

## User study log

Every question and every change is written to `study_logs/<participant ID>.json`, and each finished run to `study_logs/<participant ID>_runs.jsonl`. These files are not part of this repository.