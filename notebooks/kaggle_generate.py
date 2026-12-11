# Kaggle / Colab generation script. Copy each "# %%" block into a notebook cell.
# GPU needed (T4 16GB works with load_in_4bit: true). Internet must be ON to download the model.

# %% 1. install the project (upload the tsqlrel folder as a Kaggle Dataset or `git clone` your repo)
# !pip install -q -e /kaggle/input/tsqlrel[llm]      # adjust the path
# !pip install -q bitsandbytes                        # only if load_in_4bit

# %% 2. self-test: the printed SQL must answer the 3 questions. Copy the printed revision hash into the config.
# !tsqlrel selftest --model Qwen/Qwen2.5-Coder-7B-Instruct

# %% 3. generate (resumable). Upload ONLY prompts (runs/<run>/prompts/*.jsonl) -- never labels.jsonl.
# !tsqlrel generate --config configs/spider_dev_qwen7b.yaml --sets clean --limit 50     # smoke test first
# !tsqlrel generate --config configs/spider_dev_qwen7b.yaml                              # full run, rerun after a timeout

# %% 4. download runs/<run>/generations/<model_tag>/ and continue on your own machine (build-table, analyze)
