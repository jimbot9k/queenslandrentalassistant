uvx --from huggingface_hub hf download unsloth/Qwen3.5-9B-GGUF \
  --include "*UD-Q4_K_XL*.gguf" --local-dir gen

uvx --from huggingface_hub hf download Qwen/Qwen3-Embedding-0.6B-GGUF \
  --include "*Q8_0*.gguf" --local-dir embed

uvx --from huggingface_hub hf download ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF \
  --include "*.gguf" --local-dir rerank