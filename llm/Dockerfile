# Lab 6: the LLM server as one container (Ollama), with the model baked in, so a cold start does not download it.
# This is the image for the cloud-size run in Part 2 (2 vCPU, 4 GiB): qwen2.5:3b fits, serving 2 requests at a time.
#   docker build -f llm/Dockerfile -t ai381-llm:local llm
#   docker run -d --name ai381-llm --cpus 2 --memory 4g -p 8003:11434 ai381-llm:local
# On an NVIDIA GPU add --gpus all (and you may build a bigger model: --build-arg MODEL=qwen3:4b-instruct).
FROM ollama/ollama:0.40.21
ARG MODEL=qwen2.5:3b
ENV LLM_MODEL=${MODEL} OLLAMA_HOST=0.0.0.0:11434 OLLAMA_KEEP_ALIVE=-1 OLLAMA_NUM_PARALLEL=2 OLLAMA_CONTEXT_LENGTH=4096
RUN ollama serve & pid=$!; sleep 5; ollama pull "$MODEL"; kill $pid
EXPOSE 11434
