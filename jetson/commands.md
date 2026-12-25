# Jetson Orin Nano: build and measurement commands

Device: Jetson Orin Nano 8GB, power mode MAXN_SUPER, JetPack 6.2 (L4T R36.5), CUDA 12.6.
Engine: [TheTom/llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant) (llama.cpp fork with turbo2-6 KV cache types).

## Build (CUDA, sm_87)

```bash
export PATH=/usr/local/cuda/bin:$PATH
git clone https://github.com/TheTom/llama-cpp-turboquant.git
cd llama-cpp-turboquant
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4 --target llama-perplexity llama-bench
```

## Models and data

```bash
wget https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-fp16.gguf
wget https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-f16.gguf
bash llama-cpp-turboquant/scripts/get-wikitext-2.sh
```

## Perplexity (WikiText-2, 2048 tokens x 30 chunks)

```bash
export TURBO_AUTO_ASYMMETRIC=0
for kv in "f16 f16" "turbo4 turbo4" "q8_0 turbo4" "q4_0 q4_0" "q8_0 q4_0" "q8_0 turbo3"; do set -- $kv
  ./build/bin/llama-perplexity -m qwen2.5-1.5b-instruct-fp16.gguf -f wikitext-2-raw/wiki.test.raw \
    -c 2048 --chunks 30 -ngl 99 -fa on -ctk $1 -ctv $2 > ppl_$1_$2.log 2>&1
done
```

## KV memory and decode speed

```bash
export TURBO_AUTO_ASYMMETRIC=0
CONFIGS="f16:f16 q8_0:q8_0 q4_0:q4_0 q8_0:turbo3 q8_0:turbo4 turbo4:turbo4"
for kv in $CONFIGS; do K=${kv%:*}; V=${kv#*:}
  for C in 8192 32768 65536 131072; do
    ./build/bin/llama-perplexity -m $M -f $F -c $C --chunks 1 -ngl 99 -fa on -ctk $K -ctv $V -lv 4 > mem_${K}_${V}_c${C}.log 2>&1
  done
  ./build/bin/llama-bench -m $M -ngl 99 -fa 1 -ctk $K -ctv $V -p 0 -n 64 -d 0,4096,16384,32768 -r 2 -o md > bench_${K}_${V}.md
done
```

## CPU fallback check

```bash
./build/bin/llama-perplexity -m $M -f $F -c 2048 --chunks 2 -ngl 99 -fa on -ctk q8_0 -ctv q4_0 -lv 4 2>&1 | grep -E "graph splits|seconds per pass"
```

`TURBO_AUTO_ASYMMETRIC=0` disables the fork's automatic K/V type selection so the measured configuration is the one requested.
llama.cpp perplexity scores only the second half of each chunk, so its values are not comparable with the Hugging Face numbers in `notebooks/`.
