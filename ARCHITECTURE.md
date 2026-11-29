# Architecture — `llama.cpp` (Fork `sjseo298/llama.cpp`)

> Technical architecture reference for `llama.cpp` as used and maintained in the `llamacppselector` Apple Silicon ecosystem.
> Upstream repository: [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp). Fork repository: [`sjseo298/llama.cpp`](https://github.com/sjseo298/llama.cpp).

---

## 1. System Overview

`llama.cpp` is a C/C++ inference engine for LLM, VLM, embedding, and reranking models in **GGUF** format, built on top of the **`ggml`** tensor library. On macOS Apple Silicon, it runs GPU compute via the **Metal** backend (`GGML_METAL=ON`) paired with **Apple Accelerate BLAS** (`GGML_BLAS=ON`, `GGML_BLAS_VENDOR=Apple`) and native CPU SIMD (`GGML_NATIVE=ON`).

```
┌──────────────────────────────────────────────────────────────────────┐
│  Tools & Frontends (tools/, examples/)                               │
│    llama-server (HTTP OpenAI/Anthropic/slots/props/metrics/LoRA)     │
│    llama-cli · llama-bench · llama-fit-params · llama-quantize       │
│    llama-mtmd-cli · llama-gguf-split · llama-perplexity              │
├──────────────────────────────────────────────────────────────────────┤
│  Common Layer (common/)                                              │
│    arg parsing · sampling · chat templates (common/jinja) · PEG      │
│    speculative decoding / MTP · JSON schema grammar · logging        │
├──────────────────────────────────────────────────────────────────────┤
│  Core Inference Library (include/llama.h, src/)                      │
│    llama_model · llama_context · llama_memory (KV/recurrent/hybrid)  │
│    model graph builders (src/models/) · LoRA adapters · vocab/BPE    │
├──────────────────────────────────────────────────────────────────────┤
│  Multimodal Projection (tools/mtmd/)                                 │
│    vision & audio encoders (mmproj GGUF) · image/audio tokenization  │
├──────────────────────────────────────────────────────────────────────┤
│  Tensor & Hardware Backend (ggml/)                                   │
│    ggml-metal (Apple Silicon GPU, Flash Attention, quantized matmul) │
│    ggml-blas (Apple Accelerate) · ggml-cpu (NEON/AMX) · ggml-rpc     │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 2. Directory Map

| Path | Responsibility |
|---|---|
| `ggml/` | Tensor graph engine, quantization formats (`Q2_K`..`Q8_0`, `IQ*`, `TQ*`), and hardware backends (`ggml-metal`, `ggml-blas`, `ggml-cpu`). |
| `include/` | Public C API headers (`llama.h`, `llama-cpp.h`). |
| `src/` | Core model loader, GGUF reader, KV/SSM/hybrid memory managers, graph builder, sampling, vocabulary, and per-architecture implementations in `src/models/`. |
| `common/` | Shared utilities for tools: CLI flags (`arg.cpp`), chat templates and native Jinja engine (`common/jinja/`), PEG output parsing, sampling chains, speculative decoding, and HTTP/JSON helpers. |
| `tools/server/` | `llama-server`: OpenAI-compatible HTTP/SSE server, multi-slot batching, `/props`, `/slots`, `/metrics`, `/health`, `/lora-adapters`, and prompt caching (`--cache-ram`). |
| `tools/mtmd/` | Multimodal (`mmproj`) vision/audio projection library and CLI. |
| `tools/fit-params/` | `llama-fit-params`: fast Metal/Host memory graph estimator (used by `llamacppselector`'s `MetalComputeGraphProbe`). |
| `tools/llama-bench/` | `llama-bench`: prefill/decode throughput benchmarking binary. |
| `convert_hf_to_gguf.py`, `convert_lora_to_gguf.py`, `gguf-py/` | Python conversion scripts and GGUF inspection/writing library. |
| `build/bin/` | Compiled Release binaries consumed directly by `llamacppselector`. |

---

## 3. Build & Runtime Contracts with `llamacppselector`

`llamacppselector` (`GGUFProvider`, `MetalComputeGraphProbe`, `SmartProxyServer`, `LoraManager`, `BenchmarkRunner`) relies on these binaries and contracts from `build/bin/`:

- **Required CMake flags (Apple Silicon Release)**:
  ```sh
  cmake -B build -DGGML_METAL=ON -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=Apple -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
  cmake --build build --config Release -j$(sysctl -n hw.ncpu)
  ```
- **Binaries consumed**:
  - `build/bin/llama-server`: OpenAI API, `--slots`, `/props`, `/slots`, `/slots/N?action=save|restore`, `/lora-adapters`, `-fa on`, `-ctk`/`-ctv` (including symmetric `q8_0`, `q5_1`, `q5_0`, `q4_0` Metal Flash Attention), `--mmproj`, `--spec-type draft-mtp`, `--cache-ram`, `-ngl`.
  - `build/bin/llama-cli`: interactive CLI & smoke test (`--version`).
  - `build/bin/llama-fit-params`: dry-run memory graph probing (`-fa on`, `-ctk`, `-ctv`, `-ngl`, `-fitp on`).
  - `build/bin/llama-bench`: automated prefill/decode benchmarking.
  - `convert_lora_to_gguf.py`: PEFT-to-GGUF LoRA adapter conversion.

---

## 4. Fork Extensions Status

- **Current fork delta vs `upstream/master`**: `0` custom code commits (clean tracking fork; any future fork patches must be documented in this section and in `AGENTS.md`).
- **Metal Flash Attention invariant**: `ggml-metal` requires symmetric `K.type == V.type` for `GGML_OP_FLASH_ATTN_EXT` and supports `q8_0`, `q5_1`, `q5_0`, `q4_0` natively on Metal. Any future fork patch must preserve Metal Flash Attention, MTP (`draft-mtp`), and `llama-fit-params` output format compatibility.
