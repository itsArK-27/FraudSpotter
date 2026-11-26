# Available Groq Models

Fetched from `https://api.groq.com/openai/v1/models` on 2026-11-25.

## Summary

| Model ID | Name | Owned By | Input Modalities | Output Modalities | Context Window | Max Completion Tokens | Supported Features |
| --- | --- | --- | --- | --- | ---: | ---: | --- |
| `openai/gpt-oss-120b` | GPT OSS 120B | OpenAI | text | text | 131,072 | 65,536 | `tools`, `json_mode`, `structured_outputs`, `reasoning` |
| `openai/gpt-oss-20b` | GPT OSS 20B | OpenAI | text | text | 131,072 | 65,536 | `tools`, `json_mode`, `structured_outputs`, `reasoning` |
| `openai/gpt-oss-safeguard-20b` | Safety GPT OSS 20B | OpenAI | text | text | 131,072 | 65,536 | `tools`, `json_mode`, `structured_outputs`, `reasoning` |
| `qwen/qwen3.8-27b` | Qwen/Qwen3.8-27B | Alibaba Cloud | text, image | text | 131,072 | 16,384 | `tools`, `json_mode`, `reasoning` |
| `allam-2-7b` | ALLaM-2-7b | SDAIA | text | text | 4,096 | 4,096 | `json_mode` |
| `meta-llama/llama-prompt-guard-2-86m` | Prompt Guard 2 86M | Meta | text | text | 512 | 512 | `json_mode` |
| `meta-llama/llama-prompt-guard-2-22m` | Llama Prompt Guard 2 22M | Meta | text | text | 512 | 512 | — |
| `whisper-large-v3` | Whisper | OpenAI | audio | transcription | 448 | 448 | — |
| `whisper-large-v3-turbo` | Whisper Large V3 Turbo | OpenAI | audio | transcription | 448 | 448 | — |
| `canopylabs/orpheus-v1-english` | Canopy Labs Orpheus V1 English | Canopy Labs | text | speech | 4,000 | 50,000 | — |
| `canopylabs/orpheus-arabic-saudi` | Canopy Labs Orpheus Arabic Saudi | Canopy Labs | text | speech | 4,000 | 50,000 | — |

---

## Pricing & Sampling Details

| Model ID | Prompt ($/token) | Completion ($/token) | Cache Read ($/token) | Supported Sampling Parameters |
| --- | --- | --- | --- | --- |
| `openai/gpt-oss-120b` | `0.00000015` | `0.0000006` | `0.000000075` | `temperature`, `top_p`, `stop`, `seed`, `max_tokens` |
| `openai/gpt-oss-20b` | `0.000000075` | `0.0000003` | `0.0000000375` | `temperature`, `top_p`, `stop`, `seed`, `max_tokens` |
| `openai/gpt-oss-safeguard-20b` | `0.000000075` | `0.0000003` | `0.0000000375` | `temperature`, `top_p`, `stop`, `seed`, `max_tokens` |
| `qwen/qwen3.8-27b` | `0.0000008` | `0.000004` | `0.0000004` | `temperature`, `top_p`, `stop`, `seed`, `max_tokens` |
| `allam-2-7b` | — | — | — | `temperature`, `top_p`, `stop`, `seed`, `max_tokens` |
| `meta-llama/llama-prompt-guard-2-86m` | `0.00000004` | `0.00000004` | `0.00000002` | `temperature`, `top_p`, `stop`, `seed`, `max_tokens` |
| `meta-llama/llama-prompt-guard-2-22m` | `0.00000003` | `0.00000003` | `0.000000015` | `temperature`, `top_p`, `stop`, `seed`, `max_tokens` |
| `whisper-large-v3` | — | — | — | — |
| `whisper-large-v3-turbo` | — | — | — | — |
| `canopylabs/orpheus-v1-english` | `0.000022` | — | `0.000011` | — |
| `canopylabs/orpheus-arabic-saudi` | `0.00004` | — | `0.00002` | — |

---

## Raw API Response

```json
{
  "object": "list",
  "data": [
    {
      "model_card": "https://openai.com/index/gpt-oss-model-card",
      "id": "openai/gpt-oss-120b",
      "object": "model",
      "created": 1754408224,
      "owned_by": "OpenAI",
      "active": true,
      "context_window": 131072,
      "public_apps": null,
      "max_completion_tokens": 65536,
      "hugging_face_id": "openai/gpt-oss-120b",
      "name": "GPT OSS 120B",
      "input_modalities": ["text"],
      "output_modalities": ["text"],
      "context_length": 131072,
      "max_output_length": 65536,
      "pricing": {
        "prompt": "0.00000015",
        "completion": "0.0000006",
        "image": "0",
        "request": "0",
        "input_cache_read": "0.000000075"
      },
      "supported_sampling_parameters": ["temperature", "top_p", "stop", "seed", "max_tokens"],
      "supported_features": ["tools", "json_mode", "structured_outputs", "reasoning"]
    },
    {
      "model_card": "https://huggingface.co/openai/whisper-large-v3",
      "id": "whisper-large-v3",
      "object": "model",
      "created": 1693721698,
      "owned_by": "OpenAI",
      "active": true,
      "context_window": 448,
      "public_apps": null,
      "max_completion_tokens": 448,
      "hugging_face_id": "openai/whisper-large-v3",
      "name": "Whisper",
      "input_modalities": ["audio"],
      "output_modalities": ["transcription"],
      "context_length": 448,
      "max_output_length": 448
    },
    {
      "model_card": "https://openai.com/index/gpt-oss-model-card",
      "id": "openai/gpt-oss-20b",
      "object": "model",
      "created": 1754407957,
      "owned_by": "OpenAI",
      "active": true,
      "context_window": 131072,
      "public_apps": null,
      "max_completion_tokens": 65536,
      "hugging_face_id": "openai/gpt-oss-20b",
      "name": "GPT OSS 20B",
      "input_modalities": ["text"],
      "output_modalities": ["text"],
      "context_length": 131072,
      "max_output_length": 65536,
      "pricing": {
        "prompt": "0.000000075",
        "completion": "0.0000003",
        "image": "0",
        "request": "0",
        "input_cache_read": "0.0000000375"
      },
      "supported_sampling_parameters": ["temperature", "top_p", "stop", "seed", "max_tokens"],
      "supported_features": ["tools", "json_mode", "structured_outputs", "reasoning"]
    },
    {
      "id": "whisper-large-v3-turbo",
      "object": "model",
      "created": 1728413088,
      "owned_by": "OpenAI",
      "active": true,
      "context_window": 448,
      "public_apps": null,
      "max_completion_tokens": 448,
      "hugging_face_id": "openai/whisper-large-v3-turbo",
      "name": "Whisper Large V3 Turbo",
      "input_modalities": ["audio"],
      "output_modalities": ["transcription"],
      "context_length": 448,
      "max_output_length": 448
    },
    {
      "id": "qwen/qwen3.8-27b",
      "object": "model",
      "created": 1786984846,
      "owned_by": "Alibaba Cloud",
      "active": true,
      "context_window": 131072,
      "public_apps": null,
      "max_completion_tokens": 16384,
      "name": "Qwen/Qwen3.8-27B",
      "input_modalities": ["text", "image"],
      "output_modalities": ["text"],
      "context_length": 131072,
      "max_output_length": 16384,
      "pricing": {
        "prompt": "0.0000008",
        "completion": "0.000004",
        "image": "0",
        "request": "0",
        "input_cache_read": "0.0000004"
      },
      "supported_sampling_parameters": ["temperature", "top_p", "stop", "seed", "max_tokens"],
      "supported_features": ["tools", "json_mode", "reasoning"]
    },
    {
      "id": "canopylabs/orpheus-v1-english",
      "object": "model",
      "created": 1766186316,
      "owned_by": "Canopy Labs",
      "active": true,
      "context_window": 4000,
      "public_apps": null,
      "max_completion_tokens": 50000,
      "name": "Canopy Labs Orpheus V1 English",
      "input_modalities": ["text"],
      "output_modalities": ["speech"],
      "context_length": 4000,
      "max_output_length": 50000,
      "pricing": {
        "prompt": "0.000022",
        "image": "0",
        "request": "0",
        "input_cache_read": "0.000011"
      }
    },
    {
      "model_card": "openai/gpt-oss-safeguard-20b",
      "id": "openai/gpt-oss-safeguard-20b",
      "object": "model",
      "created": 1761708789,
      "owned_by": "OpenAI",
      "active": true,
      "context_window": 131072,
      "public_apps": null,
      "max_completion_tokens": 65536,
      "hugging_face_id": "openai/gpt-oss-safeguard-20b",
      "name": "Safety GPT OSS 20B",
      "input_modalities": ["text"],
      "output_modalities": ["text"],
      "context_length": 131072,
      "max_output_length": 65536,
      "pricing": {
        "prompt": "0.000000075",
        "completion": "0.0000003",
        "image": "0",
        "request": "0",
        "input_cache_read": "0.0000000375"
      },
      "supported_sampling_parameters": ["temperature", "top_p", "stop", "seed", "max_tokens"],
      "supported_features": ["tools", "json_mode", "structured_outputs", "reasoning"]
    },
    {
      "id": "meta-llama/llama-prompt-guard-2-86m",
      "object": "model",
      "created": 1748632165,
      "owned_by": "Meta",
      "active": true,
      "context_window": 512,
      "public_apps": null,
      "max_completion_tokens": 512,
      "name": "Prompt Guard 2 86M",
      "input_modalities": ["text"],
      "output_modalities": ["text"],
      "context_length": 512,
      "max_output_length": 512,
      "pricing": {
        "prompt": "0.00000004",
        "completion": "0.00000004",
        "image": "0",
        "request": "0",
        "input_cache_read": "0.00000002"
      },
      "supported_sampling_parameters": ["temperature", "top_p", "stop", "seed", "max_tokens"],
      "supported_features": ["json_mode"]
    },
    {
      "id": "meta-llama/llama-prompt-guard-2-22m",
      "object": "model",
      "created": 1748632101,
      "owned_by": "Meta",
      "active": true,
      "context_window": 512,
      "public_apps": null,
      "max_completion_tokens": 512,
      "name": "Llama Prompt Guard 2 22M",
      "input_modalities": ["text"],
      "output_modalities": ["text"],
      "context_length": 512,
      "max_output_length": 512,
      "pricing": {
        "prompt": "0.00000003",
        "completion": "0.00000003",
        "image": "0",
        "request": "0",
        "input_cache_read": "0.000000015"
      },
      "supported_sampling_parameters": ["temperature", "top_p", "stop", "seed", "max_tokens"]
    },
    {
      "id": "canopylabs/orpheus-arabic-saudi",
      "object": "model",
      "created": 1765926439,
      "owned_by": "Canopy Labs",
      "active": true,
      "context_window": 4000,
      "public_apps": null,
      "max_completion_tokens": 50000,
      "name": "Canopy Labs Orpheus Arabic Saudi",
      "input_modalities": ["text"],
      "output_modalities": ["speech"],
      "context_length": 4000,
      "max_output_length": 50000,
      "pricing": {
        "prompt": "0.00004",
        "image": "0",
        "request": "0",
        "input_cache_read": "0.00002"
      }
    },
    {
      "id": "allam-2-7b",
      "object": "model",
      "created": 1737672203,
      "owned_by": "SDAIA",
      "active": true,
      "context_window": 4096,
      "public_apps": null,
      "max_completion_tokens": 4096,
      "hugging_face_id": "ALLaM-AI/ALLaM-2.0-7B-Instruct",
      "name": "ALLaM-2-7b",
      "input_modalities": ["text"],
      "output_modalities": ["text"],
      "context_length": 4096,
      "max_output_length": 4096,
      "supported_sampling_parameters": ["temperature", "top_p", "stop", "seed", "max_tokens"],
      "supported_features": ["json_mode"]
    }
  ]
}
```

