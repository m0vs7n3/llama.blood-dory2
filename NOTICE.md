NOTICE
======

llama.blood-dory2 is an independent inference engine for the NVIDIA
Nemotron-Labs Dory 2.0 4B architecture and the LiquidAI LFM3 / d1 model
family. It is not affiliated with or endorsed by NVIDIA, LiquidAI, or the
llama.blood upstream authors.

Licenses
--------
- Original source code in this repository is released under the MIT License
  (see LICENSE). Base engine code is from llama.blood (MIT, Copyright (c)
  2026 Hemant); see THIRD_PARTY.md for full attribution.
- Model weights are NOT included in this repository. Dory2 weights are
  distributed by NVIDIA under their own model license (see the upstream
  Hugging Face model card for nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 and
  netprojects/Nemotron-Labs-Dory2.0-4B-GGUF); LiquidAI LFM3/d1 weights are
  distributed under the LFM Open License v1.0 (copy: LFM_OPEN_LICENSE.txt).
- Upstream Dory2 configuration/chat-template/tokenizer metadata under
  docs/upstream/ is retained for specification reproducibility and remains
  subject to the upstream Dory2 model license.
- Bundled Khronos Vulkan headers (src/vulkan/vulkan.h) remain under the
  Apache License 2.0; Blood packages pinned by package.lock remain under their
  respective upstream licenses.
- Third-party build/runtime dependencies (Vulkan loader/ICD, glslang/glslc,
  Python stdlib) remain under their respective licenses.

Credits
-------
- llama.blood by Hemant (https://github.com/Heman10x-NGU/llama.blood)
- Dory2 Vulkan/CPU/Metal/CUDA implementation: neon (llama.blood family)
- Dory2 architecture/spec: NVIDIA Nemotron-Labs Dory 2.0 4B
- LFM3/d1 architecture/spec: LiquidAI
