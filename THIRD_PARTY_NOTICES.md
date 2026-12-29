# Third-party notices

This repository contains the following material from others. It stays under its own licence.

## Prompts in the source code

| File | Material | Source | Licence |
|---|---|---|---|
| `src/memh/benchmarks/longmemeval_native.py` | Judge prompts, unchanged | [LongMemEval, `evaluate_qa.py` at 9e0b455](https://github.com/xiaowu0162/LongMemEval/blob/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/evaluation/evaluate_qa.py) | MIT, below |
| `src/memh/benchmarks/locomo_native.py` | Judge prompt, unchanged; answer rules, adapted | [Mem0, `evaluation/` at b3ede5b](https://github.com/mem0ai/mem0/tree/b3ede5b7c0ac0e847b03786a603c107ac943b3ee/evaluation) | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| `src/memh/benchmarks/memtrack_native.py` | Two judge prompts, unchanged | [MEMTRACK paper](https://arxiv.org/abs/2510.01353), appendix A.2 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

## Fonts of the web interface

| File | Material | Source | Licence |
|---|---|---|---|
| `src/memh/ui/static/fonts/geist.woff2`, `geist-mono.woff2` | Geist and Geist Mono, unchanged | [geist-font](https://github.com/vercel/geist-font) | [SIL Open Font License 1.1](src/memh/ui/static/fonts/OFL.txt) |

## Dataset samples in `docs/samples/`

Short excerpts that document the file formats. Long texts are cut.

| File | Source | Licence |
|---|---|---|
| `longmemeval.json` | [LongMemEval, cleaned](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned) | MIT, below |
| `beam.json` | [BEAM](https://huggingface.co/datasets/Mohammadta/BEAM) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| `evermembench.json` | [EverMemBench-Dynamic](https://huggingface.co/datasets/EverMind-AI/EverMemBench-Dynamic) | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| `triggerbench.json`, `triggerbench-files.txt` (names, sizes and checksums of the files) | [TriggerBench](https://github.com/KristenZHANG/TriggerBench-Official) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

## Not in this repository

- **Python packages** are installed by `uv` from PyPI under their own licences.
- **Datasets and the embedding model** are downloaded by `memh fetch-data`. `data/manifest.json` records the licence of each file.
- **Reports** that `memh report` writes contain [plotly.js](https://github.com/plotly/plotly.js) (MIT), so that they open without a network.

## LongMemEval licence

```text
MIT License

Copyright (c) 2024 Di Wu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
