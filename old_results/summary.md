# LLM Text Generation Experiment Report

## Overview

- **Total experiments**: 7
- **Models tested**: llama3-7b, mixtral-8x7b
- **Datasets used**: xsum, writing, squad, wmt16_de
- **Unique configurations**: 2

## Results by Model

### llama3-7b

Total experiments: 5

| Dataset | Config | Samples | Avg Length (Human/AI) |
|---------|--------|---------|----------------------|
| squad | T=0.8 | 493 | 118.8/118.8 |
| wmt16_de | T=0.8 | 125 | 20.9/20.9 |
| writing | T=0.8 | 120 | 149.0/149.0 |
| xsum | T=0.8 | 497 | 172.6/172.6 |
| xsum | T=0.5 | 497 | 172.0/172.0 |

### mixtral-8x7b

Total experiments: 2

| Dataset | Config | Samples | Avg Length (Human/AI) |
|---------|--------|---------|----------------------|
| squad | T=0.8 | 125 | 115.4/115.4 |
| xsum | T=0.8 | 125 | 154.6/154.6 |

## Results by Dataset

### xsum

Total experiments: 3
- **llama3-7b**: 2 experiments
- **mixtral-8x7b**: 1 experiments

### writing

Total experiments: 1
- **llama3-7b**: 1 experiments

### squad

Total experiments: 2
- **llama3-7b**: 1 experiments
- **mixtral-8x7b**: 1 experiments

### wmt16_de

Total experiments: 1
- **llama3-7b**: 1 experiments

## Configuration Analysis

- **sampling(T=0.8)**: 6 experiments
- **sampling(T=0.5)**: 1 experiments

