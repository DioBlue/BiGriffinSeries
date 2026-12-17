# BiGriffinSeries

Official PyTorch implementation for **BiGriffin: A Bidirectional Griffin-Style Recurrent-Attentive Encoder for Aspect-Based Sentiment Classification**.

This repository contains the standalone **BiGriffin** encoder, the **GBL** (Griffin-BERT co-guided and Local-context-coupled) ABSC architecture, fixed development split manifests, YAML hyperparameter configurations, and a unified leakage-free evaluation script (`evaluate.py`).

---

## Repository Structure

```text
BiGriffinSeries/
├── BiGriffin/                 # Standalone BiGriffin encoder, internal ablations, and Table II encoders
│   ├── griffin_encoder.py     # Bidirectional RG-LRU + non-causal RoPE local-window attention
│   ├── internal_ablations.py  # Directionality and attention-causality variants
│   ├── modern_encoders.py     # Standalone Mamba, RetNet, and RWKV encoders
│   ├── model.py               # MinimalABSCModel, GloVe/BERT backbones, encoder builders
│   └── data.py                # Dataset loading (.seg/.raw/.json), collator, grouped dev split
├── GBL/                       # GBL global-local ABSC model and Table V ablations/replacements
│   ├── griffin_encoder.py     # BiGriffin local branch encoder
│   ├── model.py               # Griffin_LCF_BERT (GBL) with shared BERT input embeddings and CDM/CDW
│   ├── ablations.py           # w/o BiGriffin, w/o SRD, w/o BERT, w/o Shared BERT Input Embedding
│   ├── internal_ablations.py  # Six internal BiGriffin variants inside GBL
│   ├── variants.py            # Local encoder replacements (Local Attn/Trans, BiLSTM/BiGRU, Mamba/RetNet/RWKV)
│   └── data.py                # ABSADataset, MAMSDataset, Tokenizer4Bert, grouped dev split
├── configs/                   # YAML hyperparameter configurations (Section IV-J)
│   ├── bigriffin_bert.yaml
│   ├── bigriffin_glove.yaml
│   ├── gbl_restaurant14.yaml
│   ├── gbl_laptop.yaml
│   ├── gbl_twitter.yaml
│   └── gbl_mams.yaml
├── splits/                    # Fixed sentence-grouped dev split manifests (split_seed=2026)
│   ├── restaurant_dev0p1_splitseed2026_grouped.json
│   ├── laptop_dev0p1_splitseed2026_grouped.json
│   └── twitter_dev0p1_splitseed2026_grouped.json
├── evaluate.py                # Unified dev-protocol training & held-out evaluation script
├── requirements.txt
└── LICENSE                    # MIT License
```

---

## Installation

Python 3.9+ and PyTorch 2.4+ (for `nn.RMSNorm` and `scaled_dot_product_attention`) are recommended.

```bash
pip install -r requirements.txt
```

---

## Data Preparation and Fixed Splits

Due to benchmark licensing, raw dataset texts are not redistributed. Place the standard ABSC benchmark files under `datasets/` as follows:

```text
datasets/
├── semeval14/
│   ├── Restaurants_Train.xml.seg
│   ├── Restaurants_Test_Gold.xml.seg
│   ├── Laptops_Train.xml.seg
│   └── Laptops_Test_Gold.xml.seg
├── acl-14-short-data/
│   ├── train.raw
│   └── test.raw
├── MAMS/
│   ├── train.json
│   ├── val.json
│   └── test.json
└── glove/
    └── glove.840B.300d.txt        # Required only for GloVe standalone experiments
```

**Fixed development splits (`splits/`):**
- For **Restaurant14**, **Laptop**, and **Twitter**, `splits/` provides fixed JSON index manifests (`val_ratio=0.10`, `split_seed=2026`) constructed by grouping all aspect instances from the same sentence together while approximating the full training-set sentiment label distribution.
- For **MAMS**, the official `train.json` / `val.json` / `test.json` splits are used directly.

---

## Running Controlled Experiments (`evaluate.py`)

All hyperparameters are managed via YAML files under `configs/`. The unified script enforces the leakage-free development protocol from Section IV-J:

1. Runs across the five fixed training seeds `[1000, 1001, 1002, 1003, 1004]`.
2. Evaluates development/validation Macro-F1 after each epoch and selects the checkpoint with strictly highest dev/val Macro-F1 (ties retain the earlier epoch).
3. Loads and evaluates the held-out test set **once** from that selected checkpoint, obtaining Accuracy and Macro-F1 from the same checkpoint.

### 1. GBL (Tables IV and V)

```bash
python evaluate.py --config configs/gbl_restaurant14.yaml
python evaluate.py --config configs/gbl_laptop.yaml
python evaluate.py --config configs/gbl_twitter.yaml
python evaluate.py --config configs/gbl_mams.yaml
```

To run an ablation or encoder replacement from Table V, override `--model` with any key registered in `GBL.MODEL_CLASSES` (for example, `griffin_lcf_bert_bi_rglru_causal_attention` or `variants_lcf_bert_bilstm`):

```bash
python evaluate.py --config configs/gbl_restaurant14.yaml --model griffin_lcf_bert_bi_rglru_causal_attention
```

### 2. Standalone BiGriffin (Table II)

```bash
python evaluate.py --config configs/bigriffin_bert.yaml --dataset restaurant14
python evaluate.py --config configs/bigriffin_glove.yaml --dataset laptop
```

Supported `--dataset` values: `restaurant14`, `laptop`, `twitter`, `mams`. To evaluate another standalone encoder from Table II, pass `--model` (e.g., `bilstm`, `bigru`, `local_attn`, `local_transformer`, `mamba`, `retnet`, `rwkv8`).

To run a subset of seeds, pass `--seeds`:

```bash
python evaluate.py --config configs/gbl_restaurant14.yaml --seeds 1000 1001
```

---

## Hyperparameter Summary (Section IV-J)

Hyperparameters in `configs/` follow Section IV-J of the manuscript; secondary defaults not explicitly listed in the paper are documented inline in each YAML file.

| Setting | Backbone | Hidden / LRU Width | Window $w$ | Max Len | Epochs | Batch (Train/Eval) | Optimizer / LR / L2 | Local Focusing | Seeds |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :---: |
| BiGriffin-BERT | `bert-base-uncased` | 768 / 768 | 5 | 128 | 15 | 16 / 32 | Adam, `2e-5` (BERT) / `1e-3` (encoder+MLP) | — | 1000–1004 |
| BiGriffin-GloVe | `glove.840B.300d` | 300 / 300 | 5 | 128 | 15 | 16 / 32 | Adam, `1e-3` | — | 1000–1004 |
| GBL (Restaurant14) | `bert-base-uncased` | 768 / 768 | 4 | 85 | 15 | 16 / 32 | Adam, `2e-5` (BERT) / `3e-4` (head), `1e-5` | CDM, SRD=3 | 1000–1004 |
| GBL (Laptop) | `bert-base-uncased` | 768 / 768 | 4 | 85 | 15 | 16 / 32 | Adam, `2e-5` (BERT) / `3e-4` (head), `1e-5` | CDM, SRD=3 | 1000–1004 |
| GBL (Twitter) | `bert-base-uncased` | 768 / 768 | 4 | 85 | 15 | 16 / 32 | Adam, `2e-5` (BERT) / `3e-4` (head), `1e-5` | CDW, SRD=2 | 1000–1004 |
| GBL (MAMS) | `bert-base-uncased` | 768 / 768 | 4 | 85 | 15 | 16 / 32 | Adam, `2e-5` (BERT) / `3e-4` (head), `1e-5` | CDW, SRD=3 | 1000–1004 |

---

## License

This project is released under the [MIT License](LICENSE).
