"""GBL (Griffin-BERT co-guided and Local-context-coupled) ABSC package."""

from .ablations import (
    Griffin_LCF_BERT_NoBERT,
    Griffin_LCF_BERT_NoGriffin,
    Griffin_LCF_BERT_NoLCF,
    Griffin_LCF_BERT_NoLocalBERTBase,
)
from .griffin_encoder import BiGriffinEncoder
from .internal_ablations import INTERNAL_ABLATION_MODELS
from .model import GriffinConfgiAdapterLCF, Griffin_LCF_BERT
from .variants import (
    Variants_LCF_BERT_BiGRU,
    Variants_LCF_BERT_BiLSTM,
    Variants_LCF_BERT_LocalAttention,
    Variants_LCF_BERT_LocalTransformer,
    Variants_LCF_BERT_Mamba,
    Variants_LCF_BERT_RetNet,
    Variants_LCF_BERT_RWKV,
)

MODEL_CLASSES = {
    "gbl": Griffin_LCF_BERT,
    "griffin_lcf_bert": Griffin_LCF_BERT,
    "griffin_lcf_bert_no_griffin": Griffin_LCF_BERT_NoGriffin,
    "griffin_lcf_bert_no_bert": Griffin_LCF_BERT_NoBERT,
    "griffin_lcf_bert_no_lcf": Griffin_LCF_BERT_NoLCF,
    "griffin_lcf_bert_no_local_bert_base": Griffin_LCF_BERT_NoLocalBERTBase,
    "variants_lcf_bert_local_attention": Variants_LCF_BERT_LocalAttention,
    "variants_lcf_bert_local_transformer": Variants_LCF_BERT_LocalTransformer,
    "variants_lcf_bert_bilstm": Variants_LCF_BERT_BiLSTM,
    "variants_lcf_bert_bigru": Variants_LCF_BERT_BiGRU,
    "variants_lcf_bert_mamba": Variants_LCF_BERT_Mamba,
    "variants_lcf_bert_retnet": Variants_LCF_BERT_RetNet,
    "variants_lcf_bert_rwkv": Variants_LCF_BERT_RWKV,
    **INTERNAL_ABLATION_MODELS,
}

INPUT_COLUMNS = [
    "concat_bert_indices",
    "concat_segments_indices",
    "text_bert_indices",
    "aspect_bert_indices",
]

__all__ = [
    "BiGriffinEncoder",
    "GriffinConfgiAdapterLCF",
    "Griffin_LCF_BERT",
    "MODEL_CLASSES",
    "INPUT_COLUMNS",
]
