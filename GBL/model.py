import torch
import torch.nn as nn
import copy
import numpy as np
import argparse

from transformers.models.bert.modeling_bert import BertPooler, BertSelfAttention
from .griffin_encoder import BiGriffinEncoder

class GriffinConfgiAdapterLCF:
    def __init__(self, opt):
        # 对齐 BERT 的 768 维
        self.hidden_size = getattr(opt, 'bert_dim', 768)
        self.lru_width = getattr(opt, 'lru_width', self.hidden_size)

        # 768 / 8 = 96
        self.num_attention_heads = 8
        if self.lru_width <= 0:
            raise ValueError('lru_width must be > 0')
        if self.lru_width % self.num_attention_heads != 0:
            raise ValueError(
                'lru_width must be divisible by num_attention_heads ({})'.format(
                    self.num_attention_heads
                )
            )
        self.head_dim = self.hidden_size // self.num_attention_heads
        self.num_key_value_heads = 8
        self.partial_rotary_factor = 0.5

        self.attention_window_size = getattr(opt, 'window_size', 5)
        self.attention_dropout = getattr(opt, 'dropout', 0.1)
        self.attention_bias = False
        self.rms_norm_eps = 1e-6

class SelfAttention(nn.Module):
    def __init__(self, config, opt):
        super(SelfAttention, self).__init__()
        self.opt = opt
        self.config = config
        self.SA = BertSelfAttention(config)
        self.tanh = torch.nn.Tanh()

    def forward(self, inputs):
        zero_tensor = torch.tensor(np.zeros((inputs.size(0), 1, 1, self.opt.max_seq_len),
                                            dtype=np.float32), dtype=torch.float32).to(self.opt.device)
        SA_out = self.SA(inputs, zero_tensor)
        return self.tanh(SA_out[0])

class Griffin_LCF_BERT(nn.Module):
    def __init__(self, bert, opt):
        super(Griffin_LCF_BERT, self).__init__()

        self.bert = bert
        self.opt = opt
        
        # 局部特征提取器：替换为 Griffin
        griffin_config = GriffinConfgiAdapterLCF(opt)
        self.griffin_local = BiGriffinEncoder(griffin_config)
        self.griffin_dim = griffin_config.hidden_size   # hidden_dim = 768

        self.dropout = nn.Dropout(opt.dropout)
        self.bert_SA = SelfAttention(bert.config, opt)

        # 修改：拼接后的维度是 bert_dim (768) + griffin_dim (768)
        self.linear_double = nn.Linear(opt.bert_dim + self.griffin_dim, opt.bert_dim)
        # 加入层归一化，稳定拼接后的方差
        self.fusion_norm = nn.LayerNorm(opt.bert_dim)
        self.linear_single = nn.Linear(opt.bert_dim, opt.bert_dim)
        self.bert_pooler = BertPooler(bert.config)
        self.dense = nn.Linear(opt.bert_dim, opt.polarities_dim)

    # 掩码的最后一维必须是 Griffin 的维度 (self.griffin_dim)，而不是 bert_dim
    def feature_dynamic_mask(self, text_local_indices, aspect_indices):
        texts = text_local_indices.cpu().numpy()
        asps = aspect_indices.cpu().numpy()
        mask_len = self.opt.SRD
        masked_text_raw_indices = np.ones((text_local_indices.size(0), self.opt.max_seq_len, self.griffin_dim),
                                          dtype=np.float32)
        for text_i, asp_i in zip(range(len(texts)), range(len(asps))):
            asp_len = np.count_nonzero(asps[asp_i]) - 2
            try:
                asp_begin = np.argwhere(texts[text_i] == asps[asp_i][1])[0][0]
            except:
                continue
            if asp_begin >= mask_len:
                mask_begin = asp_begin - mask_len
            else:
                mask_begin = 0
            for i in range(1, mask_begin):
                masked_text_raw_indices[text_i][i] = np.zeros((self.opt.bert_dim), dtype=np.float32)
            for j in range(asp_begin + asp_len + mask_len, self.opt.max_seq_len):
                masked_text_raw_indices[text_i][j] = np.zeros((self.opt.bert_dim), dtype=np.float32)
        masked_text_raw_indices = torch.from_numpy(masked_text_raw_indices)
        return masked_text_raw_indices.to(self.opt.device)

    def feature_dynamic_weighted(self, text_local_indices, aspect_indices):
        texts = text_local_indices.cpu().numpy()
        asps = aspect_indices.cpu().numpy()
        masked_text_raw_indices = np.ones((text_local_indices.size(0), self.opt.max_seq_len, self.opt.bert_dim),
                                          dtype=np.float32)
        for text_i, asp_i in zip(range(len(texts)), range(len(asps))):
            asp_len = np.count_nonzero(asps[asp_i]) - 2
            try:
                asp_begin = np.argwhere(texts[text_i] == asps[asp_i][1])[0][0]
                asp_avg_index = (asp_begin * 2 + asp_len) / 2
            except:
                continue
            distances = np.zeros(np.count_nonzero(texts[text_i]), dtype=np.float32)
            for i in range(1, np.count_nonzero(texts[text_i])-1):
                if abs(i - asp_avg_index) + asp_len / 2 > self.opt.SRD:
                    distances[i] = 1 - (abs(i - asp_avg_index)+asp_len/2
                                        - self.opt.SRD)/np.count_nonzero(texts[text_i])
                else:
                    distances[i] = 1
            for i in range(len(distances)):
                masked_text_raw_indices[text_i][i] = masked_text_raw_indices[text_i][i] * distances[i]
        masked_text_raw_indices = torch.from_numpy(masked_text_raw_indices)
        return masked_text_raw_indices.to(self.opt.device)

    def forward(self, inputs):
        text_bert_indices = inputs[0]
        bert_segments_ids = inputs[1]
        text_local_indices = inputs[2]
        aspect_indices = inputs[3]

        # 全局分支：BERT 跑 SPC 句对
        bert_outputs = self.bert(text_bert_indices, token_type_ids=bert_segments_ids)
        bert_spc_out = getattr(bert_outputs, 'last_hidden_state', bert_outputs[0])
        bert_spc_out = self.dropout(bert_spc_out)

        # 局部分支：获取词向量后喂给 Griffin
        # 利用 BERT 的 Embedding 层把 indices 变成向量
        local_emb = self.bert.embeddings(text_local_indices)
        local_emb = self.dropout(local_emb)

        # 伪造 position_ids (0, 1, 2, ...) 满足 Griffin 的输入要求
        seq_length = text_local_indices.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=text_local_indices.device)
        position_ids = position_ids.unsqueeze(0).expand(text_local_indices.size(0), -1)

        # 传入一个全 1 的 padding_mask (未更改核心，传入全1或基于PAD生成的mask对原本逻辑的兼容选项)
        padding_mask = (text_local_indices != 0)

        # Griffin
        griffin_local_out = self.griffin_local(local_emb, position_ids, padding_mask)

        # LCF 距离掩码直接作用在 Griffin 的高维特征上
        if self.opt.local_context_focus == 'cdm':
            masked_local_text_vec = self.feature_dynamic_mask(text_local_indices, aspect_indices)
            griffin_local_out = torch.mul(griffin_local_out, masked_local_text_vec)

        elif self.opt.local_context_focus == 'cdw':
            weighted_text_local_features = self.feature_dynamic_weighted(text_local_indices, aspect_indices)
            griffin_local_out = torch.mul(griffin_local_out, weighted_text_local_features)

        # Griffin局部特征(768维) + BERT全局特征(768维) 拼接
        out_cat = torch.cat((griffin_local_out, bert_spc_out), dim=-1)

        # 降维回 768
        mean_pool = self.linear_double(out_cat)
        # 对降维后的混合特征进行归一化，防止随机噪声掩盖 BERT 信号
        mean_pool = self.fusion_norm(mean_pool)
        self_attention_out = self.bert_SA(mean_pool)
        pooled_out = self.bert_pooler(self_attention_out)
        dense_out = self.dense(pooled_out)

        return dense_out
