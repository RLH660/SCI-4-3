from math import sqrt

import numpy as np
import torch
import torch.nn as nn

from transformers import LlamaConfig, LlamaModel, LlamaTokenizer, GPT2Config, GPT2Model, GPT2Tokenizer, BertConfig, \
    BertModel, BertTokenizer
from layers.Embed import PatchEmbedding
import transformers
from layers.StandardNorm import Normalize

transformers.logging.set_verbosity_error()


class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x


class Model(nn.Module):

    def __init__(self, configs, patch_len=16, stride=8):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.pred_len = configs.pred_len
        self.seq_len = configs.seq_len
        self.d_ff = configs.d_ff
        self.top_k = 5
        self.d_llm = configs.llm_dim
        self.patch_len = configs.patch_len
        self.stride = configs.stride
        self.use_carbon_dynamic_prompt = (
            getattr(configs, 'data', '') == 'CarbonSoft'
            and bool(getattr(configs, 'carbon_dynamic_prompt', 0))
        )
        self.use_carbon_unit_meta = (
            getattr(configs, 'data', '') == 'CarbonSoft'
            and bool(getattr(configs, 'carbon_use_unit_meta', 0))
        )
        self.use_no_prompt = bool(getattr(configs, 'no_prompt', 0))
        self.carbon_meta_maps = getattr(configs, 'carbon_meta_maps', {})

        if configs.llm_model == 'LLAMA':
            # self.llama_config = LlamaConfig.from_pretrained('/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/')
            self.llama_config = LlamaConfig.from_pretrained('huggyllama/llama-7b')
            self.llama_config.num_hidden_layers = configs.llm_layers
            self.llama_config.output_attentions = True
            self.llama_config.output_hidden_states = True
            try:
                self.llm_model = LlamaModel.from_pretrained(
                    # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/",
                    'huggyllama/llama-7b',
                    trust_remote_code=True,
                    local_files_only=True,
                    config=self.llama_config,
                    # load_in_4bit=True
                )
            except EnvironmentError:  # downloads model from HF is not already done
                print("Local model files not found. Attempting to download...")
                self.llm_model = LlamaModel.from_pretrained(
                    # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/",
                    'huggyllama/llama-7b',
                    trust_remote_code=True,
                    local_files_only=False,
                    config=self.llama_config,
                    # load_in_4bit=True
                )
            try:
                self.tokenizer = LlamaTokenizer.from_pretrained(
                    # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/tokenizer.model",
                    'huggyllama/llama-7b',
                    trust_remote_code=True,
                    local_files_only=True
                )
            except EnvironmentError:  # downloads the tokenizer from HF if not already done
                print("Local tokenizer files not found. Atempting to download them..")
                self.tokenizer = LlamaTokenizer.from_pretrained(
                    # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/tokenizer.model",
                    'huggyllama/llama-7b',
                    trust_remote_code=True,
                    local_files_only=False
                )
        elif configs.llm_model == 'GPT2':
            self.gpt2_config = GPT2Config.from_pretrained('openai-community/gpt2')

            self.gpt2_config.num_hidden_layers = configs.llm_layers
            self.gpt2_config.output_attentions = True
            self.gpt2_config.output_hidden_states = True
            try:
                self.llm_model = GPT2Model.from_pretrained(
                    'openai-community/gpt2',
                    trust_remote_code=True,
                    local_files_only=True,
                    config=self.gpt2_config,
                )
            except EnvironmentError:  # downloads model from HF is not already done
                print("Local model files not found. Attempting to download...")
                self.llm_model = GPT2Model.from_pretrained(
                    'openai-community/gpt2',
                    trust_remote_code=True,
                    local_files_only=False,
                    config=self.gpt2_config,
                )

            try:
                self.tokenizer = GPT2Tokenizer.from_pretrained(
                    'openai-community/gpt2',
                    trust_remote_code=True,
                    local_files_only=True
                )
            except EnvironmentError:  # downloads the tokenizer from HF if not already done
                print("Local tokenizer files not found. Atempting to download them..")
                self.tokenizer = GPT2Tokenizer.from_pretrained(
                    'openai-community/gpt2',
                    trust_remote_code=True,
                    local_files_only=False
                )
        elif configs.llm_model == 'BERT':
            self.bert_config = BertConfig.from_pretrained('google-bert/bert-base-uncased')

            self.bert_config.num_hidden_layers = configs.llm_layers
            self.bert_config.output_attentions = True
            self.bert_config.output_hidden_states = True
            try:
                self.llm_model = BertModel.from_pretrained(
                    'google-bert/bert-base-uncased',
                    trust_remote_code=True,
                    local_files_only=True,
                    config=self.bert_config,
                )
            except EnvironmentError:  # downloads model from HF is not already done
                print("Local model files not found. Attempting to download...")
                self.llm_model = BertModel.from_pretrained(
                    'google-bert/bert-base-uncased',
                    trust_remote_code=True,
                    local_files_only=False,
                    config=self.bert_config,
                )

            try:
                self.tokenizer = BertTokenizer.from_pretrained(
                    'google-bert/bert-base-uncased',
                    trust_remote_code=True,
                    local_files_only=True
                )
            except EnvironmentError:  # downloads the tokenizer from HF if not already done
                print("Local tokenizer files not found. Atempting to download them..")
                self.tokenizer = BertTokenizer.from_pretrained(
                    'google-bert/bert-base-uncased',
                    trust_remote_code=True,
                    local_files_only=False
                )
        else:
            raise Exception('LLM model is not defined')

        if self.tokenizer.eos_token:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        else:
            pad_token = '[PAD]'
            self.tokenizer.add_special_tokens({'pad_token': pad_token})
            self.tokenizer.pad_token = pad_token

        for param in self.llm_model.parameters():
            param.requires_grad = False

        if configs.prompt_domain:
            self.description = configs.content
        elif getattr(configs, 'data', '') == 'CarbonSoft':
            self.description = (
                'You are assisting with hourly carbon-emission soft sensing for a thermal power unit.'
            )
        else:
            self.description = 'The Electricity Transformer Temperature (ETT) is a crucial indicator in the electric power long-term deployment.'

        self.dropout = nn.Dropout(configs.dropout)

        self.patch_embedding = PatchEmbedding(
            configs.d_model, self.patch_len, self.stride, configs.dropout)

        self.word_embeddings = self.llm_model.get_input_embeddings().weight
        self.vocab_size = self.word_embeddings.shape[0]
        self.num_tokens = 1000
        self.mapping_layer = nn.Linear(self.vocab_size, self.num_tokens)

        self.reprogramming_layer = ReprogrammingLayer(configs.d_model, configs.n_heads, self.d_ff, self.d_llm)

        self.patch_nums = int((configs.seq_len - self.patch_len) / self.stride + 2)
        self.head_nf = self.d_ff * self.patch_nums

        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            self.output_projection = FlattenHead(configs.enc_in, self.head_nf, self.pred_len,
                                                 head_dropout=configs.dropout)
        else:
            raise NotImplementedError

        self.normalize_layers = Normalize(configs.enc_in, affine=False)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out[:, -self.pred_len:, :]
        return None

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        carbon_prompt_inputs = self._extract_carbon_prompt_inputs(x_mark_enc)
        x_enc = self.normalize_layers(x_enc, 'norm')

        B, T, N = x_enc.size()
        x_enc = x_enc.permute(0, 2, 1).contiguous().reshape(B * N, T, 1)

        min_values = torch.min(x_enc, dim=1)[0]
        max_values = torch.max(x_enc, dim=1)[0]
        medians = torch.median(x_enc, dim=1).values
        lags = self.calcute_lags(x_enc)
        trends = x_enc.diff(dim=1).sum(dim=1)

        prompt = []
        for b in range(x_enc.shape[0]):
            min_values_str = str(min_values[b].tolist()[0])
            max_values_str = str(max_values[b].tolist()[0])
            median_values_str = str(medians[b].tolist()[0])
            lags_values_str = str(lags[b].tolist())
            if carbon_prompt_inputs is not None:
                load_window = carbon_prompt_inputs['load'][b]
                op_window = carbon_prompt_inputs['op_time'][b]
                state_text = self._build_carbon_state_prompt(load_window, op_window)
                meta_text = ''
                if carbon_prompt_inputs.get('meta') is not None:
                    meta_text = self._build_carbon_meta_prompt(carbon_prompt_inputs['meta'][b])
                task_text = (
                    f"estimate the current one-hour CO2 mass given the previous {str(self.seq_len)} hourly observations; "
                )
                prompt_ = (
                    f"<|start_prompt|>Dataset description: {self.description} "
                    f"Task description: {task_text}"
                    f"{meta_text}"
                    f"State summary: {state_text} "
                    "Input statistics from electricity history: "
                    f"min value {min_values_str}, "
                    f"max value {max_values_str}, "
                    f"median value {median_values_str}, "
                    f"the trend of input is {'upward' if trends[b] > 0 else 'downward'}, "
                    f"top 5 lags are : {lags_values_str}<|<end_prompt>|>"
                )
            else:
                prompt_ = (
                    f"<|start_prompt|>Dataset description: {self.description}"
                    f"Task description: forecast the next {str(self.pred_len)} steps given the previous {str(self.seq_len)} steps information; "
                    "Input statistics: "
                    f"min value {min_values_str}, "
                    f"max value {max_values_str}, "
                    f"median value {median_values_str}, "
                    f"the trend of input is {'upward' if trends[b] > 0 else 'downward'}, "
                    f"top 5 lags are : {lags_values_str}<|<end_prompt>|>"
                )

            prompt.append(prompt_)

        x_enc = x_enc.reshape(B, N, T).permute(0, 2, 1).contiguous()

        prompt_embeddings = None

        source_embeddings = self.mapping_layer(self.word_embeddings.permute(1, 0)).permute(1, 0)

        x_enc = x_enc.permute(0, 2, 1).contiguous()
       
       
        patch_dtype = self.patch_embedding.value_embedding.tokenConv.weight.dtype
        enc_out, n_vars = self.patch_embedding(x_enc.to(patch_dtype))   
        #我为了调试改这里的，下面注释掉的事git bash正常跑的
        # enc_out, n_vars = self.patch_embedding(x_enc.to(torch.bfloat16))
        enc_out = self.reprogramming_layer(enc_out, source_embeddings, source_embeddings)
        if self.use_no_prompt:
            prompt_embeddings = enc_out.new_zeros((B, 0, enc_out.size(-1)))
        else:
            prompt = self.tokenizer(
                prompt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=2048
            ).input_ids
            prompt_embeddings = self.llm_model.get_input_embeddings()(prompt.to(x_enc.device))
        llama_enc_out = torch.cat([prompt_embeddings, enc_out], dim=1)
        dec_out = self.llm_model(inputs_embeds=llama_enc_out).last_hidden_state
        dec_out = dec_out[:, :, :self.d_ff]

        dec_out = torch.reshape(
            dec_out, (-1, n_vars, dec_out.shape[-2], dec_out.shape[-1]))
        dec_out = dec_out.permute(0, 1, 3, 2).contiguous()

        dec_out = self.output_projection(dec_out[:, :, :, -self.patch_nums:])
        dec_out = dec_out.permute(0, 2, 1).contiguous()

        dec_out = self.normalize_layers(dec_out, 'denorm')

        return dec_out

    def calcute_lags(self, x_enc):
        q_fft = torch.fft.rfft(x_enc.permute(0, 2, 1).contiguous(), dim=-1)
        k_fft = torch.fft.rfft(x_enc.permute(0, 2, 1).contiguous(), dim=-1)
        res = q_fft * torch.conj(k_fft)
        corr = torch.fft.irfft(res, dim=-1)
        mean_value = torch.mean(corr, dim=1)
        _, lags = torch.topk(mean_value, self.top_k, dim=-1)
        return lags

    def _extract_carbon_prompt_inputs(self, x_mark_enc):
        if x_mark_enc is None:
            return None

        if not (self.use_carbon_dynamic_prompt or self.use_carbon_unit_meta) or x_mark_enc.shape[-1] < 6:
            return None

        prompt_inputs = {
            'load': x_mark_enc[:, :, -2].detach().cpu().numpy(),
            'op_time': x_mark_enc[:, :, -1].detach().cpu().numpy(),
        }
        if self.use_carbon_unit_meta and x_mark_enc.shape[-1] >= 10:
            prompt_inputs['meta'] = x_mark_enc[:, 0, -6:-2].detach().cpu().numpy()
        else:
            prompt_inputs['meta'] = None
        return prompt_inputs

    def _build_carbon_state_prompt(self, load_window, op_window):
        load = np.asarray(load_window, dtype=np.float32)
        op_time = np.asarray(op_window, dtype=np.float32)

        eps = 1.0
        current_load = float(load[-1])
        prev_load = float(load[-2]) if load.shape[0] > 1 else current_load
        recent6 = load[-6:] if load.shape[0] >= 6 else load
        recent6_mean = float(np.mean(recent6))
        recent6_std = float(np.std(recent6))
        max_load = float(np.max(load))
        active_points = int(np.sum(load > eps))

        if np.all(load <= eps):
            regime = 'shutdown'
        elif prev_load <= eps and current_load > 5.0:
            regime = 'startup'
        elif prev_load > 5.0 and current_load <= eps:
            regime = 'shutdown transition'
        elif current_load - recent6_mean > max(10.0, 0.15 * max(recent6_mean, 1.0)):
            regime = 'ramp-up'
        elif recent6_mean - current_load > max(10.0, 0.15 * max(recent6_mean, 1.0)):
            regime = 'ramp-down'
        elif np.all(recent6 > eps) and recent6_std / (recent6_mean + 1e-6) < 0.05:
            regime = 'stable operation'
        else:
            regime = 'fluctuating operation'

        if current_load <= eps:
            load_band = 'near-zero load'
        elif max_load <= eps:
            load_band = 'near-zero load'
        elif current_load < 0.35 * max_load:
            load_band = 'low load'
        elif current_load < 0.75 * max_load:
            load_band = 'medium load'
        else:
            load_band = 'high load'

        current_op = float(op_time[-1])
        if current_op <= 1e-6:
            op_state = 'shutdown hour'
        elif current_op < 0.999:
            op_state = 'partial operating hour'
        else:
            op_state = 'full operating hour'

        recent_delta = float(current_load - prev_load)

        return (
            f"the unit is in {regime} with {load_band}; "
            f"current gross load is {current_load:.1f} MW; "
            f"recent 6-hour mean load is {recent6_mean:.1f} MW; "
            f"last-hour load change is {recent_delta:.1f} MW; "
            f"the current hour is a {op_state}; "
            f"{active_points} of the last {load.shape[0]} hours are active."
        )

    def _build_carbon_meta_prompt(self, meta_ids):
        if not self.carbon_meta_maps:
            return ''

        def lookup(key, raw_idx):
            values = self.carbon_meta_maps.get(key, [])
            idx = int(round(float(raw_idx)))
            if idx < 0 or idx >= len(values):
                return 'Unknown'
            return str(values[idx])

        facility_id = lookup('facility_id', meta_ids[0])
        unit_id = lookup('unit_id', meta_ids[1])
        fuel_type = lookup('fuel_type', meta_ids[2])
        unit_type = lookup('unit_type', meta_ids[3])
        return (
            f"Unit context: facility {facility_id}, unit {unit_id}, "
            f"primary fuel type {fuel_type}, unit type {unit_type}. "
        )


class ReprogrammingLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_keys=None, d_llm=None, attention_dropout=0.1):
        super(ReprogrammingLayer, self).__init__()

        d_keys = d_keys or (d_model // n_heads)

        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.value_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.out_projection = nn.Linear(d_keys * n_heads, d_llm)
        self.n_heads = n_heads
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, target_embedding, source_embedding, value_embedding):
        B, L, _ = target_embedding.shape
        S, _ = source_embedding.shape
        H = self.n_heads

        target_embedding = self.query_projection(target_embedding).view(B, L, H, -1)
        source_embedding = self.key_projection(source_embedding).view(S, H, -1)
        value_embedding = self.value_projection(value_embedding).view(S, H, -1)

        out = self.reprogramming(target_embedding, source_embedding, value_embedding)

        out = out.reshape(B, L, -1)

        return self.out_projection(out)

    def reprogramming(self, target_embedding, source_embedding, value_embedding):
        B, L, H, E = target_embedding.shape

        scale = 1. / sqrt(E)

        scores = torch.einsum("blhe,she->bhls", target_embedding, source_embedding)

        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        reprogramming_embedding = torch.einsum("bhls,she->blhe", A, value_embedding)

        return reprogramming_embedding
