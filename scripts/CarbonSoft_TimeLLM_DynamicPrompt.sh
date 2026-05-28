model_name=TimeLLM
llm_model=LLAMA
llm_dim=4096
llm_layers=4
use_prompt=1
use_dynamic_prompt=1

train_epochs=10
learning_rate=0.0005

num_process=1
batch_size=2
d_model=32
d_ff=128
n_heads=4

comment='CS-TLLM-Dyn-57703-CT02'

accelerate launch --mixed_precision bf16 --num_processes $num_process run_main.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path "./dataset/carbon emission/" \
  --data_path "facility_57703_unit_CT02.csv" \
  --model_id CS_TLLM_57703_CT02 \
  --model $model_name \
  --data CarbonSoft \
  --features M \
  --target "CO2 Mass (short tons)" \
  --seq_len 24 \
  --label_len 1 \
  --pred_len 1 \
  --enc_in 1 \
  --dec_in 1 \
  --c_out 1 \
  --des 'Exp' \
  --itr 1 \
  --d_model $d_model \
  --d_ff $d_ff \
  --n_heads $n_heads \
  --batch_size $batch_size \
  --learning_rate $learning_rate \
  --llm_model $llm_model \
  --llm_dim $llm_dim \
  --llm_layers $llm_layers \
  --train_epochs $train_epochs \
  --model_comment $comment \
  --num_workers 0 \
  --prompt_domain $use_prompt \
  --carbon_dynamic_prompt $use_dynamic_prompt \
  --carbon_date_col "Date" \
  --carbon_hour_col "Hour" \
  --carbon_op_time_col "Operating Time" \
  --carbon_load_col "Gross Load (MW)" \
  --carbon_target_col "CO2 Mass (short tons)" \
  --carbon_split_train 0.6 \
  --carbon_split_val 0.2
