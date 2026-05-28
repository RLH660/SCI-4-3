model_name=LSTM
train_epochs=100
learning_rate=0.0003

num_process=1
batch_size=64
d_model=128
d_ff=128
n_heads=4
e_layers=1

comment='CarbonSoft-LSTM-57703-CT02'

accelerate launch --num_processes $num_process run_main.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path "./dataset/carbon emission/" \
  --data_path "facility_57703_unit_CT02.csv" \
  --model_id CarbonSoft_57703_CT02_24_1 \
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
  --e_layers $e_layers \
  --batch_size $batch_size \
  --learning_rate $learning_rate \
  --train_epochs $train_epochs \
  --dropout 0.0 \
  --patience 10 \
  --lradj constant \
  --model_comment $comment \
  --num_workers 0 \
  --prompt_domain 0 \
  --carbon_date_col "Date" \
  --carbon_hour_col "Hour" \
  --carbon_op_time_col "Operating Time" \
  --carbon_load_col "Gross Load (MW)" \
  --carbon_target_col "CO2 Mass (short tons)" \
  --carbon_split_train 0.6 \
  --carbon_split_val 0.2
