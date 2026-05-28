import argparse
import os
import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import models
from data_provider.data_loader import Dataset_CarbonSoft, Dataset_CarbonSoftMulti
from utils.tools import load_content


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate CarbonSoft checkpoints by operating regime')

    parser.add_argument('--model', type=str, required=True,
                        choices=['TimeLLM', 'CarbonTransformer', 'LSTM', 'RidgeRegression', 'LightGBM'])
    parser.add_argument('--checkpoint_path', type=str, required=True,
                        help='path to checkpoint file or checkpoint directory')
    parser.add_argument('--display_name', type=str, default='',
                        help='name shown in outputs; defaults to checkpoint folder name')

    parser.add_argument('--root_path', type=str, default='./dataset/carbon emission/')
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--seq_len', type=int, default=24)
    parser.add_argument('--label_len', type=int, default=1)
    parser.add_argument('--pred_len', type=int, default=1)
    parser.add_argument('--features', type=str, default='M')
    parser.add_argument('--target', type=str, default='CO2 Mass (short tons)')
    parser.add_argument('--freq', type=str, default='h')
    parser.add_argument('--embed', type=str, default='timeF')

    parser.add_argument('--enc_in', type=int, default=1)
    parser.add_argument('--dec_in', type=int, default=1)
    parser.add_argument('--c_out', type=int, default=1)
    parser.add_argument('--d_model', type=int, default=32)
    parser.add_argument('--n_heads', type=int, default=4)
    parser.add_argument('--e_layers', type=int, default=2)
    parser.add_argument('--d_layers', type=int, default=1)
    parser.add_argument('--d_ff', type=int, default=128)
    parser.add_argument('--factor', type=int, default=1)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--activation', type=str, default='gelu')
    parser.add_argument('--patch_len', type=int, default=16)
    parser.add_argument('--stride', type=int, default=8)

    parser.add_argument('--llm_model', type=str, default='LLAMA')
    parser.add_argument('--llm_dim', type=int, default=4096)
    parser.add_argument('--llm_layers', type=int, default=4)
    parser.add_argument('--prompt_domain', type=int, default=0)
    parser.add_argument('--carbon_dynamic_prompt', type=int, default=0)
    parser.add_argument('--carbon_eval_mode', type=str, default='single',
                        choices=['single', 'leave_one_unit_out', 'few_shot_transfer'])
    parser.add_argument('--carbon_multi_paths', type=str, default='')
    parser.add_argument('--carbon_holdout_path', type=str, default='')
    parser.add_argument('--carbon_fewshot_ratio', type=float, default=0.05)
    parser.add_argument('--carbon_use_unit_meta', type=int, default=0)

    parser.add_argument('--carbon_date_col', type=str, default='Date')
    parser.add_argument('--carbon_hour_col', type=str, default='Hour')
    parser.add_argument('--carbon_op_time_col', type=str, default='Operating Time')
    parser.add_argument('--carbon_load_col', type=str, default='Gross Load (MW)')
    parser.add_argument('--carbon_target_col', type=str, default='CO2 Mass (short tons)')
    parser.add_argument('--carbon_split_train', type=float, default=0.6)
    parser.add_argument('--carbon_split_val', type=float, default=0.2)

    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--use_amp', action='store_true', default=False)
    parser.add_argument('--output_attention', action='store_true')

    parser.add_argument('--regime_eps', type=float, default=1.0)
    parser.add_argument('--startup_threshold', type=float, default=5.0)
    parser.add_argument('--ramp_abs_delta', type=float, default=10.0)
    parser.add_argument('--ramp_ratio_delta', type=float, default=0.15)
    parser.add_argument('--stable_cv', type=float, default=0.05)

    parser.add_argument('--output_csv', type=str, default='')
    parser.add_argument('--save_predictions', action='store_true',
                        help='also save per-sample predictions and regime labels')

    return parser.parse_args()


def resolve_checkpoint_path(path):
    if os.path.isdir(path):
        return os.path.join(path, 'checkpoint')
    return path


def resolve_display_name(args):
    if args.display_name:
        return args.display_name
    path = args.checkpoint_path
    if os.path.isdir(path):
        return os.path.basename(os.path.normpath(path))
    return os.path.basename(os.path.dirname(path)) or os.path.basename(path)


def build_dataset(args):
    dataset_cls = Dataset_CarbonSoft if args.carbon_eval_mode == 'single' else Dataset_CarbonSoftMulti
    return dataset_cls(
        root_path=args.root_path,
        data_path=args.data_path,
        flag='test',
        size=[args.seq_len, args.label_len, args.pred_len],
        features=args.features,
        target=args.target,
        timeenc=1 if args.embed == 'timeF' else 0,
        freq=args.freq,
        date_col=args.carbon_date_col,
        hour_col=args.carbon_hour_col,
        op_time_col=args.carbon_op_time_col,
        load_col=args.carbon_load_col,
        target_col=args.carbon_target_col,
        split_train=args.carbon_split_train,
        split_val=args.carbon_split_val,
        include_state_prompt_features=bool(
            args.model == 'TimeLLM' and (args.carbon_dynamic_prompt or args.carbon_use_unit_meta)
        ),
        data_paths=args.carbon_multi_paths,
        holdout_path=args.carbon_holdout_path,
        eval_mode=args.carbon_eval_mode,
        fewshot_ratio=args.carbon_fewshot_ratio,
        include_unit_meta=bool(args.carbon_use_unit_meta),
    )


def classify_regime(load_window, args):
    load = np.asarray(load_window, dtype=np.float32)
    recent6 = load[-6:] if load.shape[0] >= 6 else load
    current = float(load[-1])
    prev = float(load[-2]) if load.shape[0] > 1 else current
    recent_mean = float(np.mean(recent6))
    recent_std = float(np.std(recent6))
    ramp_thresh = max(args.ramp_abs_delta, args.ramp_ratio_delta * max(recent_mean, 1.0))

    if np.max(load) <= args.regime_eps:
        return 'shutdown'
    if prev <= args.regime_eps and current > args.startup_threshold:
        return 'startup'
    if current - recent_mean > ramp_thresh:
        return 'ramp_up'
    if recent_mean - current > ramp_thresh:
        return 'ramp_down'
    if np.all(recent6 > args.regime_eps) and recent_std / (recent_mean + 1e-6) < args.stable_cv:
        return 'stable'
    return 'fluctuating'


def collect_regimes(dataset, args):
    regimes = []
    for idx in range(len(dataset)):
        if hasattr(dataset, 'get_raw_load_window'):
            load_window = dataset.get_raw_load_window(idx)
        else:
            load_window = dataset.raw_load[idx:idx + args.seq_len, 0]
        regimes.append(classify_regime(load_window, args))
    return regimes


def build_neural_config(args):
    cfg = SimpleNamespace(
        task_name='long_term_forecast',
        pred_len=args.pred_len,
        seq_len=args.seq_len,
        label_len=args.label_len,
        features=args.features,
        enc_in=args.enc_in,
        dec_in=args.dec_in,
        c_out=args.c_out,
        d_model=args.d_model,
        n_heads=args.n_heads,
        e_layers=args.e_layers,
        d_layers=args.d_layers,
        d_ff=args.d_ff,
        factor=args.factor,
        dropout=args.dropout,
        activation=args.activation,
        patch_len=args.patch_len,
        stride=args.stride,
        llm_model=args.llm_model,
        llm_dim=args.llm_dim,
        llm_layers=args.llm_layers,
        prompt_domain=args.prompt_domain,
        carbon_dynamic_prompt=args.carbon_dynamic_prompt,
        carbon_use_unit_meta=args.carbon_use_unit_meta,
        carbon_meta_maps=getattr(args, 'carbon_meta_maps', {}),
        data='CarbonSoft',
        content='',
    )
    if args.model == 'TimeLLM' and args.prompt_domain:
        cfg.content = load_content(SimpleNamespace(data='CarbonSoft'))
    return cfg


def build_model(args):
    cfg = build_neural_config(args)
    if args.model == 'TimeLLM':
        return models.TimeLLM.Model(cfg).float()
    if args.model == 'CarbonTransformer':
        return models.CarbonTransformer.Model(cfg).float()
    if args.model == 'LSTM':
        return models.LSTM.Model(cfg).float()
    raise ValueError(f'Unsupported neural model: {args.model}')


def predict_neural(args, dataset):
    checkpoint_path = resolve_checkpoint_path(args.checkpoint_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = build_model(args)
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )

    preds = []
    trues = []
    with torch.no_grad():
        for batch_x, batch_y, batch_x_mark, batch_y_mark in loader:
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)
            batch_x_mark = batch_x_mark.float().to(device)
            batch_y_mark = batch_y_mark.float().to(device)

            dec_inp = torch.zeros_like(batch_y[:, -args.pred_len:, :]).float().to(device)
            dec_inp = torch.cat([batch_y[:, :args.label_len, :], dec_inp], dim=1).float().to(device)

            if args.use_amp and device.type == 'cuda':
                with torch.cuda.amp.autocast():
                    outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
            else:
                outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

            if args.output_attention:
                outputs = outputs[0]

            f_dim = -1 if args.features == 'MS' else 0
            outputs = outputs[:, -args.pred_len:, f_dim:]
            target = batch_y[:, -args.pred_len:, f_dim:]

            preds.append(outputs.detach().cpu().reshape(-1, outputs.shape[-1]).numpy())
            trues.append(target.detach().cpu().reshape(-1, target.shape[-1]).numpy())

    return np.concatenate(preds, axis=0), np.concatenate(trues, axis=0)


def predict_classical(args, dataset):
    checkpoint_path = resolve_checkpoint_path(args.checkpoint_path)
    with open(checkpoint_path, 'rb') as f:
        model = pickle.load(f)

    xs = []
    ys = []
    static_cards = getattr(dataset, 'static_feature_cardinalities', None)
    for idx in range(len(dataset)):
        seq_x, seq_y, _, _ = dataset[idx]
        flat_x = seq_x.reshape(-1)
        if hasattr(dataset, 'get_static_features'):
            static_feats = dataset.get_static_features(idx)
            if static_feats is not None:
                static_feats = np.asarray(static_feats, dtype=np.int64).reshape(-1)
                if static_cards is not None and len(static_cards) == len(static_feats):
                    encoded_feats = []
                    for value, card in zip(static_feats, static_cards):
                        one_hot = np.zeros(int(card), dtype=np.float32)
                        one_hot[int(value)] = 1.0
                        encoded_feats.append(one_hot)
                    flat_x = np.concatenate([flat_x] + encoded_feats, axis=0)
                else:
                    flat_x = np.concatenate([flat_x, static_feats.astype(np.float32)], axis=0)
        xs.append(flat_x)
        ys.append(float(seq_y[-1, 0]))
    x = np.asarray(xs, dtype=np.float32)
    y = np.asarray(ys, dtype=np.float32).reshape(-1, 1)
    pred = np.asarray(model.predict(x), dtype=np.float32).reshape(-1, 1)
    return pred, y


def inverse_transform(dataset, pred, true):
    if hasattr(dataset, 'inverse_transform'):
        pred = dataset.inverse_transform(pred)
        true = dataset.inverse_transform(true)
    return pred.reshape(-1), true.reshape(-1)


def group_metrics(frame):
    rows = []
    regime_order = ['overall', 'shutdown', 'startup', 'ramp_up', 'ramp_down', 'stable', 'fluctuating']

    def compute(group_name, sub_df):
        pred = sub_df['pred'].to_numpy(dtype=np.float32)
        true = sub_df['true'].to_numpy(dtype=np.float32)
        mae = float(np.mean(np.abs(pred - true)))
        rmse = float(np.sqrt(np.mean((pred - true) ** 2)))
        ss_res = float(np.sum((true - pred) ** 2))
        ss_tot = float(np.sum((true - np.mean(true)) ** 2))
        r2 = float(1.0 - ss_res / (ss_tot + 1e-8)) if len(sub_df) >= 2 and ss_tot > 1e-8 else np.nan
        rows.append({
            'regime': group_name,
            'count': int(len(sub_df)),
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
        })

    compute('overall', frame)
    for regime in regime_order[1:]:
        sub_df = frame[frame['regime'] == regime]
        if len(sub_df) > 0:
            compute(regime, sub_df)

    return pd.DataFrame(rows)


def default_output_csv(display_name):
    out_dir = os.path.join('results', 'regime_metrics')
    os.makedirs(out_dir, exist_ok=True)
    safe_name = display_name.replace(' ', '_')
    return os.path.join(out_dir, f'{safe_name}.csv')


def main():
    args = parse_args()
    display_name = resolve_display_name(args)
    dataset = build_dataset(args)
    args.carbon_meta_maps = getattr(dataset, 'meta_maps', {})
    regimes = collect_regimes(dataset, args)

    if args.model in ['RidgeRegression', 'LightGBM']:
        pred_scaled, true_scaled = predict_classical(args, dataset)
    else:
        pred_scaled, true_scaled = predict_neural(args, dataset)

    pred, true = inverse_transform(dataset, pred_scaled, true_scaled)
    frame = pd.DataFrame({
        'model': display_name,
        'sample_idx': np.arange(len(pred)),
        'regime': regimes,
        'pred': pred,
        'true': true,
    })

    metrics_df = group_metrics(frame)
    metrics_df.insert(0, 'model', display_name)

    output_csv = args.output_csv or default_output_csv(display_name)
    output_dir = os.path.dirname(output_csv)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    metrics_df.to_csv(output_csv, index=False)

    if args.save_predictions:
        pred_dir = os.path.join('results', 'regime_predictions')
        os.makedirs(pred_dir, exist_ok=True)
        frame.to_csv(os.path.join(pred_dir, f'{display_name.replace(" ", "_")}.csv'), index=False)

    print(metrics_df.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    print(f'\nSaved regime metrics to {output_csv}')


if __name__ == '__main__':
    main()
