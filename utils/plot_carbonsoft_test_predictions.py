import argparse
import csv
import os
import pickle
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import models
from data_provider.data_factory import data_provider
from utils.tools import load_content

plt.switch_backend('agg')


def build_parser():
    parser = argparse.ArgumentParser(description='Plot CarbonSoft test predictions from saved checkpoints')

    parser.add_argument('--task_name', type=str, default='long_term_forecast')
    parser.add_argument('--model_id', type=str, required=True)
    parser.add_argument('--model_comment', type=str, required=True)
    parser.add_argument('--model', type=str, required=True,
                        choices=['TimeLLM', 'CarbonTransformer', 'LSTM', 'RidgeRegression', 'LightGBM'])
    parser.add_argument('--itr_index', type=int, default=0)

    parser.add_argument('--data', type=str, default='CarbonSoft')
    parser.add_argument('--root_path', type=str, default='./dataset')
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--features', type=str, default='M')
    parser.add_argument('--target', type=str, default='CO2 Mass (short tons)')
    parser.add_argument('--freq', type=str, default='h')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/')
    parser.add_argument('--checkpoint_path', type=str, default='')
    parser.add_argument('--percent', type=int, default=100)
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly')

    parser.add_argument('--carbon_date_col', type=str, default='Date')
    parser.add_argument('--carbon_hour_col', type=str, default='Hour')
    parser.add_argument('--carbon_op_time_col', type=str, default='Operating Time')
    parser.add_argument('--carbon_load_col', type=str, default='Gross Load (MW)')
    parser.add_argument('--carbon_target_col', type=str, default='CO2 Mass (short tons)')
    parser.add_argument('--carbon_split_train', type=float, default=0.6)
    parser.add_argument('--carbon_split_val', type=float, default=0.2)
    parser.add_argument('--carbon_dynamic_prompt', type=int, default=0)
    parser.add_argument('--carbon_eval_mode', type=str, default='single',
                        choices=['single', 'leave_one_unit_out', 'few_shot_transfer'])
    parser.add_argument('--carbon_multi_paths', type=str, default='')
    parser.add_argument('--carbon_holdout_path', type=str, default='')
    parser.add_argument('--carbon_fewshot_ratio', type=float, default=0.05)
    parser.add_argument('--carbon_use_unit_meta', type=int, default=0)

    parser.add_argument('--seq_len', type=int, default=24)
    parser.add_argument('--label_len', type=int, default=1)
    parser.add_argument('--pred_len', type=int, default=1)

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
    parser.add_argument('--embed', type=str, default='timeF')
    parser.add_argument('--activation', type=str, default='gelu')
    parser.add_argument('--output_attention', action='store_true')
    parser.add_argument('--patch_len', type=int, default=16)
    parser.add_argument('--stride', type=int, default=8)
    parser.add_argument('--prompt_domain', type=int, default=0)
    parser.add_argument('--no_prompt', type=int, default=0)
    parser.add_argument('--llm_model', type=str, default='LLAMA')
    parser.add_argument('--llm_dim', type=int, default=4096)
    parser.add_argument('--llm_layers', type=int, default=4)

    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--des', type=str, default='Exp')
    parser.add_argument('--use_amp', action='store_true', default=False)

    parser.add_argument('--lgb_n_estimators', type=int, default=300)
    parser.add_argument('--lgb_learning_rate', type=float, default=0.05)
    parser.add_argument('--lgb_num_leaves', type=int, default=31)
    parser.add_argument('--lgb_max_depth', type=int, default=-1)
    parser.add_argument('--lgb_subsample', type=float, default=1.0)
    parser.add_argument('--lgb_colsample_bytree', type=float, default=1.0)
    parser.add_argument('--lgb_reg_alpha', type=float, default=0.0)
    parser.add_argument('--lgb_reg_lambda', type=float, default=0.0)
    parser.add_argument('--ridge_alpha', type=float, default=1.0)

    parser.add_argument('--out_dir', type=str, default='./results/prediction_plots')
    parser.add_argument('--plot_title', type=str, default='')
    parser.add_argument('--zoom_start', type=int, default=-1)
    parser.add_argument('--zoom_len', type=int, default=0)
    return parser


def build_setting(args):
    return '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_{}_{}'.format(
        args.task_name,
        args.model_id,
        args.model,
        args.data,
        args.features,
        args.seq_len,
        args.label_len,
        args.pred_len,
        args.d_model,
        args.n_heads,
        args.e_layers,
        args.d_layers,
        args.d_ff,
        args.factor,
        args.embed,
        args.des,
        args.itr_index)


def build_checkpoint_dir(args):
    if args.checkpoint_path:
        return args.checkpoint_path
    setting = build_setting(args)
    return os.path.join(args.checkpoints, setting + '-' + args.model_comment)


def build_classical_dataset(dataset):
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
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def collect_classical_predictions(dataset, checkpoint_dir):
    checkpoint_path = os.path.join(checkpoint_dir, 'checkpoint')
    with open(checkpoint_path, 'rb') as f:
        model = pickle.load(f)

    x, y = build_classical_dataset(dataset)
    pred = np.asarray(model.predict(x), dtype=np.float32).reshape(-1, 1)
    true = y.reshape(-1, 1)

    if hasattr(dataset, 'inverse_transform'):
        pred = dataset.inverse_transform(pred)
        true = dataset.inverse_transform(true)
    return pred.reshape(-1), true.reshape(-1)


def build_neural_model(args):
    if args.model == 'TimeLLM':
        return models.TimeLLM.Model(args).float()
    if args.model == 'CarbonTransformer':
        return models.CarbonTransformer.Model(args).float()
    if args.model == 'LSTM':
        return models.LSTM.Model(args).float()
    raise ValueError(f'Unsupported neural model: {args.model}')


def collect_neural_predictions(args, model, data_loader, device):
    preds = []
    trues = []
    model.eval()
    with torch.no_grad():
        for batch_x, batch_y, batch_x_mark, batch_y_mark in data_loader:
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)
            batch_x_mark = batch_x_mark.float().to(device)
            batch_y_mark = batch_y_mark.float().to(device)

            dec_inp = torch.zeros_like(batch_y[:, -args.pred_len:, :]).float().to(device)
            dec_inp = torch.cat([batch_y[:, :args.label_len, :], dec_inp], dim=1).float().to(device)

            if args.output_attention:
                outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
            else:
                outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

            f_dim = -1 if args.features == 'MS' else 0
            outputs = outputs[:, -args.pred_len:, f_dim:]
            batch_y = batch_y[:, -args.pred_len:, f_dim:]

            preds.append(outputs.detach().cpu().reshape(-1, outputs.shape[-1]).numpy())
            trues.append(batch_y.detach().cpu().reshape(-1, batch_y.shape[-1]).numpy())

    pred = np.concatenate(preds, axis=0)
    true = np.concatenate(trues, axis=0)

    if hasattr(data_loader.dataset, 'inverse_transform'):
        pred = data_loader.dataset.inverse_transform(pred)
        true = data_loader.dataset.inverse_transform(true)
    return pred.reshape(-1), true.reshape(-1)


def compute_metrics(pred, true):
    mae = float(np.mean(np.abs(pred - true)))
    rmse = float(np.sqrt(np.mean((pred - true) ** 2)))
    ss_res = float(np.sum((true - pred) ** 2))
    ss_tot = float(np.sum((true - np.mean(true)) ** 2))
    r2 = float(1.0 - ss_res / (ss_tot + 1e-8))
    return mae, rmse, r2


def save_csv(csv_path, pred, true):
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['index', 'true', 'pred', 'error'])
        for idx, (t, p) in enumerate(zip(true, pred)):
            writer.writerow([idx, float(t), float(p), float(p - t)])


def plot_series(png_path, pred, true, title, zoom_start=-1, zoom_len=0):
    if zoom_start >= 0 and zoom_len > 0:
        end = min(len(true), zoom_start + zoom_len)
        x = np.arange(zoom_start, end)
        true_plot = true[zoom_start:end]
        pred_plot = pred[zoom_start:end]
    else:
        x = np.arange(len(true))
        true_plot = true
        pred_plot = pred

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(x, true_plot, label='True', color='black', linewidth=2.0)
    ax.plot(x, pred_plot, label='Pred', color='tab:red', linewidth=1.6)
    ax.set_xlabel('Test sample index')
    ax.set_ylabel('CO2 Mass (short tons)')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(png_path, dpi=220, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = build_parser()
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    _, test_loader = data_provider(args, 'test')
    test_data = test_loader.dataset

    meta_source = test_data if hasattr(test_data, 'meta_maps') else None
    args.carbon_meta_maps = getattr(meta_source, 'meta_maps', {})

    if args.model == 'TimeLLM' and args.prompt_domain:
        args.content = load_content(args)
    else:
        args.content = ''

    checkpoint_dir = build_checkpoint_dir(args)
    if not os.path.exists(checkpoint_dir):
        raise FileNotFoundError(f'Checkpoint directory not found: {checkpoint_dir}')

    base_name = '{}-{}'.format(args.model_id, args.model_comment)
    csv_path = os.path.join(args.out_dir, base_name + '.csv')
    png_path = os.path.join(args.out_dir, base_name + '.png')

    if args.model in ['RidgeRegression', 'LightGBM']:
        pred, true = collect_classical_predictions(test_data, checkpoint_dir)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = build_neural_model(args).to(device)
        checkpoint_path = os.path.join(checkpoint_dir, 'checkpoint')
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)
        pred, true = collect_neural_predictions(args, model, test_loader, device)

    mae, rmse, r2 = compute_metrics(pred, true)
    save_csv(csv_path, pred, true)

    title = args.plot_title or f'{args.model_comment} | Test MAE={mae:.4f}, RMSE={rmse:.4f}, R2={r2:.4f}'
    plot_series(png_path, pred, true, title, zoom_start=args.zoom_start, zoom_len=args.zoom_len)

    print(f'Checkpoint dir: {checkpoint_dir}')
    print(f'Saved CSV: {csv_path}')
    print(f'Saved PNG: {png_path}')
    print(f'Test MAE: {mae:.4f}')
    print(f'Test RMSE: {rmse:.4f}')
    print(f'Test R2: {r2:.4f}')


if __name__ == '__main__':
    main()
