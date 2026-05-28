import argparse
import csv
import os

import matplotlib.pyplot as plt
import numpy as np

plt.switch_backend('agg')
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'legend.fontsize': 10,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
})


def read_prediction_csv(path):
    indices = []
    true_vals = []
    pred_vals = []
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            indices.append(int(row['index']))
            true_vals.append(float(row['true']))
            pred_vals.append(float(row['pred']))
    return np.asarray(indices), np.asarray(true_vals), np.asarray(pred_vals)


def save_merged_csv(path, x, true_vals, series):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        header = ['index', 'true'] + [label for label, _ in series]
        writer.writerow(header)
        for idx in range(len(x)):
            row = [int(x[idx]), float(true_vals[idx])]
            for _, pred in series:
                row.append(float(pred[idx]))
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description='Merge multiple prediction CSV files into one paper-ready figure')
    parser.add_argument('--csv1', required=True)
    parser.add_argument('--label1', required=True)
    parser.add_argument('--csv2', required=True)
    parser.add_argument('--label2', required=True)
    parser.add_argument('--csv3', required=True)
    parser.add_argument('--label3', required=True)
    parser.add_argument('--csv4', required=True)
    parser.add_argument('--label4', required=True)
    parser.add_argument('--out_png', required=True)
    parser.add_argument('--out_csv', default='')
    parser.add_argument('--title', default='')
    args = parser.parse_args()

    items = [
        (args.label1, args.csv1),
        (args.label2, args.csv2),
        (args.label3, args.csv3),
        (args.label4, args.csv4),
    ]

    x_ref = None
    true_ref = None
    series = []

    for label, path in items:
        x, true_vals, pred_vals = read_prediction_csv(path)
        if x_ref is None:
            x_ref = x
            true_ref = true_vals
        else:
            if len(x) != len(x_ref) or not np.array_equal(x, x_ref):
                raise ValueError(f'Index mismatch detected in {path}')
            if not np.allclose(true_vals, true_ref, atol=1e-4, rtol=1e-6):
                raise ValueError(f'True-value mismatch detected in {path}')
        series.append((label, pred_vals))

    out_dir = os.path.dirname(args.out_png)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    if args.out_csv:
        out_csv_dir = os.path.dirname(args.out_csv)
        if out_csv_dir:
            os.makedirs(out_csv_dir, exist_ok=True)
        save_merged_csv(args.out_csv, x_ref, true_ref, series)

    colors = {
        'True': '#1A1A1A',
        args.label1: '#8C8C8C',
        args.label2: '#4E79A7',
        args.label3: '#59A14F',
        args.label4: '#E15759',
    }

    fig, ax = plt.subplots(figsize=(13.2, 5.2), constrained_layout=True)

    ax.plot(x_ref, true_ref, color=colors['True'], linewidth=2.4, label='True')
    for label, pred in series:
        line_width = 1.9 if label == args.label4 else 1.45
        ax.plot(x_ref, pred, linewidth=line_width, label=label, color=colors.get(label, None))

    if args.title:
        ax.set_title(args.title, pad=10)
    ax.set_xlabel('Test sample index')
    ax.set_ylabel('CO2 mass (short tons)')
    ax.grid(True, color='#D9D9D9', linewidth=0.7, alpha=0.8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#444444')
    ax.spines['bottom'].set_color('#444444')
    ax.margins(x=0.01)
    ax.legend(
        loc='lower center',
        bbox_to_anchor=(0.5, 1.02),
        frameon=False,
        ncol=5,
        handlelength=2.8,
        columnspacing=1.4,
        handletextpad=0.6,
        borderaxespad=0.0,
    )

    fig.savefig(args.out_png, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f'Saved figure: {args.out_png}')
    if args.out_csv:
        print(f'Saved merged CSV: {args.out_csv}')


if __name__ == '__main__':
    main()
