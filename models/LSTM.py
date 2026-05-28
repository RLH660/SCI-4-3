import torch.nn as nn


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.pred_len = configs.pred_len
        self.c_out = configs.c_out

        hidden_size = configs.d_model
        num_layers = configs.e_layers
        dropout = configs.dropout if num_layers > 1 else 0.0

        self.lstm = nn.LSTM(
            input_size=configs.enc_in,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(configs.dropout)
        self.head = nn.Linear(hidden_size, self.pred_len * self.c_out)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        _, (hidden, _) = self.lstm(x_enc)
        out = self.dropout(hidden[-1])
        out = self.head(out)
        return out.view(out.size(0), self.pred_len, self.c_out)
