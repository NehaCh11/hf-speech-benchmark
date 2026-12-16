"""The deep architectures compared on Voice_HF.

Each was picked for a different inductive bias. The first six are the ones
compared across feature sets in Table A.1:

    MLP          plain feed-forward baseline
    ResNetMLP    residual feed-forward, pre-activation blocks
    CNN1D        local patterns along the ordered functional vector
    BiLSTM       sequential dependencies over a pseudo-sequence
    Transformer  attention over the whole vector
    Hybrid       parallel BiLSTM and Transformer branches with a fusion head

Five more are included because the augmentation table averages over eleven
architectures:

    GRU            gated recurrence with no separate cell state
    TCN            dilated causal convolutions
    FTTransformer  per-feature tokens with a CLS token
    SNN            self-normalizing SELU network
    AutoInt        self-attentive feature interactions

Input views
-----------
Models declare which view they take through ``INPUT_VIEW``:

    'flat'  (B, d)
    'seq'   (B, T, ceil(d / T))

The sequence view is a pseudo-sequence. openSMILE functionals are not a time
series, so the vector is chunked into T contiguous segments. The "time" axis
carries feature-block ordering rather than real time, which is worth
remembering before reading anything into the recurrence or the attention
weights.

Every model ends in a sigmoid and is trained with ``nn.BCELoss``.
"""

import torch
import torch.nn as nn


class MLP(nn.Module):
    """Feed-forward baseline."""

    INPUT_VIEW = "flat"

    def __init__(self, input_dim, hidden_dims=(256, 128, 64), dropout=0.3):
        super().__init__()
        layers = []
        prev = input_dim
        for width in hidden_dims:
            layers += [
                nn.Linear(prev, width),
                nn.BatchNorm1d(width),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            prev = width
        layers += [nn.Linear(prev, 1), nn.Sigmoid()]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class _ResBlock(nn.Module):
    """Pre-activation residual block."""

    def __init__(self, dim, hidden, dropout):
        super().__init__()
        self.body = nn.Sequential(
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Linear(dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )

    def forward(self, x):
        return x + self.body(x)


class ResNetMLP(nn.Module):
    """Stem, then N residual blocks, then a classification head."""

    INPUT_VIEW = "flat"

    def __init__(self, input_dim, width=128, n_blocks=3, expansion=2, dropout=0.3):
        super().__init__()
        self.stem = nn.Linear(input_dim, width)
        self.blocks = nn.Sequential(
            *[_ResBlock(width, width * expansion, dropout) for _ in range(n_blocks)]
        )
        self.head = nn.Sequential(
            nn.BatchNorm1d(width),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(width, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.head(self.blocks(self.stem(x))).squeeze(-1)


class CNN1D(nn.Module):
    """1D convolutions over the functional vector, treated as one channel."""

    INPUT_VIEW = "flat"

    def __init__(self, input_dim, channels=(32, 64, 128), kernel_size=5, dropout=0.3):
        super().__init__()
        blocks = []
        in_ch = 1
        for ch in channels:
            blocks += [
                nn.Conv1d(in_ch, ch, kernel_size=kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(ch),
                nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Dropout(dropout),
            ]
            in_ch = ch
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_ch, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.head(self.pool(self.features(x.unsqueeze(1)))).squeeze(-1)


class BiLSTM(nn.Module):
    """Bidirectional LSTM; the two final hidden states are concatenated."""

    INPUT_VIEW = "seq"

    def __init__(self, input_dim, hidden_dim=128, num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        h = torch.cat([h_n[-2], h_n[-1]], dim=1)
        return self.head(h).squeeze(-1)


class TransformerEncoder(nn.Module):
    """Transformer encoder with learned positions and mean pooling."""

    INPUT_VIEW = "seq"

    def __init__(self, input_dim, d_model=64, nhead=4, num_layers=2, dropout=0.3,
                 max_len=64):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        self.pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.1)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        z = self.proj(x)
        z = z + self.pos[:, : z.size(1), :]
        return self.head(self.encoder(z).mean(dim=1)).squeeze(-1)


class Hybrid(nn.Module):
    """BiLSTM and Transformer branches run in parallel, then fused."""

    INPUT_VIEW = "seq"

    def __init__(self, input_dim, lstm_hidden=64, d_model=64, nhead=4,
                 num_lstm_layers=2, num_transformer_layers=2, dropout=0.3,
                 max_len=64):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim,
            lstm_hidden,
            num_layers=num_lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_lstm_layers > 1 else 0.0,
        )
        self.proj = nn.Linear(input_dim, d_model)
        self.pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.1)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_transformer_layers)
        self.head = nn.Sequential(
            nn.Linear(lstm_hidden * 2 + d_model, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        h_lstm = torch.cat([h_n[-2], h_n[-1]], dim=1)
        z = self.proj(x)
        z = z + self.pos[:, : z.size(1), :]
        h_attn = self.encoder(z).mean(dim=1)
        return self.head(torch.cat([h_lstm, h_attn], dim=1)).squeeze(-1)


class GRUNet(nn.Module):
    """Bidirectional GRU (Cho et al., 2014).

    A gated recurrent alternative to the BiLSTM with fewer parameters, which
    tests whether the LSTM's separate cell state buys anything on sequences
    this short.
    """

    INPUT_VIEW = "seq"

    def __init__(self, input_dim, hidden_dim=128, num_layers=2, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        _, h_n = self.gru(x)
        h = torch.cat([h_n[-2], h_n[-1]], dim=1)
        return self.head(h).squeeze(-1)


class _Chomp1d(nn.Module):
    """Trim the right-hand padding that keeps a dilated convolution causal."""

    def __init__(self, chomp):
        super().__init__()
        self.chomp = chomp

    def forward(self, x):
        return x[:, :, : -self.chomp].contiguous() if self.chomp > 0 else x


class _TCNBlock(nn.Module):
    def __init__(self, c_in, c_out, kernel_size, dilation, dropout):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(c_in, c_out, kernel_size, padding=pad, dilation=dilation),
            _Chomp1d(pad),
            nn.BatchNorm1d(c_out),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(c_out, c_out, kernel_size, padding=pad, dilation=dilation),
            _Chomp1d(pad),
            nn.BatchNorm1d(c_out),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else None

    def forward(self, x):
        residual = x if self.downsample is None else self.downsample(x)
        return torch.relu(self.net(x) + residual)


class TCN(nn.Module):
    """Temporal convolutional network (Bai et al., 2018).

    Dilated causal convolutions give a receptive field that grows
    exponentially with depth while keeping a feed-forward gradient path.
    """

    INPUT_VIEW = "seq"

    def __init__(self, input_dim, channels=(64, 64, 64), kernel_size=3, dropout=0.3):
        super().__init__()
        blocks, c_in = [], input_dim
        for depth, c_out in enumerate(channels):
            blocks.append(_TCNBlock(c_in, c_out, kernel_size, 2 ** depth, dropout))
            c_in = c_out
        self.tcn = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.Linear(c_in, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        z = self.tcn(x.transpose(1, 2))     # (B, channels, T)
        return self.head(z.mean(dim=2)).squeeze(-1)


class FTTransformer(nn.Module):
    """Feature-tokenizer Transformer for tabular data (Gorishniy et al., 2021).

    Each scalar feature gets its own embedding, a learned CLS token is
    prepended, and attention runs over the feature tokens. The CLS
    representation drives the head.
    """

    INPUT_VIEW = "flat"

    def __init__(self, input_dim, d_token=32, nhead=4, num_layers=2, dropout=0.3):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(input_dim, d_token) * 0.02)
        self.bias = nn.Parameter(torch.zeros(input_dim, d_token))
        self.cls = nn.Parameter(torch.randn(1, 1, d_token) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=nhead,
            dim_feedforward=d_token * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_token),
            nn.Linear(d_token, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        tokens = x.unsqueeze(-1) * self.weight + self.bias
        cls = self.cls.expand(x.size(0), -1, -1)
        z = self.encoder(torch.cat([cls, tokens], dim=1))
        return self.head(z[:, 0]).squeeze(-1)


class SNN(nn.Module):
    """Self-normalizing network (Klambauer et al., 2017).

    SELU activations with alpha dropout and LeCun normal initialisation keep
    activations near zero mean and unit variance without batch normalisation,
    which suits small tabular datasets.
    """

    INPUT_VIEW = "flat"

    def __init__(self, input_dim, hidden_dims=(256, 128, 64), dropout=0.1):
        super().__init__()
        layers, prev = [], input_dim
        for width in hidden_dims:
            linear = nn.Linear(prev, width)
            nn.init.normal_(linear.weight, 0.0, (1.0 / prev) ** 0.5)
            nn.init.zeros_(linear.bias)
            layers += [linear, nn.SELU(), nn.AlphaDropout(dropout)]
            prev = width
        layers += [nn.Linear(prev, 1), nn.Sigmoid()]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class AutoInt(nn.Module):
    """Automatic feature interaction learning (Song et al., 2019).

    Features are embedded as tokens and passed through residual self-attentive
    interaction layers, so attention models explicit higher-order interactions
    between features.
    """

    INPUT_VIEW = "flat"

    def __init__(self, input_dim, d_token=16, nhead=2, num_layers=3, dropout=0.1):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(input_dim, d_token) * 0.02)
        self.bias = nn.Parameter(torch.zeros(input_dim, d_token))
        self.attention = nn.ModuleList([
            nn.MultiheadAttention(d_token, nhead, dropout=dropout, batch_first=True)
            for _ in range(num_layers)
        ])
        self.projection = nn.ModuleList(
            [nn.Linear(d_token, d_token) for _ in range(num_layers)]
        )
        self.head = nn.Sequential(
            nn.Linear(d_token, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        z = x.unsqueeze(-1) * self.weight + self.bias
        for attention, projection in zip(self.attention, self.projection):
            attended, _ = attention(z, z, z)
            z = torch.relu(projection(z) + attended)
        return self.head(z.mean(dim=1)).squeeze(-1)


# Name -> (class, constructor kwargs, learning rate). The learning rate lives
# here because it was tuned per architecture, not globally.
ARCHITECTURES = {
    "MLP": (MLP, {"hidden_dims": (256, 128, 64), "dropout": 0.3}, 1e-3),
    "ResNetMLP": (ResNetMLP, {"width": 128, "n_blocks": 3, "dropout": 0.3}, 1e-3),
    "CNN1D": (CNN1D, {"channels": (32, 64, 128), "kernel_size": 5,
                      "dropout": 0.3}, 1e-3),
    "BiLSTM": (BiLSTM, {"hidden_dim": 128, "num_layers": 2, "dropout": 0.3}, 1e-3),
    "Transformer": (TransformerEncoder, {"d_model": 64, "nhead": 4, "num_layers": 2,
                                         "dropout": 0.3}, 1e-3),
    "Hybrid": (Hybrid, {"lstm_hidden": 64, "d_model": 64, "nhead": 4,
                        "num_lstm_layers": 2, "num_transformer_layers": 2,
                        "dropout": 0.3}, 5e-4),
    "GRU": (GRUNet, {"hidden_dim": 128, "num_layers": 2, "dropout": 0.3}, 1e-3),
    "TCN": (TCN, {"channels": (64, 64, 64), "kernel_size": 3, "dropout": 0.3}, 1e-3),
    "FTTransformer": (FTTransformer, {"d_token": 32, "nhead": 4, "num_layers": 2,
                                      "dropout": 0.3}, 1e-3),
    "SNN": (SNN, {"hidden_dims": (256, 128, 64), "dropout": 0.1}, 1e-3),
    "AutoInt": (AutoInt, {"d_token": 16, "nhead": 2, "num_layers": 3,
                          "dropout": 0.1}, 1e-3),
}

# The six architectures compared across feature sets in Table A.1.
SIX_ARCHITECTURES = ["MLP", "ResNetMLP", "CNN1D", "BiLSTM", "Transformer", "Hybrid"]

# The eleven averaged in the final row of the augmentation table.
ELEVEN_ARCHITECTURES = SIX_ARCHITECTURES + [
    "GRU", "TCN", "FTTransformer", "SNN", "AutoInt",
]
