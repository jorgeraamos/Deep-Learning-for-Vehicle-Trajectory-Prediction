import torch
import torch.nn as nn


class ConstantVelocityBaseline(nn.Module):
    """Model A: Extrapolación cinemática lineal p(t + k*dt) = p(t) + v(t) * (k*dt)."""

    def __init__(self, pred_len: int = 15, dt: float = 0.2):
        super().__init__()
        self.pred_len = pred_len
        taus = torch.arange(1, pred_len + 1, dtype=torch.float32) * dt
        self.register_buffer("taus", taus.view(1, pred_len, 1))

    def forward(self, target_hist, neighbors_hist=None, neighbor_mask=None):
        # target_hist: (B, T, 4) -> [x_rel, y_rel, vx, vy]; último paso tiene p(t)=0, v(t)=target_hist[:, -1, 2:4]
        v_t = target_hist[:, -1, 2:4].unsqueeze(1)  # (B, 1, 2)
        return v_t * self.taus  # (B, H, 2)


class TargetOnlyGRU(nn.Module):
    """Model B: Encoder-Decoder GRU que procesa únicamente el historial del vehículo objetivo."""

    def __init__(self, input_dim: int = 4, hidden_dim: int = 64, pred_len: int = 15, dropout: float = 0.1):
        super().__init__()
        self.pred_len = pred_len
        self.hidden_dim = hidden_dim

        self.encoder = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.decoder_cell = nn.GRUCell(2, hidden_dim)
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2),
        )

    def decode(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B, hidden_dim)
        batch_size = h.size(0)
        dec_in = torch.zeros(batch_size, 2, device=h.device, dtype=h.dtype)
        deltas = []

        for _ in range(self.pred_len):
            h = self.decoder_cell(dec_in, h)
            step_delta = self.out_proj(h)  # desplazamiento incremental (dx, dy)
            deltas.append(step_delta)
            dec_in = step_delta

        deltas = torch.stack(deltas, dim=1)  # (B, H, 2)
        return torch.cumsum(deltas, dim=1)   # posiciones acumuladas desde (0, 0)

    def forward(self, target_hist, neighbors_hist=None, neighbor_mask=None):
        _, h_n = self.encoder(target_hist)  # h_n: (1, B, hidden_dim)
        return self.decode(h_n.squeeze(0))


class NeighborHistoryEncoder(nn.Module):
    """Codificador compartido para el historial temporal de cada vecino."""

    def __init__(self, input_dim: int = 4, obs_len: int = 10, neigh_emb_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim * obs_len, 64),
            nn.ReLU(),
            nn.Linear(64, neigh_emb_dim),
            nn.ReLU(),
        )

    def forward(self, neighbors_hist: torch.Tensor) -> torch.Tensor:
        # neighbors_hist: (B, K, T, 4) -> (B, K, neigh_emb_dim)
        B, K, T, F = neighbors_hist.shape
        flat = neighbors_hist.reshape(B, K, T * F)
        return self.net(flat)


class ConcatInteractionGRU(TargetOnlyGRU):
    """
    Model C1: Codifica cada vecino con un MLP compartido y concatena los embeddings
    ordenados por distancia al vehículo objetivo.
    """

    def __init__(
        self,
        input_dim: int = 4,
        obs_len: int = 10,
        hidden_dim: int = 64,
        neigh_emb_dim: int = 32,
        max_neighbors: int = 6,
        pred_len: int = 15,
        dropout: float = 0.1,
    ):
        super().__init__(input_dim=input_dim, hidden_dim=hidden_dim, pred_len=pred_len, dropout=dropout)
        self.max_neighbors = max_neighbors
        self.neigh_encoder = NeighborHistoryEncoder(input_dim, obs_len, neigh_emb_dim)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim + max_neighbors * neigh_emb_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, target_hist, neighbors_hist, neighbor_mask):
        # neighbors_hist: (B, K, T, 4), neighbor_mask: (B, K)
        _, h_n = self.encoder(target_hist)
        h_target = h_n.squeeze(0)  # (B, hidden_dim)

        K = neighbors_hist.size(1)
        if K == 0:
            social_vec = torch.zeros(
                h_target.size(0),
                self.max_neighbors * self.neigh_encoder.net[-2].out_features,
                device=h_target.device,
            )
        else:
            n_emb = self.neigh_encoder(neighbors_hist)  # (B, K, neigh_emb_dim)
            n_emb = n_emb * neighbor_mask.unsqueeze(-1).float()  # anular padding

            # Si K < max_neighbors (ablación K=1 o K=3), rellenar con ceros hasta max_neighbors
            if K < self.max_neighbors:
                pad = torch.zeros(
                    n_emb.size(0), self.max_neighbors - K, n_emb.size(2), device=n_emb.device
                )
                n_emb = torch.cat([n_emb, pad], dim=1)

            social_vec = n_emb.reshape(h_target.size(0), -1)

        fused = self.fusion(torch.cat([h_target, social_vec], dim=-1))
        return self.decode(fused)


class PoolingInteractionGRU(TargetOnlyGRU):
    """
    Model C2: Codifica cada vecino con el mismo MLP compartido y agrega sus embeddings
    mediante pooling simétrico ponderado por inversa de distancia (invariante a permutaciones).
    """

    def __init__(
        self,
        input_dim: int = 4,
        obs_len: int = 10,
        hidden_dim: int = 64,
        neigh_emb_dim: int = 32,
        pred_len: int = 15,
        dropout: float = 0.1,
    ):
        super().__init__(input_dim=input_dim, hidden_dim=hidden_dim, pred_len=pred_len, dropout=dropout)
        self.neigh_encoder = NeighborHistoryEncoder(input_dim, obs_len, neigh_emb_dim)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim + neigh_emb_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, target_hist, neighbors_hist, neighbor_mask):
        _, h_n = self.encoder(target_hist)
        h_target = h_n.squeeze(0)  # (B, hidden_dim)

        K = neighbors_hist.size(1)
        if K == 0:
            pooled = torch.zeros(
                h_target.size(0), self.neigh_encoder.net[-2].out_features, device=h_target.device
            )
        else:
            n_emb = self.neigh_encoder(neighbors_hist)  # (B, K, neigh_emb_dim)

            # Distancia euclídea en el instante t (último paso observado): (B, K)
            dist_t = torch.norm(neighbors_hist[:, :, -1, :2], dim=-1)
            # Peso suave inversamente proporcional a la distancia: 1 / (1 + d/10)
            weights = 1.0 / (1.0 + dist_t / 10.0)
            weights = weights * neighbor_mask.float()  # 0 para vecinos inválidos / padding

            # Suma ponderada simétrica (invariante al orden de los vecinos)
            pooled = torch.sum(n_emb * weights.unsqueeze(-1), dim=1)  # (B, neigh_emb_dim)

        fused = self.fusion(torch.cat([h_target, pooled], dim=-1))
        return self.decode(fused)