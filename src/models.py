import torch
import torch.nn as nn


class ConstantVelocityBaseline(nn.Module):
    """
    Model A: Kinematic baseline extrapolating future positions linearly from 
    the last oserved velocity p(t + k*dt) = p(t) + v(t) * (k*dt).
    This model assumes that the vehicle will mantain the same velocity as the last one observed.
    """

    def __init__(self, pred_len: int = 15, dt: float = 0.2):
        super().__init__()
        self.pred_len = pred_len # length of the prediction vector
        # Tensor with the seconds passed from the moment t: [0.2, 0.4, 0.6, ..., 3.0]
        taus = torch.arange(1, pred_len + 1, dtype=torch.float32) * dt  
        # We save it as a fixed tensor, as it's not going to be trained
        self.register_buffer("taus", taus.view(1, pred_len, 1))

    def forward(self, target_hist, neighbors_hist=None, neighbor_mask=None):
        v_t = target_hist[:, -1, 2:4].unsqueeze(1)  # We add one dimension, (B,2) -> (B, 1, 2)
        return v_t * self.taus  # (B, H, 2)


class TargetOnlyGRU(nn.Module):
    """
    Model B: Encoder-Decoder GRU processing only the target vehicle's historical states to predict future planar displacements.
    """

    def __init__(self, input_dim: int = 4, hidden_dim: int = 64, pred_len: int = 15, dropout: float = 0.1):
        super().__init__()
        self.pred_len = pred_len
        self.hidden_dim = hidden_dim # hidden neurons, by default 64, this number can be changed
        # Encoder:
        # The idea is that the network receives each previous step (xi, yi, vxi, vyi) in order, and each
        # input passes through the 64 neurons, which produce a 64 vector that is updated each time with the
        # observed steps (10 times within the 2s), compressing the observed trajectory into a final context summary h_n.
        # Decoder:
        # The decoder recives the 64-size vector produced from the encoder, and has to unfold the predicted future step by step (15 steps)
        # For doing this it uses a small linear network (64->32->2) that predicts from h_n the next step Δp1. From this,
        # it predicts the nexts steps using h_n and the previous predicted step Δp_i-1.
        # Finally each new predicted step is: p1 = Δp1, p2 = Δp1 + Δp2, p3 = Δp1 + Δp2 + Δp3... so the new predicted
        # positions are build from the initial point (0,0)

        self.encoder = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.decoder_cell = nn.GRUCell(2, hidden_dim)
        self.out_proj = nn.Sequential(  # small linear network in the decoder
            nn.Linear(hidden_dim, hidden_dim // 2),  # 64 --> 32
            nn.ReLU(),  # Non-linearity
            nn.Dropout(dropout),  # Regularization
            nn.Linear(hidden_dim // 2, 2),  # 32 --> 2
        )

    def decode(self, h: torch.Tensor) -> torch.Tensor:
        # Input vector h: (B, hidden_dim)
        batch_size = h.size(0)
        # Initial displacement from (0,0) for the first step
        dec_in = torch.zeros(batch_size, 2, device=h.device, dtype=h.dtype)
        deltas = []

        for _ in range(self.pred_len):
            h = self.decoder_cell(dec_in, h)
            step_delta = self.out_proj(h)  # incermental displacement (dx, dy)
            deltas.append(step_delta)
            dec_in = step_delta # we save the incremental step for predicting the next one from its position

        deltas = torch.stack(deltas, dim=1)  # (B, H, 2)
        return torch.cumsum(deltas, dim=1)   # positions accumulated from (0,0)

    def forward(self, target_hist, neighbors_hist=None, neighbor_mask=None):
        # The encoder processes the 10 observed previous steps_
        # The first _ is because we don't need the intermediate outputs of each step
        _, h_n = self.encoder(target_hist)  # h_n: (1, B, hidden_dim)
        # We decode the vector h_n (with squeeze to eliminate the first dimension 1) and 
        # obtain the output of the network
        return self.decode(h_n.squeeze(0))


class NeighborHistoryEncoder(nn.Module):
    """ 
    Shared encoder for the neighbours vehicles, used for the model C1 and C2
    """

    def __init__(self, input_dim: int = 4, obs_len: int = 10, neigh_emb_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim * obs_len, 64),
            nn.ReLU(),
            nn.Linear(64, neigh_emb_dim),
            nn.ReLU(),
        )

    def forward(self, neighbors_hist: torch.Tensor) -> torch.Tensor:
        # It recieves the observed trayectories of the K nearest neighbours 
        # B (batch size), K (number of neighbours), T(past steps (10 in 2s), F (state variables (x,y,vx,vy)))
        # neighbors_hist: (B, K, T, 4) -> (B, K, neigh_emb_dim)
        B, K, T, F = neighbors_hist.shape
        # We put in a same structure the steps of each neighbour
        flat = neighbors_hist.reshape(B, K, T * F)
        # Proyection to a shared MLP with the structure 40-->64-->32.
        # The vector of each neighbour are processed in parallel to the same MLP, producing a 32 vector output 
        # for each neighbour.
        return self.net(flat)


class ConcatInteractionGRU(TargetOnlyGRU):
    """
    Model C1: Extends Model B by encoding each neighbour vehicle's history with a shared MLP 
    and concatenating the resultin embedding, ordered by distance to the target vehicle.
    """

    def __init__(
        self,
        input_dim: int = 4, # Dim of the state variables (x,y,vx,vy)
        obs_len: int = 10, # Number of observed steps (10 steps (2s))
        hidden_dim: int = 64, # Dim of the hidden layer
        neigh_emb_dim: int = 32, # Dim of the neighbour embedding
        max_neighbors: int = 6, # Number of maximum neighbours
        pred_len: int = 15, # Number of steps to predict (15 steps (3s))
        dropout: float = 0.1, # Regularization
    ):
        super().__init__(input_dim=input_dim, hidden_dim=hidden_dim, pred_len=pred_len, dropout=dropout)
        self.max_neighbors = max_neighbors
        # Initialize the neighbor encoder
        self.neigh_encoder = NeighborHistoryEncoder(input_dim, obs_len, neigh_emb_dim)
        # Fusion layer that mix the information of the target vehicle with its neighbours
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim + max_neighbors * neigh_emb_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, target_hist, neighbors_hist, neighbor_mask):
        # We obtain the h vector from the encoder as in model B
        _, h_n = self.encoder(target_hist)
        h_target = h_n.squeeze(0)  # (B, hidden_dim)

        # neighbors_hist: (B, K, T, 4), neighbor_mask: (B, K)
        K = neighbors_hist.size(1)
        if K == 0:  # Case with no neighbours, it creates a tensor of zeros
            social_vec = torch.zeros(
                h_target.size(0),
                self.max_neighbors * self.neigh_encoder.net[-2].out_features,
                device=h_target.device,
            )
        else:  # Case with neighbours
            # Encode each neighbour
            n_emb = self.neigh_encoder(neighbors_hist)  # (B, K, neigh_emb_dim (32))
            n_emb = n_emb * neighbor_mask.unsqueeze(-1).float()  # drop those places where there are no neighbours

            # If K < max_neighbors, it fills with zeros until get max_neighbors
            if K < self.max_neighbors:
                pad = torch.zeros(
                    n_emb.size(0), self.max_neighbors - K, n_emb.size(2), device=n_emb.device
                )
                n_emb = torch.cat([n_emb, pad], dim=1)
            # Allocates the max_neighbors 32-vectors in one unique flatten vector
            social_vec = n_emb.reshape(h_target.size(0), -1)

        # Fusion the target vechicle vector witht the neighbors vector: (B,64) + (B,192) = (B,256)
        # The linear layer + RELU encodes that information in a (B,64) vector
        fused = self.fusion(torch.cat([h_target, social_vec], dim=-1))
        # Finally the decoder generates the 15 predicted future steps
        return self.decode(fused)


class PoolingInteractionGRU(TargetOnlyGRU):
    """
    Model C2: Codifica cada vecino con el mismo MLP compartido y agrega sus embeddings
    mediante pooling simétrico ponderado por inversa de distancia (invariante a permutaciones).
    Model C2:  Uses the same neighbor encoder as C1, but aggregates the embeddings through distance-weighted 
    symmetric pooling, ensuring permutation invariance.
    """

    def __init__(
        self,
        input_dim: int = 4, # Dim of the state variables (x,y,vx,vy)
        obs_len: int = 10, # Number of observed steps (10 steps (2s))
        hidden_dim: int = 64, # Dim of the hidden layer
        neigh_emb_dim: int = 32, # Dim of the neighbour embedding
        pred_len: int = 15, # Number of steps to predict (15 steps (3s))
        dropout: float = 0.1, # Regularization
    ):
        super().__init__(input_dim=input_dim, hidden_dim=hidden_dim, pred_len=pred_len, dropout=dropout)
        # Initialize the neighbor encoder
        self.neigh_encoder = NeighborHistoryEncoder(input_dim, obs_len, neigh_emb_dim)
        # Fusion layer that mix the information of the target vehicle with its neighbours
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim + neigh_emb_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, target_hist, neighbors_hist, neighbor_mask):
        # We obtain the h vector from the encoder as in model B and C1
        _, h_n = self.encoder(target_hist)
        h_target = h_n.squeeze(0)  # (B, hidden_dim)

        K = neighbors_hist.size(1)
        if K == 0: # Case in where the number of neighbors are 0, it creates a tensor of zeros
            pooled = torch.zeros(
                h_target.size(0), self.neigh_encoder.net[-2].out_features, device=h_target.device
            )
        else: # If there are neighbors:
            # Encode the neighbors observed history
            n_emb = self.neigh_encoder(neighbors_hist)  # (B, K, neigh_emb_dim (32))

            # Gets the last observed instant from neighbors_hist and the two first columns (x,y) and with that
            # it calculates the euclidean distance between the target vehicle and each neighbor in the instant t.
            dist_t = torch.norm(neighbors_hist[:, :, -1, :2], dim=-1)
            # Peso suave inversamente proporcional a la distancia: 1 / (1 + d/10)
            # Turns the distance into a weight between 0 and 1 which represents how near is from the target vehicle
            weights = 1.0 / (1.0 + dist_t / 10.0)
            weights = weights * neighbor_mask.float()  # 0 for those empty spots

            # Suma ponderada simétrica (invariante al orden de los vecinos)
            # Multiplies each 32-vector for its corresponding weight and sums the K vectors obteining 
            # a final 32-vector
            pooled = torch.sum(n_emb * weights.unsqueeze(-1), dim=1)  # (B, neigh_emb_dim)
        # Fusion the target vehicle with the pooled result
        fused = self.fusion(torch.cat([h_target, pooled], dim=-1))
        # The decoder obtains the 15 predicted future steps
        return self.decode(fused)