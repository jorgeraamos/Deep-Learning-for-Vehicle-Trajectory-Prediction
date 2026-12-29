import torch
import torch.nn as nn


class PhysicsInformedTrajectoryLoss(nn.Module):
    """
    L = MSE(p_hat, p_gt) + lambda * mean(||a_hat_{k+1} - a_hat_k||^2)
    Computes velocities and accelerations via finite differences from the predicted positions, 
    anchoring the first step with p_0 = (0, 0) and v_0 = last_vel.
    In other words, the loss is calculated by the MSE error between the predicted positions and the 
    real positions plus the physic regularization which penalizes a non-realistic trejectory.
    """

    def __init__(self, lam: float = 0.0, dt: float = 0.2):
        super().__init__()
        self.lam = lam
        self.dt = dt
        self.mse = nn.MSELoss()

    def forward(self, pred_pos: torch.Tensor, target_pos: torch.Tensor, last_vel: torch.Tensor):
        # pred_pos, target_pos: (B, H, 2) | last_vel: (B, 2)
        # B: batch size, H: prediction horizon (15), 2: (x,y)
        traj_loss = self.mse(pred_pos, target_pos)

        # If we train the model without regularization we return the trejectory loss
        if self.lam <= 0.0:
            return traj_loss, traj_loss.detach(), torch.tensor(0.0, device=pred_pos.device)

        # We add p_0 = (0,0) to the begining to calculate v_1 = (p1-p_0) / dt
        p0 = torch.zeros_like(pred_pos[:, :1, :])
        pos_seq = torch.cat([p0, pred_pos], dim=1)  # (B, H+1, 2)

        # We calculate the predicted velocities 
        vel_pred = (pos_seq[:, 1:, :] - pos_seq[:, :-1, :]) / self.dt

        # We add v_0 = last_vel, which is the velocity at the time t, for calculating  a_1 = (v_1 - v_0) / dt
        vel_seq = torch.cat([last_vel.unsqueeze(1), vel_pred], dim=1)  # (B, H+1, 2)

        # We calculate the predicted accelerations
        acc_pred = (vel_seq[:, 1:, :] - vel_seq[:, :-1, :]) / self.dt # (B, H, 2)

        # Diferencia de aceleración (jerk): a_{k+1} - a_k -> (B, H-1, 2)
        # Difference of acceleration (jerk): a_{k+1} - a_k -> (B, H-1, 2)
        jerk = acc_pred[:, 1:, :] - acc_pred[:, :-1, :]
        # We sum all the square differences and calculate the mean
        smooth_loss = (jerk ** 2).sum(dim=-1).mean()

        # Final loss with regularization: 
        total_loss = traj_loss + self.lam * smooth_loss
        return total_loss, traj_loss.detach(), smooth_loss.detach()