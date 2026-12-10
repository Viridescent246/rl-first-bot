"""Zero-weight grafting: let a saved bot accept MORE inputs without changing how it plays.

When the observation grows (pad vision at ~258M: 92 -> 112 numbers), the saved networks
still expect 92 inputs. Instead of starting over, we widen the FIRST layer of the policy and
the critic: every new input gets a weight of exactly 0 on every neuron, so

    neuron = sum(old inputs * learned weights) + sum(new inputs * 0) + bias

is exactly what it was before. The bot plays identically at first, then training moves the
new weights away from 0 only as far as the new inputs actually help.

Adam (the optimizer) keeps two running averages per weight; those are widened with zeros too,
which is what a brand-new weight would have.

train.py calls graft_latest_if_needed() before training starts. The original checkpoint is
copied to data/checkpoints/pre-graft/<steps> first, so nothing is lost.
"""
import os
import shutil

import torch

FIRST_WEIGHT = "model.0.weight"   # first Linear layer in rlgym-ppo's DiscreteFF / ValueEstimator


def _widen_weight(w: torch.Tensor, new_inputs: int) -> torch.Tensor:
    extra = torch.zeros(w.shape[0], new_inputs - w.shape[1], dtype=w.dtype, device=w.device)
    return torch.cat([w, extra], dim=1)


def _graft_net(folder: str, net_file: str, opt_file: str, new_inputs: int) -> int:
    net_path, opt_path = os.path.join(folder, net_file), os.path.join(folder, opt_file)
    net = torch.load(net_path, map_location="cpu")
    old_inputs = net[FIRST_WEIGHT].shape[1]
    if old_inputs >= new_inputs:
        return old_inputs
    net[FIRST_WEIGHT] = _widen_weight(net[FIRST_WEIGHT], new_inputs)
    torch.save(net, net_path)

    # The optimizer lists parameters in the same order as the network: param 0 = first weight.
    opt = torch.load(opt_path, map_location="cpu")
    first_id = opt["param_groups"][0]["params"][0]
    for key in ("exp_avg", "exp_avg_sq"):
        t = opt["state"][first_id][key]
        assert t.shape[1] == old_inputs, f"unexpected optimizer layout in {opt_path}"
        opt["state"][first_id][key] = _widen_weight(t, new_inputs)
    torch.save(opt, opt_path)
    return old_inputs


def graft_checkpoint(folder: str, new_inputs: int, backup_root: str) -> bool:
    """Widens one checkpoint folder in place (after backing it up). True if it changed."""
    policy = torch.load(os.path.join(folder, "PPO_POLICY.pt"), map_location="cpu")
    old_inputs = policy[FIRST_WEIGHT].shape[1]
    if old_inputs >= new_inputs:
        return False
    backup = os.path.join(backup_root, os.path.basename(os.path.normpath(folder)))
    if not os.path.exists(backup):
        shutil.copytree(folder, backup)
    _graft_net(folder, "PPO_POLICY.pt", "PPO_POLICY_OPTIMIZER.pt", new_inputs)
    _graft_net(folder, "PPO_VALUE_NET.pt", "PPO_VALUE_NET_OPTIMIZER.pt", new_inputs)
    print(f"Grafted {folder}: {old_inputs} -> {new_inputs} inputs (new weights = 0). "
          f"Original kept in {backup}")
    return True


def graft_latest_if_needed(checkpoints_folder: str, new_inputs: int, backup_root: str) -> None:
    """Grafts the checkpoint rlgym-ppo is about to auto-load (the highest step number)."""
    if not os.path.isdir(checkpoints_folder):
        return
    steps = [int(n) for n in os.listdir(checkpoints_folder)
             if n.isdigit() and os.path.isdir(os.path.join(checkpoints_folder, n))]
    if steps:
        graft_checkpoint(os.path.join(checkpoints_folder, str(max(steps))), new_inputs, backup_root)
