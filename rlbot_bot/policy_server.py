"""Helper process: runs the trained network. Started by bot.py with the TRAINING venv's Python.

Why a separate process: the RLBot GUI's Python has no PyTorch (and must not get it: installing
torch there could break the GUI). The training venv has torch, so bot.py starts this script
with the venv's python.exe and talks to it through pipes:

    bot.py  --(112 float32 = the observation)-->  this script  --(1 int16 = action 0..89)-->  bot.py

Protocol (binary, on stdin/stdout; everything else goes to stderr -> policy_server.log):
    this script first prints one text line "READY <checkpoint> <inputs>" when the network is loaded
    then, repeatedly: reads 112*4 bytes, writes 2 bytes. Exits when stdin closes.
"""
import argparse
import os
import struct
import sys
import time


def checkpoint_candidates(base, which):
    if which != "newest":
        return [which]
    steps = sorted((int(d) for d in os.listdir(base) if d.isdigit()), reverse=True)
    # The newest folder may still be being written by training: fall back to older ones.
    return [os.path.join(base, str(s)) for s in steps[:4]]


def load(folder, device):
    import torch
    import torch.nn as nn
    path = os.path.join(folder, "PPO_POLICY.pt")
    state = torch.load(path, map_location=device)
    linear = sorted((int(k.split(".")[1]), v.shape) for k, v in state.items() if k.endswith(".weight"))
    sizes = [linear[0][1][1]] + [shape[0] for _, shape in linear]     # in, hidden..., out
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        layers.append(nn.ReLU() if i < len(sizes) - 2 else nn.Softmax(dim=-1))

    class Net(nn.Module):               # same layout as rlgym_ppo's DiscreteFF (keys "model.N.weight")
        def __init__(self):
            super().__init__()
            self.model = nn.Sequential(*layers)

    net = Net()
    net.load_state_dict(state)
    net.to(device).eval()
    return net, sizes[0], sizes[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--checkpoint", default="newest")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--obs-size", type=int, default=112)
    args = ap.parse_args()

    out, inp = sys.stdout.buffer, sys.stdin.buffer
    sys.stdout = sys.stderr              # stray print()s must not corrupt the binary protocol
    import numpy as np
    import torch
    torch.set_num_threads(args.threads)

    net = None
    errors = []
    for folder in checkpoint_candidates(args.base, args.checkpoint):
        try:
            net, n_in, n_actions = load(folder, args.device)
            break
        except Exception as e:           # noqa: BLE001  half-written checkpoint, wrong path...
            errors.append(f"{folder}: {e}")
            print(f"could not load {folder}: {e}", file=sys.stderr, flush=True)
    if net is None:
        print("NO CHECKPOINT COULD BE LOADED: " + " | ".join(errors), file=sys.stderr, flush=True)
        sys.exit(2)
    out.write(f"READY {folder} {n_in}\n".encode("utf-8"))
    out.flush()

    nbytes = args.obs_size * 4
    with torch.no_grad():
        while True:
            data = inp.read(nbytes)
            if len(data) < nbytes:
                break                                          # bot.py closed the pipe: quit
            obs = np.frombuffer(data, dtype=np.float32)[:n_in]  # 92-input bots read the first 92
            probs = net.model(torch.as_tensor(obs, device=args.device).view(1, -1))
            probs = torch.clamp(probs.view(-1, n_actions), min=1e-11, max=1)
            if args.deterministic:
                action = int(probs.argmax().item())
            else:
                action = int(torch.multinomial(probs, 1, True).item())   # same as training / evaluate.py
            out.write(struct.pack("<h", action))
            out.flush()


if __name__ == "__main__":
    main()
