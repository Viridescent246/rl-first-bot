"""Keep one checkpoint per 100M steps forever (100M, 200M, 300M, ...).

rlgym-ppo only keeps the newest 100 checkpoints (n_checkpoints_to_keep) and deletes older
ones. This copies the first checkpoint saved at or after each 100M mark into a separate
folder that rlgym-ppo never cleans up:

    data/checkpoints/milestones/bot-v3/300032502    (the first save after 300M)
    data/checkpoints/milestones/bot-v3/400xxxxxx    (copied automatically when training gets there)

The copies are normal checkpoint folders, so evaluate.py, watch_match.py and probe_bot.py
can use them directly. Each one is ~174 MB.
"""
import os
import shutil


def _step_folders(folder):
    if not os.path.isdir(folder):
        return []
    return sorted(int(name) for name in os.listdir(folder) if name.isdigit())


WINDOW = 5_000_000  # a checkpoint must be within 5M steps after the mark to count for it


def copy_missing_milestones(save_folder, milestone_folder, every=100_000_000):
    """For each mark (every, 2*every, ...) up to the newest checkpoint: if no milestone exists
    for it yet, copy the oldest checkpoint saved within WINDOW steps after that mark (if it's
    still on disk). A mark whose checkpoints were already deleted is skipped, not faked."""
    saved = _step_folders(save_folder)
    if not saved:
        return
    kept = _step_folders(milestone_folder)
    for mark in range(every, saved[-1] + 1, every):
        if any(mark <= k < mark + WINDOW for k in kept):
            continue  # already have this one
        candidates = [s for s in saved if mark <= s < mark + WINDOW]
        if not candidates:
            continue  # nothing near that mark is left on disk (deleted long ago)
        src = os.path.join(save_folder, str(candidates[0]))
        dst = os.path.join(milestone_folder, str(candidates[0]))
        os.makedirs(milestone_folder, exist_ok=True)
        shutil.copytree(src, dst)
        kept.append(candidates[0])
        print(f"Milestone kept: {candidates[0]:,} steps -> {dst}")


def keep_milestones(learner, milestone_folder, every=100_000_000):
    """Hook into learner.save so a milestone is copied right after the save that crosses a mark."""
    original_save = learner.save

    def save_and_keep(cumulative_timesteps):
        original_save(cumulative_timesteps)
        try:
            copy_missing_milestones(learner.checkpoints_save_folder, milestone_folder, every)
        except OSError as e:  # e.g. disk full: never let this stop training
            print(f"Milestone copy failed (training continues): {e}")

    learner.save = save_and_keep
