"""Watch two checkpoints play a match in RLViser, in real time.

    .\venv\Scripts\python.exe watch_match.py --a data/checkpoints/bot-v3/251027088
    .\venv\Scripts\python.exe watch_match.py --a <ckpt A> --b <ckpt B> --minutes 5 --speed 2

--b defaults to --a (a mirror match: the bot against itself). Bot A plays blue; add
--a-orange to swap. --speed 2 plays twice as fast. The score is printed after each goal.
Uses the same setup as evaluate.py (kickoffs, 1v1, sampled actions unless --deterministic).
Close the RLViser window or press Ctrl+C here to stop.
"""
import argparse
import time

import numpy as np

from evaluate import STEPS_PER_SECOND, build_eval_env, load_policy, pick_action


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", required=True, help="checkpoint folder of bot A")
    parser.add_argument("--b", help="checkpoint folder of bot B (default: same as A)")
    parser.add_argument("--minutes", type=float, default=5.0, help="match length (default 5)")
    parser.add_argument("--speed", type=float, default=1.0, help="1 = real time, 2 = twice as fast")
    parser.add_argument("--a-orange", action="store_true", help="bot A plays orange instead of blue")
    parser.add_argument("--deterministic", dest="stochastic", action="store_false",
                        help="always take the top action (by default actions are sampled, as in training)")
    args = parser.parse_args()

    from rlgym.rocket_league.rlviser import RLViserRenderer
    policies = {"A": load_policy(args.a, "cpu")[0], "B": load_policy(args.b or args.a, "cpu")[0]}
    side_of = {"blue-0": "B" if args.a_orange else "A", "orange-0": "A" if args.a_orange else "B"}
    print(f"blue = bot {side_of['blue-0']}, orange = bot {side_of['orange-0']}")

    env = build_eval_env(renderer=RLViserRenderer())
    score = {"blue": 0, "orange": 0}
    step_time = 1.0 / (STEPS_PER_SECOND * args.speed)
    obs = env.reset()
    try:
        for step in range(int(args.minutes * 60 * STEPS_PER_SECOND)):
            t0 = time.time()
            actions = {agent: pick_action(policies[side_of[agent]], obs[agent], args.stochastic) for agent in obs}
            obs, _, terminated, truncated = env.step(actions)
            env.render()
            if any(terminated.values()) or any(truncated.values()):
                if env.state.goal_scored:
                    team = "blue" if env.state.scoring_team == 0 else "orange"
                    score[team] += 1
                    clock = step / STEPS_PER_SECOND
                    print(f"{int(clock // 60)}:{int(clock % 60):02d}  GOAL {team}   "
                          f"blue {score['blue']} - {score['orange']} orange")
                obs = env.reset()
            time.sleep(max(0.0, step_time - (time.time() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        print(f"Final: blue {score['blue']} - {score['orange']} orange")
        env.close()


if __name__ == "__main__":
    main()
