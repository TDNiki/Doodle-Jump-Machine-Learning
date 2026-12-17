
import argparse
import os
import random
from collections import deque
from copy import deepcopy

import torch
from torch import nn

GROUPS = (("platforms", 6), ("bullets", 2), ("monsters", 2), ("blackholes", 2), ("UFOs", 2))
FEATURES = ("relative_x", "relative_y", "width", "height")
INPUT_SIZE = 8 + 5 * sum(limit for _, limit in GROUPS)


def encode(state, game):
    values = [state["pos_x"] / game.SCREEN_WIDTH, state["pos_y"] / game.SCREEN_HEIGHT,
              state["velocity_y"] / abs(game.JUMP_STRENGTH),
              state["pre_velocity_y"] / abs(game.JUMP_STRENGTH)]
    values.extend(state[key] for key in ("is_left", "is_right", "is_up", "is_down"))
    for group, limit in GROUPS:
        nearest = sorted(state[group], key=lambda s: s["relative_x"]**2 + s["relative_y"]**2)[:limit]
        for sprite in nearest:
            values.extend(sprite[key] for key in FEATURES)
            values.append(1)
        values.extend([0] * (5 * (limit - len(nearest))))
    return torch.tensor(values, dtype=torch.float32)


def learn(network, target, optimizer, memory, rng):
    states, actions, rewards, following, ended = zip(*rng.sample(memory, 64))
    predictions = network(torch.stack(states)).gather(1, torch.tensor(actions)[:, None]).flatten()
    with torch.no_grad():
        batch = torch.stack(following)
        best = network(batch).argmax(dim=1, keepdim=True)
        future = target(batch).gather(1, best).flatten()
        expected = torch.tensor(rewards) + 0.99 * future * ~torch.tensor(ended)
    loss = nn.functional.smooth_l1_loss(predictions, expected)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "eval", "random"])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--model", default="doodle_ddqn.pt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    if min(args.episodes, args.max_steps) < 1:
        parser.error("--episodes и --max-steps должны быть положительными")
    if not args.show:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        os.environ["SDL_AUDIODRIVER"] = "dummy"
    from back_cmds import GameControl
    import pygame

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    rng = random.Random(args.seed)
    control = GameControl()
    network = nn.Sequential(nn.Linear(INPUT_SIZE, 128), nn.ReLU(), nn.Linear(128, 128),
                            nn.ReLU(), nn.Linear(128, 3))
    training = args.mode == "train"
    if args.mode == "eval":
        network.load_state_dict(torch.load(args.model, map_location="cpu", weights_only=True))
    target = deepcopy(network)
    optimizer = torch.optim.Adam(network.parameters(), lr=0.001)
    memory = deque(maxlen=50000)
    steps = 0
    scores = []
    for episode in range(args.episodes):
        random.seed(args.seed + episode)
        state = encode(control.reset(), control.game)
        for _ in range(args.max_steps):
            if any(event.type == pygame.QUIT for event in pygame.event.get()):
                return
            epsilon = max(0.05, 1 - steps / 50000)
            if args.mode == "random" or (training and rng.random() < epsilon):
                action = rng.randrange(3)
            else:
                with torch.no_grad():
                    action = network(state).argmax().item()
            observation, reward, ended, truncated, info = control.step(action)
            following = torch.zeros_like(state) if ended else encode(observation, control.game)
            steps += 1
            if training:
                memory.append((state, action, reward, following, ended))
                if len(memory) >= 64 and steps % 4 == 0:
                    learn(network, target, optimizer, memory, rng)
                if steps % 1000 == 0:
                    target.load_state_dict(network.state_dict())
            if args.show:
                control.game.draw()
                control.game.clock.tick(60)
            if ended or truncated:
                break
            state = following
        scores.append(control.game.score)
        print(f"episode={episode + 1} steps={control.steps} score={scores[-1]:.1f}", flush=True)
        if training:
            torch.save(network.state_dict(), args.model + ".tmp")
            os.replace(args.model + ".tmp", args.model)
    print(f"mean_score={sum(scores) / len(scores):.1f}")


if __name__ == "__main__":
    main()
