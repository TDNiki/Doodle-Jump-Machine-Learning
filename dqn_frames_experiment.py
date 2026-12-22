"""Эксперимент по кадрам. Python 3.10, pygame, numpy, torch (CPU).
Запуск из корня проекта: python dqn_frames_experiment.py
"""
import csv
import argparse
from time import perf_counter
import os
import random
from collections import deque
from copy import deepcopy
from pathlib import Path

os.environ["SDL_VIDEODRIVER"] = os.environ["SDL_AUDIODRIVER"] = "dummy"
import pygame
import torch
from torch import nn
from back_cmds import GameControl


class FrameGame(GameControl):
    def get_state(self):
        self.game.draw()
        # Панель счёта исключена. Память кадра отделена от экрана.
        crop = self.game.screen.subsurface((0, 100, 640, 800))
        small = pygame.transform.scale(crop, (48, 60))
        gray = pygame.transform.grayscale(small)
        return torch.from_numpy(pygame.surfarray.array3d(gray)[:, :, 0].T.copy())


def learn(net, target, optimizer, batch):
    s, a, r, following, done = zip(*batch)
    pred = net(torch.stack(s).float()/255).gather(1, torch.tensor(a)[:, None]).squeeze(1)
    with torch.no_grad():
        future = target(torch.stack(following).float()/255).amax(1)
        y = torch.tensor(r) + 0.99 * future * ~torch.tensor(done)
    loss = nn.functional.smooth_l1_loss(pred, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path("runs/dqn_frames"))
    parser.add_argument("--episodes",type=int,default=5)
    parser.add_argument("--tests",type=int,default=20)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    env = FrameGame()
    net = nn.Sequential(nn.Conv2d(4, 8, 4, 2), nn.ReLU(),
                        nn.Conv2d(8, 16, 3, 2), nn.ReLU(),
                        nn.Conv2d(16, 16, 3, 2), nn.ReLU(),
                        nn.Flatten(), nn.Linear(16*6*5, 64), nn.ReLU(), nn.Linear(64, 3))
    print(torch.__version__, sum(p.numel() for p in net.parameters()))
    target = deepcopy(net).eval()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.00025)
    memory = deque(maxlen=5000)
    sampler = random.Random(42)
    steps = 0
    for training, count, base in [(True, args.episodes, 42), (False, args.tests, 1000000)]:
        name = "train" if training else "eval"
        net.train(training)
        with (out / (name + ".csv")).open("w", newline="") as stream:
            log = csv.writer(stream)
            log.writerow("episode seed score steps epsilon end_reason updates mean_loss left right stay seconds".split())
            for i in range(count):
                begin = perf_counter()
                seed = base + i
                random.seed(seed)
                policy = random.Random(seed)
                eps = max(.05, .99**i) if training else 0
                env.game.frame = env.game.quadrant_idx = 0
                env.game.main_menu = False
                env.game.fade_out_alpha = 255
                state = env.reset().repeat(4, 1, 1)
                losses, actions = [], [0]*3
                for _ in range(3000):
                    if policy.random() < eps:
                        action = policy.randrange(3)
                    else:
                        with torch.no_grad():
                            action = net(state[None].float()/255).argmax(1).item()
                    actions[action] += 1
                    frame, reward, dead, cut, info = env.step(action)
                    following = torch.cat((state[1:], frame[None]))
                    if training:
                        steps += 1
                        memory.append((state, action, reward, following, dead))
                        if steps >= 64 and steps % 4 == 0:
                            losses.append(learn(net, target, optimizer, sampler.sample(memory, 32)))
                        if steps % 1000 == 0:
                            target.load_state_dict(net.state_dict())
                    state = following
                    if dead or cut:
                        break
                score = round(info["score"], 4)
                log.writerow([i+1, seed, score, info["steps"], eps,
                              "death" if dead else "step_limit", len(losses),
                              sum(losses)/len(losses) if losses else "", *actions, perf_counter()-begin])
                stream.flush()
                print(name, i+1, score, info["steps"], actions, flush=True)
        if training:
            torch.save(net.state_dict(), out / "weights.pt")


if __name__ == "__main__":
    main()
