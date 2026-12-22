"""Табличный Q-learning по внутренним переменным GameControl."""

import argparse
import csv
import json
import os
import random
from bisect import bisect_right
from pathlib import Path
from statistics import mean
from time import perf_counter, sleep


State = tuple[int, int, int]


def discretize(observation: dict) -> State:

    vy = observation["velocity_y"]
    speed_bin = bisect_right((-10, -5, 0, 5, 10, 15), vy)
    # При подъёме учитываем оставшуюся высоту прыжка v²/(2g).
    # Смещения в GameControl нормированы на размеры экрана 640 x 900.
    rise = min(vy, 0) ** 2 / (2 * 0.4 * 900)
    candidates = []
    for platform in observation["platforms"]:
        # Кратчайшее направление с учётом перехода через край экрана.
        dx = (platform["relative_x"] + 0.5) % 1 - 0.5
        # От ног игрока (30 пикселей ниже центра) до верха платформы.
        dy = platform["relative_y"] - platform["height"] / 2 - 30 / 900
        if dy >= -rise - 0.01:
            candidates.append((dy + abs(dx) * 0.5, dx, dy))

    if not candidates:
        return speed_bin, -1, -1
    _, dx, dy = min(candidates)
    x_bin = bisect_right((-0.3, -0.15, -0.06, 0.06, 0.15, 0.3), dx)
    y_bin = bisect_right((-0.2, -0.1, 0, 0.1, 0.2, 0.35), dy)
    return speed_bin, x_bin, y_bin


class QLearningAgent:
    def __init__(self, alpha=0.1, gamma=0.99, seed=None):
        self.alpha = alpha
        self.gamma = gamma
        self.rng = random.Random(seed)
        # Индексы действий GameControl: 0 — влево, 1 — вправо, 2 — стоять.
        self.table: dict[State, list[float]] = {}

    def choose_action(self, state: State, epsilon: float) -> int:
        if self.rng.random() < epsilon:
            return self.rng.randrange(3)
        values = self.table.get(state, (0, 0, 0))
        best = max(values)
        return self.rng.choice([i for i, value in enumerate(values) if value == best])

    def update(self, state: State, action: int, reward: float, next_state: State | None):
        values = self.table.setdefault(state, [0.0, 0.0, 0.0])
        target = reward
        if next_state is not None:
            target += self.gamma * max(self.table.get(next_state, (0, 0, 0)))
        values[action] += self.alpha * (target - values[action])

    def save(self, path: Path, **progress):
        rows = sorted(self.table.items())
        save_json(path, dict(version=1, table=rows, alpha=self.alpha,
                             gamma=self.gamma, **progress))

    def load(self, path: Path):
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):  # Старый формат без истории обучения.
            data = {"table": data}
        self.table = {tuple(key): values for key, values in data.pop("table")}
        self.alpha = data.get("alpha", self.alpha)
        self.gamma = data.get("gamma", self.gamma)
        return data


def save_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    # Windows может кратковременно блокировать замену при индексации файла.
    for attempt in range(6):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            sleep(0.05 * 2 ** attempt)


def run_episode(env, agent, max_steps, epsilon, training, seed, fps=None, replay=None):
    # Каждый эпизод можно запустить независимо от предыдущих игр.
    random.seed(seed)
    agent.rng.seed(seed)
    # В режиме меню Tile пропускает генерацию бонусов на стартовых платформах.
    env.game.main_menu = False
    env.game.frame = env.game.quadrant_idx = 0
    env.game.fade_out_alpha = 255
    state = discretize(env.reset())
    if fps is not None:
        import pygame
        clock = pygame.time.Clock()
    actions = []
    total_reward = 0.0
    for step in range(max_steps):
        action = replay[step] if replay is not None else agent.choose_action(state, epsilon)
        actions.append(action)
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if fps is not None:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (
                    event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                ):
                    pygame.quit()
                    raise SystemExit
            if not getattr(env, "renders_observation", False):
                env.game.draw()
            clock.tick(fps)

        next_state = None if terminated else discretize(observation)
        if training:
            agent.update(state, action, reward, next_state)
        if terminated or truncated:
            break
        state = next_state
    reason = "death" if terminated else "truncated" if truncated else "step_limit"
    return info["score"], total_reward, reason, actions


def main(*, source="internal", env_factory=None):
    parser = argparse.ArgumentParser(description=f"Q-learning ({source})")
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--max-steps", type=int)
    default_table = "q_table.json" if source == "internal" else "q_table_image.json"
    parser.add_argument("--table", type=Path, default=Path(default_table))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--fps", type=int, default=60, help="0 — без ограничения скорости")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--eval", action="store_true", help="Оценить сохранённую таблицу")
    mode.add_argument("--resume", action="store_true", help="Продолжить обучение")
    mode.add_argument("--watch", action="store_true", help="Посмотреть игру модели")
    mode.add_argument("--replay", type=Path, help="Повторить запись действий из JSON")
    args = parser.parse_args()
    visible = args.watch or args.replay is not None
    training = not (visible or args.eval)
    episodes = args.episodes if args.episodes is not None else (1 if visible else 500)
    if episodes < 1 or args.fps < 0 or (args.max_steps is not None and args.max_steps < 1):
        parser.error("Неверное количество эпизодов, шагов или кадров в секунду")

    agent = QLearningAgent()
    progress = {}
    if args.eval or args.resume or args.watch:
        if not args.table.is_file():
            parser.error(f"Таблица не найдена: {args.table}")
        progress = agent.load(args.table)
        if progress.get("source", "internal") != source:
            parser.error("Таблица использует другой источник состояния.")
    elif training and args.table.exists():
        parser.error("Модель существует. Используй --resume или укажи новый путь --table.")

    if not visible:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    from back_cmds import GameControl

    env = env_factory() if env_factory else GameControl()
    if args.replay:
        record = json.loads(args.replay.read_text(encoding="utf-8"))
        actions = record["actions"]
        score, _, reason, played = run_episode(
            env, agent, len(actions), 0, False, record["seed"], args.fps, actions
        )
        if score != record["score"] or len(played) != len(actions) or reason != record["end_reason"]:
            parser.error("Повтор отличается от записи. Проверь версию игровой среды.")
        print(f"Replay score={score:.1f} steps={len(played)}")
        return

    start = progress.get("episode", 0) if training else 0
    seed = args.seed if args.seed is not None else (progress.get("seed", 42) if training else 1000000)
    limit = args.max_steps or progress.get("max_steps", 3000)
    epsilon = progress.get("epsilon", 0.05 if args.resume else 1.0) if training else 0.0
    total_steps = progress.get("total_steps", 0) if training else 0
    best = progress.get("best_score", -1) if training else -1
    recent = progress.get("recent", []) if training else []
    scores = []
    prefix = args.table.stem + ("_train" if training else "_eval")
    metrics = args.table.with_name(prefix + ".csv")
    recording = args.table.with_name(prefix + "_best.json")
    if not visible:
        args.table.parent.mkdir(parents=True, exist_ok=True)
        if not args.resume:
            index = 1
            while metrics.exists() or recording.exists():
                index += 1
                metrics = args.table.with_name(f"{prefix}_{index}.csv")
                recording = args.table.with_name(f"{prefix}_{index}_best.json")
        elif progress.get("metrics"):
            metrics = args.table.with_name(progress["metrics"])
            recording = args.table.with_name(progress["recording"])
        print(f"CSV: {metrics}")

    for episode in range(start + 1, start + episodes + 1):
        episode_seed = seed + episode - 1
        begin = perf_counter()
        score, reward, reason, actions = run_episode(
            env, agent, limit, epsilon, training, episode_seed, args.fps if visible else None
        )
        elapsed = perf_counter() - begin
        steps = len(actions)
        scores.append(score)
        total_steps += steps
        recent = (recent + [score])[-20:]
        print(f"episode={episode} score={score:.1f} steps={steps} epsilon={epsilon:.3f}", flush=True)
        if visible:
            continue
        if score > best:
            best = score
            save_json(recording, dict(episode=episode, seed=episode_seed, score=score,
                                      end_reason=reason, actions=actions))
        row = dict(episode=episode, seed=episode_seed, steps=steps, total_steps=total_steps,
                   score=round(score, 4), mean_score_20=round(mean(recent), 4),
                   best_score=round(best, 4), reward=round(reward, 4),
                   epsilon=round(epsilon, 8), states=len(agent.table), end_reason=reason,
                   left=actions.count(0), right=actions.count(1), stay=actions.count(2),
                   seconds=round(elapsed, 6), max_steps=limit)
        with metrics.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=row.keys())
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        if training:
            epsilon = max(0.05, epsilon * 0.99)
            agent.save(args.table, source=source, episode=episode, epsilon=epsilon, total_steps=total_steps,
                       seed=seed, max_steps=limit, best_score=best, recent=recent,
                       metrics=metrics.name, recording=recording.name)
    print(f"mean={mean(scores):.1f} best={max(scores):.1f} states={len(agent.table)}")


if __name__ == "__main__":
    main()
