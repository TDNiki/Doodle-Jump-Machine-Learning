"""Запуск из корня игры. Создаёт отдельную серию кадров и журнал."""
import os
import csv
import random
from pathlib import Path

os.environ["SDL_VIDEODRIVER"] = os.environ["SDL_AUDIODRIVER"] = "dummy"
import pygame as pg
from back_cmds import GameControl
from image_state import ImageState
from q_learning import discretize

OUT = Path("vision_test")
INK = (25, 45, 70)


def sprites():
    # Робот с жёлтым корпусом и светящимися глазами.
    bot = pg.Surface((44, 44), pg.SRCALPHA)
    pg.draw.line(bot, INK, (22, 9), (22, 2), 3)
    pg.draw.circle(bot, "#fb7959", (22, 3), 3)
    for x in (9, 27):
        pg.draw.rect(bot, INK, (x, 32, 9, 10), border_radius=3)
    pg.draw.rect(bot, INK, (3, 7, 38, 30), border_radius=9)
    pg.draw.rect(bot, (202, 198, 15), (6, 10, 32, 24), border_radius=7)
    for x in (15, 29):
        pg.draw.circle(bot, INK, (x, 21), 4)
        pg.draw.circle(bot, "white", (x, 20), 2)
    # Опора с фасками и отдельной зелёной площадкой.
    pad = pg.Surface((56, 16), pg.SRCALPHA)
    pg.draw.polygon(pad, INK, [(0, 0), (56, 0), (49, 16), (7, 16)])
    pg.draw.rect(pad, (111, 183, 28), (2, 2, 52, 12), border_radius=5)
    return bot, pad


def render(game, bot, pad):
    # Координаты нужны только для отрисовки.
    frame = pg.Surface((640, 900))
    frame.fill("#172944")
    for k in range(90):
        pg.draw.circle(frame, "#547591", (k*137 % 640, k*k*7 % 900), 2)
    for obj in game.platforms:
        frame.blit(pad, pad.get_rect(center=obj.rect.center))
    frame.blit(bot, bot.get_rect(center=game.player.rect.center))
    return frame


def fog(frame, alpha):
    # Накладываем светло-голубой слой до выделения масок.
    result = frame.copy()
    layer = pg.Surface(frame.get_size())
    layer.fill((215, 230, 250))
    layer.set_alpha(alpha)
    result.blit(layer, (0, 0))
    return result


def main():
    OUT.mkdir(exist_ok=True)
    env = GameControl()
    random.seed(42)
    env.game.main_menu = False
    env.reset()
    bot, pad = sprites()
    pg.image.save(bot, str(OUT / "robot.png"))
    pg.image.save(pad, str(OUT / "pad.png"))
    # Для каждой плотности тумана нужна своя история наблюдений.
    readers = {a: ImageState() for a in (0, 32, 96)}
    with (OUT / "states.csv").open("w", newline="") as stream:
        log = csv.writer(stream)
        log.writerow(["frame", "alpha", "count", "speed", "state"])
        for i in range(121):
            frame = render(env.game, bot, pad)
            for a, reader in readers.items():
                view = fog(frame, a)
                obs = reader(view)
                state = discretize(obs)
                log.writerow([i, a, len(obs["platforms"]), obs["velocity_y"], state])
                if i == 60:
                    pg.image.save(view, str(OUT / f"scene_{a}.png"))
            if i == 120:
                break
            # Одна траектория для всех трёх вариантов изображения.
            _, _, dead, cut, _ = env.step(2)
            if dead or cut:
                break


if __name__ == "__main__":
    main()
