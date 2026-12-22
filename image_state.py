"""Обработчик кадров для стандартной темы Default. Вход — только pygame.Surface."""

from statistics import median

import pygame


class ImageState:
    def __init__(self):
        self.player = None
        self.platforms = []
        self.velocity = 0.0

    def __call__(self, screen):
        width, height = screen.get_size()
        frame = pygame.transform.scale(screen, (width // 2, height // 2))
        green = pygame.mask.from_threshold(frame, (111, 183, 28), (44, 49, 50))
        yellow = pygame.mask.from_threshold(frame, (202, 198, 15), (35, 44, 55))
        platforms = [(2*r.centerx, 2*r.centery) for r in green.get_bounding_rects()
                     if 14 <= r.width <= 30 and 2 <= r.height <= 9 and r.top > 35]
        heads = [r for r in yellow.get_bounding_rects()
                 if 4 <= r.width <= 18 and 3 <= r.height <= 16 and r.top > 35]
        if heads:
            head = max(heads, key=lambda r: r.width * r.height)
            player = (2*head.centerx, 2*head.centery)
        elif self.player:
            player = self.player
        else:
            return {"velocity_y": 0.0, "platforms": []}

        # Камера прокручивает платформы в направлении, обратном движению игрока.
        if self.player:
            shifts = []
            for x, y in platforms:
                nearby = [y-py for px, py in self.platforms
                          if abs(px-x) <= 6 and abs(py-y) <= 60]
                if nearby:
                    shifts.append(min(nearby, key=abs))
            if shifts:
                # Поза спрайта меняется при прыжке, камера удерживает игрока по Y.
                self.velocity = -median(shifts)

        self.player, self.platforms = player, platforms
        return {
            "velocity_y": self.velocity,
            "platforms": [
                {"relative_x": (x-player[0])/width, "relative_y": (y-player[1])/height,
                 "height": 15/height}
                for x, y in platforms
            ],
        }
