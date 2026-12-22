"""Табличный Q-learning по кадрам игры. Модель по умолчанию — q_table_image.json."""

from q_learning import main


def create_image_env():
    # Game открывает экран при импорте, после настройки SDL в main().
    from back_cmds import GameControl
    from image_state import ImageState

    class ImageGameControl(GameControl):
        renders_observation = True

        def reset(self):
            self.extractor = ImageState()
            return super().reset()

        def get_state(self):
            self.game.draw()
            return self.extractor(self.game.screen)

    return ImageGameControl()


if __name__ == "__main__":
    main(source="image", env_factory=create_image_env)
