
from game import Game


class GameControl():

    def __init__(self):
        self.game = Game()

        self.ACTION_LEFT = 0
        self.ACTION_RIGHT = 1
        self.ACTION_STAY = 2

        self.previous_score = 0
        self.steps = 0

    def reset(self) -> dict:
        self.game.start_game()
        self.previous_score = self.game.score
        self.steps = 0

        return self.get_state()

    def play(self):
       if self.game.play_game: return
       self.game.play_game = True
       self.game.start_game()

    def callback():
        ...


    def step(self, action: int):
        if action not in (self.ACTION_LEFT, self.ACTION_STAY, self.ACTION_RIGHT):
            raise ValueError()

        if not self.game.play_game or self.game.player.dead:
            return self.get_state(), 0.0, True, False, {}

        self.game.step(action)
        self.steps += 1

        state = self.get_state()
        current_score = self.game.score

        reward = float(current_score - self.previous_score)
        self.previous_score = current_score

        terminated = self.game.player.dead
        truncated = False

        info = {
            "score": current_score,
            "steps": self.steps,
        }

        return state, reward, terminated, truncated, info

    def game_status(self):
        return self.game.play_game


    def extract_sprite_states(self, sprites, player):
        states = []

        for sprite in sprites:
            rect = sprite.rect

            states.append({
                "relative_x": (
                    rect.centerx - player.rect.centerx
                ) / self.game.SCREEN_WIDTH,

                "relative_y": (
                    rect.centery - player.rect.centery
                ) / self.game.SCREEN_HEIGHT,

                "width": rect.width / self.game.SCREEN_WIDTH,
                "height": rect.height / self.game.SCREEN_HEIGHT,
            })

        return states


    def get_state(self) -> dict | None:
        state = {}
        if (self.game.play_game and self.game.player):
            state['pos_x'] = self.game.player.x # позиция игрока
            state['pos_y'] = self.game.player.y 
            state['velocity_y'] = self.game.player.velocity_y # верт скорость
            state['pre_velocity_y'] = self.game.player.prior_y_velocity # предыд верт скорость
            state['is_left'] = self.game.player.left # послд движ
            state['is_right'] = self.game.player.right # послд движ
            state['is_up'] = self.game.player.jumping # послд движ
            state['is_down'] = self.game.player.falling # послд движ
            
            state['platforms'] = self.extract_sprite_states(self.game.platforms, self.game.player) # послд движ
            state['bullets'] = self.extract_sprite_states(self.game.bullets, self.game.player) # послд движ
            state['monsters'] = self.extract_sprite_states(self.game.monsters, self.game.player) # послд движ
            state['blackholes'] = self.extract_sprite_states(self.game.blackholes, self.game.player) # послд движ
            state['UFOs'] = self.extract_sprite_states(self.game.UFOs, self.game.player)

        return state if state else None

if __name__ == '__main__':
    control = GameControl()
    state = control.reset()

    while True:
        action = 1

        state, reward, terminated, truncated, info = control.step(action)

        print(state, reward, info)

        if terminated or truncated:
            break
