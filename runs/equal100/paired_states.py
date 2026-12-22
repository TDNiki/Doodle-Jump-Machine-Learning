"""Сверка двух способов наблюдения на одних и тех же игровых шагах."""
import os, sys, random, csv
from pathlib import Path
os.environ['SDL_VIDEODRIVER']=os.environ['SDL_AUDIODRIVER']='dummy'
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parents[1]))
from q_learning import QLearningAgent, discretize
from q_learning_image import create_image_env
from back_cmds import GameControl
agent=QLearningAgent()
agent.load(root/'image.json')
env=create_image_env()
with (root/'paired_states.csv').open('w',newline='') as stream:
    out=csv.writer(stream)
    out.writerow('seed step iv ix iy tv tx ty action alternative score'.split())
    for seed in range(1000000,1000020):
        random.seed(seed)
        agent.rng.seed(seed)
        env.game.main_menu=False
        env.game.frame=env.game.quadrant_idx=0
        env.game.fade_out_alpha=255
        obs=env.reset()
        for step in range(1,3001):
            image=discretize(obs)
            true=discretize(GameControl.get_state(env))
            rng=agent.rng.getstate()
            alt=agent.choose_action(true,0)
            agent.rng.setstate(rng)
            action=agent.choose_action(image,0)
            obs,_,dead,cut,info=env.step(action)
            out.writerow([seed,step,*image,*true,action,alt,round(info['score'],4)])
            if dead or cut:break
