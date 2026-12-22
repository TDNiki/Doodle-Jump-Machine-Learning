import os
os.environ['SDL_VIDEODRIVER']=os.environ['SDL_AUDIODRIVER']='dummy'
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from q_learning import QLearningAgent,run_episode
from back_cmds import GameControl
import csv
root=Path('runs/equal100')
env=GameControl()
for index,name in enumerate(('left','right','stay','random','transfer')):
    agent=QLearningAgent()
    if name=='transfer':
        agent.load(root/'image.json')
    replay=[index]*3000 if index<3 else None
    with (root/(name+'.csv')).open('x',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['seed','score','steps','end_reason'])
        for seed in range(1000000,1000100):
            s,_,r,actions=run_episode(env,agent,3000,float(name=='random'),False,seed,replay=replay)
            writer.writerow([seed,round(s,4),len(actions),r])
    print(name,flush=True)
