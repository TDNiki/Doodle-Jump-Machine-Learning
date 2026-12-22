"""Пересчёт сводных таблиц и графиков по журналам эксперимента."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
names=['Внутренние признаки','Признаки из кадра','DQN','Случайный выбор','Всегда влево','Всегда вправо','Стоять','Замена признаков']
colors=['#154770','#008070','#ad4925','#6a577b','#697677','#697677','#697677','#697677']
modes=['internal','image','dqn']
def load(k,mode):
    path=f'dqn/{mode}' if k=='dqn' else k+'_'+mode
    a=pd.read_csv(root/(path+'.csv'))
    base=42 if mode=='train' else 1000000
    assert a.episode.tolist()==list(range(1,101))
    assert a.seed.tolist()==list(range(base,base+100))
    assert a[['left','right','stay']].sum(axis=1).eq(a.steps).all()
    assert a.steps.between(1,3000).all()
    assert a.steps[a.end_reason=='step_limit'].eq(3000).all()
    assert np.allclose(a.epsilon, .99**np.arange(100) if mode=='train' else 0)
    return a
train=[load(k,'train') for k in modes]
test=[load(k,'eval') for k in modes]
for k in ['random','left','right','stay','transfer']:
    a=pd.read_csv(root/(k+'.csv'))
    assert a.seed.equals(test[0].seed)
    test.append(a)
def stats(a):
    s=a.score
    return dict(mean=s.mean(),median=s.median(),std=s.std(),q1=s.quantile(.25),
                q3=s.quantile(.75),best=s.max(),min=s.min(),steps=a.steps.sum(),
                avg_steps=a.steps.mean(),limit=a.end_reason.eq('step_limit').sum(),
                per_step=s.sum()/a.steps.sum(),under2000=(s<2000).sum())
summary=pd.DataFrame([stats(a) for a in test],index=names)
summary.to_csv(root/'summary.csv',encoding='utf-8-sig')
blocks=[]
for k,a in enumerate(train):
    for i,group in a.groupby((a.episode-1)//20):
        blocks.append(dict(agent=names[k],first=20*i+1,last=20*i+20,**stats(group)))
pd.DataFrame(blocks).to_csv(root/'blocks.csv',index=False,encoding='utf-8-sig')
rng=np.random.default_rng(42)
samples=rng.integers(0,100,size=(10000,100))
pairs=[]
for i,j in [(0,1),(0,2),(1,2),(0,3),(1,3),(2,3),(7,1),(0,4),(1,4),(2,4)]:
    delta=(test[i].score-test[j].score).to_numpy()
    lo,hi=np.quantile(delta[samples].mean(axis=1),[.025,.975])
    pairs.append(dict(first=names[i],second=names[j],wins=(delta>0).sum(),ties=(delta==0).sum(),
                      mean=delta.mean(),median=np.median(delta),low=lo,high=hi))
pd.DataFrame(pairs).to_csv(root/'pairs.csv',index=False,encoding='utf-8-sig')
timing=[]
for k,(a,b) in enumerate(zip(train,test)):
    timing.append(dict(agent=names[k],train_steps=a.steps.sum(),train_seconds=a.seconds.sum(),
                       train_ms=1000*a.seconds.sum()/a.steps.sum(),eval_ms=1000*b.seconds.sum()/b.steps.sum(),
                       **{cmd:100*b[cmd].sum()/b.steps.sum() for cmd in ['left','right','stay']}))
pd.DataFrame(timing).to_csv(root/'timing.csv',encoding='utf-8-sig',index=False)
plt.rcParams.update({'font.family':'Times New Roman','font.size':13})
def draw(name,fig):
    fig.savefig(root/(name+'.png'),dpi=200,bbox_inches='tight',pad_inches=.05)
    plt.close(fig)
def plot(h=3.1):
    f,a=plt.subplots(figsize=(7.6,h),layout='constrained')
    a.grid(axis='y',alpha=.25);a.set_axisbelow(True)
    return f,a
f,a=plot(3.35)
for k,x in enumerate(train):
    a.plot(x.episode,x.score.rolling(10).mean(),label=names[k],color=colors[k],lw=2,ls=['-','--','-.'][k])
a.set(xlim=(9,101),xlabel='Эпизод обучения',ylabel='Средний счёт за 10 игр',ylim=(0,20500))
a.legend(loc='upper left',ncol=3,fontsize=11,frameon=False)
draw('learning',f)
f,a=plot(3.1)
b=test[1]
for r,col,l in [('death',colors[2],'Гибель'),('step_limit',colors[1],'Лимит шагов')]:
    z=b[b.end_reason==r];a.scatter(z.episode,z.score,color=col,s=22,label=l)
a.set(xlabel='Контрольная игра',ylabel='Очки',ylim=(0,b.score.max()*1.23))
a.legend(ncol=2,frameon=False,loc='upper left')
draw('eval_image',f)
f,a=plot(3)
ds=(test[-1].score-b.score).to_numpy()
a.bar(np.arange(1,101),ds,color=np.where(ds>0,colors[0],colors[2]),width=.85)
a.set(xlabel='Номер парного испытания',ylabel='Разность счёта, очки',xlim=(0,101))
a.axhline(0,color='black',lw=.8)
draw('transfer',f)
f,a=plot(3.55)
box=a.boxplot([v.score for v in test[:4]],orientation='horizontal',tick_labels=names[:4],patch_artist=True,
              showmeans=True,meanprops={'marker':'D','markerfacecolor':'white','markeredgecolor':'black'},
              medianprops={'color':'black','linewidth':2},flierprops={'markersize':3})
for item,col in zip(box['boxes'],colors):item.set_facecolor(col);item.set_alpha(.55)
a.invert_yaxis();a.set_xlabel('Счёт за контрольную игру');a.grid(axis='x',alpha=.25)
draw('scores',f)
f,a=plot(2.9)
start=np.zeros(3)
for cmd,col,l in zip(['left','right','stay'],colors,['Влево','Вправо','Стоять']):
    vals=np.array([v[cmd] for v in timing])
    a.barh(names[:3],vals,left=start,label=l,color=col,height=.6)
    for i,v in enumerate(vals):
        if v>8:a.text(start[i]+v/2,i,f'{v:.1f}'.replace('.',','),color='white',ha='center',va='center')
    start+=vals
a.set(xlim=(0,100),xlabel='Доля команд, %');a.invert_yaxis()
a.legend(loc='lower center',bbox_to_anchor=(.5,1.0),ncol=3,frameon=False)
draw('actions',f)
f,a=plot(3.2)
for i,x in enumerate(test[:3]):
    a.plot(np.r_[0,np.sort(x.score),summary.best.max()],np.r_[0,np.arange(1,101),100],drawstyle='steps-post',color=colors[i],label=names[i],lw=2,ls=['-','--','-.'][i])
a.set(xlabel='Порог счёта, очки',ylabel='Игр со счётом до порога, %',ylim=(0,122))
a.legend(ncol=3,fontsize=11,loc='upper left',frameon=False)
draw('cdf',f)

f,a=plot(3.45)
for r,col,l in [('death',colors[2],'Гибель'),('step_limit',colors[1],'Лимит шагов')]:
    z=b[b.end_reason==r];a.scatter(z.steps,z.score,color=col,s=24,label=l,alpha=.72)
a.set(xlabel='Шаги за игру',ylabel='Очки',xlim=(0,3180),ylim=(0,b.score.max()*1.14))
a.legend(frameon=False,loc='upper left')
draw('duration',f)
paired=pd.read_csv(root/'paired_states.csv')
episodes=paired.groupby('seed')
assert episodes.size().tolist()==b.steps.iloc[:20].tolist()
assert np.allclose(episodes.score.last(),b.score.iloc[:20])
diff=paired[['iv','ix','iy']].to_numpy()!=paired[['tv','tx','ty']].to_numpy()
change=paired.action!=paired.alternative
assert (change<=diff.any(axis=1)).all()
result=pd.DataFrame(dict(speed=diff[:,0],horizontal=diff[:,1],vertical=diff[:,2],
                         state=diff.any(axis=1),action=change))
result.agg(['size','sum','mean']).T.to_csv(root/'mismatches.csv')
