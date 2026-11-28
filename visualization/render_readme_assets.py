"""Render the README demo from a validated ASI run (no new experiment)."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from PIL import Image

from shepherding.evaluation.artifacts import validate_run

BG = '#0b1324'
PANEL = '#111e33'
FG = '#e2e8f0'
MUTED = '#94a3b8'
TEAL = '#2dd4bf'
ORANGE = '#fb923c'


def render(run_dir: Path, output: Path):
    record = validate_run(run_dir)
    states = [json.loads(line) for line in (run_dir / 'states.jsonl').read_text().splitlines()]
    metrics = record['metrics']
    scenario = record['manifest']['scenario']
    settings = record['truth']['settings']
    seed = scenario['seed']
    flock = scenario['num_sheep']
    goal = np.asarray(states[0]['goal_position'])
    radius = settings['GOAL_RADIUS']
    space = settings['SPACE_SIZE']
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11})
    fig = plt.figure(figsize=(10.4, 5.2), dpi=100, facecolor=BG)
    ax = fig.add_axes([.07, .14, .39, .78], facecolor=PANEL)
    ax.set(xlim=(0, space), ylim=(0, space), aspect='equal')
    ax.set_xticks(np.linspace(0, space, 5))
    ax.set_yticks(np.linspace(0, space, 5))
    ax.tick_params(colors=MUTED, labelsize=8, length=0, pad=7)
    for spine in ax.spines.values():
        spine.set_color('#26364d')
    ax.grid(color='#25334a', linewidth=.5, alpha=.55)
    ax.set_axisbelow(True)
    ax.add_patch(Circle(goal, radius, facecolor=TEAL, edgecolor=TEAL, alpha=.10))
    ax.add_patch(Circle(goal, radius, fill=False, edgecolor=TEAL, lw=1.4, linestyle=(0,(4,3))))
    ax.text(goal[0], goal[1], 'GOAL', color='#62d4c6', fontsize=8, ha='center', va='center', alpha=.8)
    trail, = ax.plot([], [], color=ORANGE, lw=1.4, alpha=.65)
    sheep = ax.scatter([], [], s=25, c=TEAL, edgecolors='#a8fff0', linewidths=.3, zorder=4)
    dog = ax.scatter([], [], s=78, c=ORANGE, marker='D', edgecolors='#ffdcc5', linewidths=.8, zorder=5)
    fig.text(.535,.91,'A REAL BASELINE ROLLOUT',color=TEAL,fontsize=9,weight='bold')
    fig.text(.535,.85,'One guide.\nA moving flock.',color=FG,fontsize=26,weight='bold',linespacing=1.2,va='top')
    counts = [scenario['num_abnormal_a'],scenario['num_abnormal_b'],scenario['num_abnormal_c']]
    label = 'Normal flock' if not any(counts) else 'Heterogeneous flock'
    fig.text(.535,.66,f'{label}  /  seed {seed}  /  {flock} agents',color=MUTED,fontsize=10)
    fig.text(.535,.565,'FRAME',color=MUTED,fontsize=8,weight='bold')
    fig.text(.755,.565,'INSIDE GOAL',color=MUTED,fontsize=8,weight='bold')
    frame_label = fig.text(.535,.49,'',color=FG,fontsize=24,weight='bold')
    inside_label = fig.text(.755,.49,'',color=TEAL,fontsize=24,weight='bold')
    fig.text(.535,.39,'CONTROL MODE',color=MUTED,fontsize=8,weight='bold')
    mode_label = fig.text(.535,.335,'',color=FG,fontsize=13)
    status_label = fig.text(.535,.245,'',color=MUTED,fontsize=10)
    fig.text(.535,.16,'●  Flock     ◆  Guide     ◌  Goal region',color=MUTED,fontsize=9)
    fig.text(.07,.055,'VALIDATED TRAJECTORY  ·  Frame-subsampled playback; speed is for display only.',color=MUTED,fontsize=8)
    frames=[]
    indices = sorted(set(range(0,len(states),3)) | {len(states)-1})
    for index in indices:
        state=states[index]
        positions=np.asarray(state['sheep_positions'])
        sheep.set_offsets(positions)
        dog.set_offsets([state['dog_position']])
        track=np.asarray([s['dog_position'] for s in states[max(0,index-24):index+1]])
        trail.set_data(track[:,0],track[:,1])
        inside=int(np.sum(np.linalg.norm(positions-goal,axis=1)<radius))
        frame_label.set_text(f"{state['frame']:03d} / {metrics['frames']}")
        inside_label.set_text(f'{inside:02d} / {flock}')
        mode_label.set_text(state['current_mode'].replace('_',' ').title())
        terminal=index==len(states)-1
        status_label.set_text('Task complete · pre-motion check' if terminal and metrics['success'] else 'Rule controller running' if not terminal else 'Episode reached its frame budget')
        status_label.set_color(TEAL if terminal and metrics['success'] else MUTED)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy()))
    durations=[100]*len(frames)
    durations[0]=900
    durations[-1]=1700
    palette = frames[0].quantize(colors=256)
    indexed = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    indexed[0].save(output/'shepherding-demo.gif',save_all=True,append_images=indexed[1:],duration=durations,loop=0,optimize=False,disposal=1)
    frames[-1].save(output/'shepherding-demo.png',optimize=True)
    plt.close(fig)
    print(json.dumps({'seed':seed,'states':len(states),'display_frames':len(frames),
                      'success':metrics['success'],'frames':metrics['frames'],
                      'gif_bytes':(output/'shepherding-demo.gif').stat().st_size}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path('docs/assets'))
    args=parser.parse_args()
    render(args.run_dir,args.output)
