#!/usr/bin/env python3
"""Five-scene closed-loop efficiency comparison for Step 3."""
from __future__ import annotations
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
os.environ.setdefault('JAX_PLATFORMS','cpu')
import argparse, csv, json, statistics, time, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'VBD')]
import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw
from waymax import agents, dynamics, datatypes
from waymax.config import DatasetConfig, DataFormat, EnvironmentConfig, ObjectType
from waymax.utils import geometry
from waymax.metrics import LogDivergenceMetric, OverlapMetric
from waymax.metrics.comfort import KinematicsInfeasibilityMetric
import jax
import jax.numpy as jnp
from vbd.data.dataset import WaymaxTestDataset
from vbd.data.waymax_utils import create_iter
from vbd.model.utils import set_seed
from vbd.sim_agent.sim_actor import VBDTest, sample_to_action
from vbd.sim_agent.waymax_env import WaymaxEnvironment
from vbd.sim_agent.waymax_metrics import OffroadMetric, WrongWayMetric
from vbd.waymax_visualization.plotting import plot_state
from cosolv.flow_model import CoSolvFlow
from cosolv.ddim_sampler import sample_ddim
from eval_waymax_baselines import (DIAGNOSTIC_IDS, N_SIM_AGENTS, calculate_metrics,
    compute_step_metrics, current_valid, prepare_scene, restore_background, run_log_replay)

METHODS = ('VBD-DDPM-50','VBD-DDIM-10','VBD-DDIM-8','VBD-DDIM-4',
           'CFM-Euler-8','CFM-Midpoint-4','CFM-Euler-4')

def load_vbd(ckpt, cfg_path, device):
    cfg=yaml.safe_load(Path(cfg_path).read_text(encoding='utf-8'))
    m=VBDTest(cfg=cfg,reward_func=None)
    raw=torch.load(str(ckpt),map_location='cpu',weights_only=False)
    m.load_state_dict(raw.get('state_dict',raw),strict=True)
    m.reset_agent_length(N_SIM_AGENTS); m.to(device).eval(); return m

def load_cfm(ckpt,cfg_path,device):
    cfg=yaml.safe_load(Path(cfg_path).read_text(encoding='utf-8'))
    m=CoSolvFlow(cfg)
    raw=torch.load(str(ckpt),map_location='cpu',weights_only=False)
    m.load_state_dict(raw.get('state_dict',raw),strict=True)
    m.to(device).eval(); return m

def sample(method, model, batch):
    if model.device.type=='cuda': torch.cuda.synchronize(model.device)
    start=time.perf_counter()
    if method=='VBD-DDPM-50': pred=model.sample_denoiser(batch,use_tqdm=False,save_history=False)
    elif method=='VBD-DDIM-10': pred=sample_ddim(model,batch,ddim_steps=10,eta=0.,save_history=False)
    elif method=='VBD-DDIM-8': pred=sample_ddim(model,batch,ddim_steps=8,eta=0.,save_history=False)
    elif method=='VBD-DDIM-4': pred=sample_ddim(model,batch,ddim_steps=4,eta=0.,save_history=False)
    elif method=='CFM-Euler-8': pred=model.sample_ode(batch,ode_steps=8,solver='euler',save_history=False)
    elif method=='CFM-Midpoint-4': pred=model.sample_ode(batch,ode_steps=4,solver='midpoint',save_history=False)
    elif method=='CFM-Euler-4': pred=model.sample_ode(batch,ode_steps=4,solver='euler',save_history=False)
    if model.device.type=='cuda': torch.cuda.synchronize(model.device)
    elapsed=(time.perf_counter()-start)*1000
    tr=pred['denoised_trajs'][0].detach().cpu().numpy()
    if not np.isfinite(tr).all(): raise ValueError(f'{method} returned nonfinite trajectory')
    actual_nfe=pred.get('nfe')
    if actual_nfe is None:
        actual_nfe=len(range(model.early_stop,model.noise_scheduler.num_steps,model.skip))
    return tr,elapsed,int(actual_nfe)

def evaluate(method,env,scenario,dataset,model,replan):
    t0=time.perf_counter(); state=env.reset(scenario); frames=[compute_step_metrics(state)]; masks=[current_valid(state)]
    samples=[]; plan=None; ids=None; nfe_values=[]; n_steps=int(state.remaining_timesteps)
    for t in range(n_steps):
        if t%replan==0:
            batch,ids=prepare_scene(dataset,state)
            plan,ms,nfe=sample(method,model,batch); samples.append(ms); nfe_values.append(nfe)
        curr=current_valid(state); sdc=np.asarray(state.object_metadata.is_sdc)
        keep=curr[ids]; active=ids[keep]
        action=sample_to_action(plan[:len(ids)][keep, t % replan],np.ones(len(active),bool),active,len(curr))
        ns=env.step_sim_agent(state,[action]); state=restore_background(ns,action.is_controlled)
        masks.append(current_valid(state)); frames.append(compute_step_metrics(state))
    metrics,_=calculate_metrics(frames,masks)
    elapsed=time.perf_counter()-t0
    if int(state.remaining_timesteps)!=0: raise RuntimeError('incomplete rollout')
    return metrics,dict(sample_ms_per_replan=float(np.mean(samples)),step_ms_e2e=1000*elapsed/n_steps,
        total_s=elapsed,replans=len(samples),nfe=int(round(np.mean(nfe_values))),nfe_values=nfe_values)

def save_triptych(out, sid, states):
    out.mkdir(parents=True,exist_ok=True)
    names=('Log-Replay','VBD-DDPM-50','CFM-Euler-8')
    for ti in (0,40,79):
        imgs=[Image.fromarray(plot_state(states[n][min(ti,len(states[n])-1)])) for n in names]
        w,h=imgs[0].size; canvas=Image.new('RGB',(w*3,h+32),'white'); draw=ImageDraw.Draw(canvas)
        for i,(name,img) in enumerate(zip(names,imgs)):
            canvas.paste(img,(i*w,32)); draw.text((i*w+8,8),name,fill='black')
        canvas.save(out/f'{sid}_triptych_t{ti:02d}.png')

def main():
    root=ROOT
    ap=argparse.ArgumentParser()
    ap.add_argument('--tfrecord',default='/mnt/d/womd_data/waymo_v1.2_tf/validation/validation_tfexample.tfrecord-00000-of-00150')
    ap.add_argument('--id-json',type=Path,default=root/'docs/val_300_interactive_ids.json')
    ap.add_argument('--vbd-ckpt',type=Path,default=Path('/mnt/d/womd_data/runs/vbd_smoke/VBD_local_smoke_20261224184819/epoch=09.ckpt'))
    ap.add_argument('--vbd-cfg',type=Path,default=Path('/mnt/d/womd_data/runs/vbd_smoke/VBD_local_smoke_20261224184819/config.yaml'))
    ap.add_argument('--cfm-ckpt',type=Path,required=True); ap.add_argument('--cfm-cfg',type=Path,required=True)
    ap.add_argument('--device',default='cuda'); ap.add_argument('--replan',type=int,default=10); ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--out-csv',type=Path,default=root/'docs/step3/efficiency_5scenes.csv')
    ap.add_argument('--out-json',type=Path,default=root/'docs/step3/efficiency_5scenes.json')
    ap.add_argument('--vis-dir',type=Path,default=root/'docs/step3/vis'); args=ap.parse_args()
    set_seed(args.seed)
    env=WaymaxEnvironment(dynamics_model=dynamics.StateDynamics(),config=EnvironmentConfig(controlled_object=ObjectType.VALID,max_num_objects=64,allow_new_objects_after_warmup=True))
    dataset=WaymaxTestDataset(data_dir=None,anchor_path=str(root/'VBD/vbd/data/cluster_64_center_dict.pkl'),max_object=N_SIM_AGENTS)
    vbd=load_vbd(args.vbd_ckpt,args.vbd_cfg,args.device); cfm=load_cfm(args.cfm_ckpt,args.cfm_cfg,args.device)
    id_data=json.loads(args.id_json.read_text(encoding='utf-8')); available={x['scenario_id'] for x in id_data['selected'] if x['shard']=='validation-00000'}
    remaining=set(DIAGNOSTIC_IDS); rows=[]; vis={n:{} for n in ('Log-Replay','VBD-DDPM-50','CFM-Euler-8')}
    ds=DatasetConfig(path=args.tfrecord,max_num_objects=64,repeat=1,max_num_rg_points=30000,data_format=DataFormat.TFRECORD)
    for sid,scenario in create_iter(ds):
        if sid not in remaining: continue
        remaining.remove(sid); print(f'scene={sid} remaining={len(remaining)}',flush=True)
        if sid == DIAGNOSTIC_IDS[0]:
            states=[]; st=env.reset(scenario); states.append(st)
            for _ in range(int(st.remaining_timesteps)):
                st=run_log_replay(st); states.append(st)
            vis['Log-Replay'][sid]=states
        for method in METHODS:
            set_seed(args.seed+DIAGNOSTIC_IDS.index(sid)+1)
            model=vbd if method.startswith('VBD') else cfm
            metrics,timing=evaluate(method,env,scenario,dataset,model,args.replan)
            row=dict(scenario_id=sid,method=method,**metrics,**timing)
            rows.append(row); print(json.dumps(row,allow_nan=False),flush=True)
            if sid==DIAGNOSTIC_IDS[0] and method in ('VBD-DDPM-50','CFM-Euler-8'):
                states=[]; st=env.reset(scenario); states.append(st); pl=None; ids=None
                for t in range(int(st.remaining_timesteps)):
                    if method=='Log-Replay': st=run_log_replay(st)
                    else:
                        if t%args.replan==0:
                            ba,ids=prepare_scene(dataset,st); pl,_,_=sample(method,model,ba)
                        valid=current_valid(st); active=ids[valid[ids]]
                        act=sample_to_action(pl[:len(ids)][valid[ids], t % args.replan],np.ones(len(active),bool),active,len(valid))
                        st=restore_background(env.step_sim_agent(st,[act]),act.is_controlled)
                    states.append(st)
                vis[method][sid]=states
        # Persist completed scenes on every iteration.
        args.out_csv.parent.mkdir(parents=True,exist_ok=True)
        with args.out_csv.open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        if not remaining: break
    if remaining: raise RuntimeError(f'missing diagnostic scenes {sorted(remaining)}')
    base={r['scenario_id']:r['sample_ms_per_replan'] for r in rows if r['method']=='VBD-DDPM-50'}
    basee={r['scenario_id']:r['step_ms_e2e'] for r in rows if r['method']=='VBD-DDPM-50'}
    for r in rows:
        r['sampling_speedup_vs_ddpm50']=base[r['scenario_id']]/r['sample_ms_per_replan']
        r['e2e_speedup_vs_ddpm50']=basee[r['scenario_id']]/r['step_ms_e2e']
    with args.out_csv.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary={'scene_ids':DIAGNOSTIC_IDS,'methods':{},'config':{k:str(v) for k,v in vars(args).items()}}
    for method in METHODS:
        sub=[r for r in rows if r['method']==method]; summary['methods'][method]={}
        for key in ('nfe','sample_ms_per_replan','step_ms_e2e','sampling_speedup_vs_ddpm50','e2e_speedup_vs_ddpm50','collision','offroad','wrong_way','log_divergence','kinematic_infeasibility'):
            vals=[float(r[key]) for r in sub]; summary['methods'][method][key]={'mean':statistics.mean(vals),'std':statistics.stdev(vals) if len(vals)>1 else 0.,'n':len(vals)}
    args.out_json.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    if vis['Log-Replay'] and vis['VBD-DDPM-50'] and vis['CFM-Euler-8']:
        sid=DIAGNOSTIC_IDS[0]; save_triptych(args.vis_dir,sid,{k:v[sid] for k,v in vis.items()})
    print(f'Completed {len(rows)} runs. CSV={args.out_csv} JSON={args.out_json}',flush=True)
if __name__=='__main__': main()
