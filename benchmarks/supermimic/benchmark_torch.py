#!/usr/bin/env python3
"""Controlled FP32 benchmark of pinned official SuperMimic modules.

Input fixtures are generated once by export_fixture.jl.
This harness disables the official Dynamics CUDA BF16 autocast for the FP32 row.
"""
import argparse
import contextlib
import gc
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from tensordict import TensorDict

parser = argparse.ArgumentParser()
parser.add_argument('--upstream', required=True)
parser.add_argument('--fixture', required=True)
parser.add_argument('--device', choices=('cpu', 'cuda'), required=True)
parser.add_argument('--output', required=True)
parser.add_argument('--warmup', type=int, default=3)
parser.add_argument('--samples', type=int, default=25)
parser.add_argument('--backward-samples', type=int, default=25)
parser.add_argument('--bodies', type=int, default=30)
parser.add_argument('--task', choices=('both','gencoord','maxcoord'), default='both')
parser.add_argument('--compile', action='store_true')
parser.add_argument('--gelu', choices=('exact', 'tanh'), default='exact')
parser.add_argument('--phase', choices=('all', 'wm'), default='all')
parser.add_argument('--cuda-graph', action='store_true')
args = parser.parse_args()
if args.cuda_graph and args.compile:
    parser.error('choose either --compile or --cuda-graph')
if min(args.samples, args.backward_samples) < 1 or args.warmup < 0:
    parser.error('sample counts must be positive and warmup nonnegative')
sys.path.insert(0, str(Path(args.upstream) / 'src'))
from supermimic.models import Dynamics, MultiEncoderAE
from supermimic.representations import create_representation, _assemble_goal

# Official Dynamics chooses BF16 automatically for a CUDA input. The fair FP32
# comparison explicitly overrides this scope, while preserving module code.
original_autocast = torch.autocast
@contextlib.contextmanager
def controlled_autocast(*positional, **keywords):
    yield

torch.autocast = controlled_autocast
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.set_float32_matmul_precision('highest')
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
torch.manual_seed(1)
device = torch.device(args.device)
fixture = Path(args.fixture)
metadata = json.loads((fixture / 'fixture.json').read_text())

def load_array(name):
    spec = metadata[name]
    data = np.fromfile(fixture / spec['path'], dtype='<f4').reshape(spec['numpy_shape'])
    if data.ndim == 3:
        data = data.transpose(1,0,2)
    return torch.from_numpy(data.copy()).to(device)

def sync():
    if device.type == 'cuda':
        torch.cuda.synchronize()

def measure(fn, samples=None, warmup=None):
    if samples is None: samples = args.samples
    if warmup is None: warmup = args.warmup
    for _ in range(warmup):
        fn()
    sync()
    elapsed = []
    for _ in range(samples):
        sync()
        before = time.perf_counter_ns()
        fn()
        sync()
        elapsed.append((time.perf_counter_ns() - before) / 1e6)
    return dict(median_ms=statistics.median(elapsed), min_ms=min(elapsed),
                p90_ms=float(np.percentile(elapsed, 90)), samples_ms=elapsed)

state_generalized = load_array('generalized')
references = load_array('references')
actions = load_array('actions')
scale, neutral = load_array('scale').reshape(-1), load_array('offset').reshape(-1)
batch = actions.shape[0]
goal_frames = references.shape[1]
wm_steps = actions.shape[1]
context = torch.zeros(batch, 0, device=device)
rows = []

for task in ('gencoord', 'maxcoord'):
    if args.task != 'both' and args.task != task: continue
    full = state_generalized if task == 'gencoord' else load_array('maximal')
    bodies = args.bodies
    if task == 'maxcoord' and bodies == 14:
        # The G1 body preorder from the official MJCF, restricted to the
        # tracking task's native fourteen-body list.
        indices = [0,2,4,6,8,10,12,15,17,19,22,24,26,29]
        parts = torch.split(full, (90,120,90,90), dim=-1)
        full = torch.cat([part.reshape(*part.shape[:-1],30,width)[...,indices,:].flatten(-2)
                          for part,width in zip(parts,(3,4,3,3))],-1)
    elif task == 'maxcoord' and bodies != 30:
        raise ValueError('supported MaxCoord body counts are14 and30')
    representation = create_representation(task, full.shape[-1], 29,
        1/60, 4, neutral, 'rep_state').to(device)
    dynamics = Dynamics(representation, 29, 0, scale, neutral, (256,256,256)).to(device)
    if args.gelu == 'tanh':
        for module in dynamics.modules():
            if isinstance(module, torch.nn.GELU):
                module.approximate = 'tanh'
    dynamics.eval()
    policy = MultiEncoderAE(representation.rep_state_dim, 29,
        [SimpleNamespace(name='motion', goal_dim=goal_frames*(58+6))],
        {'motion': 1.0}, 32, (256,128,64), 0.0, 1).to(device)
    policy.eval()
    aux = representation.extract_aux_state(full[:,0])
    features = representation.represent(full[:,0])
    target_aux = representation.extract_aux_state(full[:,1:])
    target_rep = representation.represent(full[:,1:])
    weights = dict(root_pos=1/.01**2, root_ori=1/.02**2,
        joint_pos=1/.1**2, joint_vel=1/3.14**2,
        body_pos=1/.05**2, body_rot=1/.1**2,
        body_vel=1.0, body_avel=1/3.14**2)
    target_blocks = representation.loss_blocks(target_rep, target_aux)

    def forward():
        with torch.no_grad():
            return dynamics(representation.represent(full[:,0]), actions[:,0],
                representation.extract_aux_state(full[:,0]), context)

    def wm_backward():
        dynamics.zero_grad(set_to_none=True)
        prediction_aux, prediction_rep = aux, features
        all_aux, all_rep = [], []
        for step in range(wm_steps):
            prediction_aux, prediction_rep = dynamics(prediction_rep,
                actions[:,step], prediction_aux, context)
            all_aux.append(prediction_aux)
            all_rep.append(prediction_rep)
        blocks = representation.loss_blocks(torch.stack(all_rep,1), torch.stack(all_aux,1))
        total_width = sum(block.shape[-1] for block in blocks.values())
        loss = sum(((block-target_blocks[name])**2).mean() * weights[name] * block.shape[-1]
                   for name, block in blocks.items()) / total_width
        loss.backward()
        return loss

    # Official goal builder takes generalized reference joint targets and anchor
    # root pose, matching Julia's raw reference goal construction.
    goal_content = torch.cat((references[:,:,7:36], references[:,:,42:71]),-1).flatten(1)
    root_aux = state_generalized[:,0,:7]
    def actor_forward():
        with torch.no_grad():
            _, goal = _assemble_goal(goal_content, root_aux[:,:3], root_aux[:,3:7],
                references[:,:,:3], references[:,:,3:7])
            sensor = representation.represent(full[:,0])
            obs = TensorDict({'history':sensor.unsqueeze(1), 'goal_motion':goal},
                batch_size=[batch])
            return policy(obs).clamp(-10,10)

    phases = [('dynamics_forward',forward),('wm_loss_backward',wm_backward),('actor_forward',actor_forward)]
    if args.phase == 'wm':
        phases = [('wm_loss_backward', wm_backward)]
    for phase, fn in phases:
        sync()
        wrapper_started = time.perf_counter_ns()
        if args.compile: fn = torch.compile(fn)
        compile_wrapper_seconds = (time.perf_counter_ns()-wrapper_started)*1e-9
        sync()
        first_started = time.perf_counter_ns()
        check = fn()
        sync()
        first_execution_seconds = (time.perf_counter_ns()-first_started)*1e-9
        if isinstance(check, tuple):
            assert all(torch.isfinite(v).all() for v in check)
        else:
            assert torch.isfinite(check).all()
        sync()
        del check
        gc.collect()
        if args.cuda_graph:
            if device.type != 'cuda': raise ValueError('CUDA graph requires CUDA')
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3): fn()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                graph_result = fn()
            fn = graph.replay
        validation = {}
        if phase == 'wm_loss_backward':
            validation['loss'] = float((graph_result if args.cuda_graph else fn()).detach().cpu())
            validation['gradient_norm'] = float(torch.sqrt(sum(p.grad.float().square().sum() for p in dynamics.parameters() if p.grad is not None)).cpu())
        timed = measure(fn, samples=args.backward_samples if phase=='wm_loss_backward' else args.samples,
                        warmup=args.warmup)
        rows.append(dict(task=task, phase=phase, batch=batch, wm_steps=wm_steps,
            state_dim=full.shape[-1], rep_dim=representation.rep_state_dim,
            prediction_dim=representation.prediction_dim, maxcoord_bodies=bodies if task=='maxcoord' else None, compile_wrapper_seconds=compile_wrapper_seconds, first_execution_seconds=first_execution_seconds, validation=validation, **timed))
        print(json.dumps(rows[-1]), flush=True)

result = dict(implementation='official-pytorch', upstream_revision='5fb92297ab4fe3d86629d9f0c635334791bb0d5f',
    device=args.device, precision='float32-autocast-disabled', compiled=args.compile, cuda_graph=args.cuda_graph,
    torch=torch.__version__, python=platform.python_version(), threads=1,
    gpu=torch.cuda.get_device_name() if device.type=='cuda' else None,
    metadata=metadata, compile_backend='inductor-default', gelu='exact-erf' if args.gelu == 'exact' else 'tanh-approximation', inductor_cache_directory=os.environ.get('TORCHINDUCTOR_CACHE_DIR'), measurements=rows)
Path(args.output).write_text(json.dumps(result,indent=2))
