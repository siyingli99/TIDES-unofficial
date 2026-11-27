#!/usr/bin/env python3
"""Run the TIDES re-implementation on a reconstructed PandaSet scene from EvRoot.

  python run_tides.py --evroot /path/to/EvRoot --scene 032 --start 5.3 --duration 0.05 \
      --variant tidesadapt_16000 --out outputs/032

Variants: tides_<rate> (linear, fixed step 1/rate), tidesq_<rate> (quadratic, fixed step),
tidesadapt_<rate> (linear, adaptive step from 1/rate down to kappa_min/rate). Optional suffix after
the kind: b (gate at either step end), n (gate off), bc / nc (b / n + catch-up), e.g. tidesn_16000.
Writes <out>/<variant>/events.npz (x, y, t, p) and diag.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

DEFAULTS = dict(kappa_min=0.1, risk_quantile=0.99, b_min=1e-3, n_max=64)   # fixed before any experiment
BASE_KINDS = ('tidesadapt', 'tidesq', 'tides')


def parse_variant(name: str) -> dict:
    kind, rate = name.split('_')
    for base in BASE_KINDS:
        if kind.startswith(base) and kind[len(base):] in ('', 'b', 'bc', 'n', 'nc'):
            suffix = kind[len(base):]
            break
    else:
        raise ValueError(f'not a TIDES variant: {name}')
    out = dict(model='quadratic' if base == 'tidesq' else 'linear',
               schedule='adaptive' if base == 'tidesadapt' else 'fixed', base_dt=1.0 / float(rate))
    if suffix.startswith('b'):
        out['gate_mode'] = 'either'
    if suffix.startswith('n'):
        out['b_min'] = 0.0
    if suffix.endswith('c'):
        if out['model'] != 'linear':
            raise ValueError('catch-up applies to the linear model only')
        out['catch_up'] = True
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--evroot', type=Path, required=True, help='EvRoot repository (renderer, scenes, assets)')
    ap.add_argument('--scene', default='032', help='PandaSet scene id of the EvRoot assets')
    ap.add_argument('--mode', choices=('ego_actor', 'ego_only', 'actor_only'), default='ego_actor')
    ap.add_argument('--start', type=float, default=5.3)
    ap.add_argument('--duration', type=float, default=0.05)
    ap.add_argument('--width', type=int, default=346)
    ap.add_argument('--height', type=int, default=260)
    ap.add_argument('--variant', default='tidesadapt_16000')
    ap.add_argument('--contrast', type=float, default=0.2)
    ap.add_argument('--out', type=Path, default=Path('outputs'))
    a = ap.parse_args()

    root = a.evroot.resolve()
    sys.path.insert(0, str(root))
    import os
    os.chdir(root)
    import numpy as np
    import torch
    import yaml
    from experiments.scripts.paper_r5.common import configure_inference_env
    from experiments.scripts.paper_r6.scenes import build_scene, make_session
    from tides_sim import TidesConfig, simulate_tides

    inference = yaml.safe_load((root / 'configs/inference_r5.yaml').read_text())
    configure_inference_env(inference)          # same renderer settings as every simulator in EvRoot
    r = inference['renderer']
    session_cfg = dict(near_plane=r['near_plane'], luminance_epsilon=r['luminance_epsilon'],
                       tile_size=inference['event_time']['tile_size'], compile_projection=r['compile_projection'])
    start, end = a.start, a.start + a.duration
    t0 = time.perf_counter()
    scene = build_scene(dict(kind='synthetic', scene=a.scene, mode=a.mode, start=start, duration=a.duration,
                             width=a.width, height=a.height))
    session = make_session(scene, session_cfg, start, end)
    session(start); session.clear(keep_scene_buffers=True)          # warm up outside the timed region
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    setup = time.perf_counter() - t0
    cfg = TidesConfig(**(DEFAULTS | parse_variant(a.variant) | dict(contrast_positive=a.contrast, contrast_negative=a.contrast)))
    x, y, t, p, diag = simulate_tides(session, start=start, end=end, cfg=cfg)

    out = (a.out if a.out.is_absolute() else HERE / a.out) / a.variant
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'events.npz', x=x.numpy(), y=y.numpy(), t=t.numpy(), p=p.numpy())
    diag.update(setup_wall_s=setup, variant=a.variant, scene=a.scene, mode=a.mode, start=start, end=end,
                width=a.width, height=a.height)
    (out / 'diag.json').write_text(json.dumps(diag, indent=2, default=float))
    print(json.dumps({k: diag[k] for k in ('events', 'queries', 'total_Q', 'wall_seconds')}, default=float))
    print(f'events -> {out / "events.npz"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
