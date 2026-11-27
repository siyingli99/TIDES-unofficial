# TIDES — unofficial re-implementation

> **This is not the official code.** It is an independent re-implementation of the event generator of
> **TIDES: Time-Derivative Event Simulation via Deformable Reconstruction**
> (Christopher Thirgood, Dipon Kumar Ghosh, Simon Hadfield, University of Surrey),
> [arXiv:2606.02058](https://arxiv.org/abs/2606.02058). The official code is at
> [ThirgoodC/TIDES](https://github.com/ThirgoodC/TIDES). Please cite the original paper and refer to the
> official repository for the authors' implementation.

We wrote this re-implementation as a baseline for [EvRoot](https://github.com/siyingli99/EvRoot), before
the official code was available. It follows Sec. 3 of the paper and runs on EvRoot's continuous-time
Gaussian renderer, which provides log brightness L, its time derivative, the accumulated opacity and its
derivative, and the contributor count per pixel. Scene reconstruction (the deformable Gaussian model of
TIDES) is **not** part of this repository; the generator runs on any scene the EvRoot renderer can load.
Any difference to the official TIDES results is our responsibility, not the authors'.

## What is implemented

| part | paper | here |
|---|---|---|
| crossing prediction | linear model (Eqs. 16–17), several events per pixel and step | `model="linear"` |
| | quadratic model using the next render | `model="quadratic"` |
| step schedule | fixed query rate | `schedule="fixed"`, step `base_dt` |
| | adaptive step from the risk score of Eq. 18 (coverage, contributor count, \|α̇\|) | `schedule="adaptive"`, step `base_dt·κ(R)` |
| emission gate | no events where the accumulated opacity b < b_min | `b_min`, `gate_mode` |
| sensor front end / readout arbiter | optional | not implemented (identity front end, the paper default) |

Constants the paper does not specify were fixed by us before any experiment: risk weights 1/3 each,
κ_min = 0.1, risk quantile 0.99, b_min = 1e-3, at most 64 events per pixel and step. Two options are our
additions for robustness studies and are off by default: `gate_mode="either"` (gate passes if b ≥ b_min at
either end of the step; the paper does not say when b is evaluated) and `catch_up=True` (linear model:
also emit crossings that the next render reveals but the linear prediction missed).

## Environment

The generator uses EvRoot's renderer and scene loaders, so set up EvRoot first:

```bash
git clone https://github.com/siyingli99/EvRoot.git
cd EvRoot
bash scripts/setup_env.sh                    # conda env "evroot" (PyTorch 2.7 + CUDA 12.8, gsplat 1.3)
bash scripts/download_assets.sh pandaset     # reconstructed PandaSet scenes
cd ..

git clone https://github.com/siyingli99/TIDES-unofficial.git
cd TIDES-unofficial
conda activate evroot
pip install --no-deps -e .
```

## Inference

```bash
python run_tides.py --evroot ../EvRoot --scene 032 --start 5.3 --duration 0.05 \
    --width 346 --height 260 --variant tidesadapt_16000 --out outputs/032
```

Events are written to `outputs/032/<variant>/events.npz` (`x`, `y`, `t` in seconds, `p` ∈ {−1, +1}) with
run statistics in `diag.json` (event count, number of renders, rendered area `total_Q`, wall time).

| variant | model | step |
|---|---|---|
| `tides_<rate>` | linear | fixed, 1/rate |
| `tidesq_<rate>` | quadratic | fixed, 1/rate |
| `tidesadapt_<rate>` | linear | adaptive, from 1/rate down to 0.1/rate |

Suffixes after the kind: `b` (gate at either step end), `n` (gate off, b_min = 0), `bc` / `nc` (`b` / `n`
plus catch-up), e.g. `tidesn_16000`, `tidesadaptn_16000`. `--mode ego_only|actor_only` freezes the actors
or the camera.

The generator can also be called from Python on any EvRoot render session:

```python
from tides_sim import TidesConfig, simulate_tides
cfg = TidesConfig(model="linear", schedule="adaptive", base_dt=1 / 16000)
x, y, t, p, diag = simulate_tides(session, start=t0, end=t1, cfg=cfg)
```

## Citation

If you use this code, please cite the original TIDES paper:

```bibtex
@article{thirgood2026tides,
  title   = {{TIDES}: Time-Derivative Event Simulation via Deformable Reconstruction},
  author  = {Thirgood, Christopher and Ghosh, Dipon Kumar and Hadfield, Simon},
  journal = {arXiv preprint arXiv:2606.02058},
  year    = {2026}
}
```

## License

MIT for this re-implementation (see [LICENSE](LICENSE)). The method belongs to the TIDES authors.
