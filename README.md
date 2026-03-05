# Apex-Loco: RMA for Quadruped Locomotion

Independent implementation of Rapid Motor Adaptation (Kumar et al., NeurIPS 2021) for the Unitree A1 in NVIDIA Isaac Gym.

## Overview

Two-phase training pipeline for sim-to-real transfer in legged locomotion:

- **Phase 1**: PPO base policy with asymmetric actor-critic. A privileged environment encoder compresses friction into an 8-dimensional latent vector z. The actor receives proprioceptive observations concatenated with z.
- **Phase 2**: 1D CNN adaptation module trained to reconstruct z from proprioceptive history alone, enabling deployment without privileged sensors.

## Results

| Metric | Value |
|--------|-------|
| Phase 1 tracking velocity reward | 0.73 |
| Phase 1 terrain curriculum level | 6.3 |
| Phase 2 adaptation loss (init) | 0.036 |
| Phase 2 adaptation loss (converged) | 0.015 |

## Usage

**Phase 1 training:**
```bash
cd legged_gym
python legged_gym/scripts/train.py --task=a1 --headless --max_iterations=1000
```

**Phase 2 training:**
```bash
python legged_gym/scripts/train_adaptation.py --task=a1 --headless \
  --load_run /path/to/logs/rough_a1/RUN_NAME --checkpoint 1000
```

**Deployment:**
```bash
python legged_gym/scripts/deploy.py --task=a1 --headless \
  --load_run /path/to/logs/rough_a1/RUN_NAME --checkpoint 1000
```

## Architecture

### Environment Encoder (Phase 1)
```
friction (1) -> Linear(1,256) -> ELU -> Linear(256,128) -> ELU -> Linear(128,8) -> z (8)
```

### Adaptation Module (Phase 2)
```
obs_history [batch, 50, 42] -> permute -> [batch, 42, 50]
-> Conv1d(42->32, k=3) -> ELU
-> Conv1d(32->32, k=3) -> ELU
-> Conv1d(32->32, k=3) -> ELU
-> flatten -> [batch, 1408]
-> Linear(1408, 128) -> ELU
-> Linear(128, 8) -> z_hat (8)
```

## Differences from Original Paper

| Aspect | Paper | This implementation |
|--------|-------|-------------------|
| Observation space | 42-dim | 235-dim (legged_gym default, includes terrain heights) |
| Environment params | friction, mass, COM, motor strength | friction only |
| Encoder input | 17-dim | 1-dim |
| Adaptation module | MLP embedding + CNN (kernels 8,5,5 stride 4,1,1) | Raw obs directly to CNN (kernels 3,3,3 stride 1,1,1) |
| Training scale | 15000 iterations, 1.2B steps | 1000 iterations, 98M steps |

## Credits

Built on top of:
- [legged_gym](https://github.com/leggedrobotics/legged_gym) (Rudin et al., ETH Zurich)
- [rsl_rl](https://github.com/leggedrobotics/rsl_rl) (ETH Zurich RSL)
- [NVIDIA Isaac Gym](https://developer.nvidia.com/isaac-gym)

Original paper:
> Kumar, A., Fu, Z., Pathak, D., & Malik, J. (2021). RMA: Rapid Motor Adaptation for Legged Robots. NeurIPS 2021.
