# jaxgcrl-envs

Standalone, modern-Brax (`brax>=0.12`, `mujoco-mjx>=3.2`) environments-only package unifying **JaxGCRL** and **scaling-crl** (`AntMaze` U2–U7 variants, `AntMazeGeneralization`, `HumanoidMaze`, `Arm*` manipulation, etc.) without `brax.v1`, agent code, or training framework dependencies.

## Installation

```bash
pip install git+https://github.com/wzhhasadream/jaxgcrl-envs.git
```

## Quick Usage

```python
import jax
import jax.numpy as jnp
import jaxgcrl_envs

print(jaxgcrl_envs.list_envs())
env = jaxgcrl_envs.make("ant_u4_maze")  # binary 0/1 sparse reward by default
eval_name = jaxgcrl_envs.eval_env_name("ant_u4_maze")  # -> "ant_u4_maze_eval"

state = env.reset(jax.random.PRNGKey(0))
next_state = env.step(state, jnp.zeros(env.action_size))
```

## Environment Families

- **Ant locomotion & mazes**: `ant`, `ant_random_start`, `ant_ball`, `ant_ball_maze`, `ant_ball_u_maze`, `ant_push`, `ant_u_maze`, `ant_u2_maze`..`ant_u7_maze` (plus `_eval` / `_single_eval` variants), `ant_big_maze`, `ant_big_maze_eval`, `ant_hardest_maze`, `ant_hardest_maze_eval`, and `ant_<layout>_gen_<config>` (e.g. `ant_u_maze_gen_1f2f`)
- **Humanoid & point mazes**: `humanoid`, `humanoid_u_maze`, `humanoid_u_maze_eval`, `humanoid_big_maze`, `humanoid_big_maze_eval`, `humanoid_hardest_maze`, `simple_u_maze`..`simple_hardest_maze`
- **Manipulation & classic control**: `arm_reach`, `arm_grasp`, `arm_grasp_<noise>`, `arm_push_easy`, `arm_push_hard`, `arm_binpick_easy`, `arm_binpick_easy_EEF`, `arm_binpick_hard`, `reacher`, `pusher`, `pusher_easy`, `pusher_hard`, `pusher_reacher`, `pusher2`, `cheetah`
