import os
import xml.etree.ElementTree as ET

import jax
import mujoco
from brax import base, math
from brax.envs.base import PipelineEnv, State
from brax.io import mjcf
from jax import numpy as jnp

# Adapted from wang-kevin3290/scaling-crl envs/ant_maze_generalization.py for modern Brax.

RESET = R = "r"
GOAL = G = "g"

U_MAZE = [
    [1, 1, 1, 1, 1],
    [1, R, 0, 0, 1],
    [1, 1, 1, 0, 1],
    [1, G, 0, 0, 1],
    [1, 1, 1, 1, 1],
]

U2_MAZE = [
    [1, 1, 1, 1, 1, 1],
    [1, R, 0, 0, 0, 1],
    [1, 1, 1, 1, 0, 1],
    [1, G, 0, 0, 0, 1],
    [1, 1, 1, 1, 1, 1],
]

U3_MAZE = [
    [1, 1, 1, 1, 1, 1, 1],
    [1, R, 0, 0, 0, 0, 1],
    [1, 1, 1, 1, 1, 0, 1],
    [1, G, 0, 0, 0, 0, 1],
    [1, 1, 1, 1, 1, 1, 1],
]

U4_MAZE = [
    [1, 1, 1, 1, 1],
    [1, 0, 0, 0, 1],
    [1, R, 1, 0, 1],
    [1, 1, 1, 0, 1],
    [1, G, 1, 0, 1],
    [1, 0, 0, 0, 1],
    [1, 1, 1, 1, 1],
]

U5_MAZE = [
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 0, 0, 0, 0, 0, 0, 1],
    [1, R, 1, 1, 1, 1, 0, 1],
    [1, 1, 1, 1, 1, 1, 0, 1],
    [1, G, 1, 1, 1, 1, 0, 1],
    [1, 0, 0, 0, 0, 0, 0, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
]

MAZE_LAYOUTS = {
    "u_maze": U_MAZE,
    "u2_maze": U2_MAZE,
    "u3_maze": U3_MAZE,
    "u4_maze": U4_MAZE,
    "u5_maze": U5_MAZE,
}

MAZE_HEIGHT = 0.5


def get_forward_path(maze_layout):
    start, end = None, None
    for i in range(len(maze_layout)):
        for j in range(len(maze_layout[0])):
            if maze_layout[i][j] == RESET:
                start = (i, j)
            elif maze_layout[i][j] == GOAL:
                end = (i, j)
    return dfs(maze_layout, start, end)


def dfs(maze_layout, start, end):
    dx = [0, 1, 0, -1]
    dy = [1, 0, -1, 0]
    prev_x, prev_y = None, None
    curr_x, curr_y = start
    path = []

    while not (curr_x == end[0] and curr_y == end[1]):
        path.append((curr_x, curr_y))
        for direction in range(4):
            next_x, next_y = curr_x + dx[direction], curr_y + dy[direction]
            assert 0 <= next_x < len(maze_layout) and 0 <= next_y < len(maze_layout[0])
            if maze_layout[next_x][next_y] == 1:
                continue
            if next_x == prev_x and next_y == prev_y:
                continue
            prev_x, prev_y = curr_x, curr_y
            curr_x, curr_y = next_x, next_y
            break

    path.append(end)
    return path


def build_start_goal_table(maze_layout, generalization_config):
    forward_path = get_forward_path(maze_layout)
    configs = [int(c) for c in generalization_config.split("f")[:-1]]
    num_valid_pairs = sum(len(forward_path) - i for i in range(1, 6) if f"{i}f" in generalization_config)
    num_distances = len(configs)
    sg_pairs, weights = [], []

    for config in configs:
        for i in range(len(forward_path) - config):
            sg_pairs.append((forward_path[i], forward_path[i + config]))
            weights.append(num_valid_pairs / num_distances / (len(forward_path) - config))

    return jnp.array(sg_pairs), jnp.array(weights)


def make_maze(maze_layout, maze_size_scaling):
    xml_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "assets", "ant_maze.xml")
    tree = ET.parse(xml_path)
    worldbody = tree.find(".//worldbody")

    for i in range(len(maze_layout)):
        for j in range(len(maze_layout[0])):
            if maze_layout[i][j] == 1:
                ET.SubElement(
                    worldbody,
                    "geom",
                    name="block_%d_%d" % (i, j),
                    pos="%f %f %f" % (i * maze_size_scaling, j * maze_size_scaling, MAZE_HEIGHT / 2 * maze_size_scaling),
                    size="%f %f %f" % (0.5 * maze_size_scaling, 0.5 * maze_size_scaling, MAZE_HEIGHT / 2 * maze_size_scaling),
                    type="box",
                    material="",
                    contype="1",
                    conaffinity="1",
                    rgba="0.7 0.5 0.3 1.0",
                )

    return ET.tostring(tree.getroot())


class AntMazeGeneralization(PipelineEnv):
    def __init__(
        self,
        ctrl_cost_weight=0.5,
        use_contact_forces=False,
        contact_cost_weight=5e-4,
        healthy_reward=1.0,
        terminate_when_unhealthy=True,
        healthy_z_range=(0.2, 1.0),
        contact_force_range=(-1.0, 1.0),
        reset_noise_scale=0.1,
        exclude_current_positions_from_observation=False,
        backend="generalized",
        maze_layout_name="u_maze",
        maze_size_scaling=4.0,
        generalization_config="1f",
        dense_reward: bool = False,
        **kwargs,
    ):
        if maze_layout_name not in MAZE_LAYOUTS:
            raise ValueError(f"Unknown generalization maze layout: {maze_layout_name}")
        self.maze_layout = MAZE_LAYOUTS[maze_layout_name]
        self.maze_size_scaling = maze_size_scaling
        self.generalization_config = generalization_config
        self._sg_pairs, self._sg_weights = build_start_goal_table(self.maze_layout, generalization_config)

        sys = mjcf.loads(make_maze(self.maze_layout, maze_size_scaling))
        n_frames = 5
        if backend in ["spring", "positional"]:
            sys = sys.tree_replace({"opt.timestep": 0.005})
            n_frames = 10
        if backend == "mjx":
            sys = sys.tree_replace(
                {
                    "opt.solver": mujoco.mjtSolver.mjSOL_NEWTON,
                    "opt.disableflags": mujoco.mjtDisableBit.mjDSBL_EULERDAMP,
                    "opt.iterations": 1,
                    "opt.ls_iterations": 4,
                }
            )
        if backend == "positional":
            sys = sys.replace(actuator=sys.actuator.replace(gear=200 * jnp.ones_like(sys.actuator.gear)))

        kwargs["n_frames"] = kwargs.get("n_frames", n_frames)
        super().__init__(sys=sys, backend=backend, **kwargs)

        self._ctrl_cost_weight = ctrl_cost_weight
        self._use_contact_forces = use_contact_forces
        self._contact_cost_weight = contact_cost_weight
        self._healthy_reward = healthy_reward
        self._terminate_when_unhealthy = terminate_when_unhealthy
        self._healthy_z_range = healthy_z_range
        self._contact_force_range = contact_force_range
        self._reset_noise_scale = reset_noise_scale
        self._exclude_current_positions_from_observation = exclude_current_positions_from_observation
        self.dense_reward = dense_reward
        self.state_dim = 29
        self.goal_indices = jnp.array([0, 1])
        self.goal_reach_thresh = 0.5

        if self._use_contact_forces:
            raise NotImplementedError("use_contact_forces not implemented.")

    def reset(self, rng: jax.Array) -> State:
        rng, rng1, rng2, rng3 = jax.random.split(rng, 4)
        idx = jax.random.choice(rng3, len(self._sg_pairs), p=self._sg_weights)
        pair = self._sg_pairs[idx]
        start_pos = pair[0] * self.maze_size_scaling
        goal_pos = pair[1] * self.maze_size_scaling

        low, hi = -self._reset_noise_scale, self._reset_noise_scale
        q = self.sys.init_q + jax.random.uniform(rng1, (self.sys.q_size(),), minval=low, maxval=hi)
        qd = hi * jax.random.normal(rng2, (self.sys.qd_size(),))
        q = q.at[:2].set(start_pos)
        q = q.at[-2:].set(goal_pos)
        qd = qd.at[-2:].set(0)

        pipeline_state = self.pipeline_init(q, qd)
        obs = self._get_obs(pipeline_state)
        reward, done, zero = jnp.zeros(3)
        metrics = {
            "reward_forward": zero,
            "reward_survive": zero,
            "reward_ctrl": zero,
            "reward_contact": zero,
            "x_position": zero,
            "y_position": zero,
            "distance_from_origin": zero,
            "x_velocity": zero,
            "y_velocity": zero,
            "forward_reward": zero,
            "dist": zero,
            "success": zero,
            "success_easy": zero,
        }
        return State(pipeline_state, obs, reward, done, metrics)

    def step(self, state: State, action: jax.Array) -> State:
        pipeline_state0 = state.pipeline_state
        pipeline_state = self.pipeline_step(pipeline_state0, action)

        velocity = (pipeline_state.x.pos[0] - pipeline_state0.x.pos[0]) / self.dt
        forward_reward = velocity[0]
        min_z, max_z = self._healthy_z_range
        is_healthy = jnp.where(pipeline_state.x.pos[0, 2] < min_z, 0.0, 1.0)
        is_healthy = jnp.where(pipeline_state.x.pos[0, 2] > max_z, 0.0, is_healthy)
        healthy_reward = self._healthy_reward if self._terminate_when_unhealthy else self._healthy_reward * is_healthy
        ctrl_cost = self._ctrl_cost_weight * jnp.sum(jnp.square(action))
        contact_cost = 0.0

        old_obs = self._get_obs(pipeline_state0)
        old_dist = jnp.linalg.norm(old_obs[:2] - old_obs[-2:])
        obs = self._get_obs(pipeline_state)
        dist = jnp.linalg.norm(obs[:2] - obs[-2:])
        vel_to_target = (old_dist - dist) / self.dt
        success = jnp.array(dist < self.goal_reach_thresh, dtype=float)
        success_easy = jnp.array(dist < 2.0, dtype=float)
        reward = 10 * vel_to_target + healthy_reward - ctrl_cost - contact_cost if self.dense_reward else success
        done = 1.0 - is_healthy if self._terminate_when_unhealthy else 0.0

        state.metrics.update(
            reward_forward=forward_reward,
            reward_survive=healthy_reward,
            reward_ctrl=-ctrl_cost,
            reward_contact=-contact_cost,
            x_position=pipeline_state.x.pos[0, 0],
            y_position=pipeline_state.x.pos[0, 1],
            distance_from_origin=math.safe_norm(pipeline_state.x.pos[0]),
            x_velocity=velocity[0],
            y_velocity=velocity[1],
            forward_reward=forward_reward,
            dist=dist,
            success=success,
            success_easy=success_easy,
        )
        return state.replace(pipeline_state=pipeline_state, obs=obs, reward=reward, done=done)

    def _get_obs(self, pipeline_state: base.State) -> jax.Array:
        qpos = pipeline_state.q[:-2]
        qvel = pipeline_state.qd[:-2]
        target_pos = pipeline_state.x.pos[-1][:2]
        if self._exclude_current_positions_from_observation:
            qpos = qpos[2:]
        return jnp.concatenate([qpos] + [qvel] + [target_pos])
