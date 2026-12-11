from typing import Any

from brax.envs.base import Env

from .envs.ant import Ant
from .envs.ant_ball import AntBall
from .envs.ant_ball_maze import AntBallMaze
from .envs.ant_maze import MAZE_LAYOUTS as ANT_MAZE_LAYOUTS
from .envs.ant_maze import AntMaze
from .envs.ant_maze_generalization import MAZE_LAYOUTS as ANT_GEN_MAZE_LAYOUTS
from .envs.ant_maze_generalization import AntMazeGeneralization
from .envs.ant_push import AntPush
from .envs.half_cheetah import Halfcheetah
from .envs.humanoid import Humanoid
from .envs.humanoid_maze import HumanoidMaze
from .envs.manipulation.arm_binpick_easy import ArmBinpickEasy
from .envs.manipulation.arm_binpick_easy_EEF import ArmBinpickEasyEEF
from .envs.manipulation.arm_binpick_hard import ArmBinpickHard
from .envs.manipulation.arm_grasp import ArmGrasp
from .envs.manipulation.arm_push_easy import ArmPushEasy
from .envs.manipulation.arm_push_hard import ArmPushHard
from .envs.manipulation.arm_reach import ArmReach
from .envs.pusher import Pusher, PusherReacher
from .envs.pusher2 import Pusher2
from .envs.reacher import Reacher
from .envs.simple_maze import SimpleMaze
from .wrappers import SparseRewardWrapper

_HUMANOID_MAZE_LAYOUTS = ("u_maze", "u_maze_eval", "big_maze", "big_maze_eval", "hardest_maze")
_SIMPLE_MAZE_LAYOUTS = ("u_maze", "u_maze_eval", "big_maze", "big_maze_eval", "hardest_maze")
_ANT_BALL_MAZE_LAYOUTS = ("u_maze", "big_maze")


def list_envs() -> list[str]:
    """Return sorted list of canonical registered environment names."""
    names = [
        "ant",
        "ant_random_start",
        "ant_ball",
        "ant_ball_maze",
        "ant_push",
        "cheetah",
        "humanoid",
        "reacher",
        "pusher",
        "pusher_easy",
        "pusher_hard",
        "pusher_reacher",
        "pusher2",
        "arm_reach",
        "arm_grasp",
        "arm_push_easy",
        "arm_push_hard",
        "arm_binpick_easy",
        "arm_binpick_easy_EEF",
        "arm_binpick_hard",
    ]
    names.extend(f"ant_ball_{layout}" for layout in _ANT_BALL_MAZE_LAYOUTS)
    names.extend(f"ant_{layout}" for layout in ANT_MAZE_LAYOUTS)
    names.extend(f"humanoid_{layout}" for layout in _HUMANOID_MAZE_LAYOUTS)
    names.extend(f"simple_{layout}" for layout in _SIMPLE_MAZE_LAYOUTS)
    return sorted(names)


def eval_env_name(env_name: str) -> str:
    """Return the dedicated evaluation env name if registered, else env_name."""
    candidate = f"{env_name}_eval"
    return candidate if candidate in list_envs() else env_name


def make(
    env_name: str,
    *,
    backend: str | None = None,
    dense_reward: bool = False,
    sparse_reward: bool | None = None,
    **kwargs: Any,
) -> Env:
    """Create a JaxGCRL / scaling-crl Brax environment by name."""
    env = _build_env(env_name, backend=backend, dense_reward=dense_reward, **kwargs)
    if sparse_reward is None:
        sparse_reward = not dense_reward
    if sparse_reward:
        env = SparseRewardWrapper(env)
    return env


def _build_env(
    env_name: str,
    backend: str | None,
    dense_reward: bool,
    **kwargs: Any,
) -> Env:
    if env_name == "ant_ball_maze":
        return AntBallMaze(backend=backend or "spring", maze_layout_name="big_maze", dense_reward=dense_reward, **kwargs)
    if env_name.startswith("ant_ball_") and env_name.removeprefix("ant_ball_") in _ANT_BALL_MAZE_LAYOUTS:
        layout = env_name.removeprefix("ant_ball_")
        return AntBallMaze(backend=backend or "spring", maze_layout_name=layout, dense_reward=dense_reward, **kwargs)

    if env_name.startswith("ant_") and "_gen_" in env_name:
        layout, gen_config = env_name.removeprefix("ant_").split("_gen_", 1)
        if layout not in ANT_GEN_MAZE_LAYOUTS:
            raise ValueError(f"Unknown AntMazeGeneralization layout: {layout}")
        return AntMazeGeneralization(
            backend=backend or "spring",
            maze_layout_name=layout,
            generalization_config=gen_config,
            dense_reward=dense_reward,
            **kwargs,
        )

    if env_name.startswith("ant_") and env_name.removeprefix("ant_") in ANT_MAZE_LAYOUTS:
        return AntMaze(
            backend=backend or "spring",
            maze_layout_name=env_name.removeprefix("ant_"),
            dense_reward=dense_reward,
            **kwargs,
        )

    if env_name.startswith("humanoid_") and env_name.removeprefix("humanoid_") in _HUMANOID_MAZE_LAYOUTS:
        return HumanoidMaze(
            backend=backend or "spring",
            maze_layout_name=env_name.removeprefix("humanoid_"),
            **kwargs,
        )

    if env_name.startswith("simple_") and env_name.removeprefix("simple_") in _SIMPLE_MAZE_LAYOUTS:
        return SimpleMaze(
            backend=backend or "spring",
            maze_layout_name=env_name.removeprefix("simple_"),
            **kwargs,
        )

    if env_name.startswith("arm_grasp_"):
        noise_scale = float(env_name.removeprefix("arm_grasp_"))
        return ArmGrasp(backend=backend or "mjx", cube_noise_scale=noise_scale, **kwargs)

    builders = {
        "reacher": lambda: Reacher(backend=backend or "generalized", dense_reward=dense_reward, **kwargs),
        "ant": lambda: Ant(backend=backend or "spring", dense_reward=dense_reward, **kwargs),
        "ant_random_start": lambda: Ant(backend=backend or "spring", randomize_start=True, dense_reward=dense_reward, **kwargs),
        "ant_ball": lambda: AntBall(backend=backend or "spring", dense_reward=dense_reward, **kwargs),
        "ant_push": lambda: AntPush(backend=backend or "mjx", dense_reward=dense_reward, **kwargs),
        "cheetah": lambda: Halfcheetah(backend=backend or "mjx", dense_reward=dense_reward, **kwargs),
        "humanoid": lambda: Humanoid(backend=backend or "spring", dense_reward=dense_reward, **kwargs),
        "pusher": lambda: Pusher(backend=backend or "generalized", kind="easy", dense_reward=dense_reward, **kwargs),
        "pusher_easy": lambda: Pusher(backend=backend or "generalized", kind="easy", dense_reward=dense_reward, **kwargs),
        "pusher_hard": lambda: Pusher(backend=backend or "generalized", kind="hard", dense_reward=dense_reward, **kwargs),
        "pusher_reacher": lambda: PusherReacher(backend=backend or "generalized", **kwargs),
        "pusher2": lambda: Pusher2(backend=backend or "generalized", **kwargs),
        "arm_reach": lambda: ArmReach(backend=backend or "mjx", **kwargs),
        "arm_grasp": lambda: ArmGrasp(backend=backend or "mjx", **kwargs),
        "arm_push_easy": lambda: ArmPushEasy(backend=backend or "mjx", **kwargs),
        "arm_push_hard": lambda: ArmPushHard(backend=backend or "mjx", **kwargs),
        "arm_binpick_easy": lambda: ArmBinpickEasy(backend=backend or "mjx", **kwargs),
        "arm_binpick_easy_EEF": lambda: ArmBinpickEasyEEF(backend=backend or "mjx", **kwargs),
        "arm_binpick_easy_eef": lambda: ArmBinpickEasyEEF(backend=backend or "mjx", **kwargs),
        "arm_binpick_hard": lambda: ArmBinpickHard(backend=backend or "mjx", **kwargs),
    }
    if env_name not in builders:
        raise ValueError(f"Unknown environment: {env_name}")
    return builders[env_name]()
