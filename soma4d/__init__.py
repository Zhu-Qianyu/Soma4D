"""Soma4D-0 streams world-space hand motion from monocular video."""

from .backbone import PretrainedOpenD4RT
from .camera import (
    UCPEQueryAdapter,
    compute_universal_camera_normal_eqs,
    estimate_universal_camera_from_queries,
    project_universal_camera,
    solve_universal_camera_from_normal_eqs,
    unify_mano_wrist_unit_rays,
    unproject_universal_rays,
)
from .ik import (
    OPENPOSE21_PARENTS,
    compute_mano_rest_op21,
    differentiable_swing_ik,
    differentiable_weighted_kabsch_se3,
    fast_weighted_kabsch_se3,
    horn_3x3_to_rotmat,
    rot6d_to_matrix,
)
from .mano import BimanualMANO, FastBimanualMANO, SingleSideMANO, load_mano_pkl
from .model import (
    Soma4DConfig,
    Soma4DModel,
    build_anchor_causal_token_mask,
    build_decoder_causal_mask,
    compute_soma4d_loss,
    encode_video_anchor_causal,
    load_soma4d_checkpoint,
)
from .smoother import smooth_accel2_joints_3d, smooth_accel2_poses_se3
from .streaming import FlashCUDAGraphKVCacheEngine, Soma4DStreamer

MODEL_NAME = Soma4DModel.model_name
__version__ = "1.0.0"

__all__ = [
    "MODEL_NAME",
    "BimanualMANO",
    "FastBimanualMANO",
    "FlashCUDAGraphKVCacheEngine",
    "OPENPOSE21_PARENTS",
    "PretrainedOpenD4RT",
    "SingleSideMANO",
    "Soma4DConfig",
    "Soma4DModel",
    "Soma4DStreamer",
    "UCPEQueryAdapter",
    "build_anchor_causal_token_mask",
    "build_decoder_causal_mask",
    "compute_mano_rest_op21",
    "compute_soma4d_loss",
    "compute_universal_camera_normal_eqs",
    "differentiable_swing_ik",
    "differentiable_weighted_kabsch_se3",
    "encode_video_anchor_causal",
    "estimate_universal_camera_from_queries",
    "fast_weighted_kabsch_se3",
    "horn_3x3_to_rotmat",
    "load_mano_pkl",
    "load_soma4d_checkpoint",
    "project_universal_camera",
    "rot6d_to_matrix",
    "smooth_accel2_joints_3d",
    "smooth_accel2_poses_se3",
    "solve_universal_camera_from_normal_eqs",
    "unify_mano_wrist_unit_rays",
    "unproject_universal_rays",
]
