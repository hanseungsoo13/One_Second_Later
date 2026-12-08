"""Map CUCPS experiment names to OSL model variants."""
from dataclasses import dataclass

from osl.variants import ModelVariant, resolve_model_variant


@dataclass(frozen=True)
class TrajectoryVariant:
    task: str
    checkpoint_key: str = 'trajectory_checkpoint'
    output_channels: int = 4


_TRAJECTORY_VARIANTS = {
    'osl_multi_horizon': TrajectoryVariant('endpoint'),
    'e2b_cumulative_trajectory': TrajectoryVariant('trajectory'),
    'osl_cumulative_trajectory': TrajectoryVariant('trajectory'),
    'osl_s_cumulative_trajectory': TrajectoryVariant('trajectory'),
    'osl_cumulative_trajectory_s_b': TrajectoryVariant('trajectory'),
}


def resolve_trajectory_variant(name: str) -> TrajectoryVariant | None:
    """Return trajectory-specific predictor settings for a CUCPS variant."""
    return _TRAJECTORY_VARIANTS.get(name)


def resolve_cucps_variant(name: str) -> ModelVariant | None:
    if name == 'baseline':
        return None
    aliases = {'temporal': 'full_bbox_c', 'graph': 'full_bbox_c',
               'osl': 'full_bbox_pose2',
               'e2b_cumulative_trajectory': 'full_bbox_b',
               'pose_p1': 'full_bbox_pose1', 'pose_p2': 'full_bbox_pose2',
               'osl_multi_horizon': 'full_bbox_pose2',
               'osl_cumulative_trajectory': 'full_bbox_pose2',
               'osl_s_cumulative_trajectory': 'full_bbox_pose_seg',
               'osl_cumulative_trajectory_s_b': 'full_bbox_c'}
    return resolve_model_variant(aliases.get(name, name))
