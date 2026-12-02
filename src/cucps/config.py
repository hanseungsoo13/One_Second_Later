"""Validate CUCPS experiment settings."""

def validate_cucps_config(config, variant_name):
    """Validate the chosen motion model's required settings before CUCPS loads."""
    from integration.variants import resolve_cucps_variant, resolve_trajectory_variant

    variant = resolve_cucps_variant(variant_name)
    if variant is None:
        return None
    motion = config.get('motion', {})
    trajectory_variant = resolve_trajectory_variant(variant_name)
    checkpoint = (trajectory_variant.checkpoint_key if trajectory_variant
                  else 'pose_checkpoint' if variant.pose_fusion else 'checkpoint')
    if not motion.get(checkpoint):
        raise ValueError(f'{variant.name} requires motion.{checkpoint}')
    if trajectory_variant is not None:
        task = motion.get('trajectory_task')
        if task != trajectory_variant.task:
            raise ValueError(f'{variant_name} requires motion.trajectory_task: {trajectory_variant.task}')
    if variant.person_branch and not motion.get('person_crop'):
        raise ValueError(f'{variant.name} requires motion.person_crop')
    if variant.semantic:
        semantic = motion.get('semantic', {})
        if not all(semantic.get(key) for key in ('model', 'revision')):
            raise ValueError('full_bbox_pose_seg requires motion.semantic model and revision')
    return variant
