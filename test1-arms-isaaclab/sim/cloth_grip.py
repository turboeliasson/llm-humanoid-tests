"""Hand-cloth contact for the H2 Plus + SHARPA Wave, ported from NVIDIA's Isaac Lab tablecloth example.

Copyright (c) 2022-2026, The Isaac Lab Project Developers. SPDX-License-Identifier: BSD-3-Clause.
Adapted: grip friction is set relative to this scene's cloth friction, and all five fingertip rubber
pads get the grip material (the example only used thumb and index).

What it does:
- every hand/arm collision mesh becomes a full mesh with an SDF (cloth needs surface contact, not hulls);
- fingertip rubber (elastomer) gets a fine SDF and a high-friction grip material;
- thumb-index (and thumb-finger) pad pairs may touch each other, so the hand can pinch cloth.
"""

from __future__ import annotations

GRIP_FRICTION = 8.0  # effective friction between fingertip rubber and cloth (geometric-mean mixing)


def material(*, friction: float, contact_stiffness: float = 1.0e4, contact_damping: float = 1.0e1):
    from isaaclab_newton.sim.spawners.materials import NewtonMaterialCfg  # noqa: PLC0415

    from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg  # noqa: PLC0415

    return [UsdPhysicsRigidBodyMaterialCfg(static_friction=friction, dynamic_friction=friction, restitution=0.0),
            NewtonMaterialCfg(contact_stiffness=contact_stiffness, contact_damping=contact_damping)]


def collision(*, contact_margin: float = 0.002, contact_gap: float = 0.001):
    from isaaclab_newton.sim.schemas import NewtonCollisionCfg  # noqa: PLC0415

    from isaaclab.sim.schemas import UsdPhysicsCollisionCfg  # noqa: PLC0415

    return [UsdPhysicsCollisionCfg(collision_enabled=True),
            NewtonCollisionCfg(contact_margin=contact_margin, contact_gap=contact_gap)]


def configure_h2_contacts(root_path: str, stage, cloth_friction: float) -> None:
    """Apply native hand precision and grip materials before scene replication."""
    from isaaclab_newton.sim.schemas import NewtonCollisionCfg, NewtonSDFCollisionCfg  # noqa: PLC0415

    from pxr import UsdGeom, UsdPhysics  # noqa: PLC0415

    import isaaclab.sim as sim_utils  # noqa: PLC0415
    from isaaclab.sim.schemas import apply_namespaced  # noqa: PLC0415
    from isaaclab.sim.spawners.materials.physics_materials import spawn_physics_material_from_fragments  # noqa: PLC0415

    grasp_material = material(friction=GRIP_FRICTION**2 / cloth_friction, contact_stiffness=1.0e4, contact_damping=20.0)
    grasp_material_path = f"{root_path}/GraspMaterial"
    spawn_physics_material_from_fragments(grasp_material_path, grasp_material, stage=stage)
    hand_parts = ("hand", "thumb", "index", "middle", "ring", "pinky")
    for mesh in sim_utils.get_all_matching_child_prims(
        root_path, predicate=lambda prim: prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI), stage=stage
    ):
        mesh_path = mesh.GetPath().pathString
        if not any(f"/{side}_{part}_" in mesh_path for side in ("left", "right") for part in hand_parts):
            continue  # only the hands get full-surface cloth contact; see prepare_contacts for the rest
        mesh.RemoveAppliedSchema("NewtonMeshCollisionAPI")
        UsdPhysics.MeshCollisionAPI(mesh).GetApproximationAttr().Set("none")
        apply_namespaced(NewtonSDFCollisionCfg(sdf_max_resolution=64, sdf_padding=0.012), mesh_path, stage)
        if any(f"/{side}_{part}_" in mesh_path for side in ("left", "right")
               for part in ("hand", "thumb", "index", "middle", "ring", "pinky")):
            apply_namespaced(NewtonCollisionCfg(contact_margin=0.0002), mesh_path, stage)
        if any(f"/{side}_{f}_DP/" in mesh_path for side in ("left", "right")
               for f in ("thumb", "index", "middle", "ring", "pinky")) and "/collisions/elastomer_" in mesh_path:
            apply_namespaced(NewtonSDFCollisionCfg(sdf_max_resolution=128, sdf_padding=0.012), mesh_path, stage)
            sim_utils.bind_physics_material(mesh.GetPath(), grasp_material_path, stage=stage)


def prepare_contacts(builder, world_index: int, *, device: str, mesh_sdf_cache: dict) -> None:
    """Cook unbaked hand mesh SDFs once and allow thumb-to-finger pad contacts (builder hook)."""
    from newton import GeoType, Mesh, ShapeFlags  # noqa: PLC0415

    root = f"/World/envs/env_{world_index}/Robot/"
    required = ShapeFlags.COLLIDE_SHAPES | ShapeFlags.COLLIDE_PARTICLES
    hand_parts = ("hand", "thumb", "index", "middle", "ring", "pinky")
    for shape, label in enumerate(builder.shape_label):
        if not label.startswith(root) or not builder.shape_flags[shape] & required:
            continue
        if not any(f"/{side}_{part}_" in label for side in ("left", "right") for part in hand_parts):
            # Arms, torso and legs keep cloth contact through their default (convex) collision shapes:
            # cheaper than the hands' detailed SDF meshes, but the body still pushes the bedding.
            continue
        if builder.shape_type[shape] != GeoType.MESH or builder.shape_flags[shape] & required != required:
            continue
        source = builder.shape_source[shape]
        if not isinstance(source, Mesh) or source.sdf is not None:
            continue
        resolution = builder.shape_sdf_max_resolution[shape]
        voxel = builder.shape_sdf_target_voxel_size[shape]
        if resolution is None and voxel is None:
            continue
        band = tuple(builder.shape_sdf_narrow_band_range[shape])
        padding = builder.shape_sdf_padding[shape]
        if padding is None:
            padding = builder.shape_gap[shape]
            if builder.shape_flags[shape] & ShapeFlags.HYDROELASTIC:
                padding += builder.shape_margin[shape]
        fmt = builder.shape_sdf_texture_format[shape]
        paired = builder.sdf_texture_paired_samples
        key = (id(source), resolution, voxel, band, padding, fmt, paired, device)
        cooked = mesh_sdf_cache.get(key)
        if cooked is None:
            cooked = source.copy(recompute_inertia=False)
            cooked.build_sdf(device=device, narrow_band_range=band, target_voxel_size=voxel, max_resolution=resolution,
                             margin=padding, shape_margin=0.0, scale=None, texture_format=fmt, paired_samples=paired)
            mesh_sdf_cache[key] = cooked
        builder.shape_source[shape] = cooked
    pads = {}
    for side in ("left", "right"):
        for f in ("thumb", "index", "middle", "ring", "pinky"):
            prefix = f"{root}{side}_{f}_DP/"
            m = [i for i, lab in enumerate(builder.shape_label) if lab.startswith(prefix)
                 and "/collisions/elastomer_" in lab and builder.shape_flags[i] & ShapeFlags.COLLIDE_SHAPES]
            if len(m) == 1:
                pads[(side, f)] = m[0]
    allow = set()
    for side in ("left", "right"):
        for f in ("index", "middle", "ring", "pinky"):
            if (side, "thumb") in pads and (side, f) in pads:
                allow.add(tuple(sorted((pads[(side, "thumb")], pads[(side, f)]))))
    builder.shape_collision_filter_pairs = [p for p in builder.shape_collision_filter_pairs if tuple(p) not in allow]
