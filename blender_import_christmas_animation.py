"""Import Christmas simulation NPZ files into Blender as animated objects.

Run with:
blender --python blender_import_christmas_animation.py -- --input christmas_simulation_data
"""

import argparse
import colorsys
import math
from pathlib import Path
import random
import sys

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector


# The simulation and OBJ assets use Y up; Blender scenes conventionally use Z up.
SIM_TO_BLENDER = Matrix.Rotation(math.pi / 2, 3, "X")


def _arguments():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="A simulation .npz file or a directory of .npz files.")
    parser.add_argument("--asset-root", type=Path,
                        help="Project root containing the saved relative OBJ paths.")
    parser.add_argument("--fps", type=float, default=60.,
                        help="Blender animation frame rate.")
    parser.add_argument("--frame-start", type=int, default=1)
    parser.add_argument("--start-frame", type=int,
                        help="Frame when the first archive starts (default: --frame-start).")
    parser.add_argument("--step", type=int, default=0,
                        help="Frames between successive archive start times.")
    parser.add_argument("--clear-scene", action="store_true",
                        help="Delete all existing scene objects before importing.")
    return parser.parse_args(argv)


def _asset_path(data, archive_path, asset_root):
    relative = Path(str(data["present_obj_path"].item()))
    roots = [asset_root, Path(str(data["project_root"].item())), archive_path.parent]
    for root in roots:
        if root is not None:
            candidate = root / relative
            if candidate.is_file():
                return candidate.resolve()
    raise FileNotFoundError(
        f"Could not locate present OBJ {relative}; pass --asset-root with the project directory"
    )


def _import_obj(path):
    before = set(bpy.data.objects)
    if hasattr(bpy.ops.wm, "obj_import"):
        bpy.ops.wm.obj_import(
            filepath=str(path),
            forward_axis="NEGATIVE_Z",
            up_axis="Y",
            use_split_objects=True,
            use_split_groups=False,
        )
    else:
        bpy.ops.import_scene.obj(
            filepath=str(path),
            axis_forward="-Z",
            axis_up="Y",
            use_split_objects=True,
            use_split_groups=False,
            use_image_search=True,
        )
    imported = [obj for obj in bpy.data.objects if obj not in before]
    if not imported:
        raise RuntimeError(f"Blender did not import any objects from {path}")
    return imported


def _connect_imported_textures(objects, asset_directory):
    for obj in objects:
        if obj.type != "MESH":
            continue
        for material in obj.data.materials:
            if material is None:
                continue
            material.use_nodes = True
            nodes = material.node_tree.nodes
            shader = next((node for node in nodes if node.type == "BSDF_PRINCIPLED"), None)
            if shader is None:
                continue
            for node in nodes:
                if node.type != "TEX_IMAGE":
                    continue
                image = node.image
                if image is None:
                    continue
                image_path = bpy.path.abspath(image.filepath)
                if not Path(image_path).is_file():
                    candidate = asset_directory / Path(image.filepath).name
                    if candidate.is_file():
                        image.filepath = str(candidate.resolve())
                if not shader.inputs["Base Color"].is_linked:
                    material.node_tree.links.new(
                        node.outputs["Color"], shader.inputs["Base Color"]
                    )


def _sim_point(point):
    return SIM_TO_BLENDER @ Vector(point)


def _frame_for_time(time, first_time, fps, frame_start):
    return frame_start + (float(time) - first_time) * fps


def _link_to_collection(obj, collection):
    if collection not in obj.users_collection:
        collection.objects.link(obj)
    for previous_collection in tuple(obj.users_collection):
        if previous_collection != collection:
            previous_collection.objects.unlink(obj)


def _add_reposition_empty(collection, name, start_frame, timeline_start):
    empty = bpy.data.objects.new(f"{name}_Reposition", None)
    collection.objects.link(empty)
    empty.empty_display_type = "PLAIN_AXES"
    empty.empty_display_size = 1.0
    if start_frame > timeline_start:
        empty.scale = (0., 0., 0.)
        empty.keyframe_insert(data_path="scale", frame=timeline_start, group="Visibility")
    empty.scale = (1., 1., 1.)
    empty.keyframe_insert(data_path="scale", frame=start_frame, group="Visibility")
    for obj in tuple(collection.objects):
        if obj is not empty and obj.parent is None:
            obj.parent = empty
            obj.matrix_parent_inverse = empty.matrix_world.inverted()
    empty["controls_collection"] = collection.name
    return empty


def _animate_present(data, name, obj_path, archive_path, fps, frame_start, collection):
    imported = _import_obj(obj_path)
    _connect_imported_textures(imported, obj_path.parent)
    for obj in imported:
        _link_to_collection(obj, collection)
    root = bpy.data.objects.new(f"{name}_Animation", None)
    collection.objects.link(root)
    for obj in imported:
        world_matrix = obj.matrix_world.copy()
        obj.parent = root
        obj.matrix_parent_inverse = root.matrix_world.inverted()
        obj.matrix_world = world_matrix

    center = _sim_point(data["body_center"])
    times = data["time"]
    positions = data["body_positions"]
    orientations = data["body_orientations"]
    first_time = float(times[0])

    root.rotation_mode = "QUATERNION"
    for time, position, orientation in zip(times, positions, orientations):
        sim_rotation = Quaternion(orientation).to_matrix()
        blender_rotation = SIM_TO_BLENDER @ sim_rotation @ SIM_TO_BLENDER.transposed()
        rotation = blender_rotation.to_quaternion()
        root.rotation_quaternion = rotation
        root.location = _sim_point(position) - rotation @ center
        frame = _frame_for_time(time, first_time, fps, frame_start)
        root.keyframe_insert(data_path="location", frame=frame, group="Present")
        root.keyframe_insert(data_path="rotation_quaternion", frame=frame, group="Present")
    root["source_obj"] = str(obj_path)
    root["simulation_data"] = str(archive_path.resolve())
    return root


def _animate_canopy(data, name, fps, frame_start, collection, color):
    positions = data["canopy_positions"]
    triangles = data["canopy_triangles"]
    if len(positions) == 0 or len(triangles) == 0:
        return None
    first_vertices = [_sim_point(vertex)[:] for vertex in positions[0]]
    faces = [tuple(int(index) for index in triangle) for triangle in triangles]
    mesh = bpy.data.meshes.new(f"{name}_CanopyMesh")
    mesh.from_pydata(first_vertices, [], faces)
    mesh.update()
    canopy = bpy.data.objects.new(f"{name}_Canopy", mesh)
    collection.objects.link(canopy)

    canopy.shape_key_add(name="Basis")
    sample_keys = []
    for index, vertices in enumerate(positions[1:], start=1):
        key = canopy.shape_key_add(name=f"Sample_{index:04d}")
        for vertex, position in zip(key.data, vertices):
            vertex.co = _sim_point(position)
        sample_keys.append(key)
    for sample_index, time in enumerate(data["time"]):
        frame = _frame_for_time(time, float(data["time"][0]), fps, frame_start)
        for key_index, key in enumerate(sample_keys, start=1):
            key.value = float(key_index == sample_index)
            key.keyframe_insert(data_path="value", frame=frame, group="Canopy")

    material = bpy.data.materials.new(f"{name}_CanopyMaterial")
    rgba = (*color, 1.0)
    material.diffuse_color = rgba
    material.use_nodes = True
    material.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = rgba
    canopy.data.materials.append(material)
    return canopy


def _suspension_tube_vertices(endpoint_pairs, radius, sides=6):
    vertices = []
    faces = []
    for start, end in endpoint_pairs:
        direction = end - start
        if direction.length_squared < 1e-12:
            direction = Vector((0., 0., 1.))
        else:
            direction.normalize()
        reference = Vector((1., 0., 0.))
        if abs(direction.dot(reference)) > 0.9:
            reference = Vector((0., 0., 1.))
        axis_x = direction.cross(reference).normalized()
        axis_y = direction.cross(axis_x).normalized()
        base = len(vertices)
        for endpoint in (start, end):
            for side in range(sides):
                angle = 2. * math.pi * side / sides
                offset = radius * (math.cos(angle) * axis_x + math.sin(angle) * axis_y)
                vertices.append(tuple(endpoint + offset))
        for side in range(sides):
            next_side = (side + 1) % sides
            faces.append((
                base + side,
                base + next_side,
                base + sides + next_side,
                base + sides + side,
            ))
    return vertices, faces


def _animate_suspension_lines(data, name, fps, frame_start, collection):
    if "suspension_edges" not in data.files:
        return None

    positions = data["canopy_positions"]
    edges = data["suspension_edges"].astype(np.int64)
    times = data["time"]
    if (edges.ndim != 2 or edges.shape[1] != 2
            or np.any(edges < 0) or np.any(edges >= positions.shape[1])
            or len(positions) != len(times)):
        raise ValueError(f"{name}: invalid suspension-line data in simulation archive")
    if len(edges) == 0:
        return None

    sample_vertices = []
    for canopy_sample in positions:
        endpoints = [
            (_sim_point(canopy_sample[start]), _sim_point(canopy_sample[end]))
            for start, end in edges
        ]
        vertices, faces = _suspension_tube_vertices(endpoints, radius=0.012)
        sample_vertices.append(vertices)

    mesh = bpy.data.meshes.new(f"{name}_SuspensionLinesMesh")
    mesh.from_pydata(sample_vertices[0], [], faces)
    mesh.update()
    lines = bpy.data.objects.new(f"{name}_SuspensionLines", mesh)
    collection.objects.link(lines)

    lines.shape_key_add(name="Basis")
    sample_keys = []
    for index, vertices in enumerate(sample_vertices[1:], start=1):
        key = lines.shape_key_add(name=f"Sample_{index:04d}")
        for vertex, position in zip(key.data, vertices):
            vertex.co = position
        sample_keys.append(key)
    for sample_index, time in enumerate(times):
        frame = _frame_for_time(time, float(times[0]), fps, frame_start)
        for key_index, key in enumerate(sample_keys, start=1):
            key.value = float(key_index == sample_index)
            key.keyframe_insert(data_path="value", frame=frame, group="Suspension Lines")

    material = bpy.data.materials.new(f"{name}_SuspensionLinesMaterial")
    material.diffuse_color = (0.12, 0.10, 0.08, 1.0)
    material.use_nodes = True
    material.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (
        0.12, 0.10, 0.08, 1.0
    )
    lines.data.materials.append(material)
    return lines


def _set_interpolation(obj, interpolation):
    animation = obj.animation_data
    if animation is None or animation.action is None:
        return
    action = animation.action
    if hasattr(action, "fcurves"):
        curves = action.fcurves
    else:
        slot = animation.action_slot
        curves = (
            curve
            for layer in action.layers
            for strip in layer.strips
            for curve in strip.channelbag(slot).fcurves
        )
    for curve in curves:
        for key in curve.keyframe_points:
            key.interpolation = interpolation


def main():
    args = _arguments()
    if not math.isfinite(args.fps) or args.fps <= 0:
        raise ValueError("--fps must be finite and positive")
    if args.step < 0:
        raise ValueError("--step must be non-negative")
    first_start_frame = args.frame_start if args.start_frame is None else args.start_frame
    input_path = args.input.expanduser().resolve()
    archives = sorted(input_path.glob("*.npz")) if input_path.is_dir() else [input_path]
    if not archives or any(not path.is_file() for path in archives):
        raise FileNotFoundError(f"No simulation NPZ files found at {input_path}")
    if args.clear_scene:
        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.delete(use_global=False)

    scene = bpy.context.scene
    scene.render.fps = max(1, round(args.fps))
    scene.render.fps_base = scene.render.fps / args.fps
    scene.frame_start = args.frame_start
    last_frame = args.frame_start
    for archive_index, archive_path in enumerate(archives):
        start_frame = first_start_frame + archive_index * args.step
        with np.load(archive_path, allow_pickle=False) as data:
            name = str(data["present_name"].item())
            collection = bpy.data.collections.new(f"{archive_path.stem}_Collection")
            scene.collection.children.link(collection)
            collection["simulation_data"] = str(archive_path.resolve())
            color_rng = random.Random(str(archive_path.resolve()))
            canopy_color = colorsys.hsv_to_rgb(color_rng.random(), 0.7, 0.9)
            obj_path = _asset_path(data, archive_path, args.asset_root)
            root = _animate_present(
                data, name, obj_path, archive_path, args.fps, start_frame, collection
            )
            canopy = _animate_canopy(
                data, name, args.fps, start_frame, collection, canopy_color
            )
            suspension_lines = _animate_suspension_lines(
                data, name, args.fps, start_frame, collection
            )
            reposition_empty = _add_reposition_empty(
                collection, name, start_frame, args.frame_start
            )
            _set_interpolation(root, "LINEAR")
            if canopy is not None:
                _set_interpolation(canopy.data.shape_keys, "LINEAR")
            if suspension_lines is not None:
                _set_interpolation(suspension_lines.data.shape_keys, "LINEAR")
            _set_interpolation(reposition_empty, "CONSTANT")
            last_frame = max(
                last_frame,
                math.ceil(_frame_for_time(data["time"][-1], float(data["time"][0]),
                                          args.fps, start_frame) - 1e-4),
            )
        print(f"Imported {name} from {archive_path}")
    scene.frame_end = last_frame
    scene.frame_set(args.frame_start)
    print(
        f"Animation range: frames {scene.frame_start}-{scene.frame_end} at {args.fps:g} fps "
        f"(first start {first_start_frame}, step {args.step})"
    )


if __name__ == "__main__":
    main()
