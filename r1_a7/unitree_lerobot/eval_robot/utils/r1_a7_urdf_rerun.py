"""Rerun visualization of the R1-A7 upper body from its URDF.

The R1-A7 evaluation script runs inside the ``unitree_lerobot`` conda env,
which has ``rerun`` but no ``pinocchio``/``yourdfpy``/``trimesh``. So this
module carries its own minimal URDF parser, forward kinematics, and binary
STL reader; it only needs numpy + rerun.

Assets live in ``assets/r1_a7`` (``A7.urdf`` plus ``meshes/*.STL``).

Typical use::

    robot = R1A7UrdfModel(urdf_path)
    viz = R1A7RerunRobot(robot)
    viz.log_static()                       # meshes, once
    viz.log_configuration(joint_positions) # per frame
"""

from __future__ import annotations

import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# The 18 values of observation.state / action, in dataset order.  This mirrors
# the ``names`` list of the LeRobot feature spec (kLeftShoulderPitch ...
# kRightDex1Finger2) and the R1_A7_DEX1_CONFIG entry in utils/constants.py.
STATE_JOINT_NAMES: tuple[str, ...] = (
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
    "left_dex1_finger_joint_1",
    "left_dex1_finger_joint_2",
    "right_dex1_finger_joint_1",
    "right_dex1_finger_joint_2",
)

ARM_JOINT_NAMES: tuple[str, ...] = STATE_JOINT_NAMES[:14]
GRIPPER_JOINT_NAMES: tuple[str, ...] = STATE_JOINT_NAMES[14:]

STATE_DIM = len(STATE_JOINT_NAMES)


@dataclass(frozen=True)
class StateLayout:
    """Where the 18 controlled joints sit inside a dataset's state/action vector.

    Older R1-A7 datasets store exactly the 18 values of ``STATE_JOINT_NAMES``.
    Newer exports (e.g. ``r1a7_8_12_data_73``) prepend a few extra channels --
    a base/waist block that stays at zero throughout those recordings -- and
    their feature ``names`` degrade to ``state_0 ... state_N``, so the offset
    cannot be read off the metadata names. ``infer`` recovers it from the
    vector width instead, and every consumer slices through ``joint_values``
    rather than assuming index 0 is the left shoulder.
    """

    dim: int
    offset: int

    @property
    def joint_slice(self) -> slice:
        return slice(self.offset, self.offset + STATE_DIM)

    @classmethod
    def infer(cls, dim: int) -> "StateLayout":
        dim = int(dim)
        if dim < STATE_DIM:
            raise ValueError(
                f"observation.state has {dim} dims, which cannot hold the "
                f"{STATE_DIM} controlled R1-A7 joints."
            )
        # The controlled joints are always the trailing block; anything before
        # them is the extra prefix this layout exists to skip.
        return cls(dim=dim, offset=dim - STATE_DIM)

    def joint_values(self, values: np.ndarray) -> np.ndarray:
        """Extract the 18 controlled joints from a full-width state/action."""
        values = np.asarray(values).reshape(-1)
        if values.size == STATE_DIM:
            # Already narrowed (e.g. a value this class produced earlier).
            return values
        if values.size != self.dim:
            widths = f"{self.dim}D" if self.dim == STATE_DIM else f"{self.dim}D or {STATE_DIM}D"
            raise ValueError(f"Expected a {widths} vector, got {values.size}D.")
        return values[self.joint_slice]

    def embed(self, joint_values: np.ndarray, template: np.ndarray | None = None) -> np.ndarray:
        """Place 18 controlled-joint values back into a full-width vector.

        ``template`` supplies the prefix channels; without one they are zero,
        which matches how the affected datasets recorded them.
        """
        joint_values = np.asarray(joint_values, dtype=np.float32).reshape(-1)
        if joint_values.size != STATE_DIM:
            raise ValueError(f"Expected {STATE_DIM} joint values, got {joint_values.size}.")
        full = (
            np.zeros(self.dim, dtype=np.float32)
            if template is None
            else np.asarray(template, dtype=np.float32).reshape(-1).copy()
        )
        full[self.joint_slice] = joint_values
        return full


# The layout of the datasets this module was originally written against.
IDENTITY_LAYOUT = StateLayout(dim=STATE_DIM, offset=0)


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF fixed-axis convention: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def axis_angle_to_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation about a (not necessarily unit) axis."""
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        return np.eye(3)
    x, y, z = axis / norm
    c, s = np.cos(angle), np.sin(angle)
    t = 1.0 - c
    return np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ],
        dtype=np.float64,
    )


def _make_transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def _parse_vector(text: str | None, default: tuple[float, float, float]) -> np.ndarray:
    if not text:
        return np.array(default, dtype=np.float64)
    return np.array([float(part) for part in text.split()], dtype=np.float64)


@dataclass
class UrdfJoint:
    name: str
    joint_type: str
    parent: str
    child: str
    origin: np.ndarray  # 4x4 parent -> joint frame at q=0
    axis: np.ndarray
    lower: float
    upper: float

    @property
    def is_actuated(self) -> bool:
        return self.joint_type in ("revolute", "continuous", "prismatic")

    def transform(self, q: float) -> np.ndarray:
        """Parent-frame transform of the child link at joint position ``q``."""
        if self.joint_type in ("revolute", "continuous"):
            motion = _make_transform(axis_angle_to_matrix(self.axis, q), np.zeros(3))
        elif self.joint_type == "prismatic":
            norm = float(np.linalg.norm(self.axis))
            direction = self.axis / norm if norm > 1e-12 else self.axis
            motion = _make_transform(np.eye(3), direction * q)
        else:  # fixed / unsupported
            motion = np.eye(4)
        return self.origin @ motion

    def clamp(self, q: float) -> float:
        if self.joint_type == "continuous":
            return q
        return float(np.clip(q, self.lower, self.upper))


@dataclass
class UrdfVisual:
    link: str
    mesh_path: Path
    origin: np.ndarray  # 4x4 link -> mesh frame
    scale: np.ndarray
    color: np.ndarray  # RGBA in 0..255


def load_binary_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a binary STL into (vertices Nx3 float32, triangles Mx3 uint32).

    Every triangle keeps its own vertices; the meshes here are small enough
    that welding them is not worth the extra work.
    """
    raw = path.read_bytes()
    if len(raw) < 84:
        raise ValueError(f"STL too short to be binary: {path}")
    triangle_count = struct.unpack("<I", raw[80:84])[0]
    expected = 84 + 50 * triangle_count
    if expected != len(raw):
        raise ValueError(
            f"{path} is not a well-formed binary STL "
            f"(header says {triangle_count} triangles = {expected} bytes, file is {len(raw)})"
        )

    records = np.frombuffer(raw, dtype=np.uint8, count=50 * triangle_count, offset=84)
    records = records.reshape(triangle_count, 50)
    # Bytes 12..48 of each record are the three vertices; 0..12 is the normal
    # and 48..50 the attribute count, both of which we drop.
    vertices = np.frombuffer(records[:, 12:48].tobytes(), dtype="<f4")
    vertices = vertices.reshape(triangle_count * 3, 3).astype(np.float32)
    triangles = np.arange(triangle_count * 3, dtype=np.uint32).reshape(triangle_count, 3)
    return vertices, triangles


class R1A7UrdfModel:
    """Minimal URDF kinematic model: joint tree, FK, and visual meshes."""

    def __init__(self, urdf_path: str | Path):
        self.urdf_path = Path(urdf_path).expanduser().resolve()
        if not self.urdf_path.exists():
            raise FileNotFoundError(f"URDF not found: {self.urdf_path}")
        self.mesh_root = self.urdf_path.parent

        root = ET.parse(self.urdf_path).getroot()
        materials = self._parse_materials(root)
        self.joints: dict[str, UrdfJoint] = {}
        self.visuals: list[UrdfVisual] = []

        for element in root.findall("joint"):
            joint = self._parse_joint(element)
            self.joints[joint.name] = joint

        for element in root.findall("link"):
            self.visuals.extend(self._parse_link_visuals(element, materials))

        children: set[str] = {joint.child for joint in self.joints.values()}
        parents: set[str] = {joint.parent for joint in self.joints.values()}
        roots = sorted(parents - children)
        if not roots:
            raise ValueError(f"{self.urdf_path} has no root link (cyclic joint tree?)")
        self.root_link = roots[0]

        # Parent-ordered joint list so a single forward pass computes all links.
        self._ordered_joints = self._topological_joint_order()
        self.actuated_joint_names = tuple(
            joint.name for joint in self._ordered_joints if joint.is_actuated
        )

    @staticmethod
    def _parse_materials(root: ET.Element) -> dict[str, np.ndarray]:
        materials: dict[str, np.ndarray] = {}
        for element in root.findall("material"):
            name = element.get("name")
            color = element.find("color")
            if name is None or color is None:
                continue
            rgba = _parse_vector(color.get("rgba"), (0.7, 0.7, 0.7, 1.0))
            materials[name] = np.clip(rgba * 255.0, 0, 255).astype(np.uint8)
        return materials

    def _parse_joint(self, element: ET.Element) -> UrdfJoint:
        name = element.get("name", "")
        joint_type = element.get("type", "fixed")
        origin = element.find("origin")
        xyz = _parse_vector(origin.get("xyz") if origin is not None else None, (0.0, 0.0, 0.0))
        rpy = _parse_vector(origin.get("rpy") if origin is not None else None, (0.0, 0.0, 0.0))
        axis_element = element.find("axis")
        axis = _parse_vector(
            axis_element.get("xyz") if axis_element is not None else None, (1.0, 0.0, 0.0)
        )
        limit = element.find("limit")
        lower = float(limit.get("lower", "-3.14159")) if limit is not None else -np.inf
        upper = float(limit.get("upper", "3.14159")) if limit is not None else np.inf

        parent = element.find("parent")
        child = element.find("child")
        if parent is None or child is None:
            raise ValueError(f"Joint {name} is missing a parent or child link")

        return UrdfJoint(
            name=name,
            joint_type=joint_type,
            parent=parent.get("link", ""),
            child=child.get("link", ""),
            origin=_make_transform(rpy_to_matrix(*rpy), xyz),
            axis=axis,
            lower=lower,
            upper=upper,
        )

    def _parse_link_visuals(
        self, element: ET.Element, materials: dict[str, np.ndarray]
    ) -> list[UrdfVisual]:
        link_name = element.get("name", "")
        visuals: list[UrdfVisual] = []
        for visual in element.findall("visual"):
            mesh = visual.find("geometry/mesh")
            if mesh is None:
                continue  # primitive geometry is not used by A7.urdf
            filename = mesh.get("filename", "")
            if not filename:
                continue
            mesh_path = Path(filename)
            if not mesh_path.is_absolute():
                mesh_path = self.mesh_root / filename
            if not mesh_path.exists():
                continue

            origin = visual.find("origin")
            xyz = _parse_vector(origin.get("xyz") if origin is not None else None, (0.0, 0.0, 0.0))
            rpy = _parse_vector(origin.get("rpy") if origin is not None else None, (0.0, 0.0, 0.0))

            material = visual.find("material")
            color = np.array([200, 205, 215, 255], dtype=np.uint8)
            if material is not None:
                inline = material.find("color")
                if inline is not None:
                    color = np.clip(
                        _parse_vector(inline.get("rgba"), (0.7, 0.7, 0.7, 1.0)) * 255.0, 0, 255
                    ).astype(np.uint8)
                elif material.get("name") in materials:
                    color = materials[material.get("name", "")]

            visuals.append(
                UrdfVisual(
                    link=link_name,
                    mesh_path=mesh_path,
                    origin=_make_transform(rpy_to_matrix(*rpy), xyz),
                    scale=_parse_vector(mesh.get("scale"), (1.0, 1.0, 1.0)),
                    color=color,
                )
            )
        return visuals

    def _topological_joint_order(self) -> list[UrdfJoint]:
        by_parent: dict[str, list[UrdfJoint]] = {}
        for joint in self.joints.values():
            by_parent.setdefault(joint.parent, []).append(joint)

        ordered: list[UrdfJoint] = []
        stack = [self.root_link]
        visited: set[str] = set()
        while stack:
            link = stack.pop()
            if link in visited:
                continue
            visited.add(link)
            for joint in by_parent.get(link, []):
                ordered.append(joint)
                stack.append(joint.child)
        return ordered

    def forward_kinematics(self, joint_positions: dict[str, float]) -> dict[str, np.ndarray]:
        """World 4x4 pose of every link, with the root link at the origin."""
        poses: dict[str, np.ndarray] = {self.root_link: np.eye(4)}
        for joint in self._ordered_joints:
            parent_pose = poses.get(joint.parent)
            if parent_pose is None:
                continue
            q = float(joint_positions.get(joint.name, 0.0)) if joint.is_actuated else 0.0
            poses[joint.child] = parent_pose @ joint.transform(joint.clamp(q))
        return poses


def state_to_joint_positions(
    state: np.ndarray,
    waist_yaw: float = 0.0,
    head_pitch: float = 0.0,
    head_yaw: float = 0.0,
    layout: StateLayout | None = None,
) -> dict[str, float]:
    """Map a state/action vector onto named URDF joints.

    ``layout`` says where the 18 controlled joints sit in ``state``; it
    defaults to the plain 18D layout. Waist and head are not part of the
    policy's output, so they are held at whatever the caller passes (the
    recorded head pose, typically).
    """
    layout = layout or IDENTITY_LAYOUT
    values = np.asarray(state, dtype=np.float64).reshape(-1)
    if values.size < layout.dim:
        values = np.pad(values, (0, layout.dim - values.size))
    values = layout.joint_values(values)
    positions = {name: float(values[i]) for i, name in enumerate(STATE_JOINT_NAMES)}
    positions["waist_yaw_joint"] = float(waist_yaw)
    positions["head_pitch_joint"] = float(head_pitch)
    positions["head_yaw_joint"] = float(head_yaw)
    return positions


class R1A7RerunRobot:
    """Log the A7 URDF into Rerun as a rigid-body mesh scene.

    Meshes are uploaded once as static data under ``<prefix>/<link>``; each
    frame only sends one ``Transform3D`` per link, which keeps the per-step
    cost near zero even at 30 Hz.
    """

    def __init__(
        self,
        model: R1A7UrdfModel,
        entity_prefix: str = "world/robot",
        color_override: tuple[int, int, int, int] | None = None,
        layout: StateLayout | None = None,
    ):
        self.model = model
        self.prefix = entity_prefix.rstrip("/")
        self.color_override = color_override
        self.layout = layout or IDENTITY_LAYOUT
        self._meshes: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
        self._static_logged = False

    def _entity_path(self, link: str) -> str:
        return f"{self.prefix}/{link}"

    def load_meshes(self) -> None:
        if self._meshes:
            return
        for visual in self.model.visuals:
            vertices, triangles = load_binary_stl(visual.mesh_path)
            # Bake the visual origin and scale into the vertices so the
            # per-frame transform is just the link pose.
            vertices = vertices * visual.scale.astype(np.float32)
            rotation = visual.origin[:3, :3].astype(np.float32)
            translation = visual.origin[:3, 3].astype(np.float32)
            vertices = vertices @ rotation.T + translation
            color = (
                np.array(self.color_override, dtype=np.uint8)
                if self.color_override is not None
                else visual.color
            )
            self._meshes.append((visual.link, vertices, triangles, color))

    def log_static(self) -> None:
        """Send view coordinates and every link mesh once."""
        import rerun as rr

        if self._static_logged:
            return
        self.load_meshes()
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        for link, vertices, triangles, color in self._meshes:
            rr.log(
                self._entity_path(link),
                rr.Mesh3D(
                    vertex_positions=vertices,
                    triangle_indices=triangles,
                    albedo_factor=color,
                ),
                static=True,
            )
        self._static_logged = True

    def log_configuration(self, joint_positions: dict[str, float]) -> None:
        """Update every link pose for the current frame."""
        import rerun as rr

        if not self._static_logged:
            self.log_static()
        poses = self.model.forward_kinematics(joint_positions)
        for link, _vertices, _triangles, _color in self._meshes:
            pose = poses.get(link)
            if pose is None:
                continue
            rr.log(
                self._entity_path(link),
                rr.Transform3D(
                    translation=pose[:3, 3].astype(np.float32),
                    mat3x3=pose[:3, :3].astype(np.float32),
                ),
            )

    def log_state(
        self,
        state: np.ndarray,
        waist_yaw: float = 0.0,
        head_pitch: float = 0.0,
        head_yaw: float = 0.0,
    ) -> None:
        self.log_configuration(
            state_to_joint_positions(state, waist_yaw, head_pitch, head_yaw, layout=self.layout)
        )
