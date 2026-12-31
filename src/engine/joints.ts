import type { MotionFrame } from '../types/choreo';

// Pure joint constants and forward kinematics with plain arrays.
// Kept free of three.js so the step list icons and scoring can load
// without pulling the 3D engine into the initial bundle.

export const JOINT_NAMES = [
  'hips',
  'leftUpperLeg',
  'rightUpperLeg',
  'spine',
  'leftLowerLeg',
  'rightLowerLeg',
  'chest',
  'leftFoot',
  'rightFoot',
  'upperChest',
  'leftToes',
  'rightToes',
  'neck',
  'leftShoulder',
  'rightShoulder',
  'head',
  'leftUpperArm',
  'rightUpperArm',
  'leftLowerArm',
  'rightLowerArm',
  'leftHand',
  'rightHand',
] as const;

export type JointName = (typeof JOINT_NAMES)[number];

export const JOINT_INDEX: Record<JointName, number> = JOINT_NAMES.reduce(
  (acc, name, idx) => {
    acc[name] = idx;
    return acc;
  },
  {} as Record<JointName, number>
);

export const JOINT_PARENTS: Record<JointName, JointName | null> = {
  hips: null,
  spine: 'hips',
  chest: 'spine',
  upperChest: 'chest',
  neck: 'upperChest',
  head: 'neck',
  leftShoulder: 'upperChest',
  leftUpperArm: 'leftShoulder',
  leftLowerArm: 'leftUpperArm',
  leftHand: 'leftLowerArm',
  rightShoulder: 'upperChest',
  rightUpperArm: 'rightShoulder',
  rightLowerArm: 'rightUpperArm',
  rightHand: 'rightLowerArm',
  leftUpperLeg: 'hips',
  leftLowerLeg: 'leftUpperLeg',
  leftFoot: 'leftLowerLeg',
  leftToes: 'leftFoot',
  rightUpperLeg: 'hips',
  rightLowerLeg: 'rightUpperLeg',
  rightFoot: 'rightLowerLeg',
  rightToes: 'rightFoot',
};

/**
 * The robot's T-pose in metres: Y up, +X its left, +Z forward.
 * The legs must match engine/rig.py, which plants the feet.
 */
export const REST_OFFSETS: Record<JointName, [number, number, number]> = {
  hips: [0, 0, 0],
  spine: [0, 0.10, 0],
  chest: [0, 0.12, 0],
  upperChest: [0, 0.13, 0],
  neck: [0, 0.17, 0],
  head: [0, 0.09, 0],
  leftShoulder: [0.05, 0.115, 0],
  leftUpperArm: [0.13, 0, 0],
  leftLowerArm: [0.27, 0, 0],
  leftHand: [0.25, 0, 0],
  rightShoulder: [-0.05, 0.115, 0],
  rightUpperArm: [-0.13, 0, 0],
  rightLowerArm: [-0.27, 0, 0],
  rightHand: [-0.25, 0, 0],
  leftUpperLeg: [0.085, -0.068, 0],
  leftLowerLeg: [0, -0.445, 0],
  leftFoot: [0, -0.445, -0.02],
  leftToes: [0, -0.087, 0.11],
  rightUpperLeg: [-0.085, -0.068, 0],
  rightLowerLeg: [0, -0.445, 0],
  rightFoot: [0, -0.445, -0.02],
  rightToes: [0, -0.087, 0.11],
};
export const TOE_TIP = 0.09;
/** Sideways and forward travel is scaled so the dancer stays in view. Same value as STAGE_TRAVEL in engine/rig.py. */
export const STAGE_TRAVEL = 0.75;

export const EVAL_ORDER: JointName[] = [
  'hips',
  'spine',
  'chest',
  'upperChest',
  'neck',
  'head',
  'leftShoulder',
  'leftUpperArm',
  'leftLowerArm',
  'leftHand',
  'rightShoulder',
  'rightUpperArm',
  'rightLowerArm',
  'rightHand',
  'leftUpperLeg',
  'leftLowerLeg',
  'leftFoot',
  'leftToes',
  'rightUpperLeg',
  'rightLowerLeg',
  'rightFoot',
  'rightToes',
];

export const SKELETON_BONE_PAIRS: [JointName, JointName][] = EVAL_ORDER.filter(
  (name) => JOINT_PARENTS[name] !== null
).map((child) => [JOINT_PARENTS[child] as JointName, child]);

type Quat = [number, number, number, number];
type Vec3 = [number, number, number];

function normalizeQuat(q: Quat): Quat {
  const len = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
  return [q[0] / len, q[1] / len, q[2] / len, q[3] / len];
}

// THREE Quaternion.multiply order: a * b applies b first, then a.
function multiplyQuat(a: Quat, b: Quat): Quat {
  return [
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
  ];
}

// Same formula as THREE Vector3.applyQuaternion for a unit quaternion.
function rotateVec(v: Vec3, q: Quat): Vec3 {
  const [x, y, z] = v;
  const [qx, qy, qz, qw] = q;
  const ix = qw * x + qy * z - qz * y;
  const iy = qw * y + qz * x - qx * z;
  const iz = qw * z + qx * y - qy * x;
  const iw = -qx * x - qy * y - qz * z;
  return [
    ix * qw + iw * -qx + iy * -qz - iz * -qy,
    iy * qw + iw * -qy + iz * -qx - ix * -qz,
    iz * qw + iw * -qz + ix * -qy - iy * -qx,
  ];
}

export function computeWorldJoints(frame: MotionFrame): Record<JointName, Vec3> {
  const worldPos = {} as Record<JointName, Vec3>;
  const worldRot = {} as Record<JointName, Quat>;

  for (const name of EVAL_ORDER) {
    const idx = JOINT_INDEX[name];
    const qArr = frame.rotations[idx] ?? [0, 0, 0, 1];
    const localQ = normalizeQuat([qArr[0], qArr[1], qArr[2], qArr[3]]);
    const parent = JOINT_PARENTS[name];

    if (!parent) {
      worldPos[name] = [frame.rootPos[0], frame.rootPos[1], frame.rootPos[2]];
      worldRot[name] = localQ;
    } else {
      const off = rotateVec(REST_OFFSETS[name], worldRot[parent]);
      const p = worldPos[parent];
      worldPos[name] = [p[0] + off[0], p[1] + off[1], p[2] + off[2]];
      worldRot[name] = multiplyQuat(worldRot[parent], localQ);
    }
  }
  return worldPos;
}
