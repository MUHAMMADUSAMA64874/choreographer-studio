import * as THREE from 'three';
import type { MotionFrame } from '../types/choreo';
import { JOINT_NAMES } from './joints';

const _qA = new THREE.Quaternion();
const _qB = new THREE.Quaternion();


export function sampleMotionFrame(
  frames: MotionFrame[],
  fps: number,
  timeSec: number,
  outRoot: THREE.Vector3,
  outQuats: THREE.Quaternion[]
): void {
  if (frames.length === 0) return;
  const maxIdx = frames.length - 1;
  const f = Math.max(0, Math.min(maxIdx, timeSec * fps));
  const i0 = Math.floor(f);
  const i1 = Math.min(maxIdx, i0 + 1);
  const alpha = f - i0;

  const fr0 = frames[i0];
  const fr1 = frames[i1];
  outRoot.set(
    fr0.rootPos[0] + (fr1.rootPos[0] - fr0.rootPos[0]) * alpha,
    fr0.rootPos[1] + (fr1.rootPos[1] - fr0.rootPos[1]) * alpha,
    fr0.rootPos[2] + (fr1.rootPos[2] - fr0.rootPos[2]) * alpha
  );

  const count = Math.min(JOINT_NAMES.length, fr0.rotations.length, outQuats.length);
  for (let j = 0; j < count; j++) {
    const r0 = fr0.rotations[j];
    const r1 = fr1.rotations[j];
    _qA.set(r0[0], r0[1], r0[2], r0[3]).normalize();
    _qB.set(r1[0], r1[1], r1[2], r1[3]).normalize();
    outQuats[j].copy(_qA).slerp(_qB, alpha);
  }
}
