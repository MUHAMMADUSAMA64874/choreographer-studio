import { describe, expect, it } from 'vitest';
import type { ChoreoV1 } from '../types/choreo';
import demo from '../../public/demo.json';
import { computeWorldJoints } from './joints';
import {
  bodyInFrame,
  buildAccuracyReport,
  coachTip,
  comparePoses,
  normalizePose,
  poseFromChoreoFrame,
  poseFromMediaPipe,
  scoreUserAgainstChoreo,
  type PoseSkeleton,
} from './scoring';

function transformPose(pose: PoseSkeleton, scale: number, dx: number, dy: number, dz: number): PoseSkeleton {
  const move = (p: { x: number; y: number; z: number }) => ({
    x: p.x * scale + dx,
    y: p.y * scale + dy,
    z: p.z * scale + dz,
  });
  return {
    leftShoulder: move(pose.leftShoulder),
    rightShoulder: move(pose.rightShoulder),
    leftElbow: move(pose.leftElbow),
    rightElbow: move(pose.rightElbow),
    leftWrist: move(pose.leftWrist),
    rightWrist: move(pose.rightWrist),
    leftHip: move(pose.leftHip),
    rightHip: move(pose.rightHip),
    leftKnee: move(pose.leftKnee),
    rightKnee: move(pose.rightKnee),
    leftAnkle: move(pose.leftAnkle),
    rightAnkle: move(pose.rightAnkle),
  };
}

describe('pose accuracy scoring', () => {
  const choreo = demo as unknown as ChoreoV1;

  it('scores identical teacher poses near 100%', () => {
    const teacher = poseFromChoreoFrame(choreo.motion.frames[45]);
    const res = comparePoses(teacher, teacher);
    expect(res.overall).toBeGreaterThanOrEqual(99);
    expect(res.limbScores.leftArm).toBeGreaterThanOrEqual(99);
  });

  it('is invariant to camera distance and position offset', () => {
    const teacher = poseFromChoreoFrame(choreo.motion.frames[60]);
    const farUser = normalizePose(transformPose(teacher, 2.7, 3.2, -1.5, 4.0));
    const res = comparePoses(farUser, teacher);
    expect(res.overall).toBeGreaterThanOrEqual(98);
  });

  it('scores inverted arms poorly', () => {
    const teacher = poseFromChoreoFrame(choreo.motion.frames[20]);
    const wrong: PoseSkeleton = {
      ...teacher,
      leftElbow: { x: teacher.leftShoulder.x, y: teacher.leftShoulder.y + 0.8, z: 0 },
      leftWrist: { x: teacher.leftShoulder.x, y: teacher.leftShoulder.y + 1.5, z: 0 },
      rightElbow: { x: teacher.rightShoulder.x, y: teacher.rightShoulder.y + 0.8, z: 0 },
      rightWrist: { x: teacher.rightShoulder.x, y: teacher.rightShoulder.y + 1.5, z: 0 },
      leftKnee: { x: teacher.leftHip.x + 0.5, y: teacher.leftHip.y + 0.4, z: 0 },
      leftAnkle: { x: teacher.leftHip.x + 0.8, y: teacher.leftHip.y + 0.7, z: 0 },
    };
    const res = comparePoses(normalizePose(wrong), teacher);
    expect(res.overall).toBeLessThan(65);
  });

  it('gives fair timing credit for slightly delayed pose matching', () => {
    const timeSec = 2.0;
    const delayedFrameIdx = Math.round((timeSec + 0.15) * choreo.motion.fps);
    const userDelayed = poseFromChoreoFrame(choreo.motion.frames[delayedFrameIdx]);
    const live = scoreUserAgainstChoreo(userDelayed, choreo, timeSec, 0.35);
    expect(live.posture).toBeGreaterThanOrEqual(90);
    expect(live.overall).toBeGreaterThanOrEqual(75);
  });

  it.each([30, 60])('gives full timing credit for a held pose at %i fps', fps => {
    const held = choreo.motion.frames[45];
    const frames = Array.from({ length: fps * 2 }, () => held);
    const dance = { ...choreo, motion: { ...choreo.motion, frames, fps } };
    expect(scoreUserAgainstChoreo(poseFromChoreoFrame(held), dance, 1)).toMatchObject({
      posture: 100, timing: 100, overall: 100,
    });
  });

  it('chooses the nearest equally good match on either side of the beat', () => {
    const target = choreo.motion.frames[140];
    const frames = Array.from({ length: 60 }, () => choreo.motion.frames[0]);
    frames[21] = frames[32] = target; // 300 ms early or 67 ms late
    const dance = { ...choreo, motion: { ...choreo.motion, frames, fps: 30 } };
    expect(scoreUserAgainstChoreo(poseFromChoreoFrame(target), dance, 1)).toMatchObject({
      posture: 100, timing: 87,
    });
  });

  it('identifies the weakest step in the accuracy report', () => {
    const samples = [
      {
        timeSec: 1.0,
        overall: 92,
        posture: 94,
        timing: 88,
        rating: 'perfect' as const,
        limbScores: { leftArm: 90, rightArm: 92, leftLeg: 93, rightLeg: 91, torso: 95 },
      },
      {
        timeSec: 5.0,
        overall: 48,
        posture: 45,
        timing: 55,
        rating: 'miss' as const,
        limbScores: { leftArm: 42, rightArm: 50, leftLeg: 48, rightLeg: 49, torso: 55 },
      },
    ];
    const report = buildAccuracyReport(samples, choreo.steps);
    expect(report.overall).toBe(70);
    expect(report.weakestStepId).toBe('music-2');
  });

  it('keeps the practice routine on the floor and its ankles apart', () => {
    for (const frame of choreo.motion.frames) {
      const at = computeWorldJoints(frame);
      const lowest = Math.min(at.leftToes[1], at.rightToes[1]);
      expect(Math.abs(lowest)).toBeLessThan(.06);
      expect(Math.hypot(...[0, 1, 2].map(i => at.leftFoot[i] - at.rightFoot[i]))).toBeGreaterThan(.06);
    }
  });
});

describe('camera coach advice', () => {
  const limbs = { leftArm: 90, rightArm: 30, leftLeg: 85, rightLeg: 80, torso: 90 };
  const frame = { timeSec: 1, overall: 60, posture: 60, timing: 90, rating: 'good' as const, limbScores: limbs };

  it('names the learner\'s own side', () => {
    // Facing the robot, its right arm is copied with the learner's left.
    expect(coachTip(frame, true)).toBe('Watch your left arm.');
    expect(coachTip(frame, false)).toBe('Watch your right arm.');
  });

  it('waits for the whole body', () => {
    const body = Array.from({ length: 33 }, () => ({ x: .5, y: .5, visibility: 1 }));
    expect(bodyInFrame(body)).toBe(true);
    body[28] = { x: .5, y: 1.3, visibility: .2 };
    expect(bodyInFrame(body)).toBe(false);
  });

  it.each([0, 13, 14, 25, 26])('withholds scores when landmark %i is obscured', index => {
    const body = Array.from({ length: 33 }, () => ({ x: .5, y: .5, visibility: 1 }));
    body[index].visibility = .1;
    expect(bodyInFrame(body)).toBe(false);
  });

  it.each(['missing', 'invalid x', 'invalid y', 'invalid z', 'collapsed'])('rejects %s world landmarks before scoring', fault => {
    const body = Array.from({ length: 33 }, (_, i) => ({ x: i % 2 ? .6 : .4, y: .03 * i, z: 0 }));
    expect(poseFromMediaPipe(body)).not.toBeNull();
    switch (fault) {
      case 'missing': delete body[14]; break;
      case 'invalid x': body[25].x = NaN; break;
      case 'invalid y': body[25].y = Infinity; break;
      case 'invalid z': body[25].z = -Infinity; break;
      case 'collapsed': body[25] = body[23]; break;
    }
    expect(poseFromMediaPipe(body)).toBeNull();
  });

  it('does not reward standing still through a step with open arms', () => {
    const p = (x: number, y: number) => ({ x, y, z: 0 });
    const still = { leftShoulder: p(.2, .5), rightShoulder: p(-.2, .5), leftElbow: p(.2, .2), rightElbow: p(-.2, .2),
      leftWrist: p(.2, -.05), rightWrist: p(-.2, -.05), leftHip: p(.1, 0), rightHip: p(-.1, 0),
      leftKnee: p(.1, -.45), rightKnee: p(-.1, -.45), leftAnkle: p(.1, -.9), rightAnkle: p(-.1, -.9) };
    const open = { ...still, leftElbow: p(.5, .5), rightElbow: p(-.5, .5), leftWrist: p(.75, .6), rightWrist: p(-.75, .6) };
    expect(comparePoses(normalizePose(still), normalizePose(open)).overall).toBeLessThan(45);
  });
});
