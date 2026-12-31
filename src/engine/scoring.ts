import type {
  AccuracyReport,
  ChoreoStep,
  ChoreoV1,
  LimbGroup,
  LiveScoreFrame,
  MotionFrame,
  StepScoreSummary,
} from '../types/choreo';
import { computeWorldJoints, type JointName } from './joints';

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

/**
 * Minimal normalized 3D landmark map shared between Teacher FK and MediaPipe Pose.
 */
export interface PoseSkeleton {
  leftShoulder: Vec3;
  rightShoulder: Vec3;
  leftElbow: Vec3;
  rightElbow: Vec3;
  leftWrist: Vec3;
  rightWrist: Vec3;
  leftHip: Vec3;
  rightHip: Vec3;
  leftKnee: Vec3;
  rightKnee: Vec3;
  leftAnkle: Vec3;
  rightAnkle: Vec3;
}

interface SegmentDef {
  from: keyof PoseSkeleton;
  to: keyof PoseSkeleton;
  group: LimbGroup;
  weight: number;
}

const SEGMENTS: SegmentDef[] = [
  { from: 'leftShoulder', to: 'leftElbow', group: 'leftArm', weight: 1.2 },
  { from: 'leftElbow', to: 'leftWrist', group: 'leftArm', weight: 1.3 },
  { from: 'rightShoulder', to: 'rightElbow', group: 'rightArm', weight: 1.2 },
  { from: 'rightElbow', to: 'rightWrist', group: 'rightArm', weight: 1.3 },
  { from: 'leftHip', to: 'leftKnee', group: 'leftLeg', weight: 1.1 },
  { from: 'leftKnee', to: 'leftAnkle', group: 'leftLeg', weight: 1.0 },
  { from: 'rightHip', to: 'rightKnee', group: 'rightLeg', weight: 1.1 },
  { from: 'rightKnee', to: 'rightAnkle', group: 'rightLeg', weight: 1.0 },
  { from: 'leftHip', to: 'leftShoulder', group: 'torso', weight: 1.1 },
  { from: 'rightHip', to: 'rightShoulder', group: 'torso', weight: 1.1 },
  { from: 'leftShoulder', to: 'rightShoulder', group: 'torso', weight: 0.9 },
];

function sub(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z };
}

function add(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x + b.x, y: a.y + b.y, z: a.z + b.z };
}

function scale(a: Vec3, s: number): Vec3 {
  return { x: a.x * s, y: a.y * s, z: a.z * s };
}

function mag(a: Vec3): number {
  return Math.sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
}

function dot(a: Vec3, b: Vec3): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

/**
 * Center pose on mid-hip and normalize by torso length so camera distance and user height
 * do not distort accuracy scoring.
 */
export function normalizePose(raw: PoseSkeleton): PoseSkeleton {
  const midHip = scale(add(raw.leftHip, raw.rightHip), 0.5);
  const midShoulder = scale(add(raw.leftShoulder, raw.rightShoulder), 0.5);
  const torsoLen = Math.max(0.001, mag(sub(midShoulder, midHip)));

  const norm = (p: Vec3): Vec3 => scale(sub(p, midHip), 1 / torsoLen);
  return {
    leftShoulder: norm(raw.leftShoulder),
    rightShoulder: norm(raw.rightShoulder),
    leftElbow: norm(raw.leftElbow),
    rightElbow: norm(raw.rightElbow),
    leftWrist: norm(raw.leftWrist),
    rightWrist: norm(raw.rightWrist),
    leftHip: norm(raw.leftHip),
    rightHip: norm(raw.rightHip),
    leftKnee: norm(raw.leftKnee),
    rightKnee: norm(raw.rightKnee),
    leftAnkle: norm(raw.leftAnkle),
    rightAnkle: norm(raw.rightAnkle),
  };
}

const SCORED_JOINTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];
const BODY = [0, ...SCORED_JOINTS]; // Nose for framing, plus every scored joint.

/**
 * Convert MediaPipe 33-landmark array into our normalized PoseSkeleton.
 * MediaPipe uses image-down Y (+Y down), so flip Y to match right-handed Y-up.
 * When mirrored is true (typical selfie/studio mirror), swap left/right perspective.
 */
export function poseFromMediaPipe(landmarks: Vec3[], mirror = true): PoseSkeleton | null {
  for (const idx of SCORED_JOINTS) {
    const p = landmarks[idx];
    if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.y) || !Number.isFinite(p.z)) return null;
  }
  const pt = (idx: number): Vec3 => {
    const p = landmarks[idx];
    return { x: mirror ? -p.x : p.x, y: -p.y, z: -p.z };
  };
  const pose = normalizePose({
    leftShoulder: pt(mirror ? 12 : 11),
    rightShoulder: pt(mirror ? 11 : 12),
    leftElbow: pt(mirror ? 14 : 13),
    rightElbow: pt(mirror ? 13 : 14),
    leftWrist: pt(mirror ? 16 : 15),
    rightWrist: pt(mirror ? 15 : 16),
    leftHip: pt(mirror ? 24 : 23),
    rightHip: pt(mirror ? 23 : 24),
    leftKnee: pt(mirror ? 26 : 25),
    rightKnee: pt(mirror ? 25 : 26),
    leftAnkle: pt(mirror ? 28 : 27),
    rightAnkle: pt(mirror ? 27 : 28),
  });
  // A collapsed segment would silently drop out of the weighted comparison.
  for (const { from, to } of SEGMENTS) {
    const length = mag(sub(pose[to], pose[from]));
    if (!Number.isFinite(length) || length < 1e-5) return null;
  }
  return pose;
}

/**
 * Extract normalized PoseSkeleton from a teacher choreo.v1.json frame via forward kinematics.
 */
export function poseFromChoreoFrame(
  frame: MotionFrame
): PoseSkeleton {
  const w = computeWorldJoints(frame);
  const pick = (name: JointName): Vec3 => ({ x: w[name][0], y: w[name][1], z: w[name][2] });
  return normalizePose({
    leftShoulder: pick('leftUpperArm'),
    rightShoulder: pick('rightUpperArm'),
    leftElbow: pick('leftLowerArm'),
    rightElbow: pick('rightLowerArm'),
    leftWrist: pick('leftHand'),
    rightWrist: pick('rightHand'),
    leftHip: pick('leftUpperLeg'),
    rightHip: pick('rightUpperLeg'),
    leftKnee: pick('leftLowerLeg'),
    rightKnee: pick('rightLowerLeg'),
    leftAnkle: pick('leftFoot'),
    rightAnkle: pick('rightFoot'),
  });
}

/**
 * Compare two normalized poses using weighted cosine similarity of limb vectors.
 * Returns overall 0..100 posture accuracy plus per-limb breakdown.
 */
export function comparePoses(
  userPose: PoseSkeleton,
  teacherPose: PoseSkeleton
): { overall: number; limbScores: Record<LimbGroup, number> } {
  let weightedSum = 0;
  let totalWeight = 0;
  const groupSums: Record<LimbGroup, { sum: number; w: number }> = {
    leftArm: { sum: 0, w: 0 },
    rightArm: { sum: 0, w: 0 },
    leftLeg: { sum: 0, w: 0 },
    rightLeg: { sum: 0, w: 0 },
    torso: { sum: 0, w: 0 },
  };

  for (const seg of SEGMENTS) {
    const vu = sub(userPose[seg.to], userPose[seg.from]);
    const vt = sub(teacherPose[seg.to], teacherPose[seg.from]);
    const mu = mag(vu);
    const mt = mag(vt);
    if (mu < 1e-5 || mt < 1e-5) continue;

    // Full marks within 12 degrees, none beyond 85. The old cosine curve still
    // gave 39% for a limb at a right angle to the robot's.
    const cos = Math.max(-1, Math.min(1, dot(vu, vt) / (mu * mt)));
    const degrees = Math.acos(cos) * 180 / Math.PI;
    const score = Math.max(0, Math.min(1, 1 - (degrees - 12) / 73)) * 100;

    // Limbs that the step really moves decide the overall score, so standing still does not pass.
    const hanging = Math.acos(Math.max(-1, Math.min(1, -vt.y / mt))) * 180 / Math.PI;
    const weight = seg.group === 'torso' ? seg.weight * 0.5 : seg.weight * (0.3 + Math.min(1, hanging / 45));
    weightedSum += score * weight;
    totalWeight += weight;
    groupSums[seg.group].sum += score * seg.weight;
    groupSums[seg.group].w += seg.weight;
  }

  const limbScores: Record<LimbGroup, number> = {
    leftArm: Math.round(groupSums.leftArm.w ? groupSums.leftArm.sum / groupSums.leftArm.w : 0),
    rightArm: Math.round(groupSums.rightArm.w ? groupSums.rightArm.sum / groupSums.rightArm.w : 0),
    leftLeg: Math.round(groupSums.leftLeg.w ? groupSums.leftLeg.sum / groupSums.leftLeg.w : 0),
    rightLeg: Math.round(groupSums.rightLeg.w ? groupSums.rightLeg.sum / groupSums.rightLeg.w : 0),
    torso: Math.round(groupSums.torso.w ? groupSums.torso.sum / groupSums.torso.w : 0),
  };

  const overall = totalWeight > 0 ? weightedSum / totalWeight : 0;
  return { overall: Math.round(overall * 10) / 10, limbScores };
}

/**
 * Dynamic time-window pose scorer: compares the user's pose against the teacher across
 * a ±0.35s sliding window so minor human reaction lag receives fair timing credit.
 */
export function scoreUserAgainstChoreo(
  userPose: PoseSkeleton,
  choreo: ChoreoV1,
  timeSec: number,
  windowSec = 0.35
): LiveScoreFrame {
  const { frames, fps } = choreo.motion;
  const maxIdx = Math.max(0, frames.length - 1);
  const centerIdx = Math.max(0, Math.min(maxIdx, Math.round(timeSec * fps)));
  const span = Math.min(maxIdx, Math.max(0, Math.round(windowSec * fps)));

  let bestPosture = -1;
  let bestOffsetSec = 0;
  let bestLimbs: Record<LimbGroup, number> = {
    leftArm: 0,
    rightArm: 0,
    leftLeg: 0,
    rightLeg: 0,
    torso: 0,
  };

  // Visit the beat first, then work outwards. Ties keep the nearest pose and
  // a perfect match can stop the search, especially during holds.
  const consider = (i: number) => {
    const teacher = poseFromChoreoFrame(frames[i]);
    const res = comparePoses(userPose, teacher);
    if (res.overall > bestPosture) {
      bestPosture = res.overall;
      bestOffsetSec = Math.abs((i - centerIdx) / fps);
      bestLimbs = res.limbScores;
    }
  };
  consider(centerIdx);
  for (let offset = 1; offset <= span && bestPosture < 100; offset++) {
    if (centerIdx >= offset) consider(centerIdx - offset);
    if (centerIdx + offset <= maxIdx) consider(centerIdx + offset);
  }

  // Exact match at centerIdx gets 100 timing; lag at edge of window tapers smoothly.
  const timing = Math.max(0, Math.min(100, Math.round((1 - bestOffsetSec / Math.max(0.05, windowSec * 1.45)) * 100)));
  const posture = Math.max(0, Math.min(100, Math.round(bestPosture)));
  const overall = Math.round(posture * 0.72 + timing * 0.28);
  const rating: LiveScoreFrame['rating'] =
    overall >= 78 ? 'perfect' : overall >= 55 ? 'good' : 'miss';

  return {
    timeSec,
    overall,
    posture,
    timing,
    rating,
    limbScores: bestLimbs,
  };
}

/** Scoring needs the whole body. Off-screen joints are guesses. */
export function bodyInFrame(landmarks: { x: number; y: number; visibility?: number }[]): boolean {
  return BODY.every(i => {
    const p = landmarks[i];
    return !!p && (p.visibility ?? 1) > 0.4 && p.x > -0.02 && p.x < 1.02 && p.y > -0.02 && p.y < 1.02;
  });
}

/** One instruction at a time, for the learner's own side. */
export function coachTip(score: LiveScoreFrame, facing: boolean): string {
  const limbs = Object.entries(score.limbScores) as [LimbGroup, number][];
  const [worst, value] = limbs.reduce((a, b) => (b[1] < a[1] ? b : a));
  if (value >= 70) return score.timing < 55 ? 'Shape is right. Land it closer to the beat.' : 'Good. Keep going.';
  if (worst === 'torso') return 'Match the robot\u2019s lean and shoulders.';
  // When learner and robot face each other, the learner copies as in a mirror.
  const left = worst.startsWith('left') !== facing;
  return `Watch your ${left ? 'left' : 'right'} ${worst.endsWith('Arm') ? 'arm' : 'leg'}.`;
}

export function buildAccuracyReport(samples: LiveScoreFrame[], steps: ChoreoStep[]): AccuracyReport {
  if (samples.length === 0) {
    return {
      overall: 0,
      posture: 0,
      timing: 0,
      bestStreak: 0,
      samples: 0,
      steps: [],
      weakestStepId: null,
    };
  }

  let sumO = 0;
  let sumP = 0;
  let sumT = 0;
  let streak = 0;
  let bestStreak = 0;

  for (const s of samples) {
    sumO += s.overall;
    sumP += s.posture;
    sumT += s.timing;
    if (s.rating === 'perfect' || s.rating === 'good') {
      streak += 1;
      if (streak > bestStreak) bestStreak = streak;
    } else {
      streak = 0;
    }
  }

  const stepSummaries: StepScoreSummary[] = [];
  for (const step of steps) {
    const bucket = samples.filter((s) => s.timeSec >= step.startSec && s.timeSec < step.endSec);
    if (bucket.length === 0) continue;
    const avgScore = Math.round(bucket.reduce((a, b) => a + b.overall, 0) / bucket.length);
    const postureScore = Math.round(bucket.reduce((a, b) => a + b.posture, 0) / bucket.length);
    const timingScore = Math.round(bucket.reduce((a, b) => a + b.timing, 0) / bucket.length);
    stepSummaries.push({
      stepId: step.id,
      label: step.gesture ? `${step.gesture}, ${Math.floor(step.startSec / 60)}:${String(Math.floor(step.startSec) % 60).padStart(2, "0")}` : step.label,
      moveName: step.moveName,
      avgScore,
      timingScore,
      postureScore,
      samples: bucket.length,
    });
  }

  let weakestStepId: string | null = null;
  if (stepSummaries.length > 0) {
    const sorted = [...stepSummaries].sort((a, b) => a.avgScore - b.avgScore);
    weakestStepId = sorted[0].stepId;
  }

  return {
    overall: Math.round(sumO / samples.length),
    posture: Math.round(sumP / samples.length),
    timing: Math.round(sumT / samples.length),
    bestStreak,
    samples: samples.length,
    steps: stepSummaries,
    weakestStepId,
  };
}
