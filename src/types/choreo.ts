export type SectionLabel = 'intro' | 'verse' | 'chorus' | 'drop' | 'outro';

export type Difficulty = 'easy' | 'medium' | 'hard';

export interface SongSection {
  label: SectionLabel;
  startSec: number;
  endSec: number;
  avgEnergy: number;
}

export interface AudioAnalysis {
  youtubeId?: string;
  timingSource?: 'manual';
  songId: string;
  filename: string;
  title: string;
  durationSec: number;
  bpm: number;
  beatOffsetSec: number;
  beats: number[];
  beatStrengths?: number[];
  downbeats: number[];
  energy: number[];
  energySampleRate: number;
  onsetStrength?: number[];
  sections: SongSection[];
}

export interface MotionFrame {
  rootPos: [number, number, number];
  rotations: [number, number, number, number][];
}

export interface ChoreoStep {
  id: string;
  index: number;
  label: string;
  moveName: string;
  gesture?: string;
  footwork?: string;
  reply?: string;
  lead?: string;
  callCue?: string;
  replyCue?: string;
  mood?: string;
  intensity?: number;
  flow?: number;
  section: string;
  startSec: number;
  endSec: number;
  startFrame: number;
  endFrame: number;
  difficulty: Difficulty;
  cue: string;
}

export interface ChoreoV1 {
  schemaVersion: '1.0';
  meta: {
    id: string;
    title: string;
    durationSec: number;
    generator: string;
    planner?: string;
    audioSha256?: string;
    style: string;
    genre?: string;
    analysisSource?: 'neural' | 'acoustic' | 'hybrid' | 'timing';
    seed: number;
    createdAt: string;
    /** Who this is in the video, by height and clothes, and the side they dance on. */
    dancer?: string;
    side?: -1 | 1;
    /** How many steps came from the video, and how. */
    copied?: object;
  };
  /** The other lead of the same video. */
  partner?: ChoreoV1;
  audio: {
    bpm: number;
    beatOffsetSec: number;
    beats: number[];
    beatStrengths?: number[];
    downbeats: number[];
    energy: number[];
    energySampleRate: number;
    onsetStrength?: number[];
    sections: SongSection[];
  };
  motion: {
    fps: number;
    skeleton: 'studio-22';
    jointNames: string[];
    frames: MotionFrame[];
  };
  steps: ChoreoStep[];
}

export type CameraPreset = 'front' | 'back' | 'side' | 'orbit';

export type LimbGroup = 'leftArm' | 'rightArm' | 'leftLeg' | 'rightLeg' | 'torso';

export interface LiveScoreFrame {
  timeSec: number;
  overall: number;
  posture: number;
  timing: number;
  rating: 'perfect' | 'good' | 'miss';
  limbScores: Record<LimbGroup, number>;
}

export interface StepScoreSummary {
  stepId: string;
  label: string;
  moveName: string;
  avgScore: number;
  timingScore: number;
  postureScore: number;
  samples: number;
}

export interface AccuracyReport {
  overall: number;
  posture: number;
  timing: number;
  bestStreak: number;
  samples: number;
  steps: StepScoreSummary[];
  weakestStepId: string | null;
}
