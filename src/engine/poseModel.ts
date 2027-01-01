import { FilesetResolver, PoseLandmarker } from '@mediapipe/tasks-vision';

const RUNTIME = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm';
const MODEL = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_';

/** Load Google's body tracker. It prefers the GPU and falls back to the CPU. The video never leaves the page. */
export async function loadPoseModel(size: 'lite' | 'full', people = 1): Promise<PoseLandmarker> {
  const vision = await FilesetResolver.forVisionTasks(RUNTIME);
  const create = (delegate: 'GPU' | 'CPU') => PoseLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: `${MODEL}${size}/float16/1/pose_landmarker_${size}.task`, delegate },
    runningMode: 'VIDEO',
    numPoses: people,
  });
  try {
    return await create('GPU');
  } catch {
    return create('CPU');
  }
}
