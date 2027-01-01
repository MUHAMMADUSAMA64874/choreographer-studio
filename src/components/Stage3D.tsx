import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { ContactShadows, Environment, Lightformer, OrbitControls } from '@react-three/drei';
import { beatAt } from '../engine/beatClock';
import { createQualityGuard } from '../engine/qualityGuard';
import { createSyncMeter } from '../engine/syncMeter';
import * as THREE from 'three';
import type { CameraPreset, ChoreoV1, LimbGroup, LiveScoreFrame } from '../types/choreo';
import { JOINT_NAMES, SKELETON_BONE_PAIRS, STAGE_TRAVEL } from '../engine/joints';
import { sampleMotionFrame } from '../engine/retarget';
import { buildRobot, disposeRobot, type Skin } from '../engine/robot';

interface Stage3DProps {
  choreo: ChoreoV1;
  currentTimeRef: React.MutableRefObject<number>;
  mirror: boolean;
  showSkeleton: boolean;
  cameraPreset: CameraPreset;
  audioRef: React.RefObject<HTMLAudioElement | null>;
  liveScore: LiveScoreFrame | null;
  isPracticing: boolean;
  skin?: string;
  showSync?: boolean;
  /** The second lead, drawn beside the one being learned. */
  partner?: ChoreoV1;
  /** Stops drawing, so the body tracker gets the whole machine. */
  paused?: boolean;
}

const RADIUS = 8;
const TARGET_Y = 1.05;
const CAMERA_HEIGHT = 1.30;
const AZIMUTH = { front: 0, back: Math.PI, side: Math.PI / 2 };
const SKINS: Record<string, Skin> = {
  classic: { body: '#eceae6', joints: '#231f29', trim: '#b0124f', glow: '#ffc13d' },
  signal: { body: '#e3b04a', joints: '#2b2110', trim: '#1f6b5e', glow: '#fff3d0' },
  crimson: { body: '#b8174f', joints: '#2b1016', trim: '#e8dccb', glow: '#ffc13d' },
};
const skinTheme = (skin?: string) => SKINS[skin ?? 'classic'] ?? SKINS.classic;

function limbScoreColor(score: number | undefined, isPracticing: boolean, glow = '#ffc13d'): string {
  if (!isPracticing || score === undefined) return glow;
  if (score >= 78) return '#34d399';
  if (score >= 55) return '#fbbf24';
  return '#fb7185';
}

function CameraRig({ preset, two }: { preset: CameraPreset; two: boolean }) {
  const { camera, size } = useThree();
  const controls = useRef<React.ComponentRef<typeof OrbitControls> | null>(null);
  const turning = useRef(false);
  const reduce = useMemo(() => window.matchMedia('(prefers-reduced-motion: reduce)'), []);
  useEffect(() => {
    if (!(camera instanceof THREE.PerspectiveCamera)) return;
    const aspect = Math.max(.1, size.width / Math.max(1,size.height));
    // Allow room for a raised hand and a full lateral step on narrow stages.
    camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(Math.max(1.36, (two ? 2.1 : 1.62) / aspect) / RADIUS));
    camera.updateProjectionMatrix();
  }, [camera, size.width, size.height, two]);

  useEffect(() => { turning.current = preset !== 'orbit'; }, [preset]);

  useFrame((_,dt) => {
    if (preset === 'orbit' || !turning.current) return;
    const p = camera.position;
    const yaw = Math.atan2(p.x, p.z);
    const gap = AZIMUTH[preset] - yaw;
    const arc = Math.atan2(Math.sin(gap),Math.cos(gap));
    const finish = reduce.matches || (Math.abs(arc)<.002 && Math.abs(p.y-CAMERA_HEIGHT)<.002);
    const amount = finish ? 1 : 1-Math.exp(-10*dt);
    const angle = yaw + arc*amount;
    p.set(RADIUS*Math.sin(angle), THREE.MathUtils.lerp(p.y,CAMERA_HEIGHT,amount), RADIUS*Math.cos(angle));
    controls.current?.target.set(0,TARGET_Y,0);
    camera.lookAt(0,TARGET_Y,0);
    turning.current = !finish;
  });

  return <OrbitControls ref={controls} makeDefault enabled={preset === 'orbit'} enablePan={false}
    enableZoom={false} enableDamping={false} minPolarAngle={Math.PI * .34} maxPolarAngle={Math.PI * .495}
    target={[0,TARGET_Y,0]} />;
}

/** Two leads stand this far from the centre mark. */
const SPREAD = .68;
const HALL = 5.5;
const WALL = 4;
const DADO = 1.15;

/** Narrow hardwood boards, drawn once. */
function boards() {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 1024;
  const pen = canvas.getContext('2d')!;
  let seed = 7;
  const random = () => (seed = seed * 16807 % 2147483647) / 2147483647;
  for (let row = 0; row < 32; row++) {
    for (let x = -random() * 300; x < 1024;) {
      const length = 220 + random() * 260;
      pen.fillStyle = `hsl(${27 + random() * 5} ${38 + random() * 8}% ${50 + random() * 7}%)`;
      pen.fillRect(x, row * 32, length - 1.5, 31);
      x += length;
    }
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.repeat.set(3, 3);
  texture.anisotropy = 4;
  return texture;
}

/** A rehearsal hall: boards, two-tone painted walls and tape for the centre mark, which lights on the beat. */
function RehearsalHall({ choreo, currentTimeRef }: Pick<Stage3DProps,'choreo'|'currentTimeRef'>) {
  const tape = useMemo(() => new THREE.MeshBasicMaterial({ color: '#f4efe4' }), []);
  const floor = useMemo(boards, []);
  useEffect(() => () => { floor.dispose(); tape.dispose(); }, [floor, tape]);
  const [rest, lit] = useMemo(() => [new THREE.Color('#f4efe4'), new THREE.Color('#ffc13d')], []);
  useFrame(() => {
    tape.color.lerpColors(rest, lit, beatAt(choreo.audio, currentTimeRef.current).pulse);
  });
  return (
    <group>
      <mesh position={[0,-.004,0]} rotation={[-Math.PI/2,0,0]} receiveShadow>
        <planeGeometry args={[HALL*2,HALL*2]} />
        <meshLambertMaterial map={floor} />
      </mesh>
      {/* Only the far walls face the camera, so the near ones never block it. */}
      {[0,1,2,3].map(i => <group key={i} rotation={[0,i*Math.PI/2,0]}>
        <mesh position={[0,DADO/2,-HALL]}><planeGeometry args={[HALL*2,DADO]} /><meshBasicMaterial color="#3f6b63" /></mesh>
        <mesh position={[0,DADO+.02,-HALL+.01]}><planeGeometry args={[HALL*2,.05]} /><meshBasicMaterial color="#2c4d47" /></mesh>
        <mesh position={[0,(DADO+WALL)/2,-HALL]}><planeGeometry args={[HALL*2,WALL-DADO]} /><meshBasicMaterial color="#8fa8a0" /></mesh>
        <mesh position={[0,.05,-HALL+.02]}><planeGeometry args={[HALL*2,.1]} /><meshBasicMaterial color="#5b3a22" /></mesh>
      </group>)}
      {[Math.PI/4,-Math.PI/4].map(turn => (
        <mesh key={turn} material={tape} rotation={[-Math.PI/2,0,turn]}>
          <planeGeometry args={[.5,.05]} />
        </mesh>
      ))}
    </group>
  );
}

function Robot({
  readout,
  showSkeleton,
  choreo,
  currentTimeRef,
  mirror,
  liveScore,
  isPracticing,
  skin,
  place = 0,
  leads = true,
}: {
  /** Metres to the side of the centre mark. */
  place?: number;
  /** The dancer to follow. Only this one lights the floor. */
  leads?: boolean;
  readout?: React.RefObject<HTMLPreElement | null>;
  showSkeleton: boolean;
  choreo: ChoreoV1;
  currentTimeRef: React.MutableRefObject<number>;
  mirror: boolean;
  liveScore: LiveScoreFrame | null;
  isPracticing: boolean;
  skin?: string;
}) {
  const sample = useMemo(() => readout && createSyncMeter(choreo.audio.beats, choreo.meta.durationSec), [readout, choreo]);
  const robot = useMemo(() => buildRobot(skinTheme(skin)), [skin]);
  useEffect(() => () => disposeRobot(robot), [robot]);
  const lineRef = useRef<THREE.LineSegments>(null);
  const points = useMemo(() => new Float32Array(SKELETON_BONE_PAIRS.length * 6), []);
  const leftRingRef = useRef<THREE.Mesh>(null);
  const leftRingMatRef = useRef<THREE.MeshBasicMaterial>(null);
  const rightRingRef = useRef<THREE.Mesh>(null);
  const rightRingMatRef = useRef<THREE.MeshBasicMaterial>(null);

  const tempRoot = useMemo(() => new THREE.Vector3(), []);
  const tempQuats = useMemo(() => JOINT_NAMES.map(() => new THREE.Quaternion()), []);
  const tmpV = useMemo(() => new THREE.Vector3(), []);
  const tmpV2 = useMemo(() => new THREE.Vector3(), []);

  useFrame(() => {
    const { root, bones, toeTips, glow } = robot;
    sampleMotionFrame(choreo.motion.frames, choreo.motion.fps, currentTimeRef.current, tempRoot, tempQuats);
    JOINT_NAMES.forEach((name, i) => bones[name].quaternion.copy(tempQuats[i]));
    bones.hips.position.set(tempRoot.x * STAGE_TRAVEL, 0, tempRoot.z * STAGE_TRAVEL);

    // Exact live shoe-to-floor grounding.
    root.position.y = 0;
    root.updateMatrixWorld(true);

    let minY = Infinity;
    let lMinY = Infinity;
    let rMinY = Infinity;
    const solePad = 0.018;
    const check = (n: THREE.Object3D, isLeft: boolean) => {
      n.getWorldPosition(tmpV);
      const y = tmpV.y - solePad;
      if (y < minY) minY = y;
      if (isLeft && y < lMinY) lMinY = y;
      if (!isLeft && y < rMinY) rMinY = y;
    };
    check(bones.leftToes, true);
    check(toeTips[0], true);
    check(bones.rightToes, false);
    check(toeTips[1], false);

    if (isFinite(minY)) {
      root.position.y = -minY;
      root.updateMatrixWorld(true);
    }

    if (sample && readout?.current) {
      const report = sample(currentTimeRef.current, bones.hips.getWorldPosition(tmpV).y, performance.now());
      if (report) readout.current.textContent = report;
    }

    if (lineRef.current) {
      const coordinates = lineRef.current.geometry.getAttribute('position');
      SKELETON_BONE_PAIRS.forEach(([a, b], i) => {
        bones[a].getWorldPosition(tmpV);
        bones[b].getWorldPosition(tmpV2);
        coordinates.setXYZ(i*2, tmpV.x, tmpV.y, tmpV.z);
        coordinates.setXYZ(i*2+1, tmpV2.x, tmpV2.y, tmpV2.z);
      });
      coordinates.needsUpdate = true;
    }
    const { pulse } = beatAt(choreo.audio, currentTimeRef.current);
    glow.emissive.set(limbScoreColor(liveScore?.overall, isPracticing, skinTheme(skin).glow));
    glow.emissiveIntensity = isPracticing ? 1.4 : .5 + 1.5 * pulse;

    const updateRing = (
      mesh: THREE.Mesh | null,
      mat: THREE.MeshBasicMaterial | null,
      footNode: THREE.Object3D | null,
      toeNode: THREE.Object3D | null,
      footY: number
    ) => {
      if (!mesh || !mat || !footNode) return;
      footNode.getWorldPosition(tmpV);
      if (toeNode) {
        toeNode.getWorldPosition(tmpV2);
        tmpV.lerp(tmpV2, 0.5);
      }
      const contact = Math.max(0, 1 - Math.max(0, footY - minY) / 0.055);
      mesh.position.set(tmpV.x, 0.004, tmpV.z);
      const sc = 0.9 + 0.14 * contact;
      mesh.scale.set(sc, sc, 1);
      mesh.visible = leads;
      mat.opacity = contact * (0.28 + 0.6 * pulse);
    };
    updateRing(leftRingRef.current, leftRingMatRef.current, bones.leftFoot, bones.leftToes, lMinY);
    updateRing(rightRingRef.current, rightRingMatRef.current, bones.rightFoot, bones.rightToes, rMinY);
  });

  return (
    <group>
      {showSkeleton && (
        <lineSegments ref={lineRef} frustumCulled={false} renderOrder={5}>
          <bufferGeometry><bufferAttribute attach="attributes-position" args={[points, 3]} /></bufferGeometry>
          <lineBasicMaterial color="#b0124f" transparent opacity={0.85} depthTest={false} />
        </lineSegments>
      )}
      <mesh ref={leftRingRef} rotation={[-Math.PI / 2, 0, 0]} position={[0.14, 0.004, 0]}>
        <ringGeometry args={[0.095, 0.122, 36]} />
        <meshBasicMaterial ref={leftRingMatRef} color="#ffc13d" transparent opacity={0.45} />
      </mesh>
      <mesh ref={rightRingRef} rotation={[-Math.PI / 2, 0, 0]} position={[-0.14, 0.004, 0]}>
        <ringGeometry args={[0.095, 0.122, 36]} />
        <meshBasicMaterial ref={rightRingMatRef} color="#ffc13d" transparent opacity={0.45} />
      </mesh>
      <group position={[mirror ? -place : place, 0, 0]} scale={[mirror ? -1 : 1, 1, 1]}>
        <primitive object={robot.root} />
      </group>
    </group>
  );
}

// Read media time before sampling the pose, even if React has skipped a paint.
function AudioSync({ audioRef, currentTimeRef }: Pick<Stage3DProps, 'audioRef' | 'currentTimeRef'>) {
  useFrame(() => {
    const el = audioRef.current;
    if (el?.hasAttribute('src') && el.readyState > 0) currentTimeRef.current = el.currentTime;
  }, -100);
  return null;
}

// Start sharp and step down on a slow or busy GPU. Smooth timing teaches better than soft shadows.
const QUALITY = [
  { dpr: .75, contact: false }, { dpr: 1, contact: false }, { dpr: 1, contact: true }, { dpr: 1.5, contact: true },
];

function QualityGuard({ onChange }: { onChange: React.Dispatch<React.SetStateAction<number>> }) {
  const guard = useMemo(() => createQualityGuard(), []);
  useFrame((_, dt) => {
    const step = guard(dt);
    if (step) onChange(now => Math.max(0, Math.min(QUALITY.length - 1, now + step)));
  });
  return null;
}

export const Stage3D = React.memo(function Stage3D({
  choreo,
  currentTimeRef,
  mirror,
  showSkeleton,
  cameraPreset,
  audioRef,
  liveScore,
  isPracticing,
  skin,
  showSync,
  partner,
  paused,
}: Stage3DProps) {
  const testing = !!showSync;
  const [level, setLevel] = useState(QUALITY.length - 1);
  const quality = QUALITY[level];
  const readout = useRef<HTMLPreElement>(null);
  return (
    <div className="relative h-full w-full overflow-hidden">
      <Canvas frameloop={paused ? 'never' : 'always'} shadows dpr={Math.min(quality.dpr, Math.max(1, window.devicePixelRatio))} gl={{alpha:true,antialias:true}}
        camera={{position:[0,CAMERA_HEIGHT,RADIUS], fov:19.3}}>
        <QualityGuard onChange={setLevel} />
        <AudioSync audioRef={audioRef} currentTimeRef={currentTimeRef} />

        <Environment resolution={256} frames={1}>
          <Lightformer form="rect" intensity={3.2} position={[0, 5, 4]} rotation={[Math.PI / 3, 0, 0]} scale={[9, 5, 1]} color="#fff7ed" />
          <Lightformer form="rect" intensity={3.6} position={[-4.5, 2.5, 1]} rotation={[0, Math.PI / 2.2, 0]} scale={[3, 6, 1]} color="#fff1dc" />
          <Lightformer form="rect" intensity={2.8} position={[4.5, 2.5, 1]} rotation={[0, -Math.PI / 2.2, 0]} scale={[3, 6, 1]} color="#e6eef2" />
          <Lightformer form="ring" intensity={1.2} position={[0, -3, 0]} rotation={[-Math.PI / 2, 0, 0]} scale={10} color="#475569" />
        </Environment>

        <ambientLight intensity={0.75} color="#f8fafc" />
        <hemisphereLight args={['#fff7ed', '#334155', 1.1]} />
        {/* Warm front portrait key light */}
        <directionalLight
          position={[2.4, 4.6, 5.0]}
          intensity={2.4}
          color="#fffbeb"
          castShadow
          shadow-mapSize={[1024, 1024]}
          shadow-bias={-0.0004}
          shadow-camera-near={1}
          shadow-camera-far={15}
        />
        {/* Crisp front fill to illuminate face & hands */}
        <directionalLight position={[-2.2, 2.0, 4.0]} intensity={0.95} color="#e0f2fe" />
        {/* Colored rim lights */}
        <pointLight position={[-2.4, 2.4, -1.4]} intensity={3} color="#ffe2b8" />
        <pointLight position={[2.4, 2.2, -1.4]} intensity={5.5} color="#ffffff" />

        <RehearsalHall choreo={choreo} currentTimeRef={currentTimeRef} />
        {quality.contact && <ContactShadows position={[0, 0.003, 0]} opacity={.8} resolution={256} scale={4.4} blur={1.7} far={1.1} />}

        <Robot
          readout={testing ? readout : undefined}
          choreo={choreo} currentTimeRef={currentTimeRef} mirror={mirror}
          showSkeleton={showSkeleton} liveScore={liveScore} isPracticing={isPracticing}
          skin={skin} place={partner ? SPREAD * (choreo.meta.side ?? -1) : 0}
        />
        {partner && <Robot choreo={partner} currentTimeRef={currentTimeRef} mirror={mirror} showSkeleton={false} liveScore={null}
          isPracticing={false} skin={skin === 'signal' ? 'classic' : 'signal'} place={SPREAD * (partner.meta.side ?? 1)} leads={false} />}
        <CameraRig preset={cameraPreset} two={!!partner} />
      </Canvas>
      {testing && <pre key={choreo.meta.id} ref={readout}
        className="pointer-events-none absolute top-12 left-2 max-w-52 rounded-lg bg-black/80 p-2 text-xs leading-4 whitespace-pre-wrap text-[#fff]">
        Robot, waiting for beats
      </pre>}
    </div>
  );
});

export type { LimbGroup };
