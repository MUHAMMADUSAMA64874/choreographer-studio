import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { ContactShadows, Environment, Grid, Lightformer, OrbitControls } from '@react-three/drei';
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
}

const RADIUS = 8;
const TARGET_Y = 1.05;
const CAMERA_HEIGHT = 1.30;
const AZIMUTH = { front: 0, back: Math.PI, side: Math.PI / 2 };
const SKINS: Record<string, Skin> = {
  classic: { body: '#d5e1ec', joints: '#12202b', glow: '#36e0ce' },
  signal: { body: '#f2dfba', joints: '#2b2110', glow: '#ffb020' },
  crimson: { body: '#ecd9d9', joints: '#2b1016', glow: '#fb7185' },
};
const skinTheme = (skin?: string) => SKINS[skin ?? 'classic'] ?? SKINS.classic;

function limbScoreColor(score: number | undefined, isPracticing: boolean, glow = '#36e0ce'): string {
  if (!isPracticing || score === undefined) return glow;
  if (score >= 78) return '#34d399';
  if (score >= 55) return '#fbbf24';
  return '#fb7185';
}

function CameraRig({ preset }: { preset: CameraPreset }) {
  const { camera, size } = useThree();
  const controls = useRef<React.ComponentRef<typeof OrbitControls> | null>(null);
  const turning = useRef(false);
  const reduce = useMemo(() => window.matchMedia('(prefers-reduced-motion: reduce)'), []);
  useEffect(() => {
    if (!(camera instanceof THREE.PerspectiveCamera)) return;
    const aspect = Math.max(.1, size.width / Math.max(1,size.height));
    // Allow room for a raised hand and a full lateral step on narrow stages.
    camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(Math.max(1.36, 1.62 / aspect) / RADIUS));
    camera.updateProjectionMatrix();
  }, [camera, size.width, size.height]);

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

function StudioStage({ choreo, currentTimeRef }: Pick<Stage3DProps,'choreo'|'currentTimeRef'>) {
  const mat = useRef<THREE.MeshBasicMaterial>(null);
  const ticks = useMemo(() => {
    const positions = [];
    for (let i=0; i<120; i++) {
      const a = i * Math.PI / 60;
      const r = i%15 === 0 ? 1.32 : i%5 === 0 ? 1.37 : 1.405;
      for (const length of [r,1.435]) positions.push(Math.sin(a)*length,.005,Math.cos(a)*length);
    }
    return new Float32Array(positions);
  },[]);
  const reduce = useMemo(() => window.matchMedia('(prefers-reduced-motion: reduce)'), []);
  useFrame(() => {
    if (!mat.current) return;
    const { pulse } = beatAt(choreo.audio,currentTimeRef.current);
    mat.current.opacity = .57 + (reduce.matches ? 0 : .4*pulse);
  });
  return (
    <group scale={[.78,1,.78]}>
      <mesh position={[0,-.017,0]} receiveShadow>
        <cylinderGeometry args={[1.53,1.57,.032,144]} />
        <meshStandardMaterial color="#1d272c" roughness={.62} metalness={.27} />
      </mesh>
      <mesh position={[0,.001,0]} rotation={[-Math.PI/2,0,0]}>
        <ringGeometry args={[1.455,1.48,144]} />
        <meshBasicMaterial ref={mat} color="#62f3df" toneMapped={false} transparent />
      </mesh>
      <lineSegments>
        <bufferGeometry><bufferAttribute attach="attributes-position" args={[ticks,3]} /></bufferGeometry>
        <lineBasicMaterial color="#98d8d1" transparent opacity={.45} />
      </lineSegments>
      <mesh position={[0,.002,0]} rotation={[-Math.PI/2,0,0]}>
        <ringGeometry args={[1.508,1.514,144]} />
        <meshBasicMaterial color="#98c9c9" transparent opacity={.65} />
      </mesh>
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
}: {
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
          <lineBasicMaterial color="#38bdf8" transparent opacity={0.85} depthTest={false} />
        </lineSegments>
      )}
      <mesh ref={leftRingRef} rotation={[-Math.PI / 2, 0, 0]} position={[0.14, 0.004, 0]}>
        <ringGeometry args={[0.095, 0.122, 36]} />
        <meshBasicMaterial ref={leftRingMatRef} color="#22d3ee" transparent opacity={0.45} />
      </mesh>
      <mesh ref={rightRingRef} rotation={[-Math.PI / 2, 0, 0]} position={[-0.14, 0.004, 0]}>
        <ringGeometry args={[0.095, 0.122, 36]} />
        <meshBasicMaterial ref={rightRingMatRef} color="#22d3ee" transparent opacity={0.45} />
      </mesh>
      <group scale={[mirror ? -1 : 1, 1, 1]}>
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
}: Stage3DProps) {
  const testing = !!showSync;
  const [level, setLevel] = useState(QUALITY.length - 1);
  const quality = QUALITY[level];
  const readout = useRef<HTMLPreElement>(null);
  return (
    <div className="relative h-full w-full overflow-hidden">
      <Canvas shadows dpr={Math.min(quality.dpr, Math.max(1, window.devicePixelRatio))} gl={{alpha:true,antialias:true}}
        camera={{position:[0,CAMERA_HEIGHT,RADIUS], fov:19.3}}>
        <QualityGuard onChange={setLevel} />
        <AudioSync audioRef={audioRef} currentTimeRef={currentTimeRef} />
        <fog attach="fog" args={['#182126', 10, 20]} />

        <Environment resolution={256} frames={1}>
          <Lightformer form="rect" intensity={3.2} position={[0, 5, 4]} rotation={[Math.PI / 3, 0, 0]} scale={[9, 5, 1]} color="#fff7ed" />
          <Lightformer form="rect" intensity={3.6} position={[-4.5, 2.5, 1]} rotation={[0, Math.PI / 2.2, 0]} scale={[3, 6, 1]} color="#7ceadd" />
          <Lightformer form="rect" intensity={2.8} position={[4.5, 2.5, 1]} rotation={[0, -Math.PI / 2.2, 0]} scale={[3, 6, 1]} color="#b5ceff" />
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
        <pointLight position={[-2.4, 2.4, -1.4]} intensity={4.5} color="#43f5d9" />
        <pointLight position={[2.4, 2.2, -1.4]} intensity={5.5} color="#a6caff" />

        <Grid
          position={[0, -0.05, 0]}
          args={[16, 16]}
          cellSize={0.5}
          cellThickness={0.5}
          cellColor="#29444c"
          sectionSize={2}
          sectionThickness={1}
          sectionColor="#35565e"
          fadeDistance={8}
          fadeStrength={2}
        />

        <StudioStage choreo={choreo} currentTimeRef={currentTimeRef} />
        {quality.contact && <ContactShadows position={[0, 0.003, 0]} opacity={.8} resolution={256} scale={4.4} blur={1.7} far={1.1} />}

        <Robot
          readout={testing ? readout : undefined}
          choreo={choreo} currentTimeRef={currentTimeRef} mirror={mirror}
          showSkeleton={showSkeleton} liveScore={liveScore} isPracticing={isPracticing}
          skin={skin}
        />
        <CameraRig preset={cameraPreset} />
      </Canvas>
      {testing && <pre key={choreo.meta.id} ref={readout}
        className="pointer-events-none absolute top-12 left-2 max-w-52 rounded-lg bg-black/70 p-2 text-[11px] leading-4 whitespace-pre-wrap text-white">
        Robot · Waiting for beats
      </pre>}
    </div>
  );
});

export type { LimbGroup };
