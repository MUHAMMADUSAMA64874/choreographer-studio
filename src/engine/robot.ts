import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';
import { JOINT_NAMES, JOINT_PARENTS, REST_OFFSETS, TOE_TIP, type JointName } from './joints';

export type Skin = { body: string; joints: string; glow: string };
export type Robot = {
  root: THREE.Group;
  bones: Record<JointName, THREE.Object3D>;
  toeTips: [left: THREE.Object3D, right: THREE.Object3D];
  /** The parts that light up on each beat. */
  glow: THREE.MeshStandardMaterial;
};

/** Studio's own dancer, built from simple shapes in the T-pose of REST_OFFSETS. */
export function buildRobot(skin: Skin): Robot {
  const shell = new THREE.MeshPhysicalMaterial({ color: skin.body, roughness: .3, metalness: .12, clearcoat: .7, clearcoatRoughness: .25 });
  const dark = new THREE.MeshStandardMaterial({ color: skin.joints, roughness: .42, metalness: .65 });
  const glass = new THREE.MeshPhysicalMaterial({ color: '#05080b', roughness: .08, metalness: .3, clearcoat: 1 });
  const glow = new THREE.MeshStandardMaterial({ color: skin.glow, emissive: skin.glow, emissiveIntensity: .6, roughness: .4 });

  const bones = Object.fromEntries(JOINT_NAMES.map(name => [name, new THREE.Bone()])) as unknown as Robot['bones'];
  for (const name of JOINT_NAMES) {
    bones[name].name = name;
    bones[name].position.set(...REST_OFFSETS[name]);
    const parent = JOINT_PARENTS[name];
    if (parent) bones[parent].add(bones[name]);
  }

  function put(joint: JointName, shape: THREE.BufferGeometry, material: THREE.Material, x = 0, y = 0, z = 0) {
    const mesh = new THREE.Mesh(shape, material);
    mesh.position.set(x, y, z);
    mesh.castShadow = mesh.receiveShadow = true;
    bones[joint].add(mesh);
    return mesh;
  }
  const ball = (r: number) => new THREE.SphereGeometry(r, 28, 20);
  const box = (x: number, y: number, z: number, r: number) => new RoundedBoxGeometry(x, y, z, 5, r);
  /** A turned shape from [distance along the bone, radius] pairs, drawn downwards from the joint. */
  const turned = (profile: [number, number][]) => {
    const curve = new THREE.SplineCurve(profile.map(([along, r]) => new THREE.Vector2(r, -along)));
    return new THREE.LatheGeometry([new THREE.Vector2(0, -profile[0][0]), ...curve.getPoints(22), new THREE.Vector2(0, -profile.at(-1)![0])].reverse(), 32);
  };

  // Torso
  put('hips', box(.25, .125, .175, .055), shell, 0, -.02, 0);
  put('hips', box(.13, .10, .165, .045), dark, 0, -.075, 0);
  put('hips', turned([[0, .088], [.05, .080], [.10, .084]]), dark, 0, .125, 0).scale.z = .8;
  put('spine', turned([[0, .100], [.05, .104], [.10, .092]]), shell, 0, .075, 0).scale.z = .78;
  put('chest', turned([[0, .102], [.05, .088], [.10, .094]]), dark, 0, .05, 0).scale.z = .8;
  const ribs = put('upperChest', turned([[0, .06], [.025, .135], [.085, .168], [.16, .150], [.225, .098], [.24, .07]]), shell, 0, .15, .004);
  ribs.scale.z = .66;
  put('upperChest', new THREE.TorusGeometry(.03, .0065, 12, 40), glow, 0, .065, .110).rotation.x = -.10;
  put('upperChest', new THREE.CircleGeometry(.024, 32), glass, 0, .065, .1105).rotation.x = -.10;

  // Head
  put('neck', new THREE.CylinderGeometry(.036, .046, .12, 24), dark, 0, .025, 0);
  put('head', ball(.108), shell, 0, .085, 0).scale.set(.90, 1.14, 1);
  const visor = put('head', new THREE.SphereGeometry(.1095, 40, 24, Math.PI * .16, Math.PI * .68, Math.PI * .33, Math.PI * .29), glass, 0, .085, .0015);
  visor.scale.set(.90, 1.14, 1);
  for (const side of [1, -1]) {
    put('head', new THREE.CapsuleGeometry(.0085, .017, 6, 14), glow, side * .036, .094, .1035).rotation.set(-.08, side * .36, 0);
    const ear = put('head', new THREE.CylinderGeometry(.027, .031, .018, 28), dark, side * .100, .085, 0);
    ear.rotation.z = Math.PI / 2;
    put('head', new THREE.TorusGeometry(.017, .004, 10, 28), glow, side * .1105, .085, 0).rotation.y = Math.PI / 2;
  }

  for (const [side, sign] of [['left', 1], ['right', -1]] as const) {
    const j = (part: string) => (side + part) as JointName;
    /** Arms point along X, so a shape drawn downwards is turned outwards. */
    const limb = (joint: JointName, profile: [number, number][]) => { put(joint, turned(profile), shell).rotation.z = sign * Math.PI / 2; };

    put(j('UpperArm'), ball(.060), dark);
    put(j('UpperArm'), new THREE.SphereGeometry(.069, 30, 14, 0, Math.PI * 2, 0, Math.PI * .5), shell, 0, .004, 0).rotation.z = -sign * .5;
    limb(j('UpperArm'), [[.055, .034], [.08, .047], [.14, .049], [.21, .041], [.235, .030]]);
    put(j('LowerArm'), ball(.038), dark);
    const elbow = put(j('LowerArm'), new THREE.TorusGeometry(.0385, .0045, 10, 32), glow);
    elbow.rotation.x = Math.PI / 2;
    limb(j('LowerArm'), [[.028, .030], [.06, .044], [.11, .045], [.18, .034], [.222, .027]]);
    put(j('Hand'), ball(.026), dark);
    put(j('Hand'), box(.080, .030, .074, .0145), shell, sign * .052, 0, .002);
    [-.026, -.009, .009, .026].forEach((z, i) => {
      const finger = put(j('Hand'), new THREE.CapsuleGeometry(.0085, [.036, .046, .043, .031][i], 6, 12), dark, sign * [.112, .118, .116, .108][i], -.005, -z);
      finger.rotation.z = sign * (Math.PI / 2 - .16);
    });
    const thumb = put(j('Hand'), new THREE.CapsuleGeometry(.0095, .032, 6, 12), dark, sign * .050, -.004, .049);
    thumb.rotation.set(Math.PI / 2, 0, -sign * .75);

    put(j('UpperLeg'), ball(.070), dark, 0, 0, 0);
    put(j('UpperLeg'), turned([[.03, .056], [.07, .079], [.16, .080], [.30, .060], [.385, .045]]), shell);
    put(j('LowerLeg'), ball(.050), dark);
    put(j('LowerLeg'), new THREE.SphereGeometry(.042, 24, 14), shell, 0, 0, .023).scale.set(.95, 1.15, .72);
    put(j('LowerLeg'), turned([[.045, .042], [.10, .059], [.17, .058], [.30, .040], [.395, .033]]), shell, 0, 0, -.004).rotation.x = -.045;
    put(j('Foot'), ball(.036), dark);
    put(j('Foot'), new THREE.TorusGeometry(.037, .0045, 10, 32), glow, 0, .022, 0).rotation.x = Math.PI / 2;
    put(j('Foot'), box(.086, .066, .185, .030), shell, 0, -.053, .020);
    put(j('Foot'), box(.090, .020, .190, .009), dark, 0, -.093, .020);
    put(j('Toes'), box(.088, .046, .105, .022), shell, 0, .014, .040);
    put(j('Toes'), box(.092, .020, .110, .009), dark, 0, -.008, .040);
  }

  const toeTips = (['leftToes', 'rightToes'] as const).map(name => {
    const tip = new THREE.Object3D();
    tip.position.z = TOE_TIP;
    bones[name].add(tip);
    return tip;
  }) as Robot['toeTips'];
  const root = new THREE.Group();
  root.add(bones.hips);
  return { root, bones, toeTips, glow };
}

export function disposeRobot({ root }: Robot) {
  root.traverse(node => {
    if (!(node instanceof THREE.Mesh)) return;
    node.geometry.dispose();
    (node.material as THREE.Material).dispose();
  });
}
