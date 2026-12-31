import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';
import { mergeGeometries, mergeVertices } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { JOINT_NAMES, JOINT_PARENTS, REST_OFFSETS, TOE_TIP, type JointName } from './joints';

export type Skin = { body: string; joints: string; trim: string; glow: string };
export type Robot = {
  root: THREE.Group;
  bones: Record<JointName, THREE.Object3D>;
  toeTips: [left: THREE.Object3D, right: THREE.Object3D];
  /** The parts that light up on each beat. */
  glow: THREE.MeshStandardMaterial;
};

/** Studio's own dancer, built from simple shapes in the T-pose of REST_OFFSETS. */
export function buildRobot(skin: Skin): Robot {
  const shell = new THREE.MeshStandardMaterial({ color: skin.body, roughness: .3, metalness: .08 });
  const trim = new THREE.MeshStandardMaterial({ color: skin.trim, roughness: .32, metalness: .1 });
  const dark = new THREE.MeshStandardMaterial({ color: skin.joints, roughness: .55, metalness: .35 });
  const steel = new THREE.MeshStandardMaterial({ color: '#8d929a', roughness: .28, metalness: .95 });
  const brass = new THREE.MeshStandardMaterial({ color: '#d9a033', roughness: .25, metalness: .9 });
  const glass = new THREE.MeshStandardMaterial({ color: '#05080b', roughness: .06, metalness: .5 });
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
  const ball = (r: number) => new THREE.SphereGeometry(r, r > .06 ? 26 : 14, r > .06 ? 18 : 10);
  const box = (x: number, y: number, z: number, r: number) => new RoundedBoxGeometry(x, y, z, 2, r);
  /** A turned shape from [distance along the bone, radius] pairs, drawn downwards from the joint. */
  const turned = (profile: [number, number][]) => {
    const curve = new THREE.SplineCurve(profile.map(([along, r]) => new THREE.Vector2(r, -along)));
    return new THREE.LatheGeometry([new THREE.Vector2(0, -profile[0][0]), ...curve.getPoints(profile.length > 3 ? 13 : 5), new THREE.Vector2(0, -profile.at(-1)![0])].reverse(), 26);
  };

  const ring = (r: number, tube: number) => new THREE.TorusGeometry(r, tube, 6, 28);
  const rod = (r: number, length: number) => new THREE.CylinderGeometry(r, r, length, 10);
  /** A flat screw head facing the audience. */
  const screw = (joint: JointName, x: number, y: number, z: number) => {
    put(joint, new THREE.CylinderGeometry(.0055, .0055, .004, 6), steel, x, y, z).rotation.x = Math.PI / 2;
  };

  // Pelvis: a cradle with side plates and a belt.
  put('hips', box(.235, .105, .165, .05), shell, 0, -.015, 0);
  put('hips', box(.125, .11, .150, .045), dark, 0, -.075, 0);
  put('hips', box(.090, .055, .012, .005), trim, 0, -.012, .082);
  put('hips', turned([[0, .100], [.014, .106], [.030, .100]]), trim, 0, .058, 0).scale.z = .78;
  for (const side of [1, -1]) {
    put('hips', new THREE.CylinderGeometry(.043, .049, .016, 32), steel, side * .121, -.03, 0).rotation.z = Math.PI / 2;
    put('hips', new THREE.CylinderGeometry(.027, .027, .022, 6), trim, side * .121, -.03, 0).rotation.z = Math.PI / 2;
    screw('hips', side * .036, -.012, .089);
  }

  // Waist: stacked discs on a steel spine, so bends and twists show.
  put('hips', rod(.022, .12), steel, 0, .11, -.055);
  [[.074, .080], [.098, .076], [.122, .079]].forEach(([y, radius]) => { put('hips', turned([[0, radius - .008], [.009, radius], [.018, radius - .008]]), dark, 0, y + .009, 0).scale.z = .78; });
  put('spine', turned([[0, .088], [.030, .099], [.070, .100], [.100, .086]]), shell, 0, .072, .002).scale.z = .77;
  put('chest', rod(.024, .16), steel, 0, -.01, 0);
  [-.058, -.036, -.014, .008, .030, .052].forEach((y, i) => { const radius = .079 + .002 * Math.abs(i - 2); put('chest', turned([[0, radius - .008], [.009, radius], [.018, radius - .008]]), dark, 0, y, 0).scale.z = .8; });

  // Chest: a hard shell split by a dark centre line, a collar, and the beat light in the middle.
  put('upperChest', turned([[0, .06], [.028, .128], [.085, .164], [.150, .150], [.198, .118], [.206, .100]]), shell, 0, .150, .002).scale.z = .66;
  put('upperChest', turned([[0, .110], [.020, .104], [.045, .080]]), dark, 0, -.045, 0).scale.z = .7;
  for (const side of [1, -1]) {
    const rib = put('upperChest', box(.052, .011, .026, .004), trim, side * .074, -.022, .076);
    rib.rotation.set(0, side * .62, side * .16);
    const vent = put('upperChest', box(.040, .008, .024, .003), steel, side * .066, -.040, .068);
    vent.rotation.set(0, side * .62, side * .16);
    put('upperChest', rod(.012, .11), steel, side * .065, .142, .004).rotation.z = Math.PI / 2 - side * .22;
  }
  put('upperChest', box(.030, .150, .030, .008), dark, 0, .045, .095);
  put('upperChest', new THREE.CylinderGeometry(.031, .034, .014, 40), steel, 0, .070, .108).rotation.x = Math.PI / 2;
  put('upperChest', ring(.021, .0055), glow, 0, .070, .116);
  put('upperChest', new THREE.CircleGeometry(.017, 32), glass, 0, .070, .1165);
  put('upperChest', turned([[0, .050], [.012, .062], [.030, .074]]), trim, 0, .158, 0).scale.z = .85;

  // Head: helmet with a crest, jaw, cheek seams and ear cups.
  put('neck', new THREE.CylinderGeometry(.038, .050, .12, 28), dark, 0, .025, 0);
  for (const y of [-.005, .015, .035, .055]) put('neck', ring(.046 - .10 * (y + .005), .0045), steel, 0, y, 0).rotation.x = Math.PI / 2;
  put('head', ball(.105), shell, 0, .090, -.003).scale.set(.88, 1.12, 1);
  const visor = put('head', new THREE.SphereGeometry(.1075, 48, 24, Math.PI * .15, Math.PI * .70, Math.PI * .335, Math.PI * .27), glass, 0, .090, .0005);
  visor.scale.set(.89, 1.12, 1);
  const brow = put('head', new THREE.TorusGeometry(.0965, .0048, 10, 40, Math.PI * .74), trim, 0, .148, .002);
  brow.rotation.set(Math.PI / 2, 0, Math.PI * .13);
  brow.scale.set(.86, 1, 1);
  put('head', box(.078, .036, .060, .015), shell, 0, .006, .046);
  put('head', box(.040, .007, .010, .003), dark, 0, .008, .076);
  const crest = put('head', new THREE.TorusGeometry(.107, .009, 10, 40, Math.PI * .5).rotateZ(Math.PI * .36), trim, 0, .094, -.004);
  crest.rotation.y = -Math.PI / 2;
  crest.scale.y = 1.08;
  for (const side of [1, -1]) {
    put('head', new THREE.CapsuleGeometry(.0078, .020, 6, 14), glow, side * .035, .098, .1020).rotation.set(-.06, side * .36, 0);
    put('head', new THREE.CylinderGeometry(.030, .034, .016, 32), dark, side * .092, .088, 0).rotation.z = Math.PI / 2;
    put('head', new THREE.CylinderGeometry(.021, .024, .014, 32), steel, side * .102, .088, 0).rotation.z = Math.PI / 2;
    put('head', ring(.015, .0036), glow, side * .1095, .088, 0).rotation.y = Math.PI / 2;
  }

  for (const [side, sign] of [['left', 1], ['right', -1]] as const) {
    const j = (part: string) => (side + part) as JointName;
    /** Arms point along X, so a shape drawn downwards is turned outwards. */
    const along = (joint: JointName, shape: THREE.BufferGeometry, material: THREE.Material, x = 0, y = 0, z = 0) => {
      const mesh = put(joint, shape, material, sign * x, y, z);
      mesh.rotation.z = sign * Math.PI / 2;
      return mesh;
    };

    // Shoulder and upper arm
    put(j('UpperArm'), ball(.052), dark);
    const cap = put(j('UpperArm'), new THREE.SphereGeometry(.068, 36, 16, 0, Math.PI * 2, 0, Math.PI * .47), shell, sign * .004, .004, 0);
    cap.rotation.z = -sign * .62;
    const hem = put(j('UpperArm'), ring(.0665, .0048), trim, sign * .008, .010, 0);
    hem.rotation.set(Math.PI / 2, sign * .62, 0);
    along(j('UpperArm'), rod(.021, .23), steel, .125);
    along(j('UpperArm'), turned([[.060, .034], [.078, .043], [.130, .046], [.185, .039], [.200, .031]]), shell);
    along(j('UpperArm'), turned([[.098, .044], [.106, .0475], [.118, .0475], [.126, .045]]), trim);
    along(j('UpperArm'), ring(.030, .0045), dark, .212).rotation.set(0, Math.PI / 2, 0);

    // Elbow hinge and forearm with a piston
    put(j('LowerArm'), new THREE.CylinderGeometry(.030, .030, .062, 28), dark);
    for (const y of [.032, -.032]) put(j('LowerArm'), new THREE.CylinderGeometry(.022, .022, .006, 6), steel, 0, y, 0);
    put(j('LowerArm'), ring(.0305, .004), glow).rotation.x = Math.PI / 2;
    along(j('LowerArm'), rod(.019, .22), steel, .115);
    along(j('LowerArm'), turned([[.036, .029], [.060, .042], [.105, .043], [.165, .034], [.196, .029]]), shell);
    along(j('LowerArm'), rod(.0055, .125), steel, .105, -.040, 0);
    along(j('LowerArm'), rod(.009, .060), dark, .090, -.040, 0);
    put(j('LowerArm'), box(.074, .010, .034, .004), trim, sign * .108, .041, 0).rotation.z = -sign * .06;
    along(j('LowerArm'), turned([[.200, .030], [.208, .034], [.220, .034], [.228, .029]]), trim);

    // Hand: palm, back plate and two-part fingers
    put(j('Hand'), ball(.022), steel);
    put(j('Hand'), box(.074, .024, .068, .010), dark, sign * .050, -.002, .002);
    put(j('Hand'), box(.060, .012, .062, .005), shell, sign * .048, .013, .002);
    [-.026, -.009, .009, .026].forEach((z, i) => {
      const length = [.030, .037, .034, .025][i];
      put(j('Hand'), ball(.0085), steel, sign * .088, .002, -z);
      const near = put(j('Hand'), new THREE.CapsuleGeometry(.0078, length * .5, 3, 8), shell, sign * (.093 + length * .35), 0, -z);
      near.rotation.z = sign * (Math.PI / 2 - .10);
      const far = put(j('Hand'), new THREE.CapsuleGeometry(.0068, length * .6, 3, 8), dark, sign * (.101 + length * 1.05), -.006, -z);
      far.rotation.z = sign * (Math.PI / 2 - .26);
    });
    const thumb = put(j('Hand'), new THREE.CapsuleGeometry(.009, .018, 3, 8), shell, sign * .046, -.004, .043);
    thumb.rotation.set(Math.PI / 2, 0, -sign * .75);
    const tip = put(j('Hand'), new THREE.CapsuleGeometry(.0075, .016, 3, 8), dark, sign * .064, -.007, .062);
    tip.rotation.set(Math.PI / 2, 0, -sign * .75);

    // Thigh: a shell split by a dark side channel
    put(j('UpperLeg'), ball(.062), dark);
    put(j('UpperLeg'), rod(.026, .36), steel, 0, -.20, 0);
    put(j('UpperLeg'), turned([[.035, .056], [.070, .076], [.160, .077], [.285, .058], [.345, .046]]), shell);
    put(j('UpperLeg'), box(.012, .200, .040, .005), dark, sign * .0735, -.165, 0).rotation.z = sign * -.05;
    put(j('UpperLeg'), box(.010, .150, .014, .004), trim, sign * .0785, -.165, 0).rotation.z = sign * -.05;
    put(j('UpperLeg'), turned([[.300, .058], [.310, .0605], [.326, .0585], [.336, .053]]), trim);
    screw(j('UpperLeg'), sign * .026, -.085, .073);
    screw(j('UpperLeg'), -sign * .026, -.085, .073);

    // Knee: hinge with a cap that stays in front
    put(j('LowerLeg'), new THREE.CylinderGeometry(.040, .040, .086, 30), dark).rotation.z = Math.PI / 2;
    for (const x of [.045, -.045]) put(j('LowerLeg'), new THREE.CylinderGeometry(.027, .027, .007, 6), steel, x, 0, 0).rotation.z = Math.PI / 2;
    put(j('LowerLeg'), new THREE.SphereGeometry(.041, 28, 16), shell, 0, .002, .024).scale.set(.95, 1.18, .66);
    put(j('LowerLeg'), box(.030, .010, .008, .003), trim, 0, .004, .0505);

    // Shin and calf
    put(j('LowerLeg'), rod(.022, .36), steel, 0, -.21, 0);
    put(j('LowerLeg'), turned([[.055, .042], [.100, .057], [.170, .056], [.290, .040], [.350, .034]]), shell, 0, 0, -.006).rotation.x = -.04;
    put(j('LowerLeg'), box(.032, .160, .016, .007), trim, 0, -.185, .0515).rotation.x = .06;
    for (const x of [.030, -.030]) {
      put(j('LowerLeg'), rod(.0055, .15), steel, x, -.315, -.034);
      put(j('LowerLeg'), rod(.0095, .075), dark, x, -.275, -.034);
    }

    // Ankle bells, two rows, as a dancer ties them
    put(j('Foot'), ball(.034), dark);
    for (const [row, y] of [.040, .058].entries()) {
      put(j('Foot'), ring(.0385, .005), trim, 0, y, 0).rotation.x = Math.PI / 2;
      for (let i = 0; i < 12; i++) {
        const a = (i + row / 2) * Math.PI / 6;
        put(j('Foot'), new THREE.SphereGeometry(.0088, 7, 5), brass, Math.sin(a) * .046, y - .004, Math.cos(a) * .046);
      }
    }
    // Shoe
    put(j('Foot'), box(.082, .058, .175, .026), shell, 0, -.052, .022);
    put(j('Foot'), box(.066, .030, .060, .012), dark, 0, -.022, .000);
    for (const z of [.040, .062, .084]) put(j('Foot'), box(.060, .006, .009, .0025), trim, 0, -.0225 - (z - .04) * .05, z);
    put(j('Foot'), box(.084, .026, .040, .010), trim, 0, -.066, -.052);
    put(j('Foot'), box(.090, .018, .190, .008), dark, 0, -.094, .020);
    put(j('Toes'), box(.084, .040, .100, .019), shell, 0, .014, .038);
    put(j('Toes'), box(.092, .018, .110, .008), dark, 0, -.009, .040);
  }

  // One mesh per joint and material keeps the detail cheap to draw.
  for (const name of JOINT_NAMES) {
    const meshes = bones[name].children.filter(node => node instanceof THREE.Mesh);
    for (const material of new Set(meshes.map(mesh => mesh.material as THREE.Material))) {
      const same = meshes.filter(mesh => mesh.material === material);
      const shapes = same.map(mesh => {
        mesh.updateMatrix();
        const flat = mesh.geometry.index ? mesh.geometry.toNonIndexed() : mesh.geometry.clone();
        mesh.geometry.dispose();
        return flat.applyMatrix4(mesh.matrix);
      });
      const merged = new THREE.Mesh(mergeVertices(mergeGeometries(shapes)), material);
      merged.receiveShadow = true;
      merged.castShadow = material === shell || material === dark; // the rest lies inside their shadow
      shapes.forEach(shape => shape.dispose());
      bones[name].remove(...same);
      bones[name].add(merged);
    }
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
