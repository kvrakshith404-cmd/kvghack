import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

// Pre-allocated scratch objects for zero-GC animation ticks
const _vec3A = new THREE.Vector3();
const _vec3B = new THREE.Vector3();
const _targetCamPos = new THREE.Vector3();
const _targetLookAt = new THREE.Vector3();
const _mat4 = new THREE.Matrix4();
const _quat = new THREE.Quaternion();
const _scale = new THREE.Vector3();

const TYPE_STYLES = {
  core: { primary: 0x6366f1, metal: 0xc7d2fe, accent: 0x818cf8, badgeHex: '#6366f1' },
  method: { primary: 0x0ea5e9, metal: 0xbae6fd, accent: 0x38bdf8, badgeHex: '#0ea5e9' },
  evidence: { primary: 0x10b981, metal: 0xa7f3d0, accent: 0x34d399, badgeHex: '#10b981' },
  gap: { primary: 0xf59e0b, metal: 0xfde68a, accent: 0xfbbf24, badgeHex: '#f59e0b' },
  application: { primary: 0x8b5cf6, metal: 0xddd6fe, accent: 0xa78bfa, badgeHex: '#8b5cf6' },
};

const VERB_BADGES = {
  READ: '#0ea5e9',
  BUILD: '#6366f1',
  COMPUTE: '#f59e0b',
  REMOVE: '#ef4444',
  OUTPUT: '#10b981',
  CONCEPT: '#8b5cf6',
};

function toVec3Coords(pos) {
  if (Array.isArray(pos)) {
    return {
      x: Number(pos[0]) || 0,
      y: Number(pos[1]) || 0,
      z: Number(pos[2]) || 0,
    };
  }
  return {
    x: Number(pos?.x) || 0,
    y: Number(pos?.y) || 0,
    z: Number(pos?.z) || 0,
  };
}

function createNodeLabelSprite(node, totalNodes, isDark) {
  const step = Number(node.stepOrder) || 0;
  const verb = String(node.operationVerb || '').toUpperCase();
  const isFirst = step === 1;
  const isLast = step > 1 && step === totalNodes;
  const prefix = step > 0 ? `#${step}` : '';
  const suffix = verb || (isFirst ? 'START' : isLast ? 'FINAL' : '');
  const rawLabel = String(node.label || 'Step');
  const displayLabel = rawLabel.length > 24 ? `${rawLabel.slice(0, 22)}…` : rawLabel;

  const canvas = document.createElement('canvas');
  canvas.width = 560;
  canvas.height = 114;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const palette = TYPE_STYLES[node.type] || TYPE_STYLES.core;
  const borderColor = VERB_BADGES[verb] || (isFirst ? '#10b981' : isLast ? '#a855f7' : palette.badgeHex);

  ctx.fillStyle = isDark ? 'rgba(15, 23, 42, 0.92)' : 'rgba(255, 255, 255, 0.95)';
  ctx.strokeStyle = borderColor;
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.roundRect(14, 16, 532, 80, 22);
  ctx.fill();
  ctx.stroke();

  let textStartX = 34;
  if (prefix) {
    const badgeText = suffix ? `${prefix} · ${suffix}` : prefix;
    ctx.font = 'bold 21px Inter, system-ui, sans-serif';
    const badgeW = ctx.measureText(badgeText).width + 24;
    ctx.fillStyle = borderColor;
    ctx.beginPath();
    ctx.roundRect(26, 31, badgeW, 50, 14);
    ctx.fill();

    ctx.fillStyle = '#ffffff';
    ctx.textBaseline = 'middle';
    ctx.fillText(badgeText, 38, 56);
    textStartX = 26 + badgeW + 14;
  }

  ctx.fillStyle = isDark ? '#f8fafc' : '#0f172a';
  ctx.font = '600 23px Inter, system-ui, sans-serif';
  ctx.textBaseline = 'middle';
  ctx.fillText(displayLabel, textStartX, 56, 526 - textStartX);

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.minFilter = THREE.LinearFilter;
  const mat = new THREE.SpriteMaterial({
    map: texture,
    transparent: true,
    depthTest: false,
    depthWrite: false,
  });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(2.72, 0.56, 1);
  sprite.position.set(0, 1.08, 0);
  sprite.renderOrder = 10;
  return { sprite, texture, mat };
}

function detectSoftwareWebGL() {
  try {
    const probeCanvas = document.createElement('canvas');
    const gl = probeCanvas.getContext('webgl2') || probeCanvas.getContext('webgl');
    if (!gl) return true;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const gpu = String(gl.getParameter(param) || '');
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
  } catch {
    return true;
  }
}

function createStageGridTexture(isDark) {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 512;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, 512, 512);

  const cx = 256;
  const cy = 256;

  const grad = ctx.createRadialGradient(cx, cy, 12, cx, cy, 248);
  if (isDark) {
    grad.addColorStop(0, 'rgba(30, 41, 66, 0.72)');
    grad.addColorStop(0.7, 'rgba(15, 23, 42, 0.35)');
    grad.addColorStop(1, 'rgba(9, 14, 26, 0)');
  } else {
    grad.addColorStop(0, 'rgba(226, 232, 240, 0.85)');
    grad.addColorStop(0.7, 'rgba(241, 245, 249, 0.4)');
    grad.addColorStop(1, 'rgba(248, 250, 252, 0)');
  }
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(cx, cy, 248, 0, Math.PI * 2);
  ctx.fill();

  ctx.strokeStyle = isDark ? 'rgba(148, 163, 184, 0.16)' : 'rgba(100, 116, 139, 0.18)';
  ctx.lineWidth = 1.25;
  [64, 128, 192, 240].forEach((r) => {
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.stroke();
  });

  ctx.strokeStyle = isDark ? 'rgba(148, 163, 184, 0.12)' : 'rgba(100, 116, 139, 0.14)';
  ctx.beginPath();
  ctx.moveTo(16, cy);
  ctx.lineTo(496, cy);
  ctx.moveTo(cx, 16);
  ctx.lineTo(cx, 496);
  ctx.stroke();

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

function createContactShadowTexture() {
  const canvas = document.createElement('canvas');
  canvas.width = 128;
  canvas.height = 128;
  const ctx = canvas.getContext('2d');
  const grad = ctx.createRadialGradient(64, 64, 6, 64, 64, 60);
  grad.addColorStop(0, 'rgba(2, 6, 23, 0.55)');
  grad.addColorStop(0.55, 'rgba(2, 6, 23, 0.2)');
  grad.addColorStop(1, 'rgba(2, 6, 23, 0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 128, 128);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createHexBevelGeometry(radius, depth) {
  const shape = new THREE.Shape();
  for (let i = 0; i < 6; i++) {
    const angle = (i / 6) * Math.PI * 2;
    const x = Math.cos(angle) * radius;
    const y = Math.sin(angle) * radius;
    if (i === 0) shape.moveTo(x, y);
    else shape.lineTo(x, y);
  }
  shape.closePath();
  const geo = new THREE.ExtrudeGeometry(shape, {
    depth,
    bevelEnabled: true,
    bevelSegments: 2,
    steps: 1,
    bevelSize: 0.04,
    bevelThickness: 0.04,
  });
  geo.center();
  geo.rotateX(Math.PI / 2);
  return geo;
}

function createTurnedCollarGeometry() {
  const pts = [
    new THREE.Vector2(0.28, -0.09),
    new THREE.Vector2(0.46, -0.06),
    new THREE.Vector2(0.5, 0.0),
    new THREE.Vector2(0.44, 0.06),
    new THREE.Vector2(0.28, 0.09),
  ];
  return new THREE.LatheGeometry(pts, 24);
}

/**
 * Builds a composite procedural 3D execution station with a Data-Structure Memory Stack
 * whose blocks visibly animate READ / BUILD / COMPUTE / REMOVE / OUTPUT operations.
 */
function buildConceptAssembly(node, totalNodes, sharedGeos, shadowTex, isSoftwareGl, isDark) {
  const palette = TYPE_STYLES[node.type] || TYPE_STYLES.core;
  const verb = String(node.operationVerb || 'CONCEPT').toUpperCase();
  const coords = toVec3Coords(node.position3d);
  const group = new THREE.Group();
  group.userData = {
    nodeId: node.id,
    type: node.type,
    stepOrder: Number(node.stepOrder) || 1,
    operationVerb: verb,
  };

  // Part 1: Primary beveled hexagonal chassis
  const chassisMat = new THREE.MeshStandardMaterial({
    color: palette.primary,
    roughness: 0.62,
    metalness: 0.14,
    transparent: true,
    opacity: 1,
  });
  const chassis = new THREE.Mesh(sharedGeos.hexChassis, chassisMat);
  chassis.castShadow = !isSoftwareGl;
  chassis.receiveShadow = true;
  group.add(chassis);

  // Part 2: Turned metallic equatorial collar
  const collarMat = new THREE.MeshStandardMaterial({
    color: palette.metal,
    roughness: 0.22,
    metalness: 0.86,
    transparent: true,
    opacity: 1,
  });
  const collar = new THREE.Mesh(sharedGeos.collar, collarMat);
  collar.castShadow = !isSoftwareGl;
  group.add(collar);

  // Part 3: Inner faceted crystal / prism core
  const crystalMat = new THREE.MeshPhysicalMaterial({
    color: palette.accent,
    roughness: 0.12,
    metalness: 0.08,
    clearcoat: 1.0,
    clearcoatRoughness: 0.08,
    emissive: palette.primary,
    emissiveIntensity: 0.22,
    transparent: true,
    opacity: 1,
  });
  const crystal = new THREE.Mesh(
    node.type === 'gap' || verb === 'REMOVE' ? sharedGeos.octaCore : sharedGeos.icosaCore,
    crystalMat
  );
  crystal.position.y = 0.28;
  crystal.castShadow = !isSoftwareGl;
  group.add(crystal);

  // Part 4: Tilted orbital ring
  const ringMat = new THREE.MeshStandardMaterial({
    color: palette.metal,
    roughness: 0.28,
    metalness: 0.8,
    transparent: true,
    opacity: 1,
  });
  const ring = new THREE.Mesh(sharedGeos.orbitRing, ringMat);
  ring.position.y = 0.28;
  ring.rotation.x = Math.PI / 3;
  ring.rotation.y = (coords.x + coords.z) * 0.2;
  group.add(ring);

  // Part 5: Dual precision anchor pins
  const pinMat = new THREE.MeshStandardMaterial({
    color: 0xe2e8f0,
    roughness: 0.3,
    metalness: 0.9,
    transparent: true,
    opacity: 1,
  });
  const pinTop = new THREE.Mesh(sharedGeos.pin, pinMat);
  pinTop.position.y = 0.62;
  group.add(pinTop);

  const pinBot = new THREE.Mesh(sharedGeos.pin, pinMat);
  pinBot.position.y = -0.18;
  group.add(pinBot);

  // Part 6: 3D Data-Structure Memory Tray + 4 animated memory blocks beside station
  const trayGroup = new THREE.Group();
  trayGroup.position.set(0.58, -0.08, 0.12);
  const trayMat = new THREE.MeshStandardMaterial({
    color: 0x334155,
    roughness: 0.4,
    metalness: 0.72,
    transparent: true,
    opacity: 1,
  });
  const trayMesh = new THREE.Mesh(sharedGeos.dsTray, trayMat);
  trayMesh.position.y = -0.07;
  trayGroup.add(trayMesh);

  const cellColor =
    verb === 'REMOVE'
      ? 0xf87171
      : verb === 'COMPUTE'
        ? 0xfbbf24
        : verb === 'OUTPUT'
          ? 0x34d399
          : 0x38bdf8;
  const dsBlocks = [];
  const dsBlockMats = [];
  for (let i = 0; i < 4; i++) {
    const cellMat = new THREE.MeshStandardMaterial({
      color: cellColor,
      emissive: cellColor,
      emissiveIntensity: 0.18,
      roughness: 0.28,
      metalness: 0.35,
      transparent: true,
      opacity: 1,
    });
    const cell = new THREE.Mesh(sharedGeos.dsCell, cellMat);
    cell.position.set(0, i * 0.11, 0);
    trayGroup.add(cell);
    dsBlocks.push(cell);
    dsBlockMats.push(cellMat);
  }
  group.add(trayGroup);

  // Floating readable 3D label badge (#1 · VERB · Topic)
  const { sprite: labelSprite, texture: labelTex, mat: labelMat } = createNodeLabelSprite(
    node,
    totalNodes,
    isDark
  );
  group.add(labelSprite);

  // Invisible hit proxy on raycaster layer 1
  const hitProxy = new THREE.Mesh(sharedGeos.hitSphere, sharedGeos.hitMaterial);
  hitProxy.position.y = 0.2;
  hitProxy.layers.set(1);
  hitProxy.userData = { nodeId: node.id };
  group.add(hitProxy);

  // Soft contact shadow directly underneath
  const shadowMat = new THREE.MeshBasicMaterial({
    map: shadowTex,
    transparent: true,
    opacity: 0.42,
    depthWrite: false,
  });
  const shadowPlane = new THREE.Mesh(sharedGeos.shadowQuad, shadowMat);
  shadowPlane.rotation.x = -Math.PI / 2;
  shadowPlane.position.y = -0.35;
  group.add(shadowPlane);

  group.userData.materials = {
    chassisMat,
    collarMat,
    crystalMat,
    ringMat,
    pinMat,
    trayMat,
    shadowMat,
    labelMat,
    dsBlockMats,
  };
  group.userData.textures = { labelTex };
  group.userData.ring = ring;
  group.userData.crystal = crystal;
  group.userData.dsBlocks = dsBlocks;
  group.userData.basePos = new THREE.Vector3(coords.x, coords.y, coords.z);
  group.userData.buildScaleCurrent = 1;

  return group;
}

export function mountKnowledgeGraph3D({
  hostEl,
  nodes,
  edges,
  selectedNodeId,
  activeFilter,
  theme,
  reducedMotion,
  onSelectNode,
  onStepChange,
  onFallbackTo2D,
}) {
  if (!hostEl) return null;

  let disposed = false;
  const isSoftwareGl = detectSoftwareWebGL();
  const isDark = theme === 'dark';

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({
      antialias: !isSoftwareGl,
      powerPreference: 'high-performance',
    });
  } catch (err) {
    console.warn('WebGL initialization failed; falling back to 2D SVG map:', err);
    if (typeof onFallbackTo2D === 'function') onFallbackTo2D();
    return null;
  }

  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.08;
  renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio || 1, 2));
  renderer.shadowMap.enabled = !isSoftwareGl;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  const width = hostEl.clientWidth || 720;
  const height = hostEl.clientHeight || 500;
  renderer.setSize(width, height);
  hostEl.innerHTML = '';
  hostEl.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const bgHex = isDark ? 0x090e1a : 0xeef2f7;
  scene.background = new THREE.Color(bgHex);
  scene.fog = new THREE.FogExp2(bgHex, 0.028);

  const camera = new THREE.PerspectiveCamera(46, width / height, 0.1, 120);
  camera.position.set(0.2, 4.8, 12.8);

  const pmremGenerator = new THREE.PMREMGenerator(renderer);
  const envTex = pmremGenerator.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environment = envTex;
  pmremGenerator.dispose();

  const hemiLight = new THREE.HemisphereLight(0x93c5fd, isDark ? 0x0f172a : 0x94a3b8, 0.72);
  scene.add(hemiLight);

  const keyLight = new THREE.DirectionalLight(0xfff1db, 1.85);
  keyLight.position.set(7, 11, 8);
  keyLight.castShadow = !isSoftwareGl;
  keyLight.shadow.mapSize.width = 1024;
  keyLight.shadow.mapSize.height = 1024;
  keyLight.shadow.camera.near = 1;
  keyLight.shadow.camera.far = 32;
  keyLight.shadow.camera.left = -10;
  keyLight.shadow.camera.right = 10;
  keyLight.shadow.camera.top = 10;
  keyLight.shadow.camera.bottom = -10;
  keyLight.shadow.bias = -0.0005;
  keyLight.shadow.normalBias = 0.02;
  scene.add(keyLight);

  const rimLight = new THREE.DirectionalLight(0x818cf8, 0.85);
  rimLight.position.set(-8, 4, -7);
  scene.add(rimLight);

  const stageTex = createStageGridTexture(isDark);
  stageTex.anisotropy = renderer.capabilities.getMaxAnisotropy();
  const stageGeo = new THREE.PlaneGeometry(24, 24);
  const stageMat = new THREE.MeshStandardMaterial({
    map: stageTex,
    transparent: true,
    roughness: 0.85,
    metalness: 0.05,
    depthWrite: false,
  });
  const stageMesh = new THREE.Mesh(stageGeo, stageMat);
  stageMesh.rotation.x = -Math.PI / 2;
  stageMesh.position.y = -3.1;
  stageMesh.receiveShadow = true;
  scene.add(stageMesh);

  const sharedGeos = {
    hexChassis: createHexBevelGeometry(0.38, 0.14),
    collar: createTurnedCollarGeometry(),
    icosaCore: new THREE.IcosahedronGeometry(0.24, 0),
    octaCore: new THREE.OctahedronGeometry(0.26, 0),
    orbitRing: new THREE.TorusGeometry(0.46, 0.024, 12, 36),
    pin: new THREE.CylinderGeometry(0.032, 0.032, 0.16, 10),
    dsTray: new THREE.BoxGeometry(0.36, 0.05, 0.36),
    dsCell: new THREE.BoxGeometry(0.26, 0.08, 0.26),
    hitSphere: new THREE.SphereGeometry(0.78, 12, 12),
    hitMaterial: new THREE.MeshBasicMaterial({ visible: false }),
    shadowQuad: new THREE.PlaneGeometry(1.3, 1.3),
    arrowCone: new THREE.ConeGeometry(0.11, 0.28, 12),
  };
  const shadowTex = createContactShadowTexture();

  const nodeMap = new Map();
  const hitProxies = [];

  const filteredNodes = nodes.filter(
    (n) => activeFilter === 'all' || n.type === activeFilter
  );
  const visibleIds = new Set(filteredNodes.map((n) => n.id));
  const orderedNodes = [...nodes].sort(
    (a, b) => (Number(a.stepOrder) || 0) - (Number(b.stepOrder) || 0)
  );
  const totalSteps = Math.max(1, orderedNodes.length);

  const hitLayer = new THREE.Layers();
  hitLayer.set(1);

  filteredNodes.forEach((node) => {
    const assembly = buildConceptAssembly(
      node,
      nodes.length,
      sharedGeos,
      shadowTex,
      isSoftwareGl,
      isDark
    );
    assembly.position.copy(assembly.userData.basePos);
    scene.add(assembly);
    nodeMap.set(node.id, assembly);
    assembly.traverse((child) => {
      if (child !== assembly && child.layers.test(hitLayer)) {
        hitProxies.push(child);
      }
    });
  });

  // Curved 3D edge tubes + directional arrowheads + InstancedMesh pulse particles
  const edgeGroup = new THREE.Group();
  scene.add(edgeGroup);
  const edgeCurves = [];
  const edgeGeos = [];
  const edgeMats = [];

  edges.forEach((edge) => {
    if (!visibleIds.has(edge.source) || !visibleIds.has(edge.target)) return;
    const srcNode = nodeMap.get(edge.source);
    const dstNode = nodeMap.get(edge.target);
    if (!srcNode || !dstNode) return;

    const p0 = srcNode.userData.basePos;
    const p2 = dstNode.userData.basePos;
    const mid = new THREE.Vector3().addVectors(p0, p2).multiplyScalar(0.5);
    mid.y += edge.isRoadmap ? 0.42 : 0.72;

    const curve = new THREE.QuadraticBezierCurve3(p0.clone(), mid, p2.clone());
    const tubeRadius = edge.isRoadmap ? 0.036 : 0.018;
    const tubeGeo = new THREE.TubeGeometry(curve, 24, tubeRadius, 8, false);
    const isHighlighted =
      edge.source === selectedNodeId || edge.target === selectedNodeId;
    const baseColor = edge.isRoadmap
      ? 0x38bdf8
      : isDark
        ? 0x475569
        : 0x94a3b8;
    const tubeMat = new THREE.MeshStandardMaterial({
      color: isHighlighted ? 0x818cf8 : baseColor,
      emissive: isHighlighted ? 0x4f46e5 : edge.isRoadmap ? 0x0284c7 : 0x000000,
      emissiveIntensity: isHighlighted ? 0.65 : edge.isRoadmap ? 0.28 : 0,
      roughness: 0.4,
      metalness: 0.45,
      transparent: true,
      opacity: isHighlighted ? 0.98 : edge.isRoadmap ? 0.88 : 0.48,
    });
    const tubeMesh = new THREE.Mesh(tubeGeo, tubeMat);
    edgeGroup.add(tubeMesh);
    edgeGeos.push(tubeGeo);
    edgeMats.push(tubeMat);

    const arrowPos = curve.getPoint(0.68);
    const arrowTangent = curve.getTangent(0.68).normalize();
    const arrowMat = new THREE.MeshStandardMaterial({
      color: edge.isRoadmap ? 0x38bdf8 : 0x818cf8,
      emissive: edge.isRoadmap ? 0x0284c7 : 0x312e81,
      emissiveIntensity: 0.35,
      roughness: 0.35,
      metalness: 0.5,
      transparent: true,
      opacity: 0.95,
    });
    const arrowMesh = new THREE.Mesh(sharedGeos.arrowCone, arrowMat);
    arrowMesh.position.copy(arrowPos);
    arrowMesh.quaternion.setFromUnitVectors(_vec3B.set(0, 1, 0), arrowTangent);
    edgeGroup.add(arrowMesh);
    edgeMats.push(arrowMat);

    edgeCurves.push({
      curve,
      source: edge.source,
      target: edge.target,
      sourceStep: srcNode.userData.stepOrder,
      targetStep: dstNode.userData.stepOrder,
      isRoadmap: Boolean(edge.isRoadmap),
      mat: tubeMat,
      arrowMat,
    });
  });

  let pulseMesh = null;
  const pulseGeo = new THREE.SphereGeometry(0.068, 10, 10);
  const pulseMat = new THREE.MeshBasicMaterial({ color: 0x7dd3fc });
  if (edgeCurves.length > 0) {
    pulseMesh = new THREE.InstancedMesh(pulseGeo, pulseMat, edgeCurves.length);
    pulseMesh.frustumCulled = false;
    scene.add(pulseMesh);
  }

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = !isSoftwareGl && !reducedMotion;
  controls.dampingFactor = 0.06;
  controls.minDistance = 4.2;
  controls.maxDistance = 24;
  controls.maxPolarAngle = Math.PI * 0.6;
  controls.autoRotate = !isSoftwareGl && !reducedMotion;
  controls.autoRotateSpeed = 0.35;

  // Interactive build-step & camera state
  let explodeTarget = 0;
  let explodeCurrent = 0;
  let activeSelection = selectedNodeId;
  let currentBuildStep = totalSteps;
  let isPlayingBuild = false;
  let buildIntervalId = null;
  let cameraTransitionActive = false;

  controls.addEventListener('start', () => {
    cameraTransitionActive = false;
  });

  const applySelectionVisuals = () => {
    nodeMap.forEach((group, id) => {
      const isSelected = id === activeSelection;
      const isBuilt = group.userData.stepOrder <= currentBuildStep;
      const mats = group.userData.materials;
      const opacity = isBuilt ? 1 : 0.24;

      mats.chassisMat.opacity = opacity;
      mats.collarMat.opacity = opacity;
      mats.crystalMat.opacity = opacity;
      mats.ringMat.opacity = opacity;
      mats.pinMat.opacity = opacity;
      mats.trayMat.opacity = opacity;
      mats.shadowMat.opacity = isBuilt ? 0.42 : 0.1;
      mats.labelMat.opacity = isBuilt ? 1 : 0.36;

      mats.crystalMat.emissiveIntensity = isSelected ? 0.92 : isBuilt ? 0.26 : 0.05;
      mats.collarMat.emissive.setHex(isSelected ? 0x6366f1 : 0x000000);
      mats.collarMat.emissiveIntensity = isSelected ? 0.4 : 0;
    });

    edgeCurves.forEach((e) => {
      const isBuiltEdge = e.sourceStep <= currentBuildStep && e.targetStep <= currentBuildStep;
      const linked = e.source === activeSelection || e.target === activeSelection;
      const baseHex = e.isRoadmap ? 0x38bdf8 : isDark ? 0x475569 : 0x94a3b8;
      e.mat.color.setHex(linked && isBuiltEdge ? 0x818cf8 : baseHex);
      e.mat.emissive.setHex(
        !isBuiltEdge ? 0x000000 : linked ? 0x4f46e5 : e.isRoadmap ? 0x0284c7 : 0x000000
      );
      e.mat.emissiveIntensity = !isBuiltEdge ? 0 : linked ? 0.65 : e.isRoadmap ? 0.25 : 0;
      e.mat.opacity = !isBuiltEdge ? 0.12 : linked ? 0.98 : e.isRoadmap ? 0.86 : 0.45;
      e.arrowMat.opacity = isBuiltEdge ? 0.95 : 0.12;
    });
  };
  applySelectionVisuals();

  const raycaster = new THREE.Raycaster();
  raycaster.layers.set(1);
  const pointer = new THREE.Vector2();
  let pointerDownPos = { x: 0, y: 0 };
  let lastHoverCheck = 0;

  const updatePointer = (e) => {
    const rect = renderer.domElement.getBoundingClientRect();
    pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
  };

  const onPointerDown = (e) => {
    pointerDownPos = { x: e.clientX, y: e.clientY };
  };

  const onPointerUp = (e) => {
    const dist = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
    if (dist > 6) return;
    updatePointer(e);
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(hitProxies, false);
    if (hits.length > 0) {
      const nodeId = hits[0].object.userData.nodeId;
      if (nodeId) {
        pauseBuild();
        const clickedGroup = nodeMap.get(nodeId);
        if (clickedGroup && clickedGroup.userData.stepOrder > currentBuildStep) {
          currentBuildStep = clickedGroup.userData.stepOrder;
        }
        activeSelection = nodeId;
        applySelectionVisuals();
        focusOnNode(nodeId);
        onSelectNode(nodeId);
        if (typeof onStepChange === 'function') {
          onStepChange(currentBuildStep, totalSteps, false, nodeId);
        }
      }
    }
  };

  const onPointerMove = (e) => {
    const now = performance.now();
    if (now - lastHoverCheck < 50) return;
    lastHoverCheck = now;
    updatePointer(e);
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(hitProxies, false);
    renderer.domElement.style.cursor = hits.length > 0 ? 'pointer' : 'grab';
  };

  renderer.domElement.addEventListener('pointerdown', onPointerDown);
  renderer.domElement.addEventListener('pointerup', onPointerUp);
  renderer.domElement.addEventListener('pointermove', onPointerMove);

  const onContextLost = (e) => {
    e.preventDefault();
    cancelLoop();
  };
  renderer.domElement.addEventListener('webglcontextlost', onContextLost);

  function setCameraPreset(preset) {
    if (preset === 'reset') {
      _targetCamPos.set(0.5, 5.2, 11.8);
      _targetLookAt.set(0, 0, 0);
      cameraTransitionActive = true;
    } else if (preset === 'top') {
      _targetCamPos.set(0, 14.5, 0.8);
      _targetLookAt.set(0, 0, 0);
      cameraTransitionActive = true;
    } else if (preset === 'focus' && activeSelection) {
      focusOnNode(activeSelection);
    }
  }

  function focusOnNode(nodeId) {
    const group = nodeMap.get(nodeId);
    if (!group) return;
    _targetLookAt.copy(group.position);
    _targetCamPos.set(
      group.position.x + 2.8,
      group.position.y + 2.1,
      group.position.z + 4.8
    );
    cameraTransitionActive = true;
  }

  function setExplode(val) {
    explodeTarget = Math.max(0, Math.min(1, Number(val) || 0));
  }

  function setAutoRotate(enabled) {
    if (isSoftwareGl || reducedMotion) return;
    controls.autoRotate = Boolean(enabled);
  }

  function setBuildStep(stepNum, shouldFocus = true) {
    const clamped = Math.max(1, Math.min(totalSteps, Math.round(Number(stepNum) || 1)));
    currentBuildStep = clamped;
    const stepNode = orderedNodes[clamped - 1] || orderedNodes[0];
    if (stepNode) {
      activeSelection = stepNode.id;
      applySelectionVisuals();
      if (shouldFocus) focusOnNode(stepNode.id);
      if (typeof onStepChange === 'function') {
        onStepChange(currentBuildStep, totalSteps, isPlayingBuild, stepNode.id);
      }
    }
  }

  function pauseBuild() {
    isPlayingBuild = false;
    if (buildIntervalId) {
      window.clearInterval(buildIntervalId);
      buildIntervalId = null;
    }
    if (typeof onStepChange === 'function') {
      onStepChange(currentBuildStep, totalSteps, false, activeSelection);
    }
  }

  function playBuild() {
    if (isPlayingBuild) {
      pauseBuild();
      return;
    }
    isPlayingBuild = true;
    const startStep = currentBuildStep >= totalSteps ? 1 : currentBuildStep + 1;
    setBuildStep(startStep, true);
    buildIntervalId = window.setInterval(() => {
      if (disposed || !isPlayingBuild) {
        pauseBuild();
        return;
      }
      if (currentBuildStep >= totalSteps) {
        pauseBuild();
        return;
      }
      setBuildStep(currentBuildStep + 1, true);
    }, 1850);
  }

  function showAllSteps() {
    pauseBuild();
    currentBuildStep = totalSteps;
    applySelectionVisuals();
    setCameraPreset('reset');
    if (typeof onStepChange === 'function') {
      onStepChange(currentBuildStep, totalSteps, false, activeSelection);
    }
  }

  function selectNodeFromExternal(nodeId) {
    const group = nodeMap.get(nodeId);
    if (group && group.userData.stepOrder > currentBuildStep) {
      currentBuildStep = group.userData.stepOrder;
    }
    activeSelection = nodeId;
    applySelectionVisuals();
    focusOnNode(nodeId);
  }

  const resizeObserver = new ResizeObserver(() => {
    if (disposed) return;
    const w = hostEl.clientWidth;
    const h = hostEl.clientHeight;
    if (w > 0 && h > 0) {
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    }
  });
  resizeObserver.observe(hostEl);

  if (!isSoftwareGl) {
    renderer.compile(scene, camera);
  }

  const clock = new THREE.Clock();
  let frameId = 0;
  let elapsedAccum = 0;

  function cancelLoop() {
    cancelAnimationFrame(frameId);
    clearTimeout(frameId);
  }

  function afterDraw(cb) {
    const gl = renderer.getContext();
    const sync = gl.fenceSync ? gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0) : null;
    if (!sync) {
      frameId = window.setTimeout(cb, 80);
      return;
    }
    gl.flush();
    const poll = () => {
      if (disposed) {
        gl.deleteSync(sync);
        return;
      }
      const state = gl.getSyncParameter(sync, gl.SYNC_STATUS);
      if (state === gl.UNSIGNALED) {
        frameId = window.setTimeout(poll, 5);
      } else {
        gl.deleteSync(sync);
        frameId = window.setTimeout(cb, 80);
      }
    };
    frameId = window.setTimeout(poll, 5);
  }

  function tick() {
    if (disposed) return;
    const dt = Math.min(clock.getDelta(), 0.1);
    elapsedAccum += dt;

    explodeCurrent = THREE.MathUtils.damp(explodeCurrent, explodeTarget, 6, dt);

    let idx = 0;
    nodeMap.forEach((group, id) => {
      const base = group.userData.basePos;
      const tierOffset = base.y * explodeCurrent * 0.75;
      const radialSpread = 1 + explodeCurrent * 0.25;
      const hoverFloat = reducedMotion ? 0 : Math.sin(elapsedAccum * 1.4 + idx) * 0.06;

      const isSelected = id === activeSelection;
      const isBuilt = group.userData.stepOrder <= currentBuildStep;
      const targetScale = isSelected ? 1.24 : isBuilt ? 1.0 : 0.74;
      group.userData.buildScaleCurrent = THREE.MathUtils.damp(
        group.userData.buildScaleCurrent,
        targetScale,
        7,
        dt
      );
      group.scale.setScalar(group.userData.buildScaleCurrent);

      group.position.set(
        base.x * radialSpread,
        base.y + tierOffset + hoverFloat,
        base.z * radialSpread
      );

      if (!reducedMotion && isBuilt) {
        const verb = group.userData.operationVerb;
        const speedBoost = verb === 'COMPUTE' ? 1.85 : 1.0;
        group.userData.ring.rotation.z += dt * 0.45 * speedBoost;
        group.userData.crystal.rotation.y += dt * 0.35 * speedBoost;

        // Animate 3D data-structure memory stack per operation_verb
        const blocks = group.userData.dsBlocks || [];
        const blockMats = group.userData.materials.dsBlockMats || [];
        for (let b = 0; b < blocks.length; b++) {
          const block = blocks[b];
          const mat = blockMats[b];
          const phase = (elapsedAccum * 0.85 + idx * 0.35 + b * 0.22) % 1;
          if (verb === 'REMOVE' && b === blocks.length - 1) {
            // Top block detaches, lifts, shrinks & fades to illustrate REMOVE / POP
            block.position.set(0, 0.33 + phase * 0.55, 0);
            const s = Math.max(0.15, 1 - phase * 0.85);
            block.scale.setScalar(s);
            mat.opacity = Math.max(0.1, 1 - phase * 0.9);
          } else if (verb === 'READ' || verb === 'BUILD') {
            // Blocks slide cleanly into stack
            const slide = Math.sin(elapsedAccum * 1.6 + b * 0.7) * 0.035;
            block.position.set(slide, b * 0.11, 0);
            block.scale.setScalar(1);
            mat.opacity = 1;
          } else if (verb === 'COMPUTE') {
            // Memory blocks pulse laterally during computation
            const pulse = 1 + Math.sin(elapsedAccum * 3.4 + b * 0.9) * 0.12;
            block.position.set(0, b * 0.11, 0);
            block.scale.set(pulse, 1, pulse);
            mat.opacity = 1;
          } else {
            block.position.set(0, b * 0.11, 0);
            block.scale.setScalar(1);
            mat.opacity = 1;
          }
        }
      } else if (!isBuilt) {
        const blockMats = group.userData.materials.dsBlockMats || [];
        blockMats.forEach((m) => {
          m.opacity = 0.2;
        });
      }
      idx += 1;
    });

    if (pulseMesh && edgeCurves.length > 0) {
      for (let i = 0; i < edgeCurves.length; i++) {
        const e = edgeCurves[i];
        const visible = e.sourceStep <= currentBuildStep && e.targetStep <= currentBuildStep;
        if (!visible) {
          _scale.setScalar(0.001);
          _vec3A.set(0, -100, 0);
        } else {
          const t = ((elapsedAccum * 0.26 + i * 0.19) % 1 + 1) % 1;
          e.curve.getPoint(t, _vec3A);
          _scale.setScalar(1);
        }
        _quat.identity();
        _mat4.compose(_vec3A, _quat, _scale);
        pulseMesh.setMatrixAt(i, _mat4);
      }
      pulseMesh.instanceMatrix.needsUpdate = true;
    }

    if (cameraTransitionActive) {
      const alpha = 1 - Math.exp(-5.5 * dt);
      camera.position.lerp(_targetCamPos, alpha);
      controls.target.lerp(_targetLookAt, alpha);
      if (
        camera.position.distanceTo(_targetCamPos) < 0.05 &&
        controls.target.distanceTo(_targetLookAt) < 0.05
      ) {
        cameraTransitionActive = false;
      }
    }

    controls.update();
    renderer.render(scene, camera);

    if (isSoftwareGl) {
      afterDraw(tick);
    } else {
      frameId = requestAnimationFrame(tick);
    }
  }

  tick();

  return {
    isSoftwareGl,
    setCameraPreset,
    setExplode,
    setAutoRotate,
    setBuildStep,
    playBuild,
    pauseBuild,
    showAllSteps,
    getBuildState: () => ({ currentStep: currentBuildStep, totalSteps, isPlaying: isPlayingBuild }),
    selectNode: selectNodeFromExternal,
    dispose() {
      if (disposed) return;
      disposed = true;
      pauseBuild();
      cancelLoop();
      resizeObserver.disconnect();
      controls.dispose();
      renderer.domElement.removeEventListener('pointerdown', onPointerDown);
      renderer.domElement.removeEventListener('pointerup', onPointerUp);
      renderer.domElement.removeEventListener('pointermove', onPointerMove);
      renderer.domElement.removeEventListener('webglcontextlost', onContextLost);

      Object.values(sharedGeos).forEach((item) => {
        if (item && typeof item.dispose === 'function') item.dispose();
      });
      edgeGeos.forEach((g) => g.dispose());
      edgeMats.forEach((m) => m.dispose());
      nodeMap.forEach((group) => {
        if (group.userData.textures?.labelTex) {
          group.userData.textures.labelTex.dispose();
        }
        group.traverse((obj) => {
          if (obj.material && typeof obj.material.dispose === 'function') {
            obj.material.dispose();
          }
        });
      });
      pulseGeo.dispose();
      pulseMat.dispose();
      stageGeo.dispose();
      stageMat.dispose();
      stageTex.dispose();
      shadowTex.dispose();
      envTex.dispose();
      renderer.dispose();
    },
  };
}
