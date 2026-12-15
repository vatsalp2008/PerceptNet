// PerceptNet 3D viewer: replays a KITTI drive exported by scripts/export_web_scene.py.
// Coordinates: KITTI's LiDAR frame (x forward, y left, z up, metres); poses take it to the world.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { CSS2DRenderer, CSS2DObject } from "three/addons/renderers/CSS2DRenderer.js";

const CLASS_COLORS = ["#4da3ff", "#ff5c8a", "#ffc04d"];
const CLASS_NAMES = ["Car", "Pedestrian", "Cyclist"];
const CLASS_PLURAL = [["car", "cars"], ["person", "people"], ["cyclist", "cyclists"]];
const LIDAR_HEIGHT = 1.73;          // KITTI's Velodyne above the road (m)
const TRAIL_FRAMES = 40;            // 4 s at 10 Hz
const LABEL_RANGE = 45;             // no labels on objects further than this (m)
const MODES = ["chase", "orbit", "top", "driver", "map"];

const params = new URLSearchParams(location.search);
const BASE = (params.get("scene") || "../data/0015/").replace(/\/?$/, "/");
const $ = (id) => document.getElementById(id);

const state = {
  scene: null, frame: 0, playing: false, speed: 1, mode: "chase", set: "live", colorMode: 0,
  layers: { tracks: true, held: false, gt: false, det: false, trails: true, labels: true, cone: true },
  geoms: [], requested: new Set(), mapLoaded: false, lastTick: 0, acc: 0, dirty: true,
};

// --------------------------------------------------------------------------- renderer, scene
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setClearColor(0x0b0f17);
$("stage").appendChild(renderer.domElement);
const labelRenderer = new CSS2DRenderer();
labelRenderer.domElement.className = "labels";
$("stage").appendChild(labelRenderer.domElement);

const scene = new THREE.Scene();
scene.fog = new THREE.Fog(0x0b0f17, 60, 140);
const camera = new THREE.PerspectiveCamera(55, 1, 0.1, 2000);
camera.up.set(0, 0, 1);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.enabled = false;
controls.maxPolarAngle = Math.PI * 0.495;

const world = new THREE.Group();            // world frame
const ego = new THREE.Group();              // the current scan's LiDAR frame
ego.matrixAutoUpdate = false;
scene.add(world, ego);

// --------------------------------------------------------------------------- point material
const pointMaterials = [];
// kind "scan": attribute = intensity + in-camera-view bit; kind "map": attribute = height above the road
function pointMaterial(scale, kind, heightScale = 0.02) {
  const m = new THREE.ShaderMaterial({
    defines: kind === "scan" ? { SCAN: 1 } : { MAP: 1 },
    uniforms: {
      uScale: { value: scale }, uSize: { value: 0.07 }, uMode: { value: 0 }, uGround: { value: -LIDAR_HEIGHT },
      uDim: { value: 0.55 }, uViewH: { value: 900 }, uMaxPx: { value: 6 }, uHScale: { value: heightScale },
      uDrop: { value: 0 },
    },
    vertexShader: /* glsl */ `
      attribute float attr;
      uniform float uScale, uSize, uMode, uGround, uDim, uViewH, uMaxPx, uHScale, uDrop;
      varying vec3 vColor;
      vec3 ramp(float t) {
        vec3 a = vec3(0.16, 0.24, 0.38), b = vec3(0.30, 0.58, 0.84), c = vec3(0.90, 0.95, 1.0);
        return t < 0.5 ? mix(a, b, t * 2.0) : mix(b, c, (t - 0.5) * 2.0);
      }
      void main() {
        if (uDrop > 0.0 && fract(sin(float(gl_VertexID) * 12.9898) * 43758.5453) < uDrop) {
          gl_Position = vec4(2.0, 2.0, 2.0, 1.0);           // a dropped dot: outside the view
          gl_PointSize = 0.0;
          return;
        }
        vec3 p = position * uScale;
        float inView = 1.0, inten = 0.5, h;
        #ifdef SCAN
        inView = attr > 127.5 ? 1.0 : 0.0;
        inten = mod(attr, 128.0) / 127.0;
        h = p.z - uGround;
        #else
        h = attr * uHScale;
        #endif
        vec3 col = uMode < 0.5 ? ramp(clamp((h + 0.15) / 2.6, 0.0, 1.0))
                               : mix(vec3(0.18, 0.24, 0.36), vec3(0.97, 0.98, 1.0), sqrt(inten));
        vColor = col * mix(uDim, 1.0, inView);
        vec4 mv = modelViewMatrix * vec4(p, 1.0);
        gl_Position = projectionMatrix * mv;
        // a dot about uSize metres across, at least a pixel and a bit
        gl_PointSize = clamp(uSize * projectionMatrix[1][1] * uViewH * 0.5 / max(-mv.z, 0.1), 1.4, uMaxPx);
      }`,
    fragmentShader: /* glsl */ `
      varying vec3 vColor;
      void main() {
        if (length(gl_PointCoord - 0.5) > 0.5) discard;
        gl_FragColor = vec4(vColor, 1.0);
      }`,
  });
  m.uniforms.uViewH.value = renderer.domElement.height || 900;
  pointMaterials.push(m);
  return m;
}
let scanMaterial = null;
const scanPoints = new THREE.Points(new THREE.BufferGeometry(), new THREE.PointsMaterial());
scanPoints.frustumCulled = false;
ego.add(scanPoints);
let mapPoints = null;

// --------------------------------------------------------------------------- boxes
function boxGeometry() {
  // 12 edges of a unit box centred on the origin, plus the front face's diagonals (x+ is forward)
  const c = [];
  for (const z of [-0.5, 0.5]) for (const [x, y] of [[0.5, 0.5], [0.5, -0.5], [-0.5, -0.5], [-0.5, 0.5]]) c.push([x, y, z]);
  const e = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7], [0, 5], [1, 4]];
  const pos = new Float32Array(e.length * 6);
  e.forEach(([a, b], i) => { pos.set(c[a], i * 6); pos.set(c[b], i * 6 + 3); });
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  return g;
}
const BOX_LINES = boxGeometry();
new THREE.LineSegments(BOX_LINES).computeLineDistances();     // for the dashed (predicted) boxes
const BOX_FILL = new THREE.BoxGeometry(1, 1, 1);
const lineMats = CLASS_COLORS.map((c) => new THREE.LineBasicMaterial({ color: c }));
const heldMats = CLASS_COLORS.map((c) => new THREE.LineBasicMaterial({ color: c, transparent: true, opacity: 0.35 }));
const fillMats = CLASS_COLORS.map((c) => new THREE.MeshBasicMaterial({ color: c, transparent: true, opacity: 0.13, depthWrite: false }));
const coastMats = CLASS_COLORS.map((c) => new THREE.LineDashedMaterial({ color: c, dashSize: 0.12, gapSize: 0.08 }));
const gtMat = new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.75 });
const detMat = new THREE.LineBasicMaterial({ color: 0x9aa4b2, transparent: true, opacity: 0.5 });

class Pool {
  constructor(make) { this.make = make; this.items = []; this.used = 0; }
  begin() { this.used = 0; }
  get() {
    if (this.used === this.items.length) this.items.push(this.make());
    const it = this.items[this.used++];
    it.visible = true;
    return it;
  }
  end() { for (let i = this.used; i < this.items.length; i++) this.items[i].visible = false; }
}
const boxPool = new Pool(() => {
  const g = new THREE.Group();
  g.add(new THREE.LineSegments(BOX_LINES, lineMats[0]), new THREE.Mesh(BOX_FILL, fillMats[0]));
  ego.add(g);
  return g;
});
const labelPool = new Pool(() => {
  const div = document.createElement("div");
  div.className = "obj-label";
  const o = new CSS2DObject(div);
  ego.add(o);
  return o;
});
const trailPool = new Pool(() => {
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(TRAIL_FRAMES * 3), 3));
  const l = new THREE.Line(g, new THREE.LineBasicMaterial({ color: CLASS_COLORS[0], transparent: true, opacity: 0.85 }));
  l.frustumCulled = false;
  world.add(l);
  return l;
});

function placeBox(row, off, mat, fill) {
  // row[off..off+6] = x, y, z, dx, dy, dz, yaw (z is the box centre)
  const g = boxPool.get();
  g.position.set(row[off], row[off + 1], row[off + 2]);
  g.scale.set(Math.max(row[off + 3], 0.05), Math.max(row[off + 4], 0.05), Math.max(row[off + 5], 0.05));
  g.rotation.set(0, 0, row[off + 6]);
  g.children[0].material = mat;
  g.children[1].visible = !!fill;
  if (fill) g.children[1].material = fill;
  return g;
}

// --------------------------------------------------------------------------- ego car, rings, camera cone
function egoCar() {
  const g = new THREE.Group();
  const body = new THREE.Mesh(new THREE.BoxGeometry(4.3, 1.75, 0.75), new THREE.MeshBasicMaterial({ color: 0x7d8ca3 }));
  body.position.set(-0.45, 0, -LIDAR_HEIGHT + 0.3 + 0.375);
  const cabin = new THREE.Mesh(new THREE.BoxGeometry(2.1, 1.55, 0.55), new THREE.MeshBasicMaterial({ color: 0x4f5d73 }));
  cabin.position.set(-0.7, 0, -LIDAR_HEIGHT + 0.3 + 0.75 + 0.27);
  for (const m of [body, cabin]) {
    g.add(m);
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(m.geometry), new THREE.LineBasicMaterial({ color: 0xd5deea }));
    edges.position.copy(m.position);
    g.add(edges);
  }
  return g;
}
const car = egoCar();
ego.add(car);

const rings = new THREE.Group();
for (let r = 10; r <= 50; r += 10) {
  const pts = [];
  for (let k = 0; k <= 96; k++) pts.push(new THREE.Vector3(r * Math.cos((k / 96) * Math.PI * 2), r * Math.sin((k / 96) * Math.PI * 2), -LIDAR_HEIGHT));
  rings.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: 0x8fa3c0, transparent: true, opacity: 0.12 })));
}
ego.add(rings);
let cone = null;

// --------------------------------------------------------------------------- calibration
let calib = null;
function setupCalib(c) {
  const V = c.V2C, R = c.R0, P = c.P2;
  const m = new THREE.Matrix4().set(V[0], V[1], V[2], V[3], V[4], V[5], V[6], V[7], V[8], V[9], V[10], V[11], 0, 0, 0, 1);
  const r = new THREE.Matrix4().set(R[0], R[1], R[2], 0, R[3], R[4], R[5], 0, R[6], R[7], R[8], 0, 0, 0, 0, 1);
  const veloToRect = r.multiply(m);
  calib = { P, veloToRect, rectToVelo: veloToRect.clone().invert(), s: c.image_scale, W: c.source_size[0], H: c.source_size[1] };
}
function toImage(x, y, z) {
  const e = calib.veloToRect.elements;                 // column-major
  const X = e[0] * x + e[4] * y + e[8] * z + e[12], Y = e[1] * x + e[5] * y + e[9] * z + e[13], Z = e[2] * x + e[6] * y + e[10] * z + e[14];
  const P = calib.P;
  const w = P[8] * X + P[9] * Y + P[10] * Z + P[11];
  return [((P[0] * X + P[1] * Y + P[2] * Z + P[3]) / w) * calib.s, ((P[4] * X + P[5] * Y + P[6] * Z + P[7]) / w) * calib.s, w];
}
function pixelToVelo(u, v, depth) {
  const P = calib.P;
  const X = ((u - P[2]) * depth - P[3]) / P[0], Y = ((v - P[6]) * depth - P[7]) / P[5];
  return new THREE.Vector3(X, Y, depth).applyMatrix4(calib.rectToVelo);
}
function buildCone() {
  const o = pixelToVelo(calib.P[2], calib.P[6], 0.001);        // the camera centre
  const far = [[0, 0], [calib.W, 0], [calib.W, calib.H], [0, calib.H]].map(([u, v]) => pixelToVelo(u, v, 25));
  const pts = [];
  for (const f of far) pts.push(o, f);
  for (let k = 0; k < 4; k++) pts.push(far[k], far[(k + 1) % 4]);
  cone = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: 0x7fd1ff, transparent: true, opacity: 0.2 }));
  ego.add(cone);
}
function corners(row, off) {
  const [x, y, z, dx, dy, dz, yaw] = row.slice(off, off + 7);
  const c = Math.cos(yaw), s = Math.sin(yaw), out = [];
  for (const sz of [-0.5, 0.5]) for (const [sx, sy] of [[0.5, 0.5], [0.5, -0.5], [-0.5, -0.5], [-0.5, 0.5]]) {
    const lx = sx * dx, ly = sy * dy;
    out.push([x + lx * c - ly * s, y + lx * s + ly * c, z + sz * dz]);
  }
  return out;
}
const EDGES = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]];

// --------------------------------------------------------------------------- data
const poses = [];
const history = {};                       // set -> Map(id -> {cls, frames: [i...], pts: [Vector3...]})

function poseMatrix(p) {
  return new THREE.Matrix4().set(...p);
}
function buildHistory(setName) {
  const h = new Map();
  const v = new THREE.Vector3();
  state.scene.frames.forEach((fr, i) => {
    for (const row of fr[setName]) {
      v.set(row[2], row[3], row[4] - row[7] / 2).applyMatrix4(poses[i]);
      let t = h.get(row[0]);
      if (!t) h.set(row[0], (t = { cls: row[1], frames: [], pts: [] }));
      t.frames.push(i);
      t.pts.push(v.clone());
    }
  });
  history[setName] = h;
}

async function fetchJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
}
function parseChunk(buf, first) {
  const dv = new DataView(buf);
  const n = dv.getUint32(0, true);
  const counts = [];
  let total = 0;
  for (let k = 0; k < n; k++) { counts.push(dv.getUint32(4 + 4 * k, true)); total += counts[k]; }
  const off = 4 + 4 * n;
  const xyz = new Int16Array(buf, off, 3 * total);
  const attr = new Uint8Array(buf, off + 6 * total, total);
  let start = 0;
  counts.forEach((c, k) => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(xyz.subarray(3 * start, 3 * (start + c)), 3));
    g.setAttribute("attr", new THREE.BufferAttribute(attr.subarray(start, start + c), 1));
    state.geoms[first + k] = g;
    start += c;
  });
}
async function loadChunk(k) {
  state.requested.add(k);
  const r = await fetch(BASE + state.scene.chunks[k]);
  if (!r.ok) throw new Error(`chunk ${k}: ${r.status}`);
  parseChunk(await r.arrayBuffer(), k * state.scene.chunk_frames);
  state.dirty = true;
}
function nextChunk() {
  const n = state.scene.chunks.length, cur = Math.floor(state.frame / state.scene.chunk_frames);
  for (let d = 0; d < n; d++) { const k = (cur + d) % n; if (!state.requested.has(k)) return k; }
  return -1;
}
async function chunkWorker() {
  for (;;) {
    const k = nextChunk();
    if (k < 0) return;
    try { await loadChunk(k); } catch (e) { console.error(e); state.requested.delete(k); await new Promise((r) => setTimeout(r, 1500)); }
  }
}
async function loadMap() {
  if (state.mapLoaded) return;
  state.mapLoaded = true;
  const r = await fetch(BASE + state.scene.map.file);
  const buf = await r.arrayBuffer();
  const n = new DataView(buf).getUint32(0, true);
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(new Int16Array(buf, 4, 3 * n), 3));
  g.setAttribute("attr", new THREE.BufferAttribute(new Uint8Array(buf, 4 + 6 * n, n), 1));
  mapPoints = new THREE.Points(g, pointMaterial(state.scene.map.scale, "map", state.scene.map.height_scale));
  mapPoints.material.uniforms.uSize.value = 0.1;
  mapPoints.material.uniforms.uMaxPx.value = 4;
  mapPoints.frustumCulled = false;
  mapPoints.visible = state.mode === "map";
  world.add(mapPoints);
  buildMapPaths();
  state.dirty = true;
}
let mapPaths = null;
function buildMapPaths() {
  mapPaths = new THREE.Group();
  const trajectory = poses.map((P) => new THREE.Vector3(0, 0, -LIDAR_HEIGHT + 0.05).applyMatrix4(P));
  const over = (color, opacity) => new THREE.LineBasicMaterial({ color, transparent: true, opacity, depthTest: false });
  mapPaths.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(trajectory), over(0xffffff, 0.9)));
  for (const t of history.live.values()) {
    if (t.pts.length < 5) continue;
    mapPaths.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(t.pts), over(CLASS_COLORS[t.cls], 0.95)));
  }
  mapPaths.renderOrder = 10;
  mapPaths.children.forEach((c) => (c.renderOrder = 10));
  mapPaths.visible = state.mode === "map";
  world.add(mapPaths);
}

// --------------------------------------------------------------------------- per-frame drawing
const tmpV = new THREE.Vector3();
function speedText(row) {
  const kmh = Math.hypot(row[9], row[10]) * 3.6;
  return kmh < 2 ? "stopped" : `${Math.round(kmh)} km/h`;
}
function drawFrame() {
  const sc = state.scene, i = state.frame, fr = sc.frames[i];
  ego.matrix.copy(poses[i]);
  ego.matrixWorldNeedsUpdate = true;
  const g = state.geoms[i];
  $("buffering").hidden = !!g;
  if (g) scanPoints.geometry = g;
  const meta = sc.track_sets[state.set] || {};
  if (scanMaterial) scanMaterial.uniforms.uDrop.value = meta.drop || 0;

  boxPool.begin(); labelPool.begin(); trailPool.begin();
  const set = state.set;
  const rows = fr[set];
  const counts = [0, 0, 0];
  if (state.layers.tracks) {
    for (const row of rows) {
      const predicted = row[12] > 0;
      placeBox(row, 2, predicted ? coastMats[row[1]] : lineMats[row[1]], predicted ? null : fillMats[row[1]]);
      counts[row[1]]++;
      if (state.layers.labels && Math.hypot(row[2], row[3]) < LABEL_RANGE) {
        const l = labelPool.get();
        l.position.set(row[2], row[3], row[4] + row[7] / 2 + 0.35);
        l.element.className = predicted ? "obj-label held" : "obj-label";
        l.element.style.setProperty("--c", CLASS_COLORS[row[1]]);
        l.element.textContent = `${CLASS_NAMES[row[1]]} ${row[0]} · ${predicted ? "predicted, not seen" : speedText(row)}`;
      }
      if (state.layers.trails) drawTrail(set, row[0], i);
    }
  }
  if (state.layers.held && set === "live") {
    const shown = new Set(rows.map((r) => r[0]));
    for (const row of fr.all) {
      if (shown.has(row[0])) continue;
      placeBox(row, 2, heldMats[row[1]], null);
      if (state.layers.labels && Math.hypot(row[2], row[3]) < LABEL_RANGE) {
        const l = labelPool.get();
        l.position.set(row[2], row[3], row[4] + row[7] / 2 + 0.35);
        l.element.className = "obj-label held";
        l.element.style.setProperty("--c", CLASS_COLORS[row[1]]);
        l.element.textContent = `not sure yet · ${Math.round(row[11] * 100)}%`;
      }
    }
  }
  if (state.layers.gt) for (const row of fr.gt) placeBox(row, 2, gtMat, null);
  if (state.layers.det) for (const row of fr.det) placeBox(row, 1, detMat, null);
  boxPool.end(); labelPool.end(); trailPool.end();

  if (cone) cone.visible = state.layers.cone && state.mode !== "map";
  rings.visible = state.mode !== "map" && state.mode !== "driver";
  if (mapPoints) mapPoints.visible = state.mode === "map";
  if (mapPaths) mapPaths.visible = state.mode === "map";
  scene.fog.far = state.mode === "map" ? 2000 : 140;

  $("scrub").value = i;
  $("time").textContent = `${(i / sc.fps).toFixed(1)} / ${((sc.n_frames - 1) / sc.fps).toFixed(1)} s`;
  $("egoSpeed").textContent = `${Math.round(sc.ego_speed[i] * 3.6)} km/h`;
  $("counts").innerHTML = counts.map((n, k) => `<span><i style="--c:${CLASS_COLORS[k]}"></i>${n} ${CLASS_PLURAL[k][n === 1 ? 0 : 1]}</span>`).join("");
  drawInset(fr, i);
}
function drawTrail(set, id, i) {
  const t = history[set].get(id);
  if (!t) return;
  let end = t.frames.length;
  while (end > 0 && t.frames[end - 1] > i) end--;
  let start = end;
  while (start > 0 && t.frames[start - 1] > i - TRAIL_FRAMES) start--;
  if (end - start < 2) return;
  const line = trailPool.get();
  const attr = line.geometry.attributes.position;
  for (let k = start; k < end; k++) attr.setXYZ(k - start, t.pts[k].x, t.pts[k].y, t.pts[k].z + 0.05);
  attr.needsUpdate = true;
  line.geometry.setDrawRange(0, end - start);
  line.material.color.set(CLASS_COLORS[t.cls]);
}

// camera inset: the image, with the same boxes projected into it
const camImg = $("cam"), camCanvas = $("camOverlay"), ctx = camCanvas.getContext("2d");
let insetFrame = -1;
function drawInset(fr, i) {
  if (insetFrame !== i) {
    insetFrame = i;
    camImg.src = `${BASE}${state.scene.image.dir}/${String(i).padStart(6, "0")}.${state.scene.image.ext}`;
    for (let k = 1; k <= 3; k++) if (i + k < state.scene.n_frames) new Image().src = `${BASE}${state.scene.image.dir}/${String(i + k).padStart(6, "0")}.${state.scene.image.ext}`;
  }
  const { width: W, height: H } = state.scene.image;
  if (camCanvas.width !== W) { camCanvas.width = W; camCanvas.height = H; }
  ctx.clearRect(0, 0, W, H);
  if ((state.scene.track_sets[state.set] || {}).camera_off) {
    ctx.fillStyle = "rgba(6, 9, 15, 0.86)";
    ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = "#e6ebf2";
    ctx.font = `600 ${Math.round(H / 7)}px system-ui, sans-serif`;
    ctx.textAlign = "center";
    ctx.fillText("Camera off", W / 2, H / 2 + H / 20);
    ctx.textAlign = "start";
  }
  ctx.lineWidth = 1.6;
  const draw = (row, off, color, alpha) => {
    const uv = corners(row, off).map(([x, y, z]) => toImage(x, y, z));
    if (uv.some((p) => p[2] < 0.5)) return;
    ctx.strokeStyle = color;
    ctx.globalAlpha = alpha;
    ctx.beginPath();
    for (const [a, b] of EDGES) { ctx.moveTo(uv[a][0], uv[a][1]); ctx.lineTo(uv[b][0], uv[b][1]); }
    ctx.stroke();
  };
  if (state.layers.gt) for (const row of fr.gt) draw(row, 2, "#ffffff", 0.8);
  if (state.layers.tracks) for (const row of fr[state.set]) draw(row, 2, CLASS_COLORS[row[1]], 1);
  ctx.globalAlpha = 1;
}

// --------------------------------------------------------------------------- cameras
const prevEgo = new THREE.Vector3();
let modeStart = true;
function egoPoint(x, y, z, i = state.frame) { return new THREE.Vector3(x, y, z).applyMatrix4(poses[i]); }
function setMode(mode) {
  state.mode = mode;
  modeStart = true;
  document.querySelectorAll(".modes button").forEach((b) => b.classList.toggle("on", b.dataset.mode === mode));
  controls.enabled = mode === "orbit" || mode === "map";
  camera.fov = mode === "driver" ? 2 * Math.atan(calib.H / 2 / calib.P[5]) * 180 / Math.PI * 1.15 : 55;
  camera.updateProjectionMatrix();
  if (mode === "map") loadMap();
  state.dirty = true;
}
function updateCamera(dt) {
  const i = state.frame;
  const e = egoPoint(0, 0, 0);
  if (state.mode === "chase" || state.mode === "top" || state.mode === "driver") {
    let pos, look;
    if (state.mode === "chase") { pos = egoPoint(-15, 0, 8); look = egoPoint(14, 0, -1.2); }
    else if (state.mode === "top") { pos = egoPoint(8, 0, 75); look = egoPoint(8.01, 0, 0); }
    else { pos = egoPoint(0.27, 0, -0.08); look = egoPoint(30, 0, -0.6); }
    const k = modeStart || !state.playing ? 1 : 1 - Math.exp(-dt * 6);
    camera.position.lerp(pos, k);
    if (state.mode === "top") camera.up.copy(egoPoint(1, 0, 0).sub(e)).normalize();
    else camera.up.set(0, 0, 1);
    camera.lookAt(look);
  } else if (state.mode === "orbit") {
    camera.up.set(0, 0, 1);
    if (modeStart) { camera.position.copy(egoPoint(-18, -14, 12)); controls.target.copy(egoPoint(6, 0, -1)); }
    else { const d = e.clone().sub(prevEgo); camera.position.add(d); controls.target.add(d); }
    controls.update();
  } else if (state.mode === "map") {
    camera.up.set(0, 0, 1);
    if (modeStart) {
      const box = new THREE.Box3();
      poses.forEach((P) => box.expandByPoint(new THREE.Vector3().setFromMatrixPosition(P)));
      const c = box.getCenter(new THREE.Vector3()), size = box.getSize(new THREE.Vector3());
      const r = Math.max(size.x, size.y, 60);
      controls.target.copy(c);
      camera.position.set(c.x - r * 0.55, c.y - r * 0.75, c.z + r * 0.7);
    }
    controls.update();
  }
  prevEgo.copy(e);
  modeStart = false;
}

// --------------------------------------------------------------------------- loop, UI
function resize() {
  const w = window.innerWidth, h = window.innerHeight;
  renderer.setSize(w, h, false);
  labelRenderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  for (const m of pointMaterials) m.uniforms.uViewH.value = renderer.domElement.height;
  state.dirty = true;
}
function setFrame(i) {
  state.frame = Math.max(0, Math.min(state.scene.n_frames - 1, i));
  state.dirty = true;
}
function setPlaying(on) {
  state.playing = on;
  $("play").textContent = on ? "❚❚" : "▶";
  $("play").setAttribute("aria-label", on ? "Pause" : "Play");
}
function tick(now) {
  requestAnimationFrame(tick);
  const dt = Math.min((now - (state.lastTick || now)) / 1000, 0.1);
  state.lastTick = now;
  if (!state.scene) return;
  if (state.playing) {
    state.acc += dt * state.scene.fps * state.speed;
    while (state.acc >= 1) {
      state.acc -= 1;
      if (!state.geoms[state.frame + 1] && state.frame + 1 < state.scene.n_frames) { state.acc = 0; break; }
      if (state.frame + 1 >= state.scene.n_frames) setFrame(0); else setFrame(state.frame + 1);
    }
  }
  if (state.dirty) { drawFrame(); state.dirty = false; }
  updateCamera(dt);
  renderer.render(scene, camera);
  labelRenderer.render(scene, camera);
  declutterLabels();
}

// hide a label that would cover a nearer object's label
function declutterLabels() {
  const shown = [], cam = camEgo();
  for (let k = 0; k < labelPool.used; k++) {
    const o = labelPool.items[k];
    if (o.element.style.display === "none") continue;
    o.element.style.visibility = "";
    shown.push([o.position.distanceToSquared(cam), o]);
  }
  shown.sort((a, b) => a[0] - b[0]);
  const placed = [];
  for (const [, o] of shown) {
    const r = o.element.getBoundingClientRect();
    if (placed.some((q) => r.left < q.right && r.right > q.left && r.top < q.bottom && r.bottom > q.top)) {
      o.element.style.visibility = "hidden";
    } else placed.push(r);
  }
}
const _ce = new THREE.Vector3(), _inv = new THREE.Matrix4();
function camEgo() {                         // the camera's position in the scan's LiDAR frame
  return _ce.copy(camera.position).applyMatrix4(_inv.copy(ego.matrix).invert());
}

function bindUI() {
  $("play").onclick = () => setPlaying(!state.playing);
  $("scrub").oninput = (e) => setFrame(+e.target.value);
  $("speed").onchange = (e) => (state.speed = +e.target.value);
  document.querySelectorAll(".modes button").forEach((b) => (b.onclick = () => setMode(b.dataset.mode)));
  document.querySelectorAll("[data-layer]").forEach((c) => (c.onchange = () => { state.layers[c.dataset.layer] = c.checked; state.dirty = true; }));
  document.querySelectorAll("input[name=set]").forEach((r) => (r.onchange = () => { state.set = r.value; state.dirty = true; }));
  document.querySelectorAll("input[name=color]").forEach((r) => (r.onchange = () => { scanMaterial.uniforms.uMode.value = +r.value; }));
  $("infoBtn").onclick = () => $("info").showModal();
  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" && e.target.type !== "checkbox" && e.target.type !== "radio") return;
    if (e.code === "Space") { e.preventDefault(); setPlaying(!state.playing); }
    else if (e.code === "ArrowRight") { setPlaying(false); setFrame(state.frame + 1); }
    else if (e.code === "ArrowLeft") { setPlaying(false); setFrame(state.frame - 1); }
    else if (/^Digit[1-5]$/.test(e.code)) setMode(MODES[+e.code.slice(5) - 1]);
  });
  window.addEventListener("resize", resize);
}


// --------------------------------------------------------------------------- scripting (recording clips)
window.__pn = {
  ready: null,
  frames: () => state.scene.n_frames,
  loaded: () => state.geoms.filter(Boolean).length,
  setFrame: (i) => { setPlaying(false); setFrame(i); },
  setMode: (m) => setMode(m),
  setSet: (s) => { state.set = s; state.dirty = true; },
  setLayers: (o) => { Object.assign(state.layers, o); state.dirty = true; },
  setCamera: (pos, target) => {               // world coordinates; orbit and map modes
    camera.position.set(...pos); controls.target.set(...target); controls.update(); modeStart = false;
  },
  egoWorld: (i, x = 0, y = 0, z = 0) => egoPoint(x, y, z, i).toArray(),
  // map mode: look at the whole drive from an angle (radians), a distance and a height (x its size)
  mapView: (angle, dist = 0.9, height = 0.7) => {
    const box = new THREE.Box3();
    poses.forEach((P) => box.expandByPoint(new THREE.Vector3().setFromMatrixPosition(P)));
    const c = box.getCenter(new THREE.Vector3()), size = box.getSize(new THREE.Vector3());
    const r = Math.max(size.x, size.y, 60);
    controls.target.copy(c);
    camera.position.set(c.x + Math.cos(angle) * r * dist, c.y + Math.sin(angle) * r * dist, c.z + r * height);
    controls.update(); modeStart = false;
  },
  // resolves once the requested frame is drawn and rendered
  settle: () => new Promise((res) => requestAnimationFrame(() => requestAnimationFrame(() => res(true)))),
};

async function main() {
  bindUI();
  resize();
  requestAnimationFrame(tick);
  const sc = await fetchJSON(BASE + "scene.json");
  sc.poses.forEach((p) => poses.push(poseMatrix(p)));
  state.scene = sc;
  setupCalib(sc.calib);
  buildCone();
  const sets = Object.keys(sc.frames[0]).filter((k) => !["all", "gt", "det"].includes(k));
  for (const s of sets) buildHistory(s);
  document.querySelectorAll("input[name=set]").forEach((r) => { if (!sets.includes(r.value)) r.closest("label").remove(); });
  scanMaterial = pointMaterial(sc.point_scale, "scan");
  scanPoints.material = scanMaterial;
  $("scrub").max = sc.n_frames - 1;
  $("subtitle").textContent = `${sc.title} · ${(sc.n_frames / sc.fps).toFixed(0)} s · ${sc.model}`;
  $("attribution").textContent = sc.attribution;

  const want = params.get("set");
  if (want && sets.includes(want)) { state.set = want; document.querySelector(`input[name=set][value=${want}]`).checked = true; }
  if (params.get("clean") === "1") document.body.classList.add("clean");
  if (params.get("caption")) {
    const cap = document.createElement("div");
    cap.className = "caption";
    cap.textContent = params.get("caption");
    document.body.appendChild(cap);
  }
  setFrame(+(params.get("frame") || 0));
  setMode(MODES.includes(params.get("mode")) ? params.get("mode") : "chase");

  // first seconds before the loading screen goes, then the rest in the background
  const first = Math.min(3, sc.chunks.length);
  let done = 0;
  const startChunk = Math.floor(state.frame / sc.chunk_frames);
  await Promise.all(Array.from({ length: first }, (_, d) => loadChunk((startChunk + d) % sc.chunks.length).then(() => {
    done++;
    $("loadBar").style.width = `${(done / first) * 100}%`;
  })));
  $("loading").remove();
  const workers = Array.from({ length: 3 }, () => chunkWorker());
  window.__pn.ready = Promise.all(workers).then(() => true);
  if (params.get("autoplay") !== "0") setPlaying(true);
}
main().catch((e) => {
  console.error(e);
  $("loadText").textContent = `Could not load the drive: ${e.message}`;
});
