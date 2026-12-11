"""Build a standalone 3D send viewer from <clip>.scene.json + <clip>.wall.jpg.

Usage: python scripts/build_viewer.py data/sends/clip.mp4  ->  data/sends/clip.betascan.html
"""
import base64, json, sys
from pathlib import Path

TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>BetaScan send</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
  :root{--bg:#0f1115;--panel:#171a21;--line:#2a2f3a;--txt:#e8eaf0;--mut:#8a90a0;--acc:#5ad17a;--hot:#ff6a3d}
  *{box-sizing:border-box} html,body{margin:0;height:100%;background:var(--bg);color:var(--txt);font:14px/1.4 system-ui,Segoe UI,Roboto,sans-serif;overflow:hidden}
  #c{position:absolute;inset:0;width:100%;height:100%;display:block}
  #hud{position:absolute;left:16px;top:14px;pointer-events:none}
  #hud h1{margin:0;font-size:16px;font-weight:600;letter-spacing:.02em}
  #hud .sub{color:var(--mut);font-size:12px;margin-top:2px}
  #hud .now{margin-top:10px;font-size:13px}
  #hud .now b{color:var(--acc)}
  #side{position:absolute;right:0;top:0;bottom:0;width:260px;background:var(--panel);border-left:1px solid var(--line);display:flex;flex-direction:column}
  #side h2{margin:0;padding:14px 16px 8px;font-size:12px;text-transform:uppercase;letter-spacing:.08em;color:var(--mut)}
  #moves{flex:1;overflow:auto;padding:0 8px 8px}
  .mv{display:flex;gap:10px;align-items:center;padding:7px 8px;border-radius:6px;cursor:pointer;color:var(--mut)}
  .mv:hover{background:#1f2430}
  .mv.on{background:#203528;color:var(--txt)}
  .mv.done{color:var(--txt)}
  .mv .n{width:22px;height:22px;border-radius:50%;background:#2a2f3a;display:grid;place-items:center;font-size:11px;font-weight:600;flex:none}
  .mv.on .n{background:var(--acc);color:#0f1115}
  .mv .limb{font-weight:600;width:26px}
  .mv .dot{width:12px;height:12px;border-radius:50%;border:1px solid #0008;flex:none}
  .mv .t{margin-left:auto;font-size:11px;color:var(--mut)}
  #bar{position:absolute;left:0;right:260px;bottom:0;padding:12px 16px;background:linear-gradient(transparent,#0f1115 40%);display:flex;gap:10px;align-items:center}
  button{background:#1f2430;color:var(--txt);border:1px solid var(--line);border-radius:6px;padding:6px 10px;cursor:pointer;font:inherit}
  button:hover{background:#2a3040} button.on{border-color:var(--acc);color:var(--acc)}
  input[type=range]{flex:1;accent-color:var(--acc)}
  #time{width:86px;text-align:right;font-variant-numeric:tabular-nums;color:var(--mut);font-size:12px}
  .views{display:flex;gap:4px}
  @media (max-width:720px){#side{display:none}#bar{right:0}}
</style></head><body>
<canvas id="c"></canvas>
<div id="hud"><h1>BetaScan · reconstructed send</h1><div class="sub" id="sub"></div><div class="now" id="now"></div></div>
<div id="side"><h2>Beta · move list</h2><div id="moves"></div></div>
<div id="bar">
  <button id="play">Play</button>
  <input id="seek" type="range" min="0" max="1000" value="0">
  <span id="time">0.0 s</span>
  <button id="speed">1×</button>
  <div class="views"><button data-v="front">Front</button><button data-v="side">Side</button><button data-v="iso">Iso</button><button id="follow">Follow</button></div>
  <button id="ghost">Ghosts</button>
</div>
<script type="importmap">{"imports":{"three":"https://unpkg.com/three@0.160.0/build/three.module.js","three/addons/":"https://unpkg.com/three@0.160.0/examples/jsm/"}}</script>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
const S = __SCENE__;
const WALL_IMG = "__WALL__";
const fps = S.fps, N = S.frames.length, pxm = S.px_per_m, tilt = THREE.MathUtils.degToRad(S.tilt_deg || 0);
const WW = S.pano_size[0] / pxm, WH = S.pano_size[1] / pxm;
const endT = (S.top_t != null ? Math.min(N / fps, S.top_t + 1.5) : N / fps);

// ---------- renderer / scene ----------
const canvas = document.getElementById('c');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x0f1115); scene.fog = new THREE.Fog(0x0f1115, 14, 30);
const camera = new THREE.PerspectiveCamera(45, 1, 0.05, 100);
const controls = new OrbitControls(camera, canvas); controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xdfe6ff, 0x30241c, 0.9));
const sun = new THREE.DirectionalLight(0xffffff, 1.6); sun.position.set(4, 8, 7); sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048); sun.shadow.camera.left = -6; sun.shadow.camera.right = 6; sun.shadow.camera.top = 6; sun.shadow.camera.bottom = -6;
scene.add(sun);

// ---------- wall (tilted group: x=u right, y=v up, z=w out of the wall) ----------
const wall = new THREE.Group(); wall.rotation.x = tilt; scene.add(wall);
const tex = new THREE.TextureLoader().load(WALL_IMG); tex.colorSpace = THREE.SRGBColorSpace;
const plane = new THREE.Mesh(new THREE.PlaneGeometry(WW, WH), new THREE.MeshStandardMaterial({ map: tex, roughness: 0.95 }));
plane.position.set(WW / 2, -WH / 2, -0.012); plane.receiveShadow = true; wall.add(plane);
// edge slab so the wall has thickness from the side
const slab = new THREE.Mesh(new THREE.BoxGeometry(WW, WH, 0.12), new THREE.MeshStandardMaterial({ color: 0x2b2f38, roughness: 1 }));
slab.position.set(WW / 2, -WH / 2, -0.075); wall.add(slab);

const holdMeshes = [];
const moveByHold = {}; for (const m of S.moves) (moveByHold[m.hold] ||= []).push(m.n);
S.holds.forEach((h, i) => {
  const r = Math.max(h.rm, 0.06);
  const geo = new THREE.SphereGeometry(1, 24, 16);
  const mat = new THREE.MeshStandardMaterial({ color: h.color, roughness: 0.6, emissive: h.color, emissiveIntensity: h.used ? 0.15 : 0 });
  const m = new THREE.Mesh(geo, mat); m.scale.set(r, r * 0.85, r * 0.55); m.position.set(h.u, h.v, 0); m.castShadow = true; m.receiveShadow = true;
  if (!h.used) { mat.transparent = true; mat.opacity = 0.55; }
  wall.add(m); holdMeshes.push(m);
  if (h.used) wall.add(label(moveByHold[i].join('·'), h.u, h.v + r + 0.09, 0.06));
});
function label(text, x, y, z) {
  const c = document.createElement('canvas'); c.width = 256; c.height = 96; const g = c.getContext('2d');
  g.fillStyle = 'rgba(15,17,21,.85)'; roundRect(g, 8, 8, 240, 80, 24); g.fill();
  g.fillStyle = '#5ad17a'; g.font = '600 48px system-ui'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(text, 128, 50);
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), depthTest: false }));
  sp.scale.set(0.34, 0.13, 1); sp.position.set(x, y, z); sp.renderOrder = 10; return sp;
}
function roundRect(g, x, y, w, h, r) { g.beginPath(); g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r); g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath(); }

// floor
const floorY = -WH;
const floor = new THREE.Mesh(new THREE.PlaneGeometry(40, 40), new THREE.MeshStandardMaterial({ color: 0x1a1d25, roughness: 1 }));
floor.rotation.x = -Math.PI / 2; floor.position.set(WW / 2, floorY * Math.cos(tilt) - 0.02, 2); floor.receiveShadow = true; scene.add(floor);
const grid = new THREE.GridHelper(40, 40, 0x2a2f3a, 0x22262f); grid.position.copy(floor.position); grid.position.y += 0.005; scene.add(grid);

// ---------- climber (capsule mannequin) ----------
const SEG = [[11,13],[13,15],[12,14],[14,16],[23,25],[25,27],[24,26],[26,28],[11,12],[23,24],[27,31],[28,32],[15,19],[16,20]];
const RAD = { '11-13':.045,'13-15':.04,'12-14':.045,'14-16':.04,'23-25':.065,'25-27':.055,'24-26':.065,'26-28':.055,'11-12':.05,'23-24':.06,'27-31':.035,'28-32':.035,'15-19':.03,'16-20':.03 };
const LIMB_JOINT = { LH: 19, RH: 20, LF: 31, RF: 32 };
function makeFigure(opacity) {
  const g = new THREE.Group();
  const base = new THREE.MeshStandardMaterial({ color: 0xf2a65a, roughness: 0.5, transparent: opacity < 1, opacity, depthWrite: opacity === 1 });
  const parts = {};
  for (const [a, b] of SEG) {
    const m = new THREE.Mesh(new THREE.CapsuleGeometry(1, 1, 4, 12), base.clone()); m.castShadow = opacity === 1; g.add(m); parts[a + '-' + b] = m;
  }
  const torso = new THREE.Mesh(new THREE.CapsuleGeometry(1, 1, 6, 16), base.clone()); torso.castShadow = opacity === 1; g.add(torso); parts.torso = torso;
  const head = new THREE.Mesh(new THREE.SphereGeometry(0.11, 24, 16), base.clone()); head.castShadow = opacity === 1; g.add(head); parts.head = head;
  const hands = {}; for (const k in LIMB_JOINT) { const s = new THREE.Mesh(new THREE.SphereGeometry(0.05, 16, 12), base.clone()); g.add(s); hands[k] = s; }
  wall.add(g); return { g, parts, hands, base };
}
const up = new THREE.Vector3(0, 1, 0), tmpA = new THREE.Vector3(), tmpB = new THREE.Vector3(), dir = new THREE.Vector3();
function setCapsule(mesh, a, b, r) {
  tmpA.set(a[0], a[1], a[2]); tmpB.set(b[0], b[1], b[2]); dir.subVectors(tmpB, tmpA); const len = Math.max(dir.length(), 0.01);
  mesh.position.copy(tmpA).addScaledVector(dir, 0.5); mesh.quaternion.setFromUnitVectors(up, dir.normalize());
  mesh.scale.set(r, Math.max(len / 2 - r, 0.005) , r); // capsule: radius r, cylinder length 2*(scale.y)
}
function poseFigure(fig, J, contacts) {
  for (const [a, b] of SEG) setCapsule(fig.parts[a + '-' + b], J[a], J[b], RAD[a + '-' + b]);
  const sm = mid(J[11], J[12]), hm = mid(J[23], J[24]);
  setCapsule(fig.parts.torso, sm, hm, 0.11);
  const nose = J[0], neck = sm; fig.parts.head.position.set(neck[0] * 0.3 + nose[0] * 0.7, neck[1] * 0.3 + nose[1] * 0.7 + 0.03, neck[2] * 0.3 + nose[2] * 0.7);
  for (const k in LIMB_JOINT) { const j = J[LIMB_JOINT[k]]; const s = fig.hands[k]; s.position.set(j[0], j[1], j[2]);
    const on = contacts && contacts[k] != null; s.material.color.set(on ? 0x5ad17a : 0xf2a65a); s.material.emissive.set(on ? 0x2f8f4a : 0x000000); }
}
const mid = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
const fig = makeFigure(1);

// ghosts at each move start
const ghosts = new THREE.Group(); ghosts.visible = false; wall.add(ghosts);
for (const m of S.moves) { const f = S.frames[Math.min(N - 1, Math.round(m.t0 * fps))]; if (!f) continue; const gf = makeFigure(0.18); poseFigure(gf, f, null); ghosts.add(gf.g); }

// ---------- camera presets ----------
const centre = new THREE.Vector3(WW / 2, -WH / 2 * Math.cos(tilt), 0);
const views = { front: [WW / 2, -WH / 2 + 0.5, 7.5], side: [WW / 2 + 7, -WH / 2 + 0.5, 0.8], iso: [WW / 2 + 4.5, -WH / 2 + 2.2, 5.5] };
let follow = false;
function setView(v) { camera.position.set(...views[v]); controls.target.copy(centre); follow = false; document.getElementById('follow').classList.remove('on'); }
setView('iso');

// ---------- playback ----------
let t = 0, playing = false, speed = 1, last = performance.now(), lastW = 0, lastH = 0;
const speeds = [0.25, 0.5, 1, 2];
const playBtn = document.getElementById('play'), seek = document.getElementById('seek'), timeEl = document.getElementById('time'), nowEl = document.getElementById('now');
document.getElementById('sub').textContent = `${S.holds.length} holds detected · ${S.moves.length} moves · wall ${S.tilt_deg.toFixed(0)}° overhang (estimated) · ${WH.toFixed(1)} m tall`;
playBtn.onclick = () => { playing = !playing; playBtn.textContent = playing ? 'Pause' : 'Play'; if (playing && t >= endT - 0.05) t = 0; };
seek.oninput = () => { t = seek.value / 1000 * endT; playing = false; playBtn.textContent = 'Play'; };
document.getElementById('speed').onclick = e => { speed = speeds[(speeds.indexOf(speed) + 1) % speeds.length]; e.target.textContent = speed + '×'; };
document.querySelectorAll('[data-v]').forEach(b => b.onclick = () => setView(b.dataset.v));
document.getElementById('follow').onclick = e => { follow = !follow; e.target.classList.toggle('on', follow); };
document.getElementById('ghost').onclick = e => { ghosts.visible = !ghosts.visible; e.target.classList.toggle('on', ghosts.visible); };
addEventListener('keydown', e => { if (e.code === 'Space') { e.preventDefault(); playBtn.click(); } });

// move list
const mvEl = document.getElementById('moves');
const rows = S.moves.map(m => { const d = document.createElement('div'); d.className = 'mv';
  d.innerHTML = `<span class="n">${m.n}</span><span class="limb">${m.limb}</span><span class="dot" style="background:${S.holds[m.hold].color}"></span><span>hold ${m.hold}</span><span class="t">${m.t0.toFixed(1)} s</span>`;
  d.onclick = () => { t = m.t0; playing = false; playBtn.textContent = 'Play'; }; mvEl.appendChild(d); return d; });

function contactsAt(time) { const c = {}; for (const m of S.moves) if (time >= m.t0 && time <= m.t1) c[m.limb] = m; return c; }
function frameAt(time) { let i = Math.round(time * fps); i = Math.max(0, Math.min(N - 1, i)); let k = i; while (k >= 0 && !S.frames[k]) k--; if (k < 0) { k = i; while (k < N && !S.frames[k]) k++; } return S.frames[Math.min(k, N - 1)]; }

function tick(now) {
  const dt = (now - last) / 1000; last = now;
  if (playing) { t += dt * speed; if (t >= endT) { t = endT; playing = false; playBtn.textContent = 'Replay'; } }
  const J = frameAt(t); const c = contactsAt(t);
  if (J) { poseFigure(fig, J, c);
    if (follow) { const hm = mid(J[23], J[24]); const p = new THREE.Vector3(hm[0], hm[1], hm[2]).applyMatrix4(wall.matrixWorld); controls.target.lerp(p, 0.08); const want = p.clone().add(new THREE.Vector3(2.2, 0.6, 4.2)); camera.position.lerp(want, 0.04); }
  }
  seek.value = Math.round(t / endT * 1000); timeEl.textContent = t.toFixed(1) + ' s';
  let cur = null; rows.forEach((r, i) => { const m = S.moves[i]; const on = t >= m.t0 && t <= m.t1; r.classList.toggle('on', on); r.classList.toggle('done', t > m.t1); if (on) cur = r; });
  if (cur && playing) cur.scrollIntoView({ block: 'nearest' });
  nowEl.innerHTML = ['LH', 'RH', 'LF', 'RF'].map(k => `${k} → ${c[k] ? '<b>hold ' + c[k].hold + '</b>' : '<span style="color:#8a90a0">free</span>'}`).join(' &nbsp; ');
  const w = canvas.clientWidth, h = canvas.clientHeight; if (w !== lastW || h !== lastH) { lastW = w; lastH = h; renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); }
  controls.update(); renderer.render(scene, camera); requestAnimationFrame(tick);
}
requestAnimationFrame(tick);
</script></body></html>
"""

def main(src):
    src = Path(src)
    scene = json.loads(src.with_suffix(".scene.json").read_text())
    img = base64.b64encode(src.with_suffix(".wall.jpg").read_bytes()).decode()
    html = TEMPLATE.replace("__SCENE__", json.dumps(scene, separators=(",", ":"))).replace("__WALL__", "data:image/jpeg;base64," + img)
    out = src.with_suffix(".betascan.html")
    out.write_text(html, encoding="utf-8")
    print("wrote", out, f"{out.stat().st_size/1e6:.1f} MB")

if __name__ == "__main__":
    main(sys.argv[1])
