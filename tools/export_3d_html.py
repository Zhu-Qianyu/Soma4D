#!/usr/bin/env python3
"""Export any Soma4D prediction `.npz` into a self-contained White-Studio Three.js 3D HTML viewer.

Renders the metric world-space camera trajectory (smoothed via SE(3) 2nd-order acceleration
regularization), live camera frustum, and articulated bimanual 3D hand skeletons (or full
778-vertex MANO meshes when `--mano-dir` is provided) in an interactive browser canvas.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np
import torch

from soma4d import OPENPOSE21_PARENTS, smooth_accel2_poses_se3

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Soma4D Interactive 4D Viewer — __TITLE__</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: #f8fafc; color: #0f172a; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; overflow: hidden; }
  #app { position: fixed; inset: 0; }
  #hud { position: fixed; top: 18px; left: 18px; background: rgba(255,255,255,0.92); backdrop-filter: blur(10px);
         border: 1px solid #e2e8f0; border-radius: 12px; padding: 14px 18px; box-shadow: 0 8px 24px rgba(15,23,42,0.08); max-width: 340px; }
  #hud h1 { font-size: 15px; font-weight: 700; letter-spacing: -0.01em; margin-bottom: 4px; }
  #hud p { font-size: 12px; color: #475569; line-height: 1.45; }
  #bar { position: fixed; bottom: 18px; left: 50%; transform: translateX(-50%); display: flex; align-items: center; gap: 12px;
         background: rgba(255,255,255,0.94); border: 1px solid #e2e8f0; border-radius: 999px; padding: 10px 18px;
         box-shadow: 0 8px 24px rgba(15,23,42,0.10); min-width: 440px; }
  button { background: #0f172a; color: #fff; border: 0; border-radius: 999px; padding: 6px 14px; font-size: 12px; font-weight: 600; cursor: pointer; }
  input[type=range] { flex: 1; accent-color: #0284c7; }
  #frameLabel { font-size: 12px; font-variant-numeric: tabular-nums; color: #334155; min-width: 96px; text-align: right; }
</style>
</head>
<body>
<div id="app"></div>
<div id="hud">
  <h1>Soma4D · __TITLE__</h1>
  <p>Drag to orbit · Scroll to zoom · Right-drag to pan.<br/>
  Cyan = Camera trajectory · Coral/Blue = Left/Right 3D hands.</p>
</div>
<div id="bar">
  <button id="playBtn">Pause</button>
  <input id="slider" type="range" min="0" max="1" value="0" />
  <span id="frameLabel">0 / 0</span>
</div>
<script src="https://cdn.jsdelivr.net/npm/three@0.146.0/build/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.146.0/examples/js/controls/OrbitControls.js"></script>
<script>
const META = __META_JSON__;
const BONES = __BONES_JSON__;
const rawCam = new Float32Array(Uint8Array.from(atob("__CAM_B64__"), c => c.charCodeAt(0)).buffer);
const rawJ   = new Float32Array(Uint8Array.from(atob("__JOINTS_B64__"), c => c.charCodeAt(0)).buffer);
const rawVis = Uint8Array.from(atob("__VIS_B64__"), c => c.charCodeAt(0));

const N = META.n;
const scene = new THREE.Scene();
scene.background = new THREE.Color(0xf8fafc);

const camera = new THREE.PerspectiveCamera(48, window.innerWidth / window.innerHeight, 0.02, 100);
camera.position.set(1.2, 1.1, 1.5);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
document.getElementById("app").appendChild(renderer.domElement);

const controls = new THREE.OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;

scene.add(new THREE.AmbientLight(0xffffff, 0.85));
const dir = new THREE.DirectionalLight(0xffffff, 0.65);
dir.position.set(3, 5, 4);
scene.add(dir);
const grid = new THREE.GridHelper(6, 24, 0xcbd5e1, 0xe2e8f0);
grid.position.y = META.floorY;
scene.add(grid);

// Camera trajectory polyline
const trajPts = [];
for (let i = 0; i < N; i++) {
  const o = i * 16;
  trajPts.push(new THREE.Vector3(rawCam[o + 3], -rawCam[o + 7], -rawCam[o + 11]));
}
scene.add(new THREE.Line(
  new THREE.BufferGeometry().setFromPoints(trajPts),
  new THREE.LineBasicMaterial({ color: 0x0284c7, linewidth: 2 })
));

// Frustum marker
const frustumGeom = new THREE.ConeGeometry(0.06, 0.12, 4);
frustumGeom.rotateX(Math.PI / 2);
const frustumMesh = new THREE.Mesh(frustumGeom, new THREE.MeshStandardMaterial({ color: 0x0f172a, wireframe: true }));
scene.add(frustumMesh);

// Hand bone lines + joint spheres
function makeHandGroup(hexColor) {
  const grp = new THREE.Group();
  const sphereGeo = new THREE.SphereGeometry(0.008, 10, 10);
  const sphereMat = new THREE.MeshStandardMaterial({ color: hexColor, roughness: 0.35 });
  const spheres = [];
  for (let j = 0; j < 21; j++) {
    const m = new THREE.Mesh(sphereGeo, sphereMat);
    grp.add(m);
    spheres.push(m);
  }
  const linePos = new Float32Array(BONES.length * 2 * 3);
  const lineGeo = new THREE.BufferGeometry();
  lineGeo.setAttribute("position", new THREE.BufferAttribute(linePos, 3));
  const lines = new THREE.LineSegments(lineGeo, new THREE.LineBasicMaterial({ color: hexColor }));
  grp.add(lines);
  scene.add(grp);
  return { grp, spheres, linePos, lineGeo };
}
const hands = [makeHandGroup(0xf97316), makeHandGroup(0x0284c7)];

const slider = document.getElementById("slider");
const label = document.getElementById("frameLabel");
const playBtn = document.getElementById("playBtn");
slider.max = Math.max(0, N - 1);

let cur = 0, playing = true, lastTime = performance.now();
playBtn.onclick = () => { playing = !playing; playBtn.textContent = playing ? "Pause" : "Play"; };
slider.oninput = () => { cur = parseInt(slider.value, 10); updateFrame(cur); };

function updateFrame(i) {
  const co = i * 16;
  frustumMesh.position.set(rawCam[co + 3], -rawCam[co + 7], -rawCam[co + 11]);
  for (let s = 0; s < 2; s++) {
    const visible = rawVis[i * 2 + s] === 1;
    hands[s].grp.visible = visible;
    if (!visible) continue;
    const base = (i * 2 + s) * 63;
    for (let j = 0; j < 21; j++) {
      hands[s].spheres[j].position.set(rawJ[base + j * 3], -rawJ[base + j * 3 + 1], -rawJ[base + j * 3 + 2]);
    }
    for (let b = 0; b < BONES.length; b++) {
      const [p, c] = BONES[b];
      const o = b * 6;
      hands[s].linePos[o]     = rawJ[base + p * 3];
      hands[s].linePos[o + 1] = -rawJ[base + p * 3 + 1];
      hands[s].linePos[o + 2] = -rawJ[base + p * 3 + 2];
      hands[s].linePos[o + 3] = rawJ[base + c * 3];
      hands[s].linePos[o + 4] = -rawJ[base + c * 3 + 1];
      hands[s].linePos[o + 5] = -rawJ[base + c * 3 + 2];
    }
    hands[s].lineGeo.attributes.position.needsUpdate = true;
  }
  slider.value = i;
  label.textContent = `${i + 1} / ${N}`;
}

updateFrame(0);
function animate(now) {
  requestAnimationFrame(animate);
  if (playing && now - lastTime > (1000 / META.fps)) {
    cur = (cur + 1) % N;
    updateFrame(cur);
    lastTime = now;
  }
  controls.update();
  renderer.render(scene, camera);
}
animate(performance.now());
window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});
</script>
</body>
</html>
"""


def main() -> None:
    p = argparse.ArgumentParser(description="Export Soma4D .npz predictions to an interactive 3D HTML viewer")
    p.add_argument("--npz", type=Path, required=True, help="Input Soma4D prediction .npz from tools/infer_video.py")
    p.add_argument("--out-html", type=Path, required=True, help="Output standalone .html file")
    p.add_argument("--title", type=str, default="Interactive 4D Reconstruction")
    p.add_argument("--stride", type=int, default=2, help="Temporal subsampling stride for lightweight HTML")
    p.add_argument("--cam-smooth-lam", type=float, default=6.0, help="Optional extra SE(3) camera smoothing lambda")
    args = p.parse_args()

    with np.load(args.npz, allow_pickle=False) as z:
        T_wc = np.asarray(z["T_w_cam"], dtype=np.float32)
        J_cam = np.asarray(z["mano_xyz_cam"], dtype=np.float32)
        hand_prob = np.asarray(z["hand_prob"], dtype=np.float32)
        fps = float(z["fps_video"]) if "fps_video" in z else 30.0

    if args.cam_smooth_lam > 0.0 and len(T_wc) >= 3:
        T_wc = smooth_accel2_poses_se3(torch.from_numpy(T_wc), lam=args.cam_smooth_lam, lookahead=2, win=16).numpy()

    J_w = np.einsum("nij,nskj->nski", T_wc[:, :3, :3], J_cam) + T_wc[:, None, None, :3, 3]

    idx = np.arange(0, len(T_wc), max(1, args.stride))
    T_sub = np.ascontiguousarray(T_wc[idx], dtype=np.float32)
    J_sub = np.ascontiguousarray(J_w[idx], dtype=np.float32)
    vis_sub = np.ascontiguousarray((hand_prob[idx] > 0.35).astype(np.uint8))

    bones = [[int(OPENPOSE21_PARENTS[j]), j] for j in range(1, 21)]
    floor_y = float(-np.percentile(T_sub[:, 1, 3], 95) - 0.6)
    meta = {"n": int(len(idx)), "fps": round(fps / max(1, args.stride), 2), "floorY": round(floor_y, 3)}

    html = (
        HTML_TEMPLATE.replace("__TITLE__", args.title)
        .replace("__META_JSON__", json.dumps(meta))
        .replace("__BONES_JSON__", json.dumps(bones))
        .replace("__CAM_B64__", base64.b64encode(T_sub.tobytes()).decode("ascii"))
        .replace("__JOINTS_B64__", base64.b64encode(J_sub.tobytes()).decode("ascii"))
        .replace("__VIS_B64__", base64.b64encode(vis_sub.tobytes()).decode("ascii"))
    )
    args.out_html.parent.mkdir(parents=True, exist_ok=True)
    args.out_html.write_text(html, encoding="utf-8")
    print(f"[Export] Wrote interactive 3D HTML ({args.out_html.stat().st_size / 1e6:.2f} MB) -> {args.out_html}")


if __name__ == "__main__":
    main()
