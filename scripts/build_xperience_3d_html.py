#!/usr/bin/env python3
"""Build a 100% offline, self-contained White-Studio Three.js Interactive 3D HTML Viewer
for Soma4D-Final's 4.85-minute (5,820-frame) Zero-Shot bare-hand Xperience-10M reconstruction.

Inlines Three.js r128 UMD + OrbitControls.js + gzipped base64 3D bundle so double-clicking
the HTML file works instantaneously on `file://` with zero internet or server required!
"""
from __future__ import annotations

import argparse
import base64
import json
import gzip
from pathlib import Path


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Soma4D · 4.85-Min Zero-Shot 4D Reconstruction (Interactive 3D)</title>
<style>
  :root {
    --bg: #f6f9fc;
    --panel: rgba(255, 255, 255, 0.86);
    --border: rgba(15, 42, 74, 0.11);
    --ink: #0f2540;
    --muted: #5a6d84;
    --teal: #0d9488;
    --blue: #0284c7;
    --coral: #e11d48;
    --orange: #f97316;
    --gold: #d97706;
    --shadow: 0 8px 28px rgba(15, 37, 64, 0.08);
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%; height: 100%; overflow: hidden;
    background: var(--bg);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", "PingFang SC", "Helvetica Neue", sans-serif;
    color: var(--ink);
    -webkit-font-smoothing: antialiased;
  }
  #canvas-wrap { position: fixed; inset: 0; }
  canvas { display: block; }

  .glass {
    background: var(--panel);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid var(--border);
    border-radius: 14px;
    box-shadow: var(--shadow);
  }

  /* Top-Left Title & Scene Info */
  #hud-title {
    position: fixed; top: 16px; left: 16px; z-index: 10;
    padding: 12px 16px; max-width: 440px;
  }
  .badge-row { display: flex; align-items: center; gap: 8px; margin-bottom: 4px; }
  .pill-brand {
    font-size: 11px; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase;
    padding: 3px 8px; border-radius: 999px;
    background: #0f2540; color: #fff;
  }
  .pill-zero {
    font-size: 11px; font-weight: 600; padding: 3px 8px; border-radius: 999px;
    background: rgba(13, 148, 136, 0.12); color: var(--teal);
  }
  #hud-title h1 { font-size: 16px; font-weight: 700; line-height: 1.25; color: var(--ink); }
  #hud-title p { font-size: 12px; color: var(--muted); margin-top: 3px; line-height: 1.35; }

  /* Top-Right Live Telemetry + Sparkline */
  #hud-metrics {
    position: fixed; top: 16px; right: 16px; z-index: 10;
    padding: 12px 15px; width: 320px;
  }
  .m-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px 12px; }
  .m-item .lbl { font-size: 10.5px; color: var(--muted); font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }
  .m-item .val { font-size: 17px; font-weight: 700; font-variant-numeric: tabular-nums; margin-top: 1px; }
  .val.teal { color: var(--teal); }
  .val.coral { color: var(--coral); }
  .val.ink { color: var(--ink); }
  .m-sub { font-size: 10.5px; color: var(--muted); font-weight: 500; }
  #spark-wrap {
    margin-top: 10px; padding-top: 8px; border-top: 1px solid var(--border);
  }
  .spark-hdr { display: flex; justify-content: space-between; font-size: 10.5px; color: var(--muted); margin-bottom: 4px; }
  #sparkline { width: 100%; height: 64px; border-radius: 8px; background: rgba(241, 245, 249, 0.75); }

  /* Left-Center Layer & View Controls */
  #hud-controls {
    position: fixed; top: 126px; left: 16px; z-index: 10;
    padding: 10px 12px; width: 224px;
    display: flex; flex-direction: column; gap: 8px;
  }
  .sec-lbl {
    font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em;
    color: var(--muted); margin-bottom: 2px;
  }
  .toggle-list { display: flex; flex-direction: column; gap: 5px; }
  .t-btn {
    display: flex; align-items: center; justify-content: space-between;
    padding: 5px 9px; border-radius: 8px; border: 1px solid var(--border);
    background: rgba(255,255,255,0.7); cursor: pointer; font-size: 12px; font-weight: 500; color: var(--ink);
    transition: all 0.15s ease;
  }
  .t-btn:hover { background: #fff; border-color: rgba(15, 37, 64, 0.25); }
  .t-btn.off { opacity: 0.45; }
  .t-left { display: flex; align-items: center; gap: 7px; }
  .dot { width: 9px; height: 9px; border-radius: 50%; flex-shrink: 0; }
  .dot.dashed { border: 2px dashed #475569; background: transparent; }

  .cam-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 5px; }
  .v-btn {
    padding: 5px 6px; border-radius: 7px; border: 1px solid var(--border);
    background: rgba(248, 250, 252, 0.9); cursor: pointer;
    font-size: 11px; font-weight: 600; color: var(--ink);
    transition: all 0.15s ease;
  }
  .v-btn:hover { background: #0f2540; color: #fff; border-color: #0f2540; }

  .slider-row { display: flex; align-items: center; justify-content: space-between; gap: 8px; font-size: 11px; color: var(--muted); }
  .slider-row input { width: 100px; accent-color: var(--teal); }

  /* Bottom-Left Synchronized First-Person RGB PiP */
  #pip-card {
    position: fixed; bottom: 84px; left: 16px; z-index: 10;
    padding: 8px; width: 224px;
  }
  #pip-card .pip-hdr {
    display: flex; justify-content: space-between; align-items: center;
    font-size: 10.5px; font-weight: 700; color: var(--ink); margin-bottom: 6px;
  }
  #pip-img {
    width: 100%; aspect-ratio: 1 / 1; object-fit: cover;
    border-radius: 8px; display: block; background: #0f172a;
    border: 1px solid var(--border);
  }
  .pip-cap { font-size: 10px; color: var(--muted); margin-top: 5px; display: flex; justify-content: space-between; }

  /* Bottom Playback Scrubber Bar */
  #hud-play {
    position: fixed; bottom: 16px; left: 50%; transform: translateX(-50%); z-index: 10;
    padding: 10px 16px; width: min(820px, calc(100vw - 32px));
    display: flex; align-items: center; gap: 12px;
  }
  #play-btn {
    width: 34px; height: 34px; border-radius: 50%; border: none; cursor: pointer;
    background: #0f2540; color: #fff; font-size: 13px; font-weight: 700;
    display: flex; align-items: center; justify-content: center; flex-shrink: 0;
    transition: transform 0.12s ease, background 0.15s ease;
  }
  #play-btn:hover { background: var(--teal); transform: scale(1.05); }
  #time-readout {
    font-size: 12.5px; font-weight: 700; font-variant-numeric: tabular-nums;
    min-width: 118px; color: var(--ink);
  }
  #scrubber { flex: 1; accent-color: var(--teal); cursor: pointer; height: 5px; }
  .spd-group { display: flex; gap: 4px; }
  .spd-btn {
    padding: 4px 7px; border-radius: 6px; border: 1px solid var(--border);
    background: rgba(255,255,255,0.7); cursor: pointer;
    font-size: 11px; font-weight: 700; color: var(--muted);
  }
  .spd-btn.active { background: var(--teal); color: #fff; border-color: var(--teal); }

  /* Loading Splash */
  #loader {
    position: fixed; inset: 0; z-index: 99;
    background: var(--bg);
    display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 10px;
    transition: opacity 0.35s ease;
  }
  .spinner {
    width: 34px; height: 34px; border: 3px solid rgba(13,148,136,0.18);
    border-top-color: var(--teal); border-radius: 50%;
    animation: spin 0.8s linear infinite;
  }
  @keyframes spin { to { transform: rotate(360deg); } }

  /* Subtle Hint Bottom-Right */
  #hint {
    position: fixed; bottom: 84px; right: 16px; z-index: 9;
    padding: 6px 10px; font-size: 11px; color: var(--muted);
  }
</style>
</head>
<body>
<div id="loader">
  <div class="spinner"></div>
  <div style="font-size:13px;font-weight:600;color:#0f2540;">Unpacking 4.85-Min 4D World Scene &amp; Bare-Hand MANO Meshes…</div>
</div>

<div id="canvas-wrap"></div>

<!-- Top-Left Title -->
<div id="hud-title" class="glass">
  <div class="badge-row">
    <span class="pill-brand">Soma4D-Final</span>
    <span class="pill-zero">Zero-Shot · Bare Hands · 100% Blind</span>
  </div>
  <h1>4.85-Minute Uncut Egocentric 4D Reconstruction</h1>
  <p id="sub-meta">Xperience-10M Pour-Over Coffee · 5,820 frames · Constant 600.1 MB KV-Cache</p>
</div>

<!-- Left Controls -->
<div id="hud-controls" class="glass">
  <div class="sec-lbl">Scene Layers</div>
  <div class="toggle-list">
    <button class="t-btn" id="tog-on"><span class="t-left"><span class="dot" style="background:#0d9488;"></span>Soma4D (Anchors ON)</span><span>ON</span></button>
    <button class="t-btn" id="tog-off"><span class="t-left"><span class="dot" style="background:#e11d48;"></span>No Anchors (Drift OFF)</span><span>ON</span></button>
    <button class="t-btn" id="tog-gt"><span class="t-left"><span class="dot dashed"></span>Ground Truth SLAM</span><span>ON</span></button>
    <button class="t-btn" id="tog-hands"><span class="t-left"><span class="dot" style="background:linear-gradient(90deg,#0ea5e9,#f97316);"></span>Bimanual Bare Hands</span><span>ON</span></button>
    <button class="t-btn" id="tog-anc"><span class="t-left"><span class="dot" style="background:#d97706;"></span>Static Anchors (K=6)</span><span>ON</span></button>
    <button class="t-btn" id="tog-cloud"><span class="t-left"><span class="dot" style="background:#64748b;"></span>Metric Scene Cloud</span><span>ON</span></button>
    <button class="t-btn" id="tog-pip"><span class="t-left"><span class="dot" style="background:#0f2540;"></span>First-Person RGB PiP</span><span>ON</span></button>
  </div>
  <div class="slider-row">
    <span>Point Size</span>
    <input type="range" id="pt-size" min="0.6" max="3.2" step="0.1" value="1.5" />
  </div>
  <div class="sec-lbl" style="margin-top:2px;">Camera View</div>
  <div class="cam-grid">
    <button class="v-btn" id="view-studio">3/4 Studio</button>
    <button class="v-btn" id="view-top">Top-Down</button>
    <button class="v-btn" id="view-hands">Hands Close</button>
    <button class="v-btn" id="view-follow">Follow Ego</button>
  </div>
</div>

<!-- Top-Right Live Telemetry -->
<div id="hud-metrics" class="glass">
  <div class="m-grid">
    <div class="m-item">
      <div class="lbl">Soma4D ATE (ON)</div>
      <div class="val teal" id="m-ate-on">-- mm</div>
      <div class="m-sub" id="m-ate-on-avg">Mean: -- mm</div>
    </div>
    <div class="m-item">
      <div class="lbl">No Anchors (OFF)</div>
      <div class="val coral" id="m-ate-off">-- mm</div>
      <div class="m-sub" id="m-ate-ratio">Drift: --×</div>
    </div>
    <div class="m-item">
      <div class="lbl">World Hand / PA</div>
      <div class="val ink" id="m-hand">-- / --</div>
      <div class="m-sub" id="m-cam-f">Blind fx: --</div>
    </div>
    <div class="m-item">
      <div class="lbl">Memory / Speed</div>
      <div class="val ink" id="m-sys">600 MB</div>
      <div class="m-sub" id="m-fps">-- FPS</div>
    </div>
  </div>
  <div id="spark-wrap">
    <div class="spark-hdr">
      <span>Live Camera Drift (0:00 → 4:51)</span>
      <span id="lock-badge" style="color:#0d9488;font-weight:700;">● Anchor Locked</span>
    </div>
    <canvas id="sparkline" width="290" height="64"></canvas>
  </div>
</div>

<!-- Bottom-Left First-Person RGB Monitor -->
<div id="pip-card" class="glass">
  <div class="pip-hdr">
    <span>First-Person View (Bare Hands)</span>
    <span id="pip-frame" style="color:#0d9488;">f=0</span>
  </div>
  <img id="pip-img" alt="First-person view" />
  <div class="pip-cap">
    <span style="color:#0284c7;font-weight:600;">● Left Hand</span>
    <span style="color:#ea580c;font-weight:600;">● Right Hand</span>
  </div>
</div>

<!-- Bottom-Right Interaction Hint -->
<div id="hint" class="glass">Drag: Orbit · Scroll: Zoom · Right-Drag: Pan · Space: Play/Pause</div>

<!-- Bottom Playback Bar -->
<div id="hud-play" class="glass">
  <button id="play-btn" title="Play / Pause (Space)">❚❚</button>
  <div id="time-readout">00:00 / 04:51</div>
  <input type="range" id="scrubber" min="0" max="100" value="0" />
  <div class="spd-group">
    <button class="spd-btn" data-spd="1">1×</button>
    <button class="spd-btn" data-spd="4">4×</button>
    <button class="spd-btn active" data-spd="8">8×</button>
    <button class="spd-btn" data-spd="16">16×</button>
  </div>
</div>

<script>
__THREE_JS__
</script>
<script>
__ORBIT_CONTROLS_JS__
</script>
<script>
const BUNDLE_GZ_B64 = "__BUNDLE_GZ_B64__";

function b64ToUint8(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

async function gunzipJson(b64) {
  const bytes = b64ToUint8(b64);
  const ds = new DecompressionStream("gzip");
  const stream = new Blob([bytes]).stream().pipeThrough(ds);
  const txt = await new Response(stream).text();
  return JSON.parse(txt);
}

function decodeDeltaVerts(b64, M, scaleQ) {
  const u8 = b64ToUint8(b64);
  const dv = new Int16Array(u8.buffer, u8.byteOffset, u8.byteLength / 2);
  const stride = 778 * 3;
  const out = new Float32Array(M * stride);
  const invS = 1.0 / scaleQ;
  const acc = new Int32Array(stride);
  for (let m = 0; m < M; m++) {
    const base = m * stride;
    for (let k = 0; k < stride; k++) {
      acc[k] += dv[base + k];
      out[base + k] = acc[k] * invS;
    }
  }
  return out;
}

function makeFrustumMesh(colorHex, scale = 0.085, opacity = 1.0) {
  const grp = new THREE.Group();
  const z = scale * 1.15;
  const w = scale * 0.85;
  const h = scale * 0.85;
  const pts = [
    0,0,0, -w,-h,z,  0,0,0, w,-h,z,  0,0,0, w,h,z,  0,0,0, -w,h,z,
    -w,-h,z, w,-h,z,  w,-h,z, w,h,z,  w,h,z, -w,h,z,  -w,h,z, -w,-h,z
  ];
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
  const m = new THREE.LineBasicMaterial({ color: colorHex, transparent: opacity < 1, opacity });
  grp.add(new THREE.LineSegments(g, m));

  // Translucent image plane quad
  const pg = new THREE.PlaneGeometry(2 * w, 2 * h);
  const pm = new THREE.MeshBasicMaterial({
    color: colorHex, side: THREE.DoubleSide, transparent: true, opacity: opacity * 0.22, depthWrite: false
  });
  const plane = new THREE.Mesh(pg, pm);
  plane.position.set(0, 0, z);
  grp.add(plane);

  // Origin dot
  const sg = new THREE.SphereGeometry(scale * 0.16, 12, 12);
  const sm = new THREE.MeshBasicMaterial({ color: colorHex, transparent: opacity < 1, opacity });
  grp.add(new THREE.Mesh(sg, sm));
  return grp;
}

function fmtTime(sec) {
  const s = Math.max(0, Math.floor(sec));
  const mm = String(Math.floor(s / 60)).padStart(2, "0");
  const ss = String(s % 60).padStart(2, "0");
  return `${mm}:${ss}`;
}

(async function main() {
  const B = await gunzipJson(BUNDLE_GZ_B64);
  const S = B.stats;
  const M = B.num_sub;
  const scaleQ = B.scale_q;

  // Populate static summary HUD
  document.getElementById("sub-meta").textContent =
    `Xperience-10M Pour-Over Coffee · ${S.num_frames.toLocaleString()}f (${S.duration_min} min, ${S.path_m} m path) · Step ${S.step.toLocaleString()} EMA`;
  document.getElementById("m-ate-on-avg").textContent = `Mean: ${S.ate_on_all_mm} mm (Fin: ${S.ate_on_fin_mm})`;
  document.getElementById("m-ate-ratio").textContent = `Final Min: ${S.ate_ratio_fin}× lower`;
  document.getElementById("m-hand").textContent = `${S.world_hand_on_mm} / ${S.pa_mm} mm`;
  document.getElementById("m-cam-f").textContent = `Blind fx=${S.blind_fx} (GT ${S.gt_fx}, α=${S.blind_alpha})`;
  document.getElementById("m-sys").textContent = `${S.kv_mb} MB KV`;
  document.getElementById("m-fps").textContent = `${S.stream_fps} FPS (A5000) · 113 FPS (A100)`;

  const sc = document.getElementById("scrubber");
  sc.max = String(M - 1);

  // Decode quantized point cloud & delta MANO meshes
  const ptsU8 = b64ToUint8(B.pts_q_b64);
  const ptsI16 = new Int16Array(ptsU8.buffer, ptsU8.byteOffset, ptsU8.byteLength / 2);
  const ptsPos = new Float32Array(B.num_pts * 3);
  const invS = 1.0 / scaleQ;
  for (let i = 0; i < ptsPos.length; i++) ptsPos[i] = ptsI16[i] * invS;

  const rgbU8 = b64ToUint8(B.pts_rgb_b64);
  const ptsCol = new Float32Array(B.num_pts * 3);
  for (let i = 0; i < ptsCol.length; i++) ptsCol[i] = rgbU8[i] / 255.0;

  const vertsL = decodeDeltaVerts(B.vL_delta_b64, M, scaleQ);
  const vertsR = decodeDeltaVerts(B.vR_delta_b64, M, scaleQ);

  // Three.js Scene — Luminous White Studio
  const wrap = document.getElementById("canvas-wrap");
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xf6f9fc);

  const camera = new THREE.PerspectiveCamera(44, window.innerWidth / window.innerHeight, 0.02, 40.0);
  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  wrap.appendChild(renderer.domElement);

  const controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;

  // Soft studio lighting
  scene.add(new THREE.AmbientLight(0xffffff, 0.72));
  const dir1 = new THREE.DirectionalLight(0xffffff, 0.75);
  dir1.position.set(2.5, 4.5, 2.8);
  scene.add(dir1);
  const dir2 = new THREE.DirectionalLight(0xdbeafe, 0.35);
  dir2.position.set(-3.0, 2.0, -2.5);
  scene.add(dir2);

  // Subtle metric studio floor grid (0.5 m spacing)
  const grid = new THREE.GridHelper(6.0, 12, 0xcbd5e1, 0xe2e8f0);
  grid.position.y = -0.01;
  scene.add(grid);

  // 1. Static Metric Colored Scene Point Cloud
  const cloudGeo = new THREE.BufferGeometry();
  cloudGeo.setAttribute("position", new THREE.BufferAttribute(ptsPos, 3));
  cloudGeo.setAttribute("color", new THREE.BufferAttribute(ptsCol, 3));
  const cloudMat = new THREE.PointsMaterial({
    size: 0.015, vertexColors: true, sizeAttenuation: true, transparent: true, opacity: 0.92
  });
  const cloudObj = new THREE.Points(cloudGeo, cloudMat);
  scene.add(cloudObj);

  // Compute nice camera center from ON trajectory
  let cx = 0, cy = 0, cz = 0;
  for (let i = 0; i < M; i++) {
    cx += B.pos_on[i][0]; cy += B.pos_on[i][1]; cz += B.pos_on[i][2];
  }
  cx /= M; cy /= M; cz /= M;
  const studioTarget = new THREE.Vector3(cx, Math.max(0.25, cy - 0.35), cz);

  // 2. Trajectories (Full faint ghost + live progressive solid line)
  function buildTrail(posArr, colorHex, dashed = false, ghostOpacity = 0.16) {
    const flat = new Float32Array(M * 3);
    for (let i = 0; i < M; i++) {
      flat[3*i] = posArr[i][0]; flat[3*i+1] = posArr[i][1]; flat[3*i+2] = posArr[i][2];
    }
    const gGhost = new THREE.BufferGeometry();
    gGhost.setAttribute("position", new THREE.BufferAttribute(flat, 3));
    const mGhost = dashed
      ? new THREE.LineDashedMaterial({ color: colorHex, dashSize: 0.04, gapSize: 0.03, transparent: true, opacity: 0.48 })
      : new THREE.LineBasicMaterial({ color: colorHex, transparent: true, opacity: ghostOpacity });
    const lGhost = new THREE.Line(gGhost, mGhost);
    if (dashed) lGhost.computeLineDistances();

    const gLive = new THREE.BufferGeometry();
    gLive.setAttribute("position", new THREE.BufferAttribute(flat.slice(), 3));
    gLive.setDrawRange(0, 2);
    const mLive = dashed
      ? new THREE.LineDashedMaterial({ color: colorHex, dashSize: 0.035, gapSize: 0.025, transparent: true, opacity: 0.85 })
      : new THREE.LineBasicMaterial({ color: colorHex, linewidth: 2 });
    const lLive = new THREE.Line(gLive, mLive);
    if (dashed) lLive.computeLineDistances();

    const grp = new THREE.Group();
    grp.add(lGhost);
    grp.add(lLive);
    return { grp, gLive };
  }

  const trGT  = buildTrail(B.pos_gt,  0x334155, true, 0.35);
  const trON  = buildTrail(B.pos_on,  0x0d9488, false, 0.22);
  const trOFF = buildTrail(B.pos_off, 0xe11d48, false, 0.18);
  scene.add(trGT.grp, trON.grp, trOFF.grp);

  // Live Camera Frustums
  const frustumON = makeFrustumMesh(0x0d9488, 0.095, 1.0);
  const frustumOFF = makeFrustumMesh(0xe11d48, 0.085, 0.72);
  trON.grp.add(frustumON);
  trOFF.grp.add(frustumOFF);

  // 3. Static Anchors Group (golden frustums revealed at their promotion frame!)
  const ancGrp = new THREE.Group();
  const ancMeshes = [];
  for (let i = 0; i < B.anc_frames.length; i++) {
    const fm = makeFrustumMesh(0xd97706, 0.072, 0.92);
    const p = B.anc_pos[i], q = B.anc_quat[i];
    fm.position.set(p[0], p[1], p[2]);
    fm.quaternion.set(q[0], q[1], q[2], q[3]);
    fm.visible = (B.anc_frames[i] === 0);
    ancGrp.add(fm);
    ancMeshes.push({ mesh: fm, frame: B.anc_frames[i], pos: new THREE.Vector3(p[0], p[1], p[2]) });
  }
  // Dynamic anchor lock beam connecting live ON camera to nearest promoted anchor
  const beamGeo = new THREE.BufferGeometry();
  beamGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(6), 3));
  const beamLine = new THREE.Line(
    beamGeo,
    new THREE.LineBasicMaterial({ color: 0x0ea5e9, transparent: true, opacity: 0.7 })
  );
  ancGrp.add(beamLine);
  scene.add(ancGrp);

  // 4. Bimanual Bare-Hand 778-Vertex MANO Meshes (Left Cyan, Right Warm Coral)
  const handsGrp = new THREE.Group();
  function makeHandMesh(facesArr, colorHex) {
    const geo = new THREE.BufferGeometry();
    const pos = new Float32Array(778 * 3);
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geo.setIndex(facesArr);
    const mat = new THREE.MeshStandardMaterial({
      color: colorHex, roughness: 0.42, metalness: 0.05, side: THREE.DoubleSide
    });
    const mesh = new THREE.Mesh(geo, mat);
    return { mesh, geo, pos };
  }
  const handL = makeHandMesh(B.faces_L, 0x0ea5e9);
  const handR = makeHandMesh(B.faces_R, 0xf97316);
  handsGrp.add(handL.mesh, handR.mesh);
  scene.add(handsGrp);

  // Camera view presets
  let followMode = false;
  function setView(mode) {
    followMode = (mode === "follow");
    if (mode === "studio") {
      camera.position.set(studioTarget.x + 1.55, studioTarget.y + 1.45, studioTarget.z + 1.65);
      controls.target.copy(studioTarget);
    } else if (mode === "top") {
      camera.position.set(studioTarget.x, studioTarget.y + 3.2, studioTarget.z + 0.01);
      controls.target.copy(studioTarget);
    } else if (mode === "hands") {
      const p = B.pos_on[curIdx];
      camera.position.set(p[0] + 0.55, p[1] + 0.35, p[2] + 0.55);
      controls.target.set(p[0], p[1] - 0.32, p[2]);
    }
    controls.update();
  }
  let curIdx = 0;
  setView("studio");

  // Sparkline renderer
  const spCanvas = document.getElementById("sparkline");
  const spCtx = spCanvas.getContext("2d");
  const maxAte = Math.max(400, ...B.ate_off_sub);
  function drawSparkline(idx) {
    const W = spCanvas.width, H = spCanvas.height;
    spCtx.clearRect(0, 0, W, H);
    // Horizontal grid lines
    spCtx.strokeStyle = "rgba(100,116,139,0.16)";
    spCtx.lineWidth = 1;
    for (const frac of [0.25, 0.5, 0.75]) {
      const y = H * frac;
      spCtx.beginPath(); spCtx.moveTo(0, y); spCtx.lineTo(W, y); spCtx.stroke();
    }
    const drawCurve = (arr, col, lw) => {
      spCtx.strokeStyle = col; spCtx.lineWidth = lw;
      spCtx.beginPath();
      for (let i = 0; i <= idx; i++) {
        const x = (i / (M - 1)) * W;
        const y = H - 4 - (Math.min(arr[i], maxAte) / maxAte) * (H - 8);
        if (i === 0) spCtx.moveTo(x, y); else spCtx.lineTo(x, y);
      }
      spCtx.stroke();
    };
    drawCurve(B.ate_off_sub, "#e11d48", 1.8);
    drawCurve(B.ate_on_sub, "#0d9488", 2.2);
    // Cursor bar
    const cxP = (idx / (M - 1)) * W;
    spCtx.strokeStyle = "rgba(15,37,64,0.35)";
    spCtx.lineWidth = 1;
    spCtx.beginPath(); spCtx.moveTo(cxP, 0); spCtx.lineTo(cxP, H); spCtx.stroke();
  }

  // First-person RGB PiP binary search helper
  const pipImg = document.getElementById("pip-img");
  const pipLbl = document.getElementById("pip-frame");
  let lastPipK = -1;
  function updatePip(frameNum) {
    let lo = 0, hi = B.pip_frames.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (B.pip_frames[mid] <= frameNum) lo = mid; else hi = mid - 1;
    }
    if (lo !== lastPipK) {
      lastPipK = lo;
      pipImg.src = "data:image/jpeg;base64," + B.pip_jpegs[lo];
    }
    pipLbl.textContent = `f=${frameNum}`;
  }

  // Update scene to frame index `idx` (0 .. M-1)
  const totalSec = S.num_frames / S.fps_src;
  const totalStr = fmtTime(totalSec);
  const elTime = document.getElementById("time-readout");
  const elAteOn = document.getElementById("m-ate-on");
  const elAteOff = document.getElementById("m-ate-off");
  const elLock = document.getElementById("lock-badge");

  function setFrame(idx) {
    curIdx = Math.max(0, Math.min(M - 1, idx));
    sc.value = String(curIdx);
    const fNum = B.frames[curIdx];
    const sec = fNum / S.fps_src;
    elTime.textContent = `${fmtTime(sec)} / ${totalStr}`;
    elAteOn.textContent = `${B.ate_on_sub[curIdx].toFixed(1)} mm`;
    elAteOff.textContent = `${B.ate_off_sub[curIdx].toFixed(0)} mm`;

    // Trails draw range
    const cnt = Math.max(2, curIdx + 1);
    trGT.gLive.setDrawRange(0, cnt);
    trON.gLive.setDrawRange(0, cnt);
    trOFF.gLive.setDrawRange(0, cnt);

    // Camera frustums
    const po = B.pos_on[curIdx], qo = B.quat_on[curIdx];
    frustumON.position.set(po[0], po[1], po[2]);
    frustumON.quaternion.set(qo[0], qo[1], qo[2], qo[3]);

    const pf = B.pos_off[curIdx], qf = B.quat_off[curIdx];
    frustumOFF.position.set(pf[0], pf[1], pf[2]);
    frustumOFF.quaternion.set(qf[0], qf[1], qf[2], qf[3]);

    // Static anchors reveal & lock beam
    let nearestAnc = null, bestD = 1e9;
    const camV = new THREE.Vector3(po[0], po[1], po[2]);
    for (const a of ancMeshes) {
      a.mesh.visible = (a.frame <= fNum);
      if (a.mesh.visible) {
        const d = a.pos.distanceTo(camV);
        if (d < bestD) { bestD = d; nearestAnc = a.pos; }
      }
    }
    const locked = B.reappear[curIdx] > 0 && nearestAnc !== null;
    beamLine.visible = locked;
    if (locked) {
      const bp = beamGeo.attributes.position.array;
      bp[0] = po[0]; bp[1] = po[1]; bp[2] = po[2];
      bp[3] = nearestAnc.x; bp[4] = nearestAnc.y; bp[5] = nearestAnc.z;
      beamGeo.attributes.position.needsUpdate = true;
      elLock.textContent = "● Anchor Locked";
      elLock.style.color = "#0d9488";
    } else {
      elLock.textContent = "○ Odometry Active";
      elLock.style.color = "#d97706";
    }

    // Update 778-vert bare-hand MANO meshes
    const vis = B.h_vis[curIdx];
    const stride = 778 * 3;
    const base = curIdx * stride;
    handL.mesh.visible = !!vis[0];
    if (vis[0]) {
      handL.pos.set(vertsL.subarray(base, base + stride));
      handL.geo.attributes.position.needsUpdate = true;
      handL.geo.computeVertexNormals();
    }
    handR.mesh.visible = !!vis[1];
    if (vis[1]) {
      handR.pos.set(vertsR.subarray(base, base + stride));
      handR.geo.attributes.position.needsUpdate = true;
      handR.geo.computeVertexNormals();
    }

    if (followMode) {
      const off = new THREE.Vector3(0.45, 0.35, 0.55);
      camera.position.lerp(camV.clone().add(off), 0.12);
      controls.target.lerp(new THREE.Vector3(po[0], po[1] - 0.28, po[2]), 0.15);
    }

    drawSparkline(curIdx);
    updatePip(fNum);
  }

  // Bind layer toggles
  function bindToggle(btnId, obj, isDom = false) {
    const btn = document.getElementById(btnId);
    let state = true;
    btn.addEventListener("click", () => {
      state = !state;
      if (isDom) obj.style.display = state ? "block" : "none";
      else obj.visible = state;
      btn.classList.toggle("off", !state);
      btn.lastElementChild.textContent = state ? "ON" : "OFF";
    });
  }
  bindToggle("tog-on", trON.grp);
  bindToggle("tog-off", trOFF.grp);
  bindToggle("tog-gt", trGT.grp);
  bindToggle("tog-hands", handsGrp);
  bindToggle("tog-anc", ancGrp);
  bindToggle("tog-cloud", cloudObj);
  bindToggle("tog-pip", document.getElementById("pip-card"), true);

  document.getElementById("pt-size").addEventListener("input", (e) => {
    cloudMat.size = parseFloat(e.target.value) * 0.01;
  });
  document.getElementById("view-studio").addEventListener("click", () => setView("studio"));
  document.getElementById("view-top").addEventListener("click", () => setView("top"));
  document.getElementById("view-hands").addEventListener("click", () => setView("hands"));
  document.getElementById("view-follow").addEventListener("click", () => setView("follow"));

  // Playback state
  let playing = true;
  let speedMul = 8;
  const playBtn = document.getElementById("play-btn");
  function setPlaying(v) {
    playing = v;
    playBtn.textContent = playing ? "❚❚" : "▶";
  }
  playBtn.addEventListener("click", () => setPlaying(!playing));
  document.querySelectorAll(".spd-btn").forEach((b) => {
    b.addEventListener("click", () => {
      speedMul = parseFloat(b.dataset.spd);
      document.querySelectorAll(".spd-btn").forEach((x) => x.classList.toggle("active", x === b));
    });
  });
  sc.addEventListener("input", () => {
    setPlaying(false);
    setFrame(parseInt(sc.value, 10));
  });
  window.addEventListener("keydown", (e) => {
    if (e.code === "Space") { e.preventDefault(); setPlaying(!playing); }
  });
  window.addEventListener("resize", () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });

  setFrame(0);
  const loader = document.getElementById("loader");
  loader.style.opacity = "0";
  setTimeout(() => loader.remove(), 360);

  // Smooth animation loop
  let accF = 0;
  let lastT = performance.now();
  const subFps = S.fps_src / B.stride;  // 20 / 4 = 5 sub-frames per real second
  function animate(now) {
    requestAnimationFrame(animate);
    const dt = Math.min(0.1, (now - lastT) / 1000.0);
    lastT = now;
    if (playing) {
      accF += dt * subFps * speedMul;
      if (accF >= 1.0) {
        const step = Math.floor(accF);
        accF -= step;
        setFrame((curIdx + step) % M);
      }
    }
    controls.update();
    renderer.render(scene, camera);
  }
  requestAnimationFrame(animate);
})();
</script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-gz", type=Path, required=True)
    ap.add_argument("--out-html", type=Path, default=Path("/Users/zhuqianyu/selfguage/paper/demos/soma4d_xperience_5min_3d.html"))
    ap.add_argument("--vendor-dir", type=Path, default=Path("/Users/zhuqianyu/selfguage/scripts/vendor"))
    args = ap.parse_args()

    three_js = (args.vendor_dir / "three.min.js").read_text(encoding="utf-8")
    orbit_js = (args.vendor_dir / "OrbitControls.js").read_text(encoding="utf-8")
    gz_b64 = base64.b64encode(args.bundle_gz.read_bytes()).decode("ascii")

    html = (
        HTML_TEMPLATE
        .replace("__THREE_JS__", three_js)
        .replace("__ORBIT_CONTROLS_JS__", orbit_js)
        .replace("__BUNDLE_GZ_B64__", gz_b64)
    )
    args.out_html.parent.mkdir(parents=True, exist_ok=True)
    args.out_html.write_text(html, encoding="utf-8")
    print(f"[BuildHTML] Saved standalone 100% offline 3D HTML -> {args.out_html} ({args.out_html.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
