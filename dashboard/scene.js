/* LangBridge 3D scene: a revolving turntable diorama of the experiment.
   The Panda (teacher) demonstrates "red cube -> right tray", then the Sawyer (student) repeats it.
   Scroll drives the camera through chapter keyframes. Original assets: everything is built from primitives. */
(function () {
  const T = window.THREE, cv = document.getElementById("gl");
  const bail = () => document.documentElement.classList.add("nogl");
  if (!T || !cv) return bail();
  let R;
  try { R = new T.WebGLRenderer({ canvas: cv, antialias: true, powerPreference: "high-performance" }); } catch (e) { return bail(); }
  const lite = matchMedia("(max-width:820px)").matches;
  R.setPixelRatio(Math.min(devicePixelRatio || 1, lite ? 1.5 : 1.75));
  R.outputEncoding = T.sRGBEncoding; R.toneMapping = T.ACESFilmicToneMapping; R.toneMappingExposure = 0.95;
  const NIGHT = 0x0f0c2b, scene = new T.Scene();
  scene.background = new T.Color(NIGHT); scene.fog = new T.FogExp2(NIGHT, 0.026);
  const cam = new T.PerspectiveCamera(38, 1, 0.1, 200);

  // ---------- lights
  scene.add(new T.HemisphereLight(0x7a6dff, 0x150f3a, 0.45));
  const key = new T.DirectionalLight(0xfff1de, 0.95); key.position.set(6, 11, 9); scene.add(key);
  const rimL = new T.PointLight(0xd4ff3a, 2.0, 36, 1.2); rimL.position.set(-8, 4.5, -5); scene.add(rimL);
  const rimC = new T.PointLight(0xff8a6b, 2.0, 36, 1.2); rimC.position.set(8, 3.5, -6); scene.add(rimC);
  const M = (c, o = {}) => new T.MeshStandardMaterial({ color: c, metalness: o.m ?? 0.15, roughness: o.r ?? 0.55, emissive: o.e ?? 0x000000, emissiveIntensity: o.ei ?? 1 });
  const B = c => new T.MeshBasicMaterial({ color: c });
  function glow(x, y, z, col, s, a) {
    const c = document.createElement("canvas"); c.width = c.height = 128; const g = c.getContext("2d"), r = g.createRadialGradient(64, 64, 0, 64, 64, 64);
    r.addColorStop(0, col); r.addColorStop(1, "rgba(0,0,0,0)"); g.fillStyle = r; g.fillRect(0, 0, 128, 128);
    const sp = new T.Sprite(new T.SpriteMaterial({ map: new T.CanvasTexture(c), blending: T.AdditiveBlending, transparent: true, opacity: a, depthWrite: false }));
    sp.position.set(x, y, z); sp.scale.set(s, s, 1); scene.add(sp); return sp;
  }
  glow(-8, 4.5, -5, "rgba(212,255,58,.9)", 9, 0.16); glow(8, 3.5, -6, "rgba(255,138,107,.9)", 9, 0.16);

  // ---------- ground and distant rings
  const ground = new T.Mesh(new T.CircleGeometry(70, 64), M(0x070518, { r: 1, m: 0 })); ground.rotation.x = -Math.PI / 2; ground.position.y = -0.55; scene.add(ground);
  for (let r = 9; r <= 45; r += 6) { const m = new T.Mesh(new T.RingGeometry(r, r + 0.04, 128), new T.MeshBasicMaterial({ color: 0xd4ff3a, transparent: true, opacity: 0.07 })); m.rotation.x = -Math.PI / 2; m.position.y = -0.5; scene.add(m); }

  // ---------- the diorama (turntable)
  const D = new T.Group(); scene.add(D);
  const plat = new T.Mesh(new T.CylinderGeometry(5.9, 6.1, 0.5, 80), M(0x110e30, { m: 0.5, r: 0.45 })); plat.position.y = -0.25; D.add(plat);
  const top = new T.Mesh(new T.CylinderGeometry(5.6, 5.6, 0.05, 80), M(0x16123f, { r: 0.95, m: 0.0 })); top.position.y = 0.02; D.add(top);
  const rim = new T.Mesh(new T.TorusGeometry(5.68, 0.05, 10, 140), B(0xd4ff3a)); rim.rotation.x = Math.PI / 2; rim.position.y = 0.04; D.add(rim);
  [4.2, 3.0, 1.8].forEach((r, i) => { const m = new T.Mesh(new T.RingGeometry(r, r + 0.025, 120), new T.MeshBasicMaterial({ color: 0x8c7dff, transparent: true, opacity: 0.35 - i * 0.07 })); m.rotation.x = -Math.PI / 2; m.position.y = 0.055; D.add(m); });
  for (let i = 0; i < 72; i++) { const a = i / 72 * Math.PI * 2, t = new T.Mesh(new T.BoxGeometry(i % 6 ? 0.04 : 0.09, 0.05, i % 6 ? 0.18 : 0.34), B(i % 6 ? 0x6a5acd : 0xf4efe6)); t.position.set(Math.cos(a) * 6.22, -0.1, Math.sin(a) * 6.22); t.rotation.y = -a; D.add(t); }

  // ---------- night-drive route around the lab
  // These primitive landmarks keep the research scene self-contained while
  // giving the camera a small navigable world rather than a bare turntable.
  const road = new T.Mesh(new T.TorusGeometry(8.35, 0.72, 10, 100), M(0x17142d, { r: 0.82, m: 0.05 })); road.rotation.x = Math.PI / 2; road.position.y = -0.13; D.add(road);
  for (let i = 0; i < 48; i++) { const a = i / 48 * Math.PI * 2, dash = new T.Mesh(new T.BoxGeometry(0.10, 0.035, 0.28), B(0xf0e581)); dash.position.set(Math.cos(a) * 8.35, -0.07, Math.sin(a) * 8.35); dash.rotation.y = -a; D.add(dash); }
  function palm(a, r) {
    const g = new T.Group(), x = Math.cos(a) * r, z = Math.sin(a) * r;
    const trunk = new T.Mesh(new T.CylinderGeometry(0.07, 0.11, 1.6, 8), M(0x6b4b47, { r: 0.9 })); trunk.position.y = .75; g.add(trunk);
    for (let k = 0; k < 6; k++) { const leaf = new T.Mesh(new T.ConeGeometry(.42, 1.35, 5), M(k % 2 ? 0x245f52 : 0x31755a, { r: .9 })); leaf.position.y = 1.65; leaf.rotation.z = Math.PI / 2; leaf.rotation.y = k * Math.PI / 3; g.add(leaf); }
    g.position.set(x, 0, z); D.add(g);
  }
  function landmark(a, r, h, color) {
    const g = new T.Group(), x = Math.cos(a) * r, z = Math.sin(a) * r;
    const base = new T.Mesh(new T.BoxGeometry(1.05, h, .82), M(color, { r: .55, m: .16, e: color, ei: .08 })); base.position.y = h / 2; g.add(base);
    const roof = new T.Mesh(new T.ConeGeometry(.66, .52, 4), M(0x302759, { r: .65 })); roof.position.y = h + .25; roof.rotation.y = Math.PI / 4; g.add(roof);
    const sign = new T.Mesh(new T.BoxGeometry(.72, .23, .04), B(0xd4ff3a)); sign.position.set(0, h * .55, .44); g.add(sign);
    g.position.set(x, 0, z); g.rotation.y = -a; D.add(g);
  }
  function routeLabel(text, x, y, z, accent = 0xd4ff3a) {
    const c = document.createElement("canvas"), g = c.getContext("2d"); c.width = 512; c.height = 112;
    g.fillStyle = "rgba(13,10,39,.94)"; g.beginPath(); g.roundRect(4, 4, 504, 104, 34); g.fill();
    g.strokeStyle = "rgba(244,239,230,.22)"; g.lineWidth = 3; g.stroke();
    g.fillStyle = "#" + accent.toString(16).padStart(6, "0"); g.beginPath(); g.arc(42, 56, 10, 0, Math.PI * 2); g.fill();
    g.fillStyle = "#f4efe6"; g.font = "700 32px monospace"; g.fillText(text, 70, 68);
    const s = new T.Sprite(new T.SpriteMaterial({ map: new T.CanvasTexture(c), transparent: true, depthWrite: false })); s.position.set(x, y, z); s.scale.set(3.05, .67, 1); D.add(s); return s;
  }
  function rickshaw() {
    const g = new T.Group(), body = M(0x2d9b75, { r: .48, m: .22 }), canopy = M(0x172242, { r: .5, m: .15 });
    const base = new T.Mesh(new T.BoxGeometry(1.15, .32, 1.5), body); base.position.y = .32; g.add(base);
    const cab = new T.Mesh(new T.BoxGeometry(1.05, .72, .72), canopy); cab.position.set(0, .72, -.22); g.add(cab);
    const roof = new T.Mesh(new T.BoxGeometry(1.22, .12, 1.1), body); roof.position.y = 1.16; g.add(roof);
    for (const [x, z] of [[-.54,.5],[.54,.5],[0,-.68]]) { const w = new T.Mesh(new T.CylinderGeometry(.19,.19,.12,12), B(0x090816)); w.rotation.z = Math.PI / 2; w.position.set(x,.2,z); g.add(w); }
    const lamp = new T.Mesh(new T.SphereGeometry(.09, 10, 8), B(0xd4ff3a)); lamp.position.set(0,.5,.78); g.add(lamp);
    g.position.set(5.45, .05, 5.65); g.rotation.y = -.7; D.add(g); return g;
  }
  for (let i = 0; i < 11; i++) palm(i / 11 * Math.PI * 2 + .18, 10.3 + (i % 2) * .45);
  landmark(.6, 10.8, 2.1, 0x755bd4); landmark(2.15, 10.5, 2.8, 0x356b8c); landmark(3.65, 10.7, 1.65, 0xd36554); landmark(5.05, 10.4, 2.45, 0x527b68);
  routeLabel("01  THE LAB", -7.8, 2.1, 5.5); routeLabel("02  THE ARENA", 7.8, 2.4, 4.4, 0xff8a6b); routeLabel("03  THE LEDGER", -8.1, 2.1, -4.7, 0x8c7dff);
  routeLabel("LANG  BRIDGE", 0, 4.8, -5.6);
  const auto = rickshaw();

  function tray(x, z, glowCol) {
    const g = new T.Group(), mat = M(0xb7b0e8, { r: 0.5, m: 0.1 });
    const f = new T.Mesh(new T.BoxGeometry(2, 0.08, 2), M(0xd9d4ff, { r: 0.6 })); f.position.y = 0.08; g.add(f);
    [[0, 1], [0, -1], [1, 0], [-1, 0]].forEach(([a, b]) => { const w = new T.Mesh(new T.BoxGeometry(a ? 0.1 : 2.1, 0.3, b ? 0.1 : 2.1), mat); w.position.set(a * 1.0, 0.2, b * 1.0); g.add(w); });
    const e = new T.LineSegments(new T.EdgesGeometry(new T.BoxGeometry(2.5, 0.02, 2.5)), new T.LineBasicMaterial({ color: glowCol })); e.position.y = 0.06; g.add(e);
    g.position.set(x, 0.05, z); D.add(g); return g;
  }
  const TL = new T.Vector3(-2.5, 0, 0.3), TR = new T.Vector3(2.5, 0, 0.3);
  tray(TL.x, TL.z, 0x8c7dff); tray(TR.x, TR.z, 0xd4ff3a);
  const cubeGeo = new T.BoxGeometry(0.5, 0.5, 0.5);
  const red = new T.Mesh(cubeGeo, M(0xff3b4e, { e: 0xff1f3a, ei: 0.55, r: 0.4 })), blue = new T.Mesh(cubeGeo, M(0x4a78ff, { e: 0x2a50ff, ei: 0.55, r: 0.4 }));
  const RC = new T.Vector3(-0.55, 0.27, -0.2); red.position.copy(RC); blue.position.set(0.7, 0.27, -0.4); D.add(red, blue);
  const pulse = new T.Mesh(new T.RingGeometry(0.2, 0.28, 48), new T.MeshBasicMaterial({ color: 0xd4ff3a, transparent: true, opacity: 0, side: T.DoubleSide })); pulse.rotation.x = -Math.PI / 2; pulse.position.set(RC.x, 0.07, RC.z); D.add(pulse);

  // ---------- arms (2-link IK, built from primitives)
  const cyl = r => new T.Mesh(new T.CylinderGeometry(r, r, 1, 18), null), V = (x, y, z) => new T.Vector3(x, y, z), UP = V(0, 1, 0);
  function place(m, a, b) { m.position.copy(a).add(b).multiplyScalar(0.5); const d = b.clone().sub(a), l = d.length(); m.scale.set(1, Math.max(l, 1e-3), 1); m.quaternion.setFromUnitVectors(UP, d.divideScalar(l || 1)); }
  function makeArm(bx, bz, main, joint, dark) {
    const g = new T.Group(); D.add(g); const base = new T.Mesh(new T.CylinderGeometry(0.62, 0.78, 0.5, 28), dark); base.position.set(bx, 0.25, bz); g.add(base);
    const col = new T.Mesh(new T.CylinderGeometry(0.42, 0.5, 0.7, 24), main); col.position.set(bx, 0.85, bz); g.add(col);
    const mk = (r, m) => { const c = cyl(r); c.material = m; g.add(c); return c; };
    const l1 = mk(0.27, main), l2 = mk(0.21, main), l3 = mk(0.1, dark);
    const sph = r => { const s = new T.Mesh(new T.SphereGeometry(r, 20, 14), joint); g.add(s); return s; };
    const j0 = sph(0.4), j1 = sph(0.33), j2 = sph(0.25), fA = new T.Mesh(new T.BoxGeometry(0.09, 0.34, 0.14), dark), fB = fA.clone(); g.add(fA, fB);
    const L1 = 3.0, L2 = 2.9, sh = V(bx, 1.25, bz); j0.position.copy(sh);
    return {
      bx, bz, sh, head: V(bx, 3.2, bz),
      pose(T3, grip) {
        const W = T3.clone().add(V(0, 0.38, 0)), dx = W.x - sh.x, dz = W.z - sh.z, h = Math.hypot(dx, dz) || 1e-3, v = W.y - sh.y;
        let d = Math.hypot(h, v); d = Math.min(Math.max(d, 0.9), L1 + L2 - 0.02);
        const a = (L1 * L1 - L2 * L2 + d * d) / (2 * d), hh = Math.sqrt(Math.max(L1 * L1 - a * a, 0)), ux = h / d, uy = v / d;
        const eh = a * ux - hh * uy, ev = a * uy + hh * ux, hx = dx / h, hz = dz / h, E = V(sh.x + hx * eh, sh.y + ev, sh.z + hz * eh);
        const Wc = V(sh.x + hx * Math.min(h, d), sh.y + v * Math.min(1, d / Math.hypot(h, v)), sh.z + hz * Math.min(h, d)), Wp = W.clone();
        j1.position.copy(E); j2.position.copy(Wp); place(l1, sh, E); place(l2, E, Wp); place(l3, Wp, T3.clone().add(V(0, 0.12, 0)));
        const pxz = V(-hz, 0, hx), gap = 0.3 - 0.17 * grip;
        fA.position.copy(T3).addScaledVector(pxz, gap).add(V(0, 0.1, 0)); fB.position.copy(T3).addScaledVector(pxz, -gap).add(V(0, 0.1, 0)); fA.rotation.y = fB.rotation.y = Math.atan2(hx, hz);
      }
    };
  }
  const panda = makeArm(-1.5, -3.4, M(0xf4efe6, { r: 0.4, m: 0.1 }), M(0x2a2748, { r: 0.4, m: 0.4 }), M(0x2a2748, { r: 0.5, m: 0.4 }));
  const sawyer = makeArm(1.5, -3.4, M(0xff5a4a, { r: 0.4, m: 0.2 }), M(0x15122e, { r: 0.4, m: 0.5 }), M(0x15122e, { r: 0.5, m: 0.5 }));
  const ss = (a, b, x) => { x = Math.min(1, Math.max(0, (x - a) / (b - a))); return x * x * (3 - 2 * x) };
  function waypoints(arm, c, tr) {
    const hm = V(arm.bx * 0.9, 2.7, arm.bz + 2.4);
    return [[0, hm, 0], [1.5, V(c.x, 1.55, c.z), 0], [2.4, V(c.x, 0.47, c.z), 0], [3.0, V(c.x, 0.47, c.z), 1], [3.9, V(c.x, 1.8, c.z), 1], [5.2, V(tr.x, 1.8, tr.z), 1], [6.0, V(tr.x, 0.8, tr.z), 1], [6.4, V(tr.x, 0.8, tr.z), 0], [7.2, V(tr.x, 1.8, tr.z), 0], [8.0, hm, 0]];
  }
  function sample(w, u) { u = Math.min(Math.max(u, 0), 8); let i = 0; while (i < w.length - 2 && u > w[i + 1][0]) i++; const a = w[i], b = w[i + 1], s = ss(a[0], b[0], u); return { p: a[1].clone().lerp(b[1], s), g: a[2] + (b[2] - a[2]) * s }; }
  const wP = waypoints(panda, RC, TR), wS = waypoints(sawyer, RC, TR), CYCLE = 18.4;
  const home = a => V(a.bx * 0.9, 2.7, a.bz + 2.4);
  const lbl = { a: document.getElementById("lblA"), b: document.getElementById("lblB") };

  // ---------- dust
  const N = lite ? 260 : 620, pos = new Float32Array(N * 3), colr = new Float32Array(N * 3);
  for (let i = 0; i < N; i++) { const r = 8 + Math.random() * 30, a = Math.random() * 6.283; pos.set([Math.cos(a) * r, Math.random() * 16 - 1, Math.sin(a) * r], i * 3); const l = Math.random() < 0.18; colr.set(l ? [0.83, 1, 0.23] : [0.8, 0.78, 1], i * 3); }
  const pg = new T.BufferGeometry(); pg.setAttribute("position", new T.BufferAttribute(pos, 3)); pg.setAttribute("color", new T.BufferAttribute(colr, 3));
  const dust = new T.Points(pg, new T.PointsMaterial({ size: 0.09, vertexColors: true, transparent: true, opacity: 0.75, depthWrite: false })); scene.add(dust);

  // ---------- camera keyframes per chapter: position, look-at, turntable angle, diorama x-shift
  const KF = [
    { p: [0.0, 6.0, 18.0], t: [0, 1.0, 0], r: 0, gx: 3.3 },
    { p: [8.5, 6.2, 9.5], t: [0, 1.4, -1], r: 0.35, gx: 0 },
    { p: [5.2, 3.6, 5.4], t: [2.3, 0.6, 0.2], r: 0, gx: 0 },
    { p: [-8.4, 4.4, 7.0], t: [0, 1.2, -1], r: -0.25, gx: 0 },
    { p: [0.4, 12.5, 4.2], t: [0, 0, -0.5], r: 0.5, gx: 0 },
    { p: [-4.6, 2.2, 9.2], t: [0, 1.1, -1.2], r: 0.15, gx: 0 },
    { p: [9.6, 3.4, -5.6], t: [0, 1.2, -0.5], r: 0.9, gx: 0 },
    { p: [0, 4.8, 16.5], t: [0, 1.2, 0], r: 0, gx: 0 }
  ];
  const API = (window.LBScene = { f: 0, ready: true });
  const cur = { p: V(...KF[0].p), t: V(...KF[0].t), r: 0, gx: KF[0].gx }, mouse = { x: 0, y: 0 }; let spin = 0, last = performance.now(), clock = 0;
  addEventListener("pointermove", e => { mouse.x = e.clientX / innerWidth - 0.5; mouse.y = e.clientY / innerHeight - 0.5; }, { passive: true });
  function resize() { const w = innerWidth, h = innerHeight; R.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix(); }
  addEventListener("resize", resize); resize();
  const lerp = (a, b, s) => a + (b - a) * s, tmp = V(0, 0, 0);
  function frame(now) {
    const dt = Math.min((now - last) / 1000, 0.05); last = now; clock += dt;
    const f = Math.min(Math.max(API.f, 0), KF.length - 1), i = Math.min(Math.floor(f), KF.length - 2), s = ss(0, 1, f - i), A = KF[i], Bk = KF[i + 1];
    const tp = V(lerp(A.p[0], Bk.p[0], s), lerp(A.p[1], Bk.p[1], s), lerp(A.p[2], Bk.p[2], s)), tt = V(lerp(A.t[0], Bk.t[0], s), lerp(A.t[1], Bk.t[1], s), lerp(A.t[2], Bk.t[2], s));
    const tr = lerp(A.r, Bk.r, s), tg = lerp(A.gx, Bk.gx, s), k = 1 - Math.exp(-dt * 3.4);
    cur.p.lerp(tp, k); cur.t.lerp(tt, k); cur.r = lerp(cur.r, tr, k); cur.gx = lerp(cur.gx, tg, k);
    const w = 1 - Math.min(1, f * 1.7); spin = (spin + dt * 0.22 * w) % (Math.PI * 2);
    let sp = spin; if (sp > Math.PI) sp -= Math.PI * 2;
    D.rotation.y = sp * w + cur.r; D.position.x = cur.gx * (innerWidth > 900 ? 1 : 0);
    const asp = cam.aspect, far = asp < 1 ? 1 + (1 - asp) * 1.1 : 1;
    cam.position.copy(cur.t).addScaledVector(tmp.copy(cur.p).sub(cur.t), far);
    cam.position.x += mouse.x * 1.6; cam.position.y += -mouse.y * 0.9; cam.lookAt(cur.t); cam.position.x += 0;
    // choreography
    const c = clock % CYCLE; let uP = c, uS = c - 9.6, redP = RC.clone(), gP = 0, gS = 0, popS = 1;
    const pP = c < 8.2 ? sample(wP, uP) : { p: home(panda), g: 0 }, pS = c > 9.6 && c < 17.8 ? sample(wS, uS) : { p: home(sawyer), g: 0 };
    panda.pose(pP.p, pP.g); sawyer.pose(pS.p, pS.g);
    const carry = (u, w) => { if (u >= 3.0 && u < 6.4) return pickPos(u, w); return null; };
    function pickPos(u, w) { return sample(w, u).p.clone().add(V(0, -0.4, 0)); }
    const tray = TR.clone().add(V(0, 0.3, 0));
    if (c < 8.2) { const cp = carry(uP, wP); if (cp) redP.copy(cp); else if (uP >= 6.4) redP.lerp(tray, 1), redP.copy(V(TR.x, lerp(sample(wP, 6.4).p.y - 0.4, 0.34, ss(6.4, 6.9, uP)), TR.z)); }
    else if (c < 9.6) { redP.copy(V(TR.x, 0.34, TR.z)); }
    else if (c < 17.8) { const u = uS; if (u < 3.0) redP.copy(RC); else if (u < 6.4) redP.copy(pickPos(u, wS)); else redP.copy(V(TR.x, lerp(sample(wS, 6.4).p.y - 0.4, 0.34, ss(6.4, 6.9, u)), TR.z)); }
    else redP.copy(V(TR.x, 0.34, TR.z));
    if (c >= 9.1 && c < 9.7 && c < 9.6) { redP.copy(RC); popS = ss(9.1, 9.6, c); }
    red.position.copy(redP); red.scale.setScalar(Math.max(popS, 0.001)); red.rotation.y = redP.x === RC.x ? 0 : 0;
    pulse.material.opacity = c >= 9.1 && c < 9.9 ? (1 - ss(9.1, 9.9, c)) * 0.9 : 0; pulse.scale.setScalar(1 + ss(9.1, 9.9, c) * 5);
    dust.rotation.y += dt * 0.012;
    auto.rotation.y = -.7 + Math.sin(clock * .4) * .08; auto.position.y = .05 + Math.sin(clock * 1.8) * .025;
    // labels
    for (const [el, arm, on, txt] of [[lbl.a, panda, c < 8.4, "PANDA · the teacher shows it"], [lbl.b, sawyer, c > 9.6 && c < 18, "SAWYER · never saw this one"]]) {
      if (!el) continue; const p = V(arm.bx, 3.9, arm.bz); D.localToWorld(p); p.project(cam);
      el.style.transform = `translate(${(p.x * 0.5 + 0.5) * innerWidth}px,${(-p.y * 0.5 + 0.5) * innerHeight}px) translate(-50%,-100%)`; el.textContent = txt; el.classList.toggle("on", on && p.z < 1);
    }
    R.render(scene, cam); requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
  document.documentElement.classList.add("gl");
})();
