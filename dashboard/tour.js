/* Guided tour: a short scripted "how to use this site" simulation. Plays once per browser (localStorage), replay with the TOUR button.
   LBTour.start(steps, storageKey, force). Step: {title, text, target?, scrollTo?, act?(), undo?(), demo?():Promise, wait?:ms} */
(function () {
  const css = `
.tr-spot{position:fixed;z-index:9000;border:4px solid #ffd23f;box-shadow:0 0 0 9999px rgba(5,4,15,.78);pointer-events:none;transition:all .45s steps(8)}
.tr-spot.none{border-color:transparent;left:50%!important;top:50%!important;width:0!important;height:0!important}
.tr-box{position:fixed;z-index:9002;width:min(380px,calc(100vw - 24px));background:#14123a;border:4px solid #f4f0ff;box-shadow:6px 6px 0 #000;padding:14px;font:15px/1.5 "Space Grotesk",system-ui,sans-serif;color:#f4f0ff}
.tr-box h4{font:10px/1.5 "Press Start 2P",monospace;color:#5cf2c2;margin-bottom:8px}
.tr-box .tr-n{position:absolute;right:8px;top:-14px;background:#ffd23f;color:#000;font:9px/1 "Press Start 2P",monospace;padding:6px 7px;border:3px solid #000}
.tr-box .tr-bar{display:flex;gap:8px;margin-top:12px;flex-wrap:wrap}
.tr-box button{font:9px/1 "Press Start 2P",monospace;cursor:pointer;border:3px solid #f4f0ff;background:#0b0a1f;color:#f4f0ff;padding:9px 10px;box-shadow:3px 3px 0 #000}
.tr-box button:hover{background:#ff6b81;color:#000}.tr-box button:active{transform:translate(3px,3px);box-shadow:none}
.tr-box button.go{background:#ffd23f;color:#000;margin-left:auto}.tr-box button.go:hover{background:#5cf2c2}
.tr-box small{display:block;margin-top:8px;color:#a49ed6;font-size:12px}
.tr-face{float:left;width:34px;height:30px;margin:0 10px 4px 0;background:#ff4d6d;border:3px solid #000;position:relative}
.tr-face::before,.tr-face::after{content:"";position:absolute;top:8px;width:6px;height:6px;background:#000}.tr-face::before{left:6px}.tr-face::after{right:6px}
.tr-cur{position:fixed;z-index:9003;width:22px;height:22px;pointer-events:none;left:50%;top:60%;transition:left .9s ease-in-out,top .9s ease-in-out;filter:drop-shadow(2px 2px 0 #000)}
.tr-cur svg{width:100%;height:100%;display:block}
.tr-cur.click svg{animation:trclick .45s steps(4)}
@keyframes trclick{50%{transform:scale(.6)}}
.tr-cur.click::after{content:"";position:absolute;left:-8px;top:-8px;width:30px;height:30px;border:3px solid #ffd23f;border-radius:50%;animation:trring .45s steps(5) forwards}
@keyframes trring{from{transform:scale(.3);opacity:1}to{transform:scale(1.4);opacity:0}}
@media(prefers-reduced-motion:reduce){.tr-spot,.tr-cur{transition:none}}`;
  const st = document.createElement("style"); st.textContent = css; document.head.appendChild(st);
  let S, i, key, spot, box, cur, active = false, tok = 0, raf = 0;
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const vis = el => el && el.getClientRects().length && getComputedStyle(el).visibility !== "hidden";
  async function settle() { let last = -1, n = 0; for (let k = 0; k < 40 && n < 4; k++) { await sleep(60); n = scrollY === last ? n + 1 : 0; last = scrollY } }
  function build() {
    spot = document.createElement("div"); spot.className = "tr-spot none";
    box = document.createElement("div"); box.className = "tr-box";
    cur = document.createElement("div"); cur.className = "tr-cur"; cur.style.display = "none";
    cur.innerHTML = '<svg viewBox="0 0 11 16" shape-rendering="crispEdges"><path d="M0 0h2v2h2v2h2v2h2v2h-3v2h1v4h-2v-4h-2v2h-2z" fill="#fff" stroke="#000" stroke-width=".6"/></svg>';
    document.body.append(spot, cur, box);
    addEventListener("keydown", keys, true); addEventListener("resize", place); loop();
  }
  function loop() { if (!active) return; place(); raf = requestAnimationFrame(loop) }
  function target() { const s = S[i]; if (!s || !s.target) return null; const t = document.querySelector(s.target); return vis(t) ? t : null }
  function place() {
    if (!active || !box) return; const t = target();
    if (!t) { spot.className = "tr-spot none"; box.style.left = Math.max(12, (innerWidth - box.offsetWidth) / 2) + "px"; box.style.top = Math.max(70, (innerHeight - box.offsetHeight) / 2 - 20) + "px"; return }
    const r = t.getBoundingClientRect(), p = 6; spot.className = "tr-spot";
    Object.assign(spot.style, { left: r.left - p + "px", top: r.top - p + "px", width: r.width + 2 * p + "px", height: r.height + 2 * p + "px" });
    const bh = box.offsetHeight, bw = box.offsetWidth; let top = r.bottom + 18; if (top + bh > innerHeight - 10) top = r.top - bh - 18; if (top < 60) top = Math.min(innerHeight - bh - 10, Math.max(70, r.bottom - 40));
    box.style.top = Math.max(60, top) + "px"; box.style.left = Math.min(innerWidth - bw - 12, Math.max(12, r.left + r.width / 2 - bw / 2)) + "px";
  }
  async function show(n, dir) {
    const my = ++tok; const prev = S[i]; if (prev && prev.undo) try { prev.undo() } catch (e) { }
    i = n; const s = S[i];
    if (!s) return end(true);
    if (s.target && !vis(document.querySelector(s.target)) && !s.scrollTo) return show(i + dir, dir);
    box.innerHTML = `<span class="tr-n">${i + 1}/${S.length}</span><h4><span class="tr-face"></span>${s.title}</h4><div>${s.text}</div><small>Enter = next · Esc = skip</small><div class="tr-bar"><button data-a="back" ${i === 0 ? "disabled style='opacity:.4'" : ""}>BACK</button><button data-a="skip">SKIP</button><button class="go" data-a="next">${i === S.length - 1 ? "LET'S GO" : "NEXT ▶"}</button></div>`;
    box.querySelectorAll("button").forEach(b => b.onclick = () => ({ back: () => show(i - 1, -1), skip: () => end(false), next: () => show(i + 1, 1) })[b.dataset.a]());
    cur.style.display = "none"; place();
    if (s.demo) { await s.demo(); if (my !== tok) return }
    if (s.scrollTo) { const t = document.querySelector(s.scrollTo); if (t) { t.scrollIntoView({ block: "center", behavior: "smooth" }); await settle(); if (my !== tok) return } }
    place();
    const t = target();
    if (t) { const r = t.getBoundingClientRect(); cur.style.display = "block"; cur.style.left = innerWidth / 2 + "px"; cur.style.top = innerHeight * .75 + "px"; await sleep(60); if (my !== tok) return; cur.style.left = r.left + Math.min(r.width * .5, 80) + "px"; cur.style.top = r.top + Math.min(r.height * .6, 28) + "px"; await sleep(1000); if (my !== tok) return; cur.classList.add("click"); if (s.act) try { s.act() } catch (e) { } await sleep(480); cur.classList.remove("click") }
    else if (s.act) { try { s.act() } catch (e) { } }
  }
  function keys(e) {
    if (!active) return; if (["Enter", "ArrowRight", " "].includes(e.key)) { e.preventDefault(); e.stopImmediatePropagation(); show(i + 1, 1) }
    else if (e.key === "ArrowLeft") { e.preventDefault(); e.stopImmediatePropagation(); if (i > 0) show(i - 1, -1) }
    else if (e.key === "Escape") { e.preventDefault(); e.stopImmediatePropagation(); end(false) }
    else if (e.key.length === 1 || e.key.startsWith("Arrow")) { e.stopImmediatePropagation() }
  }
  function end(done) {
    if (!active) return; const s = S[i]; if (s && s.undo) try { s.undo() } catch (e) { }
    active = false; tok++; cancelAnimationFrame(raf); removeEventListener("keydown", keys, true); removeEventListener("resize", place);
    spot.remove(); box.remove(); cur.remove(); try { localStorage.setItem(key, "1") } catch (e) { } if (done && S.onfinish) S.onfinish();
  }
  window.LBTour = {
    start(steps, k, force) { if (active) return; if (!force) { try { if (localStorage.getItem(k)) return } catch (e) { } } S = steps; key = k; i = -1; active = true; build(); show(0, 1) }
  };
})();
