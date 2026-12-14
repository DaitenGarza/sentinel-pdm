/* Motion runtime. Streamlit's components v2 runs this module in the page itself (no iframe), so one
   copy serves every page. It only touches HTML produced by components.py, marked with data-*:

     data-roll="key"       digits roll from the previous value of that key to the new one
     data-swap="key"       the old text slides out and the new text slides in
     data-bar="key"        a bar glides from its previous length to the new one
     data-open="P-101A"    click opens that pump (sent to Python as the "open" trigger)
     data-tilt             tilts toward the pointer, at most 4 degrees
     data-celebrate="id"   success check; with data-confetti also one particle burst, once per id

   Native buttons inside a container whose key starts with "swap-" get the same label swap.
   Without this script the page is complete, only still (and the fleet table still opens pumps). */

const MAX_TILT = 4;

function createRuntime() {
  const query = window.matchMedia('(prefers-reduced-motion: reduce)');
  const reduced = () => query.matches;
  const token = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const spring = token('--sp-ease-spring') || 'ease-out';
  const out = token('--sp-ease-out') || 'ease-out';
  const rolled = new Map(), swapped = new Map(), bars = new Map(), labels = new Map(), celebrated = new Set(), seen = new WeakSet();
  const rt = { open: null };

  function roll(el) {
    seen.add(el);
    const key = el.dataset.roll, next = el.textContent, prev = rolled.get(key);
    rolled.set(key, next);
    if (reduced() || prev === next || !/\d/.test(next)) return;
    const old = (prev || '').replace(/\D/g, ''), digits = next.replace(/\D/g, '').length;
    const wrap = document.createElement('span');
    wrap.className = 'sp-roll';
    wrap.setAttribute('aria-hidden', 'true');
    let n = 0, last = null;
    const moves = [];
    for (const ch of next) {
      const cell = document.createElement('span');
      wrap.append(cell);
      if (!/\d/.test(ch)) { cell.textContent = ch === ' ' ? ' ' : ch; continue; }
      const from = Number(old[old.length - digits + n] || 0), to = Number(ch);
      const column = document.createElement('span'), step = to >= from ? 1 : -1, steps = [from];
      while (steps[steps.length - 1] !== to) steps.push(steps[steps.length - 1] + step);
      const travel = steps.length - 1;
      steps.push((to + step + 10) % 10);                      // visible only while the spring overshoots
      for (const v of steps) { const i = document.createElement('i'); i.textContent = v; column.append(i); }
      cell.className = 'd';
      cell.append(column);
      if (travel) moves.push([column, travel, n]);
      n += 1;
    }
    if (!moves.length) return;
    const spoken = document.createElement('span');
    spoken.className = 'sp-sr';
    spoken.textContent = next;
    el.replaceChildren(spoken, wrap);
    for (const [column, travel, i] of moves) {
      last = column.animate([{ transform: 'none' }, { transform: `translateY(${-1.15 * travel}em)` }],
        { duration: (prev === undefined ? 640 : 340) + 45 * i, easing: spring, fill: 'both' });
    }
    last.finished.then(() => { el.textContent = next; }, () => {});
  }

  function swap(el) {
    seen.add(el);
    const key = el.dataset.swap, next = el.textContent, prev = swapped.get(key);
    swapped.set(key, next);
    if (reduced() || prev === undefined || prev === next) return;
    const ghost = document.createElement('span'), label = el.firstElementChild;
    ghost.className = 'sp-swap-out';
    ghost.textContent = prev;
    ghost.setAttribute('aria-hidden', 'true');
    el.append(ghost);
    label?.animate([{ transform: 'translateY(70%)', opacity: 0 }, { transform: 'none', opacity: 1 }], { duration: 240, easing: out });
    ghost.animate([{ transform: 'none', opacity: 1 }, { transform: 'translateY(-70%)', opacity: 0 }],
      { duration: 160, easing: 'ease-in', fill: 'both' }).finished.then(() => ghost.remove(), () => {});
  }

  function glide(el) {
    seen.add(el);
    const key = el.dataset.bar, next = el.style.getPropertyValue('--v'), prev = bars.get(key);
    bars.set(key, next);
    if (reduced() || prev === undefined || prev === next) return;
    el.animate([{ width: prev }, { width: next }], { duration: 420, easing: out });
  }

  function swapLabel(box) {
    const key = [...box.classList].find((c) => c.startsWith('st-key-swap-'));
    const label = box.querySelector('button [data-testid="stMarkdownContainer"]');
    if (!label) return;
    const next = label.textContent, prev = labels.get(key);
    if (prev === next) return;
    labels.set(key, next);
    if (prev === undefined || reduced()) return;
    label.animate([{ transform: 'translateY(60%)', opacity: 0 }, { transform: 'none', opacity: 1 }], { duration: 220, easing: out });
    box.querySelector('button [data-testid="stIconMaterial"]')?.animate(
      [{ transform: 'scale(.6)', opacity: 0 }, { transform: 'none', opacity: 1 }],
      { duration: 260, delay: 50, easing: spring, fill: 'backwards' });
  }

  function celebrate(el) {
    seen.add(el);
    const id = el.dataset.celebrate;
    if (celebrated.has(id)) return;
    celebrated.add(id);
    if (reduced()) return;
    const check = el.querySelector('.sp-check');
    if (check) {
      check.innerHTML = '<svg viewBox="0 0 44 44"><circle cx="22" cy="22" r="22"/><path d="M13.5 22.8l5.8 5.7 11.4-12"/></svg>';
      check.classList.add('play');
    }
    if ('confetti' in el.dataset) setTimeout(() => burst((check || el).getBoundingClientRect()), 320);
  }

  function burst(box) {
    const canvas = document.createElement('canvas'), ctx = canvas.getContext('2d'), dpr = window.devicePixelRatio || 1;
    const colors = ['--sp-ink', '--sp-accent-soft', '--sp-positive', '--sp-ink-3'].map(token);
    canvas.width = innerWidth * dpr;
    canvas.height = innerHeight * dpr;
    canvas.style.cssText = `position:fixed;inset:0;width:100vw;height:100vh;pointer-events:none;z-index:${token('--sp-z-effects')}`;
    canvas.setAttribute('aria-hidden', 'true');
    document.body.append(canvas);
    ctx.scale(dpr, dpr);
    const bits = Array.from({ length: 38 }, (_, i) => {
      const angle = -Math.PI / 2 + (Math.random() - .5) * 2.1, speed = 150 + Math.random() * 230;
      return { x: box.left + box.width / 2, y: box.top + box.height / 2, vx: Math.cos(angle) * speed, vy: Math.sin(angle) * speed,
        r: Math.random() * 6, w: 4 + Math.random() * 3, spin: (Math.random() - .5) * 14, color: colors[i % colors.length] };
    });
    const start = performance.now();
    let before = start;
    requestAnimationFrame(function frame(now) {
      const dt = Math.min(Math.max(now - before, 0) / 1000, .04), t = Math.max(now - start, 0) / 1100;
      before = now;
      ctx.clearRect(0, 0, innerWidth, innerHeight);
      ctx.globalAlpha = Math.max(0, 1 - t * t);
      for (const b of bits) {                                 // ballistic arc with drag
        b.vy += 620 * dt; b.vx *= 1 - 1.4 * dt; b.x += b.vx * dt; b.y += b.vy * dt; b.r += b.spin * dt;
        ctx.save(); ctx.translate(b.x, b.y); ctx.rotate(b.r);
        ctx.fillStyle = b.color; ctx.fillRect(-b.w / 2, -1.5, b.w, 3); ctx.restore();
      }
      if (t < 1) requestAnimationFrame(frame); else canvas.remove();
    });
  }

  /* Tilt: the pointer sets a target; a damped loop follows it and settles back when it leaves. */
  const tilt = { el: null, x: 0, y: 0, tx: 0, ty: 0, frame: 0 };
  const clamp = (v) => Math.max(-1, Math.min(1, v));
  function settle() {
    tilt.x += (tilt.tx - tilt.x) * .11;
    tilt.y += (tilt.ty - tilt.y) * .11;
    const el = tilt.el;
    if (el?.isConnected) {
      el.style.setProperty('--rx', `${(-tilt.y * MAX_TILT).toFixed(3)}deg`);
      el.style.setProperty('--ry', `${(tilt.x * MAX_TILT).toFixed(3)}deg`);
      el.style.setProperty('--lx', `${(22 + tilt.x * 18).toFixed(1)}%`);
      el.style.setProperty('--ly', `${(tilt.y * 14).toFixed(1)}%`);
    }
    const moving = Math.abs(tilt.tx - tilt.x) + Math.abs(tilt.ty - tilt.y) > .002;
    tilt.frame = moving && el?.isConnected ? requestAnimationFrame(settle) : 0;
  }
  document.addEventListener('pointermove', (e) => {
    if (e.pointerType === 'touch' || reduced()) return;
    const scene = e.target.closest?.('.sp-scene');            // the untilted parent: its box does not move
    if (scene) {
      const box = scene.getBoundingClientRect();
      tilt.el = scene.querySelector('[data-tilt]');
      tilt.tx = clamp((e.clientX - box.left) / box.width * 2 - 1);
      tilt.ty = clamp((e.clientY - box.top) / box.height * 2 - 1);
    } else if (tilt.tx || tilt.ty) {
      tilt.tx = 0;
      tilt.ty = 0;
    } else return;
    if (!tilt.frame) tilt.frame = requestAnimationFrame(settle);
  }, { passive: true });

  document.addEventListener('click', (e) => {
    const target = e.target.closest?.('[data-open]');
    if (target && rt.open) rt.open(target.dataset.open);
  });

  const each = (selector, fn) => { for (const el of document.querySelectorAll(selector)) if (!seen.has(el)) fn(el); };
  rt.reduced = reduced;
  rt.scan = () => {
    each('[data-roll]', roll);
    each('[data-swap]', swap);
    each('[data-bar]', glide);
    each('[data-celebrate]', celebrate);
    document.querySelectorAll('[class*="st-key-swap-"]').forEach(swapLabel);
  };
  new MutationObserver(rt.scan).observe(document.body, { childList: true, subtree: true, characterData: true });
  return rt;
}

export default function (component) {
  const { data, setStateValue, setTriggerValue } = component;
  const rt = (window.__sentinelMotion ??= createRuntime());
  rt.open = (asset) => setTriggerValue('open', asset);
  rt.scan();
  // Plotly transitions are set in Python, so Python has to know about the preference too.
  if (rt.reduced() !== Boolean(data?.reduced)) setStateValue('reduced', rt.reduced());
}
