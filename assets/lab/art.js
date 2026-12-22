function surface(el) {
  let w = el.clientWidth,
    h = el.clientHeight,
    c = el.getContext("2d");
  el.width = w * 2;
  el.height = h * 2;
  c.scale(2, 2);
  function dot(x, y, r, col) {
    c.fillStyle = col;
    c.beginPath();
    c.arc(x, y, r, 0, 7);
    c.fill();
  }
  function glow(x, y, r, col) {
    let g = c.createRadialGradient(x, y, 0, x, y, r);
    g.addColorStop(0, col);
    g.addColorStop(1, col.slice(0, 7) + "00");
    dot(x, y, r, g);
  }
  function line(x, y, X, Y, col, l = 1) {
    c.strokeStyle = col;
    c.lineWidth = l;
    c.beginPath();
    c.moveTo(x, y);
    c.lineTo(X, Y);
    c.stroke();
  }
  return { c, w, h, dot, glow, line };
}
function hero() {
  let { c, w, h, dot, glow, line } = surface(space),
    mobile = innerWidth <= 850,
    H = mobile ? 230 : h,
    W = mobile ? w : w * 0.59;
  c.fillStyle = "#0e1e3a";
  c.fillRect(0, 0, w, h);
  c.translate(w - W, h - H);
  glow(0.56 * W, 0.78 * H, 0.92 * H, "#1756afa8");
  glow(0.76 * W, 0.7 * H, 0.52 * H, "#248efa66");
  let seed = 17,
    r = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  for (let i = 0; i < 990; i++)
    dot(W * (r() * 1.4 - 0.4), r() * H, r() ** 4 * 1.2, "#a9dfff99");
  for (let i = 0; i < W; i += 40) line(i, 0, i, H, "#a8ccff0b");
  for (let i = 0; i < H; i += 40) line(0, i, W, i, "#a8ccff0b");
  for (let z = 0; z < 87; z++) {
    let old;
    for (let x = -0.6 * W; x < W + 4; x += 3) {
      let u = x / W,
        t = z / 87,
        amp = Math.exp(-((u - 0.83) ** 2) * 19),
        y =
          H *
          (0.81 +
            t * 0.29 +
            0.036 * Math.sin(u * 12 + t * 6) +
            amp *
              (0.12 * Math.sin(10 * u + t * 4) +
                0.038 * Math.cos(26 * u - t * 7) -
                0.13) +
            0.05 * Math.sin(24 * u + 4 * t) * Math.cos(6 * t));
      c.globalAlpha =
        Math.max(0, Math.min(1, (u + 0.56) * 1.8)) * (0.2 + 0.8 * r());
      if (old && z % 3 === 0) line(x - 3, old, x, y, "#519aff75", 0.7);
      dot(x, y, r() * 0.95, z % 6 ? "#4a9fff" : "#96eaff");
      old = y;
    }
  }
  c.globalAlpha = 1;
  let X = (t) => W * (0.055 + 0.91 * t),
    Y = (t) => H * (0.818 - 2.43 * t + 2.12 * t * t),
    p = 0.69;
  for (let k = 0; k < 3; k++) {
    c.beginPath();
    c.moveTo(X(0), Y(0));
    c.quadraticCurveTo(
      X(0.5),
      H * (-0.397 + k * 0.27),
      X(1),
      Y(1) + k * 0.074 * H,
    );
    c.strokeStyle = k ? "#82ceff88" : "#fcd7a0";
    c.lineWidth = k ? 1 : 2;
    c.setLineDash(k ? [3, 6] : []);
    c.shadowColor = "#ffac42";
    c.shadowBlur = k ? 0 : 15;
    c.stroke();
  }
  c.setLineDash([]);
  c.shadowBlur = 0;
  for (let i = 0; i < 1800; i++) {
    let t = r() * p;
    dot(
      X(t),
      Y(t) + (r() + r() - 1) * H * (p - t) * 0.13,
      r() * 1.25,
      "#ffc56999",
    );
  }
  for (let t of [0, 0.17, 0.34, 0.51, p]) {
    glow(X(t), Y(t), t === p ? 65 : 22, "#ff9a29bf");
    glow(X(t), Y(t), t === p ? 23 : 8, "#ffbc48");
    dot(X(t), Y(t), t === p ? 8 : 3, "#ffffe9");
  }
}
// Card pictures: a motif per section, varied by the lesson itself.
const MOTIFS = {
  intro: { color: "#7bb9ff", draw: drawVectors },
  mechanics: { color: "#ffcb71", draw: drawMotion },
  thermal: { color: "#ff9d7a", draw: drawMolecules },
  electro: { color: "#7fc4ff", draw: drawFieldLines },
  optics: { color: "#6ee7c8", draw: drawInterference },
  relativity: { color: "#b199ff", draw: drawCurvedSpace },
  quantum: { color: "#c79bff", draw: drawWavePacket },
  nuclear: { color: "#ff8fb0", draw: drawNucleus },
  condensed: { color: "#6fd8ff", draw: drawLattice },
  astro: { color: "#ffd98a", draw: drawGalaxy },
};

// Small repeatable generator, so that a lesson always gets the same picture.
function seeded(text) {
  let state = 7;
  for (const char of text) state = (state * 31 + char.charCodeAt(0)) % 2147483647;
  state = state || 1;
  return () => (state = (state * 16807) % 2147483647) / 2147483647;
}

function illustrate(el, topic) {
  const brush = surface(el);
  const { c, w, h, glow } = brush;
  const { color, draw } = MOTIFS[topic.section] ?? MOTIFS.intro;
  const random = seeded(topic.slug ?? topic.title);
  random();
  glow(w * (0.35 + 0.3 * random()), h * 0.65, w * 0.55, color + "33");
  c.translate(w / 2, h / 2);
  c.scale(h / 150, h / 150);
  draw(brush, color, random);
}

function curve(c, points, color, width = 1.6) {
  c.beginPath();
  for (const [x, y] of points) c.lineTo(x, y);
  c.strokeStyle = color;
  c.lineWidth = width;
  c.stroke();
}
const range = (n) => [...Array(n).keys()];

function drawVectors({ c, dot, line }, color, random) {
  for (let i = -5; i <= 5; i++) line(i * 26, -62, i * 26, 62, color + "1c");
  for (let i = -2; i <= 2; i++) line(-135, i * 26, 135, i * 26, color + "1c");
  const bend = 0.6 + random();
  curve(c, range(121).map((i) => [i * 2 - 120, 45 * Math.sin((i / 60) * bend * 2 + random() * 0.01) - 4]), color);
  let [x, y] = [-104, 48];
  for (let i = 0; i < 3; i++) {
    const [X, Y] = [x + 50 + 30 * random(), y - 12 - 30 * random()];
    line(x, y, X, Y, "#ffcb71", 2.5);
    dot(X, Y, 4, "#ffe6b0");
    [x, y] = [X, Y];
  }
}

function drawMotion({ c, dot, glow, line }, color, random) {
  const kind = Math.floor(random() * 3);
  if (kind === 0) {
    const height = 70 + 40 * random();
    const path = (t, k) => [-118 + 236 * t, 48 - 4 * height * k * t * (1 - t)];
    for (const k of [1, 0.7, 0.42])
      curve(c, range(60).map((i) => path(i / 59, k)), k === 1 ? color : "#60bcff77", 2);
    const [x, y] = path(0.3 + 0.4 * random(), 1);
    glow(x, y, 32, "#ffab45");
    dot(x, y, 7, "#fff5cd");
  } else if (kind === 1) {
    c.rotate(-0.3 + 0.5 * random());
    for (let j = 1; j <= 4; j++) {
      c.beginPath();
      c.ellipse(0, 0, j * 31, j * (11 + 3 * random()), 0, 0, 7);
      c.strokeStyle = "#6badff88";
      c.stroke();
      const a = random() * 6.3;
      dot(j * 31 * Math.cos(a), j * 12 * Math.sin(a), j + 3, "#bdeaff");
    }
    glow(0, 0, 40, "#ffb45a");
    dot(0, 0, 11, "#fff5cd");
  } else {
    const phase = random() * 6;
    for (let j = 0; j < 9; j++) {
      const angle = 0.75 * Math.sin(phase + j * 0.28);
      const [x, y] = [104 * Math.sin(angle), -58 + 104 * Math.cos(angle)];
      line(0, -58, x, y, `#7bb9ff${j === 8 ? "ff" : "33"}`, j === 8 ? 2 : 1);
      dot(x, y, j === 8 ? 10 : 4, j === 8 ? color : color + "55");
    }
    line(-40, -58, 40, -58, "#a5b5ce", 3);
  }
}

function drawMolecules({ dot, glow, line }, color, random) {
  const speed = 8 + 26 * random();
  for (let j = 0; j < 46; j++) {
    const [x, y, a] = [260 * random() - 130, 116 * random() - 58, 6.3 * random()];
    const r = 2.5 + 4 * random();
    line(x, y, x - speed * Math.cos(a), y - speed * Math.sin(a), color + "55");
    glow(x, y, r * 2.4, color + "55");
    dot(x, y, r, j % 6 ? color : "#ffe6b0");
  }
}

function drawFieldLines({ c, dot, glow }, color, random) {
  const charges = [
    [-44 - 20 * random(), 14 * random() - 7, 1],
    [44 + 20 * random(), 14 * random() - 7, random() < 0.7 ? -1 : 1],
  ];
  for (const [X, Y, q] of charges)
    for (let k = 0; k < 14; k++) {
      let [x, y] = [X + 9 * Math.cos((k * 6.283) / 14), Y + 9 * Math.sin((k * 6.283) / 14)];
      const points = [[x, y]];
      for (let step = 0; step < 90; step++) {
        let [ex, ey] = [0, 0];
        for (const [cx, cy, s] of charges) {
          const d = Math.max(Math.hypot(x - cx, y - cy), 4) ** 3;
          ex += (s * (x - cx)) / d;
          ey += (s * (y - cy)) / d;
        }
        const e = Math.hypot(ex, ey) || 1;
        x += (3 * q * ex) / e;
        y += (3 * q * ey) / e;
        points.push([x, y]);
        if (charges.some(([cx, cy]) => Math.hypot(x - cx, y - cy) < 7)) break;
      }
      curve(c, points, color + "77", 1.1);
    }
  for (const [x, y, q] of charges) {
    glow(x, y, 26, q > 0 ? "#ffab45" : "#4a9fff");
    dot(x, y, 8, q > 0 ? "#ffcb71" : "#7bb9ff");
  }
}

function drawInterference({ c, dot, glow }, color, random) {
  const gap = 18 + 26 * random();
  const wave = 9 + 6 * random();
  for (const y of [-gap, gap]) {
    for (let r = wave; r < 270; r += wave) {
      c.beginPath();
      c.arc(-110, y, r, -1.3, 1.3);
      c.strokeStyle = color + (r < 120 ? "66" : "33");
      c.lineWidth = 1.3;
      c.stroke();
    }
    glow(-110, y, 18, color);
    dot(-110, y, 4, "#ffffff");
  }
}

function drawCurvedSpace({ c, dot, glow }, color, random) {
  const [mass, tilt] = [26 + 26 * random(), 0.36];
  const place = (u, v) => [u, v * tilt + mass / (1 + (u * u + v * v) / 700) - 18];
  for (let i = -7; i <= 7; i++) {
    const steps = range(61).map((k) => k * 4.6 - 138);
    curve(c, steps.map((k) => place(k, i * 19)), color + "66", 1);
    curve(c, steps.map((k) => place(i * 19, k)), color + "44", 1);
  }
  glow(0, mass - 26, 34, "#ffd9a0");
  dot(0, mass - 26, 11, "#fff5cd");
}

function drawWavePacket({ c, glow }, color, random) {
  const k = 0.16 + 0.22 * random();
  const wide = 900 + 1800 * random();
  glow(0, 0, 70, color + "55");
  for (let j = 0; j < 8; j++)
    curve(c, range(141).map((i) => {
      const x = i * 2 - 140;
      return [x, (54 - j * 5) * Math.exp((-x * x) / wide) * Math.cos(k * x + j * 0.35)];
    }), j ? color + "44" : "#efe2ff", j ? 1 : 2);
  const envelope = range(141).map((i) => i * 2 - 140);
  for (const s of [1, -1])
    curve(c, envelope.map((x) => [x, s * 56 * Math.exp((-x * x) / wide)]), "#ffcb7177", 1);
}

function drawNucleus({ c, dot, glow }, color, random) {
  for (let j = 0; j < 7; j++) {
    const [a, bend] = [random() * 6.3, 0.02 * random() - 0.01];
    let [x, y, angle] = [0, 0, a];
    const track = range(60).map(() => {
      angle += bend;
      return [(x += 3 * Math.cos(angle)), (y += 3 * Math.sin(angle))];
    });
    curve(c, track, j % 3 ? color + "88" : "#7bb9ff99", 1.2);
  }
  glow(0, 0, 46, color);
  for (let j = 0; j < 26; j++) {
    const [r, a] = [20 * Math.sqrt(random()), random() * 6.3];
    dot(r * Math.cos(a), r * Math.sin(a), 6.5, j % 2 ? "#ffcb71" : "#8fb4ea");
  }
}

function drawLattice({ c, dot, line }, color, random) {
  const shift = 8 + 14 * random();
  const phase = 6.3 * random();
  const at = (i, j, k) => [
    i * 30 + k * shift - 8,
    j * 30 - k * 12 + 4 * Math.sin(phase + i * 0.9),
  ];
  for (const k of [1, 0])
    for (let i = -4; i <= 4; i++)
      for (let j = -2; j <= 2; j++) {
        const [x, y] = at(i, j, k);
        const tone = color + (k ? "33" : "77");
        if (i < 4) line(x, y, ...at(i + 1, j, k), tone);
        if (j < 2) line(x, y, ...at(i, j + 1, k), tone);
        if (!k) line(x, y, ...at(i, j, 1), color + "33");
        dot(x, y, k ? 3 : 5, k ? color + "77" : (i + j) % 2 ? color : "#ffcb71");
      }
}

function drawGalaxy({ c, dot, glow }, color, random) {
  c.rotate(-0.4 + 0.8 * random());
  c.scale(1, 0.42 + 0.25 * random());
  const winding = 3 + 3 * random();
  for (let j = 0; j < 620; j++) {
    const t = Math.sqrt(random());
    const a = winding * t + (j % 2) * Math.PI + 0.7 * (random() - 0.5);
    dot(128 * t * Math.cos(a), 128 * t * Math.sin(a), 0.5 + 1.5 * random(), j % 5 ? color + "aa" : "#9cc8ff");
  }
  glow(0, 0, 44, "#ffe6b0");
  dot(0, 0, 8, "#ffffff");
}
