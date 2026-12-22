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
function illustrate(el, title) {
  let i = /статика|законы ньютона|сил[аы]|механиз|инерц|масс|давлен|связанн|работа|напряжен/i.test(title)
    ? 0
    : /газ|температур|тепл|броун|термод|плавл|кипен|атом/i.test(title)
      ? 1
      : 2;
  let { c, w, h, dot, glow, line } = surface(el),
    color = ["#56dbff", "#b199ff", "#4fe7c7"][i % 3];
  glow(w / 2, h * 0.65, w * 0.55, color + "40");
  c.translate(w / 2, h / 2);
  c.scale(h / 150, h / 150);
  if (/баллист|падение|кинематика|равноускор|уравнения движения|наименьш/i.test(title)) {
    for (let arc = 0; arc < 3; arc++) {
      c.beginPath();
      c.moveTo(-119, 45);
      c.quadraticCurveTo(0, -145 + arc * 52, 119, 45);
      c.strokeStyle = arc ? "#60bcff88" : "#ffce78";
      c.lineWidth = 2;
      c.stroke();
    }
    glow(0, -50, 34, "#ffab45");
    dot(0, -50, 7, "#fff5cd");
  } else if (/инерц|двигател|орбит|тяготен|атом|кеплер|окружност|центральн|гироскоп/i.test(title)) {
    c.rotate(-0.25);
    for (let j = 1; j <= 4; j++) {
      c.beginPath();
      c.ellipse(0, 0, j * 32, j * 12, 0, 0, Math.PI * 2);
      c.strokeStyle = "#6badff99";
      c.stroke();
      const a = j * 4;
      dot(j * 32 * Math.cos(a), j * 12 * Math.sin(a), j + 3, "#bdeaff");
    }
    glow(0, 0, 42, "#78adff");
    dot(0, 0, 12, "white");
  } else if (/колеб|волн|оптика|индукц|термод|ток|линз|отражен|маятник|звук|осциллятор|жидкост|гамильтон/i.test(title)) {
    for (let j = 0; j < 18; j++) {
      c.beginPath();
      for (let x = -150; x <= 150; x++) {
        c.lineTo(x, Math.sin(x / 29 + j / 10) * 52 * Math.cos(x / 96));
      }
      c.strokeStyle = j % 2 ? "#6edeffaa" : "#a99eff88";
      c.stroke();
    }
  } else if (i % 3 === 0) {
    for (let j = -3; j <= 3; j++) {
      line(-110, j * 16 + 20, 110, j * 16 - 20, color + "27");
      line(j * 33, -60, j * 33, 60, color + "27");
    }
    line(-98, 17, 98, -17, color, 4);
    line(-13, 34, 0, 0, color, 2);
    line(13, 34, 0, 0, color, 2);
    line(-16, 35, 16, 35, color, 2);
    for (let x of [-70, 70]) {
      let y = -x * 0.175;
      line(x, y, x, y + 31, color);
      line(x, y + 31, x - 6, y + 24, color);
      line(x, y + 31, x + 6, y + 24, color);
      glow(x, y - 16, 42, color + "80");
      dot(x, y - 16, 16, color);
      glow(x - 5, y - 22, 16, "#ffffff");
    }
  } else if (i % 3 === 1) {
    for (let j = 0; j < 52; j++) {
      let x = Math.sin(j * 194) * 126,
        y = Math.sin(j * 57) * 54,
        r = 3 + (j % 6);
      line(x, y, x - 22 * Math.cos(j), y + 14 * Math.sin(j), color + "72");
      glow(x, y, r * 2.6, color + "66");
      dot(x, y, r, color);
      glow(x - r * 0.3, y - r * 0.4, r, "#ffffff");
    }
  } else {
    for (let j = 0; j < 25; j++) {
      c.rotate((Math.PI * 2) / 25);
      c.beginPath();
      c.ellipse(0, 0, 110, 23, 0, 0, 7);
      c.strokeStyle = color + "66";
      c.stroke();
    }
    glow(0, 0, 58, color);
    dot(0, 0, 11, "white");
  }
}
