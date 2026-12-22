// Turns lesson markup from the database into safe DOM with rendered formulas.
// The lists must stay in step with src/model/content_check.py.
const TAGS = new Set(
  (
    "h2 h3 h4 p ul ol li b i strong em sup sub br table thead tbody tr th td " +
    "figure figcaption details summary div svg g path line circle ellipse rect " +
    "polyline polygon text tspan"
  ).split(" "),
);
const CLASSES = new Set(
  "note key axis line dash accent force warm soft fill".split(" "),
);
const ATTRIBUTES = new Set(
  (
    "viewBox d x y x1 y1 x2 y2 cx cy r rx ry dx dy points transform width height " +
    "text-anchor font-size colspan rowspan"
  ).split(" "),
);
const MARKERS = new Set(["url(#arrow)", "url(#arrow-warm)"]);

function escapeText(value) {
  const el = document.createElement("span");
  el.textContent = value;
  return el.innerHTML;
}

function cleanAttributes(node) {
  for (const name of node.getAttributeNames()) {
    const value = node.getAttribute(name);
    if (name === "class") {
      const kept = value.split(/\s+/).filter((c) => CLASSES.has(c));
      node.setAttribute("class", kept.join(" "));
    } else if (/^marker-(end|start)$/.test(name) && MARKERS.has(value)) continue;
    else if (!ATTRIBUTES.has(name)) node.removeAttribute(name);
  }
}

function tex(source, display) {
  const span = document.createElement("span");
  katex.render(source, span, { displayMode: display, throwOnError: false });
  return span;
}

function renderMath(root) {
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  const nodes = [];
  while (walker.nextNode())
    if (/\\[([]/.test(walker.currentNode.data)) nodes.push(walker.currentNode);
  for (const node of nodes) {
    const parts = document.createDocumentFragment();
    let last = 0;
    for (const m of node.data.matchAll(/\\\(([^]+?)\\\)|\\\[([^]+?)\\\]/g)) {
      parts.append(
        node.data.slice(last, m.index),
        tex(m[1] ?? m[2], m[2] !== undefined),
      );
      last = m.index + m[0].length;
    }
    parts.append(node.data.slice(last));
    node.replaceWith(parts);
  }
}

// Returns an HTML string so that it can be used inside templates.
function rich(html) {
  const template = document.createElement("template");
  template.innerHTML = html;
  for (const node of template.content.querySelectorAll("*")) {
    if (!TAGS.has(node.localName)) node.replaceWith(node.textContent);
    else cleanAttributes(node);
  }
  renderMath(template.content);
  for (const figure of template.content.querySelectorAll("figure")) {
    const svg = figure.querySelector("svg");
    svg?.setAttribute("role", "img");
    svg?.setAttribute(
      "aria-label",
      figure.querySelector("figcaption")?.textContent || "Рисунок",
    );
  }
  // Wide tables scroll on their own instead of stretching the page.
  for (const table of template.content.querySelectorAll("table")) {
    const box = document.createElement("div");
    box.className = "scroll";
    table.replaceWith(box);
    box.append(table);
  }
  return template.innerHTML;
}
