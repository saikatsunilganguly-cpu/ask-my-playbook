// Writes an answer onto the ruled page as it arrives.
//
// Fonts are filled outlines with no record of how a pen would draw them, so a true
// stroke-by-stroke animation isn't possible. Instead each word is uncovered by a slanted
// edge moving left to right, goes down dark and wet, then dries. Underlines are real strokes.
//
// The words are real text on the page from the moment they arrive. Space is reserved for
// them straight away and text is only ever added at the end, so nothing already written moves.
// Model text is only ever placed with textContent, never as HTML.

const reduced = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const make = (tag, cls, parent) => {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (parent) parent.append(el);
  return el;
};

/* ---------- a small Markdown reader: paragraphs, lists, headings, code, bold, italics, links ---------- */

function inline(src, open, tokens, style = {}, state = { space: false }) {
  // `open` means more text is still coming, so an unclosed mark at the end is held back.
  const plain = (text) => {
    for (const part of text.split(/(\s+)/)) {
      if (!part) continue;
      if (/^\s+$/.test(part)) state.space = true;
      else {
        tokens.push({ ...style, text: part, space: state.space });
        state.space = false;
      }
    }
  };
  let i = 0, from = 0;
  const nest = (body, extra, end) => {
    plain(src.slice(from, i));
    if (extra.code) { tokens.push({ ...style, ...extra, text: body, space: state.space }); state.space = false; }
    else inline(body, false, tokens, { ...style, ...extra }, state);
    i = from = end;
  };
  while (i < src.length) {
    const rest = src.slice(i), ch = src[i];
    let m;
    if (ch === "`") {
      if ((m = /^`([^`]+)`/.exec(rest))) { nest(m[1], { code: true }, i + m[0].length); continue; }
      if (open) break;
    } else if (ch === "[") {
      if ((m = /^\[([^\]]+)\]\(((?:https?:\/\/|mailto:|\/)[^)\s]+)\)/.exec(rest))) { nest(m[1], { href: m[2] }, i + m[0].length); continue; }
      if (open && /^\[[^\]]*$|^\[[^\]]+\]$|^\[[^\]]+\]\([^)]*$/.test(rest)) break;
    } else if (rest.startsWith("**")) {
      if ((m = /^\*\*(?=\S)([\s\S]*?\S)\*\*/.exec(rest))) { nest(m[1], { bold: true }, i + m[0].length); continue; }
      if (open) break;
      i += 2; continue;
    } else if ((ch === "*" || ch === "_") && /^.\S/.test(rest) && !/\w/.test(src[i - 1] || "")) {
      const close = ch === "*" ? /^\*(?=\S)([^*]*?\S)\*(?!\*)/ : /^_(?=\S)([^_]*?\S)_(?!\w)/;
      if ((m = close.exec(rest))) { nest(m[1], { italic: true }, i + m[0].length); continue; }
      if (open) break;
    }
    i += 1;
  }
  plain(src.slice(from, i));
  return tokens;
}

export function parse(src, final) {
  // Until the end, the last word may still be growing ("impro" -> "improvements"): wait for a space.
  const text = final ? src : src.slice(0, src.search(/\S*$/));
  const blocks = [];
  let gap = true, fence = null;
  for (const line of text.split("\n")) {
    const last = blocks[blocks.length - 1];
    if (/^\s*```/.test(line)) {
      if (fence) fence = null;
      else blocks.push((fence = { tag: "pre", src: "" }));
      gap = true;
      continue;
    }
    if (fence) { fence.src += (fence.src ? "\n" : "") + line; continue; }
    if (!line.trim()) { gap = true; continue; }
    let m;
    if ((m = /^#{1,6}\s+(.*)/.exec(line))) { blocks.push({ tag: "h2", src: m[1] }); gap = true; continue; }
    if ((m = /^(\s*)(?:[-*+•]|(\d+)[.)])\s+(.*)/.exec(line)))
      blocks.push({ tag: "li", number: m[2] || "", deep: m[1].length >= 2, src: m[3] });
    else if (last && last.tag !== "pre" && last.tag !== "h2" && (!gap || (last.tag === "li" && /^\s/.test(line))))
      last.src += " " + line.trim();
    else blocks.push({ tag: "p", src: line.trim() });
    gap = false;
  }
  blocks.forEach((b, i) => {
    const open = !final && i === blocks.length - 1;
    b.tokens = b.tag === "pre" ? b.src.split("\n").map((t, k) => ({ text: (k ? "\n" : "") + t })) : inline(b.src, open, []);
  });
  return blocks;
}

/* ---------- the page ---------- */

class Page {
  constructor(root, data) {
    this.root = root;
    this.id = data.id;
    root.replaceChildren();
    this.blocks = [];
    this.queue = [];
    this.wait = 0;
    this.live = data.live;
    this.final = false;
    this.settled = false;
    this.instant = !data.live || !data.motion || reduced();

    this.skip = make("button", "nb-skip", root);
    this.skip.type = "button";
    this.skip.textContent = "Skip animation";
    this.skip.hidden = this.instant;
    this.skip.onclick = () => this.finishNow();

    this.heading = make("h1", "nb-q", root);
    this.words(data.question, this.heading);
    this.rule = make("div", "nb-rule", root);
    this.rule.innerHTML =
      '<svg viewBox="0 0 330 30" preserveAspectRatio="none" aria-hidden="true">' +
      '<path pathLength="1" d="M3 9C60 5 118 4 170 7s110 1 157-3"/><path pathLength="1" d="M40 16c70-5 150-3 214-7"/></svg>';
    this.body = make("div", "nb-ans", root);
    this.note = make("p", "nb-wait", this.body);
    this.note.textContent = data.waiting || "";
    this.note.hidden = !data.live;
    this.status = make("div", "nb-sr", root);
    this.status.setAttribute("role", "status");
    this.below = make("button", "nb-below", root);
    this.below.type = "button";
    this.below.textContent = "Still writing below";
    this.below.hidden = true;
    this.below.onclick = () => this.at?.scrollIntoView({ block: "center", behavior: this.instant ? "auto" : "smooth" });

    if (data.live) {
      root.dataset.busy = "1";
      this.status.textContent = "Writing an answer.";
      const page = root.closest(".st-key-page") || root;
      if (page.getBoundingClientRect().top < 0 || innerWidth <= 900) page.scrollIntoView({ block: "start" });
    }
    this.flushIfInstant();
  }

  words(text, into) {  // the question: plain text, never read as Markdown
    text.split(/(\s+)/).forEach((part) => {
      if (/^\s*$/.test(part)) { if (part) into.append(" "); return; }
      this.enqueue(make("span", "nb-w nb-off", into), part);
    });
  }

  enqueue(span, text) { span.textContent = text; this.queue.push(span); }

  setText(text, final) {
    if (this.final) return;
    if (text && !this.note.hidden) this.noteDue = true;
    this.final = final;
    const next = parse(text, final);
    // Normally text only grows. If the finished text differs from what streamed, redo from there.
    next.forEach((b, i) => {
      const mine = this.blocks[i];
      const same = mine && mine.sig === b.tag + b.number + b.deep &&
        mine.done.every((t, k) => b.tokens[k] && b.tokens[k].text === t.text && b.tokens[k].href === t.href);
      if (mine && !same) this.cut(i);
      if (!this.blocks[i]) this.open(b);
      this.grow(this.blocks[i], b.tokens);
    });
    if (next.length < this.blocks.length) this.cut(next.length);
    this.flushIfInstant();
  }

  cut(from) {
    this.blocks.splice(from).forEach((b) => b.el.remove());
    this.body.querySelectorAll("ol:empty, ul:empty").forEach((l) => l.remove());
    this.queue = this.queue.filter((w) => w.isConnected);
  }

  open(b) {
    let parent = this.body;
    if (b.tag === "li") {
      const tag = b.number ? "ol" : "ul", last = this.body.lastElementChild;
      parent = last && (last.localName === tag || (b.deep && /^[ou]l$/.test(last.localName))) ? last : make(tag, "", this.body);
      parent.setAttribute("role", "list");
    }
    const el = make(b.tag, "", parent);
    if (b.tag === "li") {
      el.classList.add("nb-unmarked");
      if (b.number) { el.dataset.n = b.number; el.value = +b.number; }
      if (b.deep) el.classList.add("nb-deep");
    }
    this.blocks.push({ sig: b.tag + b.number + b.deep, el, done: [], host: null, style: "" });
  }

  grow(block, tokens) {
    for (const t of tokens.slice(block.done.length)) {
      const style = [t.href || "", t.bold, t.italic, t.code].join("|");
      if (t.space && style !== block.style) block.el.append(" ");
      if (style !== block.style || !block.host) {
        let host = block.el;
        if (t.href) {
          host = make("a", "", host);
          host.href = t.href;
          if (/^https?:/.test(t.href)) { host.target = "_blank"; host.rel = "noopener"; }
        }
        if (t.bold) host = make("strong", "", host);
        if (t.italic) host = make("em", "", host);
        if (t.code) host = make("code", "", host);
        block.host = host;
        block.style = style;
      } else if (t.space) block.host.append(" ");
      this.enqueue(make("span", "nb-w nb-off", block.host), t.text);
      block.done.push(t);
    }
  }

  show(word) {
    word.classList.remove("nb-off");
    word.closest("li")?.classList.remove("nb-unmarked");
    if (this.noteDue && this.body.contains(word)) this.note.hidden = true;
  }

  flushIfInstant() {
    if (!this.instant) return;
    this.queue.splice(0).forEach((w) => this.show(w));
    this.rule.classList.add("nb-drawn", "nb-still");
    if (this.final) this.settle();
  }

  finishNow() {
    this.instant = true;
    this.skip.hidden = true;
    this.root.querySelectorAll(".nb-ink").forEach((w) => w.classList.remove("nb-ink"));
    this.flushIfInstant();
    this.below.hidden = true;
  }

  step(now) {
    if (this.settled) return;
    if (!this.instant && reduced()) this.finishNow();
    const dt = Math.min(now - (this.last || now), 60);
    this.last = now;
    // Unhurried, but always faster than reading, and quicker when a lot of text is waiting.
    const behind = this.queue.length;
    const rate = behind > 70 ? 1.9 : behind > 35 ? 1.45 : 1;
    this.wait -= dt * rate;
    while (this.wait <= 0 && this.queue.length) {
      const word = this.queue.shift(), text = word.textContent;
      const time = Math.max(48, Math.min(text.length, 24) * 15);
      word.style.setProperty("--d", (time / rate) * 1.25 + "ms");
      this.show(word);
      word.classList.add("nb-ink");
      setTimeout(() => word.classList.remove("nb-ink"), 1300);
      this.at = word;
      const block = word.closest("p, li, h1, h2, pre"), next = this.queue[0];
      this.wait += time + (/[.:;?!]$/.test(text) ? 90 : /,$/.test(text) ? 40 : 8);
      if (!next || next.closest("p, li, h1, h2, pre") !== block) {
        this.wait += 150;
        if (block === this.heading) this.rule.classList.add("nb-drawn");
      }
    }
    if (this.wait < 0) this.wait = 0;
    const r = this.at && this.at.getBoundingClientRect();
    this.below.hidden = !(r && r.top > innerHeight - 12 && this.queue.length);
    if (this.final && !this.queue.length) this.settle();
  }

  settle() {  // done: leave ordinary text behind, laid out exactly the same
    if (this.settled) return;
    this.settled = true;
    this.skip.hidden = this.below.hidden = this.note.hidden = true;
    delete this.root.dataset.busy;
    if (this.live) this.status.textContent = "Answer ready. " + this.body.innerText;
    setTimeout(() => {
      if (!this.root.isConnected) return;
      this.root.querySelectorAll(".nb-w").forEach((w) => w.replaceWith(w.textContent));
      this.root.querySelectorAll("p, li, h1, h2, strong, em, a, code").forEach((el) => el.normalize());
    }, this.instant ? 0 : 1350);
  }
}

export default function ink({ data, parentElement }) {
  const root = parentElement.querySelector(".nb-ink-root");
  let page = root.page;
  if (!page || page.id !== data.id) page = root.page = new Page(root, data);
  if (!data.live) page.setText(data.text, true);
  if (!data.motion && !page.instant) page.finishNow();

  // Streamlit remounts a component whenever its data changes, which would restart the ink.
  // So streamed text arrives in a hidden element beside it, and is read from there.
  let frame = 0;
  const tick = (now) => {
    if (!page.final) {
      const feed = document.querySelector(`.st-key-${data.feed} [data-state]`);
      if (feed) page.setText(feed.textContent, feed.dataset.state === "done");
    }
    page.step(now);
    if (!page.settled) frame = requestAnimationFrame(tick);
  };
  if (!page.settled) frame = requestAnimationFrame(tick);
  return () => cancelAnimationFrame(frame);
}
