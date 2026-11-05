/* Spatter PTV — интерфейс. Без сборки и библиотек: обычный JavaScript.
   Python отвечает через window.pywebview.api (окно) или через /api/<метод> (браузерный режим). */
"use strict";

// ---------------------------------------------------------------- мост к Python
const KEY = document.querySelector('meta[name="bridge-key"]').content;
const NATIVE = KEY.startsWith("%%");
const ready = NATIVE ? new Promise((res) => {
  if (window.pywebview && window.pywebview.api && window.pywebview.api.state) return res();
  window.addEventListener("pywebviewready", () => res(), { once: true });
}) : Promise.resolve();

async function call(name, ...args) {
  let r;
  if (NATIVE) {
    await ready;
    r = await window.pywebview.api[name](...args);
  } else {
    const resp = await fetch("/api/" + name, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Spatter-Key": KEY },
      body: JSON.stringify(args),
    });
    r = await resp.json();
  }
  if (!r || !r.ok) throw new Error((r && r.error) || "Программа не ответила.");
  return r.data;
}

// ---------------------------------------------------------------- пиксельные иконки 8×8
const ICONS = {
  right: ["....#...", "....##..", "#######.", "########", "#######.", "....##..", "....#...", "........"],
  gear: ["...##...", ".######.", ".##..##.", "###..###", "###..###", ".##..##.", ".######.", "...##..."],
  folder: ["........", "###.....", "####....", "########", "#......#", "#......#", "########", "........"],
  search: [".####...", "#....#..", "#....#..", "#....#..", ".####...", "....##..", ".....##.", "......##"],
  check: ["........", ".......#", "......##", "#....##.", "##..##..", ".####...", "..##....", "........"],
  cross: ["##....##", ".##..##.", "..####..", "...##...", "..####..", ".##..##.", "##....##", "........"],
  play: [".#......", ".##.....", ".###....", ".####...", ".###....", ".##.....", ".#......", "........"],
  plus: ["...##...", "...##...", "...##...", "########", "########", "...##...", "...##...", "...##..."],
  ext: ["....####", "......##", ".....#.#", "....#..#", "#..#....", "#.#.....", "#.......", "#####..."],
  trash: ["..####..", "########", ".#....#.", ".#.##.#.", ".#.##.#.", ".#.##.#.", ".######.", "........"],
  chev: [".##.....", "..##....", "...##...", "....##..", "...##...", "..##....", ".##.....", "........"],
  box: ["########", "#..##..#", "#......#", "#..##..#", "#......#", "#..##..#", "#......#", "########"],
  layers: ["...##...", ".##..##.", "#......#", ".##..##.", "#.####.#", ".##..##.", "#.####.#", "...##..."],
};
function rot(m) { return m.map((_, y) => m.map((r) => r[y]).reverse().join("")); }
ICONS.down2 = rot(ICONS.right); ICONS.left = rot(ICONS.down2); ICONS.up = rot(ICONS.left);

function icon(name, size = 16) {
  const m = ICONS[name];
  if (!m) return "";
  let d = "";
  m.forEach((row, y) => {
    let x = 0;
    while (x < 8) {
      if (row[x] !== "#") { x++; continue; }
      const x0 = x; while (x < 8 && row[x] === "#") x++;
      d += `M${x0} ${y}h${x - x0}v1h-${x - x0}z`;
    }
  });
  return `<svg class="icon" width="${size}" height="${size}" viewBox="0 0 8 8" aria-hidden="true"><path fill="currentColor" d="${d}"/></svg>`;
}

// ---------------------------------------------------------------- форматирование
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
function num(v, digits = 1) {
  if (v === null || v === undefined || Number.isNaN(+v)) return "—";
  return (+v).toLocaleString("ru-RU", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}
function int(v) { return v === null || v === undefined ? "—" : Math.round(+v).toLocaleString("ru-RU"); }
function bytes(b) {
  if (b === null || b === undefined) return "—";
  const u = ["Б", "КБ", "МБ", "ГБ", "ТБ"]; let i = 0; let v = +b;
  while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
  return `${num(v, v < 10 && i > 0 ? 1 : 0)} ${u[i]}`;
}
function dur(s) {
  if (s === null || s === undefined || !isFinite(s)) return "—";
  s = Math.max(0, Math.round(s));
  if (s < 60) return `${s} с`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m} мин ${s % 60} с`;
  return `${Math.floor(m / 60)} ч ${m % 60} мин`;
}
function parseNum(v) {
  if (v === null || v === undefined) return null;
  const t = String(v).trim().replace(",", ".").replace(/\s/g, "");
  if (t === "") return null;
  const n = Number(t);
  return Number.isFinite(n) ? n : NaN;
}
const pad2 = (n) => String(n).padStart(2, "0");
function runLabel(name) {
  const [d, t] = String(name).split("_");
  return `${d ? d.slice(8, 10) + "." + d.slice(5, 7) : ""} ${t ? t.slice(0, 2) + ":" + t.slice(2, 4) : ""}`.trim();
}

// ---------------------------------------------------------------- состояние
const S = {
  tab: "data",
  app: null,
  dsId: null,
  info: {},
  data: { path: "", err: null, notice: null },
  proc: { params: {}, index: 0, preview: null, prevErr: null, prevLoading: false, scale: null, scaleErr: null, scalePath: "", showScale: false, err: null },
  st: { run: null, data: null, err: null, loading: false, T: null, show: "both", notice: null,
        src: null, picking: false, drag: null },
  res: { runs: [], run: null, data: null, chart: "angle", err: null },
  jobs: [],
  dialog: null,
  setErr: null,
  confirm: null,
};
const store = {
  get(k, d) { try { const v = localStorage.getItem("spatter:" + k); return v ? JSON.parse(v) : d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem("spatter:" + k, JSON.stringify(v)); } catch { /* браузерное хранилище может быть недоступно */ } },
};

const DEFAULT_PARAMS = { fps: "", exposure_s: "", mm_per_px: "0.12888", normal_deg: 0, speed_cone_deg: 20,
  k_high: 6, k_low: 3, mask_bright: 25, max_disp_px: 450, ncc_min: 0.5, acceptance_correction: true, use_single_frame: true };

function paramsFor(id) {
  if (!S.proc.params[id]) {
    const ds = dataset(id) || {};
    S.proc.params[id] = { ...DEFAULT_PARAMS, ...(ds.params || {}), ...store.get("params:" + id, {}) };
  }
  return S.proc.params[id];
}
function dataset(id) { return (S.app?.datasets || []).find((d) => d.id === id); }
function jobOf(kind) {
  const js = S.jobs.filter((j) => j.kind === kind);
  return js.find((j) => j.state === "running") || js[js.length - 1];
}
function runningJob() { return S.jobs.find((j) => j.state === "running"); }
function dsTitle(id) { return dataset(id)?.title || id; }

// ---------------------------------------------------------------- общие куски разметки
function panel(title, body, { aside = "", cls = "", bodyCls = "", id = "" } = {}) {
  return `<section class="panel ${cls}" ${id ? `id="${id}"` : ""}>
    <h2 class="panel__title"><span>${title}</span>${aside ? `<span class="panel__aside">${aside}</span>` : ""}</h2>
    <div class="panel__body ${bodyCls}">${body}</div></section>`;
}
function note(text, kind = "", mark = "!") {
  return `<div class="note ${kind ? "note--" + kind : ""}" role="${kind === "error" ? "alert" : "status"}">
    <span class="note__mark">${mark}</span><div>${text}</div></div>`;
}
function meter(frac, segs = 16, cls = "") {
  const on = Math.round(Math.max(0, Math.min(1, frac || 0)) * segs);
  let h = `<div class="meter ${cls}" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round((frac || 0) * 100)}">`;
  for (let i = 0; i < segs; i++) h += `<span class="meter__seg ${i < on ? "is-on" : ""}"></span>`;
  return h + "</div>";
}
function field(label, inner, hint = "") {
  return `<label class="field"><span class="field__label px px-8">${label}</span>${inner}${hint ? `<span class="field__hint">${hint}</span>` : ""}</label>`;
}
function dirButtons(value, attr) {
  const dirs = [[0, "right", "Вправо"], [90, "up", "Вверх"], [180, "left", "Влево"], [270, "down2", "Вниз"]];
  return `<div class="dirs" role="group" aria-label="Направление нормали">${dirs.map(([deg, ic, t]) =>
    `<button class="btn btn--icon ${+value === deg ? "is-on" : ""}" ${attr}="${deg}" title="${t}" aria-pressed="${+value === deg}">${icon(ic)}</button>`).join("")}</div>`;
}
function jobProgress(j, opts = {}) {
  if (!j) return "";
  if (j.state === "running") {
    let line = esc(j.message || "");
    if (j.eta) line += ` · осталось ≈ ${dur(j.eta)}`;
    return `<div class="progress" data-job="${j.id}">
      <div class="toolbar"><span class="badge badge--neon">Идёт</span><span class="grow ellipsis">${esc(j.title)}</span>
        <button class="btn btn--sm" data-act="cancel" data-id="${j.id}">${icon("cross")}Отмена</button></div>
      ${meter(j.fraction, opts.segs || 32)}
      <div class="small dim">${line}</div></div>`;
  }
  if (j.state === "error") return note(`<p>${esc(j.error)}</p>`, "error");
  if (j.state === "cancelled") return note("<p>Остановлено.</p>");
  return "";
}
function tile(v, label, cls = "") {
  return `<div class="tile ${cls}"><span class="tile__num">${v}</span><span class="tile__label px px-8">${label}</span></div>`;
}

// ---------------------------------------------------------------- шапка и подвал
function renderTabs() {
  document.querySelectorAll(".tab").forEach((b) => {
    const on = b.dataset.tab === S.tab;
    b.classList.toggle("is-on", on);
    b.setAttribute("aria-current", on ? "page" : "false");
  });
}
function renderFoot() {
  const j = runningJob();
  const f = document.getElementById("foot");
  if (j) {
    f.innerHTML = `<div class="foot__msg"><span class="badge badge--neon">Идёт</span>
      <span class="ellipsis">${esc(j.title)} — ${esc(j.message || "")}</span></div>
      ${meter(j.fraction, 16)}<span class="foot__pct px px-16">${Math.round(j.fraction * 100)}%</span>
      <button class="btn btn--sm" data-act="cancel" data-id="${j.id}">${icon("cross")}Отмена</button>`;
  } else {
    const lib = S.app?.settings?.library_dir || "";
    f.innerHTML = `<div class="foot__msg"><span class="badge">Готов</span>
      <span class="small dim ellipsis">Результаты: ${esc(lib)}</span></div>
      <span class="small dim">${NATIVE ? "" : "браузерный режим · "}v${esc(S.app?.version || "")}</span>`;
  }
}

// ---------------------------------------------------------------- экран «Данные»
function dsMeta(d) {
  const where = d.kind === "zip" ? `${d.path.split(/[\\/]/).pop()}${d.inner ? " › " + d.inner : ""}` : d.path;
  return `${esc(where)} · ${int(d.frames)} кадров${d.bytes ? " · " + bytes(d.bytes) : ""}`;
}
function renderData() {
  const dsList = S.app?.datasets || [];
  let left = "";
  if (S.data.notice) left += note(`<p>${S.data.notice}</p>`, "ok", icon("check"));
  if (!dsList.length) {
    left += `<div class="empty"><div class="px px-32">Наборов нет</div>
      <p>Добавь zip-архив с кадрами или папку с ними. Архив распаковывать не нужно — кадры читаются прямо из него.</p></div>`;
  } else {
    left += `<div class="list">${dsList.map((d, i) => {
      const cur = d.id === S.dsId;
      const tag = d.status === "ready" ? (cur ? "Выбран" : d.kind === "zip" ? "Zip" : "Папка") : "Нет файла";
      return `<button class="item ${cur ? "is-current" : ""}" data-act="select-ds" data-id="${esc(d.id)}">
        <span class="item__n px px-16">${pad2(i + 1)}</span>
        <span><span class="item__title" style="display:block">${esc(d.title)}</span><span class="item__meta" style="display:block">${dsMeta(d)}</span></span>
        <span class="item__tag px px-8">${tag}</span></button>`;
    }).join("")}</div>`;
  }
  left += `<div class="col" style="margin-top:auto">
    ${S.app?.native ? `<div class="row"><button class="btn btn--brass" data-act="add-zip">${icon("plus")}Zip-архив</button>
      <button class="btn" data-act="add-folder">${icon("folder")}Папка</button></div>` : ""}
    <form class="inline" data-form="add">
      <input class="input" name="path" value="${esc(S.data.path)}" placeholder="${S.app?.native ? "или путь к zip / папке" : "путь к zip или папке"}" aria-label="Путь к zip или папке">
      <button class="btn ${S.app?.native ? "" : "btn--brass"}" type="submit">${icon("plus")}Добавить</button></form>
    ${S.data.err ? note(`<p>${esc(S.data.err)}</p>`, "error") : ""}</div>`;

  const ds = dataset(S.dsId);
  let right;
  if (!ds) {
    right = `<div class="empty"><div class="px px-16">Набор не выбран</div>
      <p>Если в архиве несколько папок с записями, каждая станет отдельным набором. Служебные файлы архивов (__MACOSX и т. п.) пропускаются.</p></div>`;
  } else {
    const info = S.info[ds.id];
    const confirm = S.confirm === "remove:" + ds.id;
    right = `<h3 class="lead" style="margin:0">${esc(ds.title)}</h3>`;
    if (ds.status !== "ready") right += note(`<p>Файла нет на месте: <code>${esc(ds.path)}</code>. Если его перенесли — убери набор и добавь заново из нового места.</p>`, "error");
    const rows = [
      ["Файл", ds.kind === "zip" ? esc(ds.path) : "—"],
      ["Папка", ds.kind === "zip" ? (ds.inner ? esc(ds.inner) : "корень архива") : esc(ds.path)],
      ["Кадров", info ? int(info.frames) : int(ds.frames)],
      ["Номера", info && info.first !== undefined ? `${info.first} – ${info.last}${info.gaps ? ` · пропусков ${info.gaps}` : " · без пропусков"}` : "…"],
      ["Объём кадров", bytes(ds.bytes)],
      ["Добавлен", esc(ds.added || "")],
    ];
    right += `<dl class="facts">${rows.map(([k, v]) => `<dt class="px px-8">${k}</dt><dd>${v}</dd>`).join("")}</dl>`;
    right += `<div class="row">
      <button class="btn btn--brass" data-act="to-proc" ${ds.status !== "ready" ? "disabled" : ""}>${icon("play")}Обработать</button>
      <button class="btn" data-act="open-path" data-path="${esc(ds.kind === "zip" ? ds.path.replace(/[\\/][^\\/]*$/, "") : ds.path)}">${icon("folder")}Где лежит</button>
      <button class="btn btn--sm right" data-act="remove-ds" data-id="${esc(ds.id)}">${icon("trash", 8)}${confirm ? "Точно?" : "Убрать из списка"}</button></div>`;
    const runs = info?.runs || [];
    if (runs.length) {
      right += `<h3 class="section-title px px-8">Обработки этого набора</h3><div class="list">${runs.map((r, i) => `
        <button class="item" data-act="goto-run" data-path="${esc(r.path)}">
          <span class="item__n px px-8">${pad2(runs.length - i)}</span>
          <span><span class="item__title" style="display:block">${esc(runLabel(r.name))} · ${int(r.particles)} частиц</span>
          <span class="item__meta" style="display:block">${r.max_blur_px ? `резкость ≤ ${num(r.max_blur_px, 2)} пикс: ${int(r.kept)} частиц` : "без отбора по резкости"}${r.speed_median ? " · " + num(r.speed_median, 1) + " м/с" : ""}</span></span>
          <span class="item__tag px px-8">${icon("layers")}</span></button>`).join("")}</div>`;
    }
    right += `<p class="small dim" style="margin:0">«Убрать из списка» не трогает сам архив или папку.</p>`;
  }
  return `<div class="screen screen--data">
    ${panel("Наборы кадров", left, { aside: dsList.length ? `${dsList.length}` : "" })}
    ${panel("Набор", right)}</div>`;
}

// ---------------------------------------------------------------- экран «Обработка»
function renderProc() {
  const ready = (S.app?.datasets || []).filter((d) => d.status === "ready");
  if (!ready.length) {
    return `<div class="screen screen--one">${panel("Обработка", `<div class="empty">
      <div class="px px-32">Нечего обрабатывать</div><p>Сначала добавь zip-архив или папку с кадрами на вкладке «Данные».</p>
      <button class="btn btn--brass" data-tab-go="data">${icon("left")}К данным</button></div>`)}</div>`;
  }
  if (!S.dsId || !ready.find((d) => d.id === S.dsId)) S.dsId = ready[0].id;
  const p = paramsFor(S.dsId);
  const info = S.info[S.dsId];
  const job = jobOf("process");
  const busy = job && job.state === "running";

  let left = field("Набор", `<select class="select" data-act="choose-ds">${ready.map((d) =>
    `<option value="${esc(d.id)}" ${d.id === S.dsId ? "selected" : ""}>${esc(d.title)}</option>`).join("")}</select>`,
    info?.frames ? `${int(info.frames)} кадров · № ${info.first}–${info.last}${info.gaps ? ` · пропусков ${info.gaps}` : ""}` : "Считаю кадры…");
  left += `<div class="grid2">
    ${field("Частота кадров", `<div class="inline"><input class="input input--num" data-p="fps" value="${esc(p.fps)}" inputmode="decimal" placeholder="например 525"><span class="unit small">кадр/с</span></div>`)}
    ${field("Экспозиция", `<div class="inline"><input class="input input--num" data-p="exposure_s" value="${esc(p.exposure_s)}" inputmode="decimal" placeholder="не знаю"><span class="unit small">с</span></div>`)}
  </div>`;
  left += field("Масштаб", `<div class="inline"><input class="input input--num" data-p="mm_per_px" value="${esc(p.mm_per_px)}" inputmode="decimal"><span class="unit small">мм/пикс</span>
      <button class="btn" data-act="scale">По линейке</button></div>`,
    "Масштаб меняется после любой перестановки камеры.");
  if (S.proc.showScale) {
    left += `<form class="inline" data-form="scale"><input class="input" name="path" value="${esc(S.proc.scalePath)}" placeholder="путь к фото линейки"><button class="btn" type="submit">Измерить</button></form>`;
  }
  if (S.proc.scaleErr) left += note(`<p>${esc(S.proc.scaleErr)}</p>`, "error");
  if (S.proc.scale) left += note(`<p>${num(S.proc.scale.px_per_mm, 2)} пикс/мм → ${num(S.proc.scale.mm_per_px, 5)} мм/пикс · делений ${S.proc.scale.ticks}, разброс по кадру ${num(100 * (S.proc.scale.nonuniformity || 0), 1)} %</p>`, "ok", icon("check"));
  left += field("Нормаль к образцу на кадре", dirButtons(p.normal_deg, "data-normal"), "Куда смотрит перпендикуляр к поверхности монетки. Монетка слева — вправо.");
  left += field("Скорости по частицам", `<div class="row"><div class="seg">${[10, 20, 30].map((c) =>
    `<button class="btn ${+p.speed_cone_deg === c ? "is-on" : ""}" data-cone="${c}">±${c}°</button>`).join("")}
    <button class="btn ${p.speed_cone_deg === "all" ? "is-on" : ""}" data-cone="all">Все</button></div></div>`,
    "В узком конусе у нормали камера видит почти все частицы, поэтому распределение честнее.");
  left += `<details class="more"><summary class="px px-8">${icon("chev")}Тонкая настройка</summary><div class="col">
    <div class="grid2">
      ${field("Порог ядра, σ", `<input class="input input--num" data-p="k_high" value="${esc(p.k_high)}">`)}
      ${field("Порог края, σ", `<input class="input input--num" data-p="k_low" value="${esc(p.k_low)}">`)}
      ${field("Маска яркого фона", `<input class="input input--num" data-p="mask_bright" value="${esc(p.mask_bright)}">`)}
      ${field("Макс. смещение, пикс", `<input class="input input--num" data-p="max_disp_px" value="${esc(p.max_disp_px)}">`)}
      ${field("Мин. корреляция R", `<input class="input input--num" data-p="ncc_min" value="${esc(p.ncc_min)}">`)}
    </div>
    <label class="check"><input type="checkbox" data-pb="acceptance_correction" ${p.acceptance_correction ? "checked" : ""}><span>Поправка на поле зрения<br><span class="small dim">возвращает частицы, которые часто вылетают за край кадра</span></span></label>
    <label class="check"><input type="checkbox" data-pb="use_single_frame" ${p.use_single_frame ? "checked" : ""}><span>Частицы, видные на одном кадре<br><span class="small dim">скорость по длине следа и экспозиции</span></span></label>
  </div></details>`;
  if (S.proc.err) left += note(`<p>${esc(S.proc.err)}</p>`, "error");
  left += `<div class="sticky-bottom"><button class="btn btn--brass btn--lg btn--wide" data-act="run" ${busy ? "disabled" : ""}>${icon("play")}Запустить</button></div>`;

  const maxIdx = Math.max((info?.frames || 2) - 2, 0);
  const idx = Math.min(S.proc.index, maxIdx);
  let right = "";
  if (job && (job.state === "running" || job.state === "error" || job.state === "cancelled")) right += jobProgress(job, { segs: 32 });
  right += `<div class="toolbar">
      <button class="btn btn--icon" data-act="frame-step" data-d="-1" aria-label="Предыдущий кадр" ${S.proc.prevLoading ? "disabled" : ""}>${icon("left")}</button>
      <input class="range grow" type="range" min="0" max="${maxIdx}" value="${idx}" data-act="frame-range" aria-label="Кадр">
      <button class="btn btn--icon" data-act="frame-step" data-d="1" aria-label="Следующий кадр" ${S.proc.prevLoading ? "disabled" : ""}>${icon("right")}</button>
      <span class="px px-16" style="min-width:96px;text-align:right">${int(idx)}</span>
    </div>
    <div class="row"><button class="btn btn--brass" data-act="preview" ${S.proc.prevLoading ? "disabled" : ""}>${icon("play")}Показать</button>
      <button class="btn" data-act="busy" ${S.proc.prevLoading ? "disabled" : ""}>${icon("search")}Где частицы</button>
      <span class="small dim">Проверь пороги на паре кадров до запуска.</span></div>`;
  if (S.proc.prevErr) right += note(`<p>${esc(S.proc.prevErr)}</p>`, "error");
  if (S.proc.prevLoading) right += `<div class="viewer"><div class="empty"><div class="px px-16 blink">Считаю…</div></div></div>`;
  else if (S.proc.preview) {
    const v = S.proc.preview;
    right += `<div class="viewer"><div class="viewer__img"><img src="${v.image}" alt="Пара соседних кадров с найденными частицами"></div>
      <div class="stats"><span>кадр № ${v.frame}</span><span>частиц: ${v.detections[0]} и ${v.detections[1]}</span>
      <span>связей: ${v.links}${v.ncc?.length ? " (R = " + v.ncc.map((x) => num(x, 2)).join(", ") + ")" : ""}</span><span>шум σ = ${num(v.noise[0], 2)}</span></div></div>`;
  } else {
    right += `<div class="empty"><div class="px px-16">Кадры не показаны</div>
      <p>«Где частицы» найдёт кадр с частицами, «Показать» нарисует его и следующий: рамки — найденные частицы, стрелки — связи между кадрами.</p></div>`;
  }
  return `<div class="screen screen--proc">
    ${panel("Параметры", left)}
    ${panel("Просмотр кадров", right, { aside: info?.frames ? `${int(info.frames)} кадров` : "" })}</div>`;
}

// ---------------------------------------------------------------- экран «Наложение»
const BLUR_STEP = 0.05;
function blurRange(D) {
  const b = D.particles.blur.filter((v) => v !== null).sort((a, c) => a - c);
  if (!b.length) return { lo: 0, hi: 1, sorted: b };
  const q = (p) => b[Math.min(b.length - 1, Math.floor(p * (b.length - 1)))];
  const lo = Math.max(0, Math.floor((b[0] - BLUR_STEP) * 20) / 20);
  const hi = Math.ceil(q(0.995) * 20) / 20 + BLUR_STEP;      // крайнее правое положение = без отбора
  return { lo, hi, sorted: b };
}
// ---- отбор «из источника»: та же проверка, что spatter/source.py (ray_hits_rect); их сверяет тест
const SOURCE_MARGIN_PX = 2.0;
// луч (x, y) + t·(dx, dy), t ≥ 0, проходит через прямоугольник r = [x0, y0, x1, y1] (с запасом m)
function rayHitsRect(x, y, dx, dy, r, m) {
  if (![x, y, dx, dy].every(Number.isFinite) || (dx === 0 && dy === 0)) return false;
  let tmin = 0, tmax = Infinity;
  const ax = [[x, dx, r[0] - m, r[2] + m], [y, dy, r[1] - m, r[3] + m]];
  for (const [p, d, lo, hi] of ax) {
    if (Math.abs(d) < 1e-12) { if (p < lo || p > hi) return false; continue; }
    const t1 = (lo - p) / d, t2 = (hi - p) / d;
    tmin = Math.max(tmin, Math.min(t1, t2));
    tmax = Math.min(tmax, Math.max(t1, t2));
  }
  return tmin <= tmax;
}
// частица прилетела из источника: её траектория, продлённая назад от первого положения, проходит через него
function sourceMask(D) {
  const P = D.particles, n = P.blur.length, r = S.st.src;
  if (!r || !P.x0) return new Array(n).fill(true);
  const key = S.st.run + "|" + r.join(",");
  if (D._srcKey !== key) {
    D._srcMask = P.x0.map((x, i) => rayHitsRect(x, P.y0[i], -(P.vx0[i] ?? NaN), -(P.vy0[i] ?? NaN), r, SOURCE_MARGIN_PX));
    D._srcKey = key;
  }
  return D._srcMask;
}
function keptMask(D, T) {
  const src = sourceMask(D);
  return D.particles.blur.map((v, i) => (T === null || (v !== null && v <= T)) && src[i]);
}
function sameRect(a, b) { return JSON.stringify(a ?? null) === JSON.stringify(b ?? null); }
function selectionDirty(D) {
  return (D.selection?.max_blur_px ?? null) !== (S.st.T ?? null) || !sameRect(D.selection?.source, S.st.src);
}
function savedSelectionText(D) {
  const sel = D.selection || {};
  const parts = [];
  if (sel.max_blur_px) parts.push(`размытие ≤ ${num(sel.max_blur_px, 2)} пикс`);
  if (sel.source) parts.push("только из источника");
  return parts.length ? `Графики сейчас построены по частицам: ${parts.join(", ")} (${int(sel.kept)} из ${int(sel.total)}).`
    : "Графики сейчас построены по всем частицам.";
}
function wstats(xs, ws) {
  let sw = 0, m = 0;
  for (let i = 0; i < xs.length; i++) { sw += ws[i]; m += ws[i] * xs[i]; }
  if (!sw) return { mean: null, sd: null };
  m /= sw;
  let v = 0;
  for (let i = 0; i < xs.length; i++) v += ws[i] * (xs[i] - m) ** 2;
  return { mean: m, sd: Math.sqrt(v / sw) };
}
function median(xs) {
  if (!xs.length) return null;
  const s = [...xs].sort((a, b) => a - b); const k = s.length >> 1;
  return s.length % 2 ? s[k] : (s[k - 1] + s[k]) / 2;
}
function selectionStats(D, T) {
  const keep = keptMask(D, T);
  const P = D.particles;
  const pick = (arr, on) => arr.filter((v, i) => keep[i] === on && v !== null);
  const ang = [], w = [], angAll = [], wAll = [];
  P.angle.forEach((a, i) => {
    if (a === null) return;
    const wi = P.weight[i] ?? 1;
    angAll.push(a); wAll.push(wi);
    if (keep[i]) { ang.push(a); w.push(wi); }
  });
  return {
    keep, n: keep.filter(Boolean).length, total: keep.length,
    nSrc: S.st.src ? sourceMask(D).filter(Boolean).length : null,
    speedKept: median(pick(P.speed, true)), speedAll: median(P.speed.filter((v) => v !== null)),
    angKept: wstats(ang, w), angAll: wstats(angAll, wAll), ang, w, angAllArr: angAll, wAll,
  };
}
function renderStack() {
  const runs = S.res.runs || [];
  if (!runs.length) {
    return `<div class="screen screen--one">${panel("Наложение кадров", `<div class="empty">
      <div class="px px-32">Пока пусто</div><p>Наложение появится после первой обработки: все кадры записи на одной картинке и следы найденных частиц поверх.</p>
      <button class="btn btn--brass" data-tab-go="proc">${icon("left")}К обработке</button></div>`)}</div>`;
  }
  const D = S.st.data;
  const pickRun = `<select class="select" data-act="choose-run" aria-label="Обработка">${runs.map((r) =>
    `<option value="${esc(r.path)}" ${r.path === S.st.run ? "selected" : ""}>${esc(dsTitle(r.dataset))} · ${esc(runLabel(r.name))} · ${int(r.particles)} частиц</option>`).join("")}</select>`;
  let left = pickRun;
  if (S.st.err) left += note(`<p>${esc(S.st.err)}</p>`, "error");
  if (S.st.loading || (!D && !S.st.err)) left += `<div class="empty"><div class="px px-16 blink">Загружаю…</div></div>`;
  let right = "";
  if (D) {
    const shows = [["both", "Все следы"], ["kept", "Отобранные"], ["rejected", "Отброшенные"],
      ["particles", "По частицам"], ["none", "Без следов"]];
    left += `<div class="row"><div class="seg" role="group" aria-label="Что показывать поверх">${shows.map(([k, t]) =>
      `<button class="btn btn--sm ${S.st.show === k ? "is-on" : ""}" data-show="${k}" aria-pressed="${S.st.show === k}">${t}</button>`).join("")}</div>
      <span class="legend small"><span class="swatch swatch--kept"></span>отобранные <span class="swatch swatch--rej"></span>отброшенные</span></div>
      <div class="stackview" id="stackview"><canvas id="stack-canvas" aria-label="Наложение всех кадров со следами частиц"></canvas></div>
      <p class="small dim" style="margin:0">${int(D.frames)} кадров друг на друге: в каждой точке — самая яркая вспышка за запись (кадр минус фон).
        Линия — траектория одной частицы: через её положения на всех кадрах; частица, видная на одном кадре, — короткий штрих её следа.</p>`;

    const { lo, hi } = blurRange(D);
    const T = S.st.T;
    const val = T === null ? hi : Math.min(Math.max(T, lo), hi);
    const st = selectionStats(D, T);
    const dirty = selectionDirty(D);
    right += field("Источник частиц", `<div class="toolbar">
        <button class="btn btn--sm ${S.st.picking ? "is-on" : ""}" data-act="pick-src" aria-pressed="${S.st.picking}">${S.st.picking ? "Обведи источник на картинке…" : S.st.src ? "Выбрать заново" : "Выбрать на картинке"}</button>
        <button class="btn btn--sm" data-act="clear-src" ${S.st.src ? "" : "disabled"}>Весь кадр</button></div>`,
      "Обведи мышью пятно, откуда вылетают частицы. Останутся частицы, чья траектория, продлённая назад, проходит через эту область, — рикошеты от стенок отсеются.");
    right += `<p class="small" style="margin:0">Частица, вылетающая из фокальной плоскости, размыта. Отрежь размытые —
      останутся летящие в резком слое, и угол у них измеряется без искажения проекцией.</p>`;
    right += field("Допустимое размытие края, пикс", `<div class="toolbar">
        <input class="range grow" type="range" min="${lo}" max="${hi}" step="${BLUR_STEP}" value="${val}" data-act="blur-range" aria-label="Допустимое размытие края, пикс">
        <span class="px px-16 blur-val" id="blur-val">${T === null ? "все" : num(T, 2)}</span>
        <button class="btn btn--sm" data-act="reset-sel" ${T === null ? "disabled" : ""}>Все</button></div>`,
      "Размытие края — на скольких пикселях яркость поперёк следа спадает с 80 до 20 %. Вправо до упора — без отбора.");
    right += `<div class="hist"><canvas id="hist-blur" aria-label="Распределение размытия края"></canvas></div>`;
    right += `<table class="cmp" id="sel-table">${selTable(st)}</table>`;
    right += `<div class="hist hist--tall"><canvas id="hist-angle" aria-label="Распределение углов: все и отобранные"></canvas></div>
      <span class="legend small"><span class="swatch swatch--kept-fill"></span>отобранные <span class="swatch swatch--line"></span>все · угол к нормали, доли</span>`;
    if (S.st.notice) right += note(`<p>${S.st.notice}</p>`, "ok", icon("check"));
    const job = jobOf("plots");
    if (job && job.state !== "done") right += jobProgress(job, { segs: 24 });
    const busy = job && job.state === "running";
    right += `<button class="btn btn--brass btn--wide" data-act="apply-sel" ${busy || !st.n ? "disabled" : ""}>${icon("check")}${dirty ? "Применить к графикам" : "Перестроить графики"}</button>
      <p class="small dim" style="margin:0" id="sel-saved">${savedSelectionText(D)}</p>`;
  }
  return `<div class="screen screen--stack">
    ${panel("Наложение кадров", left, { aside: D ? `${D.width}×${D.height} пикс` : "" })}
    ${panel("Отбор частиц", right || `<div class="empty"></div>`)}</div>`;
}
function selTable(st) {
  const pct = st.total ? Math.round((100 * st.n) / st.total) : 0;
  return `<thead><tr><th></th><th class="px px-8">отобранные</th><th class="px px-8">все</th></tr></thead><tbody>
    <tr><td>частиц</td><td>${int(st.n)} <span class="dim">(${pct} %)</span></td><td>${int(st.total)}</td></tr>
    ${st.nSrc !== null ? `<tr><td>из них из источника</td><td></td><td>${int(st.nSrc)}</td></tr>` : ""}
    <tr><td>разброс угла σ</td><td>${num(st.angKept.sd, 1)}°</td><td>${num(st.angAll.sd, 1)}°</td></tr>
    <tr><td>медиана скорости</td><td>${num(st.speedKept, 1)} м/с</td><td>${num(st.speedAll, 1)} м/с</td></tr></tbody>`;
}

// ---- рисование наложения и гистограмм
const IMGS = {};
function image(src) {
  if (!IMGS[src]) { const im = new Image(); im.onload = () => drawStack(); im.src = src; IMGS[src] = im; }
  return IMGS[src];
}
function cssVar(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
const PARTICLE_COLORS = ["#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231", "#911eb4", "#46f0f0",
  "#f032e6", "#bcf60c", "#fabebe", "#008080", "#e6beff"];
const SRC_COLOR = "#ffd166";
const SEG_KEPT = "#62f2e2";
const SEG_REJ = "#ff5a4a";
function fitCanvas(cv, w, h) {
  const dpr = window.devicePixelRatio || 1;
  cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
  cv.style.width = w + "px"; cv.style.height = h + "px";
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}
function drawStack() {
  const D = S.st.data;
  const cv = document.getElementById("stack-canvas");
  if (!cv || !D) return;
  // без следов — цветное наложение; со следами — серое, чтобы цвета следов читались
  const im = image(S.st.show === "none" ? D.image : D.image_gray);
  if (!im.complete || !im.naturalWidth) return;
  const box = cv.parentElement;
  const bw = box.clientWidth, bh = box.clientHeight;
  if (!bw || !bh) return;
  const k = Math.min(bw / D.width, bh / D.height);
  const w = Math.max(1, Math.floor(D.width * k)), h = Math.max(1, Math.floor(D.height * k));
  const ctx = fitCanvas(cv, w, h);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(im, 0, 0, w, h);
  const sx = w / D.width, sy = h / D.height;
  const X = (v) => (v + 0.5) * sx, Y = (v) => (v + 0.5) * sy;
  cv.style.cursor = S.st.picking ? "crosshair" : "";
  if (S.st.show !== "none") drawTracks(ctx, D, k, X, Y);
  // источник: сохранённый — сплошной рамкой, выделяемый сейчас — пунктиром
  for (const [r, dash] of [[S.st.src, []], [S.st.drag, [6, 4]]]) {
    if (!r) continue;
    const x0 = X(Math.min(r[0], r[2])), y0 = Y(Math.min(r[1], r[3]));
    const x1 = X(Math.max(r[0], r[2])), y1 = Y(Math.max(r[1], r[3]));
    ctx.setLineDash(dash); ctx.lineWidth = 2; ctx.strokeStyle = SRC_COLOR;
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
    ctx.setLineDash([]);
    if (!dash.length) {
      ctx.font = "600 12px 'IBM Plex Mono', monospace"; ctx.fillStyle = SRC_COLOR; ctx.textBaseline = "bottom";
      ctx.fillText("источник", x0, y0 - 3);
    }
  }
}
function drawTracks(ctx, D, k, X, Y) {
  // траектория частицы — ломаная через её положения на всех кадрах; частица, видная на одном
  // кадре, — штрих её следа (у старых запусков точек траекторий нет — тогда только штрихи)
  const tracks = D.tracks || [];
  const path = (i) => {
    const p = tracks[i];
    if (p && p.length >= 4) {
      ctx.moveTo(X(p[0]), Y(p[1]));
      for (let j = 2; j < p.length; j += 2) ctx.lineTo(X(p[j]), Y(p[j + 1]));
      return true;
    }
    return false;
  };
  const single = (i) => !(tracks[i] && tracks[i].length >= 4);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  if (S.st.show === "particles") {
    // каждая частица своим цветом: одна цепочка бус — одна линия одного цвета от начала до конца;
    // смена цвета посреди цепочки — траекторию разрезали на несколько частиц
    ctx.lineWidth = Math.max(1.5, Math.min(3, k * 1.2));
    const n = D.particles.blur.length;
    for (let i = 0; i < n; i++) {
      ctx.strokeStyle = PARTICLE_COLORS[(i * 7) % PARTICLE_COLORS.length];
      ctx.beginPath();
      path(i);
      ctx.stroke();
    }
    for (const s of D.segs) {
      if (!single(s[0])) continue;
      ctx.strokeStyle = PARTICLE_COLORS[(s[0] * 7) % PARTICLE_COLORS.length];
      ctx.beginPath();
      ctx.moveTo(X(s[1]), Y(s[2]));
      ctx.lineTo(X(s[3]), Y(s[4]));
      ctx.stroke();
    }
    return;
  }
  const keep = keptMask(D, S.st.T);
  ctx.lineWidth = Math.max(1, Math.min(2, k * 0.8));
  for (const pass of ["rejected", "kept"]) {
    if (S.st.show !== "both" && S.st.show !== pass) continue;
    ctx.strokeStyle = pass === "kept" ? SEG_KEPT : SEG_REJ;
    ctx.beginPath();
    for (let i = 0; i < keep.length; i++) {
      if (keep[i] === (pass === "kept")) path(i);
    }
    for (const s of D.segs) {
      if (!single(s[0]) || keep[s[0]] !== (pass === "kept")) continue;
      ctx.moveTo(X(s[1]), Y(s[2]));
      ctx.lineTo(X(s[3]), Y(s[4]));
    }
    ctx.stroke();
  }
}
function niceStep(span, n) {
  const raw = span / n; const p = 10 ** Math.floor(Math.log10(raw)); const f = raw / p;
  return (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * p;
}
function axes(ctx, w, h, pad, xs, fmt) {
  ctx.fillStyle = cssVar("--ink-dim");
  ctx.font = "500 12px 'IBM Plex Mono', monospace";
  ctx.textAlign = "center"; ctx.textBaseline = "top";
  ctx.fillRect(pad.l, h - pad.b, w - pad.l - pad.r, 2);
  for (const [x, v] of xs) {
    ctx.fillRect(Math.round(x) - 1, h - pad.b + 2, 2, 4);
    ctx.fillText(fmt(v), x, h - pad.b + 8);
  }
}
function drawBlurHist() {
  const D = S.st.data; const cv = document.getElementById("hist-blur");
  if (!cv || !D) return;
  const w = cv.parentElement.clientWidth, h = cv.parentElement.clientHeight;
  if (!w || !h) return;
  const ctx = fitCanvas(cv, w, h);
  const { lo, hi, sorted } = blurRange(D);
  const pad = { l: 8, r: 8, t: 8, b: 28 };
  const nb = 48; const bw = (hi - lo) / nb;
  const kept = new Array(nb).fill(0), rej = new Array(nb).fill(0);
  const T = S.st.T;
  for (const v of sorted) {
    const i = Math.min(nb - 1, Math.max(0, Math.floor((v - lo) / bw)));
    if (T === null || v <= T) kept[i]++; else rej[i]++;
  }
  const top = Math.max(1, ...kept.map((c, i) => c + rej[i]));
  const X = (v) => pad.l + ((v - lo) / (hi - lo)) * (w - pad.l - pad.r);
  const Y = (c) => (h - pad.b) - (c / top) * (h - pad.b - pad.t);
  const colK = cssVar("--neon"), colR = cssVar("--brick");
  for (let i = 0; i < nb; i++) {
    const x0 = Math.round(X(lo + i * bw)) + 1, x1 = Math.round(X(lo + (i + 1) * bw)) - 1;
    if (rej[i]) { ctx.fillStyle = colR; ctx.fillRect(x0, Math.round(Y(kept[i] + rej[i])), Math.max(1, x1 - x0), Math.round(Y(kept[i]) - Y(kept[i] + rej[i]))); }
    if (kept[i]) { ctx.fillStyle = colK; ctx.fillRect(x0, Math.round(Y(kept[i])), Math.max(1, x1 - x0), Math.round(Y(0) - Y(kept[i]))); }
  }
  const step = niceStep(hi - lo, 6);
  const ticks = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) ticks.push([X(v), v]);
  axes(ctx, w, h, pad, ticks, (v) => num(v, step < 1 ? 1 : 0));
  if (T !== null) {
    ctx.fillStyle = cssVar("--brass");
    ctx.fillRect(Math.round(X(T)) - 1, pad.t - 4, 3, h - pad.b - pad.t + 4);
  }
}
function drawAngleHist() {
  const D = S.st.data; const cv = document.getElementById("hist-angle");
  if (!cv || !D) return;
  const w = cv.parentElement.clientWidth, h = cv.parentElement.clientHeight;
  if (!w || !h) return;
  const ctx = fitCanvas(cv, w, h);
  const st = selectionStats(D, S.st.T);
  const pad = { l: 8, r: 8, t: 8, b: 28 };
  const lo = -90, hi = 90, bw = 10, nb = (hi - lo) / bw;
  const hist = (xs, ws) => {
    const c = new Array(nb).fill(0); let s = 0;
    xs.forEach((x, i) => { const k = Math.floor((x - lo) / bw); if (k >= 0 && k < nb) { c[k] += ws[i]; s += ws[i]; } });
    return c.map((v) => (s ? v / s : 0));
  };
  const all = hist(st.angAllArr, st.wAll), kept = hist(st.ang, st.w);
  const top = Math.max(1e-9, ...all, ...kept);
  const X = (v) => pad.l + ((v - lo) / (hi - lo)) * (w - pad.l - pad.r);
  const Y = (c) => (h - pad.b) - (c / top) * (h - pad.b - pad.t);
  ctx.fillStyle = cssVar("--neon");
  kept.forEach((c, i) => {
    const x0 = Math.round(X(lo + i * bw)) + 1, x1 = Math.round(X(lo + (i + 1) * bw)) - 1;
    if (c) ctx.fillRect(x0, Math.round(Y(c)), x1 - x0, Math.round(Y(0) - Y(c)));
  });
  ctx.strokeStyle = cssVar("--ink"); ctx.lineWidth = 2; ctx.beginPath();
  all.forEach((c, i) => {
    const x0 = X(lo + i * bw), x1 = X(lo + (i + 1) * bw), y = Math.round(Y(c)) + 1;
    if (i === 0) ctx.moveTo(x0, Y(0)); ctx.lineTo(x0, y); ctx.lineTo(x1, y);
  });
  ctx.lineTo(X(hi), Y(0)); ctx.stroke();
  axes(ctx, w, h, pad, [-90, -60, -30, 0, 30, 60, 90].map((v) => [X(v), v]), (v) => `${v}°`);
}
function drawStackAll() { drawStack(); drawBlurHist(); drawAngleHist(); }
function updateSelection() {
  const D = S.st.data; if (!D) return;
  const T = S.st.T;
  const lbl = document.getElementById("blur-val"); if (lbl) lbl.textContent = T === null ? "все" : num(T, 2);
  const tbl = document.getElementById("sel-table"); if (tbl) tbl.innerHTML = selTable(selectionStats(D, T));
  const btn = document.querySelector('[data-act="apply-sel"]');
  if (btn) btn.innerHTML = `${icon("check")}${selectionDirty(D) ? "Применить к графикам" : "Перестроить графики"}`;
  const reset = document.querySelector('[data-act="reset-sel"]'); if (reset) reset.disabled = T === null;
  drawStackAll();
}
const ro = new ResizeObserver(() => { if (S.tab === "stack") drawStackAll(); });

// ---------------------------------------------------------------- экран «Результаты»
const CHARTS = [
  ["angle", "Углы", "Угол между скоростью и нормалью к образцу. Заштрихованы углы, где камера видит меньше половины частиц."],
  ["rose", "Роза", "Те же углы по кругу. Площадь лепестка пропорциональна числу частиц."],
  ["speed", "Скорости", "Столбики — скорость в плоскости кадра, линия — компонента вдоль нормали."],
  ["size", "Размеры", "Видимая ширина следа: в неё входят расфокусировка и свечение, настоящие капли мельче."],
  ["stack", "Наложение", "Все кадры записи друг на друге: в каждой точке — самая яркая вспышка за запись."],
  ["visibility", "Видимость", "Какую долю частиц при данной скорости и угле вообще можно измерить в этом поле зрения."],
];
function renderRes() {
  const runs = S.res.runs || [];
  if (!runs.length) {
    return `<div class="screen screen--one">${panel("Результаты", `<div class="empty">
      <div class="px px-32">Пока пусто</div><p>Результаты появятся здесь после первой обработки.</p>
      <button class="btn btn--brass" data-tab-go="proc">${icon("left")}К обработке</button></div>`)}</div>`;
  }
  const left = `<div class="list">${runs.map((r) => {
    const cur = S.res.run === r.path;
    return `<button class="item ${cur ? "is-current" : ""}" data-act="open-run" data-path="${esc(r.path)}">
      <span class="item__n px px-8">${esc(r.name.slice(8, 10))}.${esc(r.name.slice(5, 7))}</span>
      <span><span class="item__title" style="display:block">${esc(dsTitle(r.dataset))}</span>
      <span class="item__meta" style="display:block">${esc(runLabel(r.name).split(" ")[1] || "")} · ${int(r.max_blur_px ? r.kept : r.particles)} частиц${r.max_blur_px ? " · резкие" : ""}${r.speed_median ? " · " + num(r.speed_median, 1) + " м/с" : ""}</span></span>
      <span class="item__tag px px-8"></span></button>`;
  }).join("")}</div>`;

  let right = "";
  const D = S.res.data;
  if (S.res.err) right += note(`<p>${esc(S.res.err)}</p>`, "error");
  if (D) {
    const s = D.summary, k = D.kept || {};
    const sel = D.selection || {};
    right += `<div class="tiles">
      ${tile(int(k.n ?? s.particles), sel.max_blur_px || sel.source ? `частиц из ${int(sel.total)}` : "частиц")}
      ${tile(num(k.speed?.median, 1), "медиана скорости, м/с")}
      ${tile(num(k.v_normal?.median, 1), "вдоль нормали, м/с")}
      ${tile(num(k.width?.median, 2), "ширина следа, мм")}
      ${tile(sel.max_blur_px ? num(sel.max_blur_px, 2) : "все", "порог размытия, пикс")}
      ${tile(sel.source ? "да" : "нет", "только из источника")}</div>`;
    right += `<div class="row" role="tablist">${CHARTS.filter(([c]) => D.figures[c]).map(([c, t]) =>
      `<button class="btn ${S.res.chart === c ? "is-on" : ""}" role="tab" aria-selected="${S.res.chart === c}" data-chart="${c}">${t}</button>`).join("")}</div>`;
    const ch = CHARTS.find(([c]) => c === S.res.chart && D.figures[c]) || CHARTS.find(([c]) => D.figures[c]);
    if (ch) right += `<div class="chart"><img src="${D.figures[ch[0]]}" alt="${esc(ch[1])}"></div><p class="small dim" style="margin:0">${ch[2]}</p>`;
    const confirm = S.confirm === "run:" + D.path;
    right += `<div class="row">
      <button class="btn" data-act="goto-run" data-path="${esc(D.path)}">${icon("layers")}Резкость</button>
      <button class="btn" data-act="open-path" data-path="${esc(D.files.figures)}">${icon("folder")}Графики PNG и PDF</button>
      <button class="btn" data-act="open-path" data-path="${esc(D.files.particles)}">${icon("ext")}Таблица частиц</button>
      <button class="btn" data-act="open-path" data-path="${esc(D.path)}">${icon("folder")}Папка</button>
      <button class="btn btn--sm right" data-act="delete-run" data-path="${esc(D.path)}">${icon("trash", 8)}${confirm ? "Точно?" : "Удалить"}</button></div>`;
  } else if (!S.res.err) right += `<div class="empty"><div class="px px-16 blink">Загружаю…</div></div>`;
  return `<div class="screen screen--res">
    ${panel("Обработки", left, { aside: `${runs.length}` })}
    ${panel("Распределения", right, { aside: esc(D?.dataset?.title || "") })}</div>`;
}

// ---------------------------------------------------------------- окна поверх
function renderDialog() {
  const root = document.getElementById("overlay-root");
  if (!S.dialog) { root.innerHTML = ""; return; }
  const html = S.dialog === "settings" ? settingsDialog() : "";
  root.innerHTML = `<div class="overlay" data-act="close-dialog-bg"><div class="dialog" role="dialog" aria-modal="true">${html}</div></div>`;
  const first = root.querySelector("input, select, button");
  if (first && !root.contains(document.activeElement)) first.focus();
}
function settingsDialog() {
  const s = S.app.settings;
  const b = `<form class="col" data-form="settings">
    ${field("Папка результатов", `<div class="inline"><input class="input" name="library_dir" value="${esc(s.library_dir)}">${S.app.native ? `<button class="btn" type="button" data-act="pick-lib">Выбрать</button>` : ""}</div>`,
      "Сюда складываются результаты обработок: таблицы, графики, наложение кадров. Сами кадры остаются там, где лежат.")}
    ${field("Процессов обработки", `<input class="input input--num" name="workers" value="${esc(s.workers || "")}" placeholder="все ядра (${S.app.cpu})">`,
      "Меньше процессов — компьютер свободнее, обработка дольше.")}
    ${S.setErr ? note(`<p>${esc(S.setErr)}</p>`, "error") : ""}
    <div class="row"><button class="btn btn--brass" type="submit">${icon("check")}Сохранить</button>
      <button class="btn" type="button" data-act="close-dialog">Отмена</button></div></form>`;
  return panel("Настройки", b, { aside: "v" + esc(S.app.version) });
}

// ---------------------------------------------------------------- отрисовка
function render() {
  renderTabs();
  const main = document.getElementById("main");
  const scroll = [...main.querySelectorAll(".panel__body")].map((e) => e.scrollTop);
  main.innerHTML = S.tab === "data" ? renderData() : S.tab === "proc" ? renderProc()
    : S.tab === "stack" ? renderStack() : renderRes();
  main.querySelectorAll(".panel__body").forEach((e, i) => { if (scroll[i]) e.scrollTop = scroll[i]; });
  renderFoot();
  renderDialog();
  ro.disconnect();
  if (S.tab === "stack") {
    for (const id of ["stackview", "hist-blur", "hist-angle"]) {
      const el = document.getElementById(id); if (el) ro.observe(id === "stackview" ? el : el.parentElement);
    }
    drawStackAll();
  }
}
document.querySelectorAll("[data-icon]").forEach((e) => { e.outerHTML = icon(e.dataset.icon); });

// ---------------------------------------------------------------- действия
async function refreshState() {
  S.app = await call("state");
  if (S.dsId && !dataset(S.dsId)) S.dsId = null;
}
async function loadInfo(id) {
  if (!id) return;
  try { S.info[id] = await call("dataset_info", id); } catch (e) { S.proc.err = e.message; }
}
async function loadRuns() {
  try { S.res.runs = await call("runs", null); } catch (e) { S.res.err = e.message; }
}
async function openRuns(pathToOpen) {
  await loadRuns();
  const target = pathToOpen || S.res.run || S.res.runs[0]?.path;
  if (target) await openRun(target, false);
  render();
}
async function openRun(path, rerender = true) {
  S.res.run = path; S.res.data = null; S.res.err = null;
  if (rerender) render();
  try { S.res.data = await call("run_results", path); } catch (e) { S.res.err = e.message; }
  if (rerender) render();
}
async function openStack(path) {
  await loadRuns();
  const target = path || S.st.run || S.res.run || S.res.runs[0]?.path;
  if (!target) { render(); return; }
  if (target !== S.st.run || !S.st.data) {
    S.st.run = target; S.st.data = null; S.st.err = null; S.st.loading = true; S.st.notice = null; render();
    try {
      S.st.data = await call("stack_data", target);
      S.st.T = S.st.data.selection?.max_blur_px ?? null;
      S.st.src = S.st.data.selection?.source ?? null;
      S.st.picking = false; S.st.drag = null;
    } catch (e) { S.st.err = e.message; }
    S.st.loading = false;
  }
  render();
}
function currentParams() {
  const p = { ...paramsFor(S.dsId) };
  const out = {};
  for (const k of ["fps", "exposure_s", "mm_per_px", "k_high", "k_low", "mask_bright", "max_disp_px", "ncc_min"]) {
    const v = parseNum(p[k]);
    if (Number.isNaN(v)) throw new Error(`Не понял число в поле «${fieldName(k)}».`);
    if (v !== null) out[k] = v;
  }
  out.normal_deg = +p.normal_deg;
  out.speed_cone_deg = p.speed_cone_deg === "all" ? "all" : +p.speed_cone_deg;
  out.acceptance_correction = !!p.acceptance_correction;
  out.use_single_frame = !!p.use_single_frame;
  return out;
}
function fieldName(k) {
  return { fps: "Частота кадров", exposure_s: "Экспозиция", mm_per_px: "Масштаб", k_high: "Порог ядра", k_low: "Порог края",
    mask_bright: "Маска яркого фона", max_disp_px: "Макс. смещение", ncc_min: "Мин. корреляция" }[k] || k;
}
async function doPreview() {
  S.proc.prevErr = null; S.proc.prevLoading = true; render();
  try { S.proc.preview = await call("preview", S.dsId, currentParams(), S.proc.index); }
  catch (e) { S.proc.prevErr = e.message; }
  S.proc.prevLoading = false; render();
}
function saveParams() { store.set("params:" + S.dsId, S.proc.params[S.dsId]); }
function askConfirm(key) {
  if (S.confirm === key) { S.confirm = null; return true; }
  S.confirm = key; render();
  setTimeout(() => { if (S.confirm === key) { S.confirm = null; render(); } }, 3000);
  return false;
}
async function addSource(path) {
  S.data.err = null; S.data.notice = null;
  const added = await call("add_source", path);
  await refreshState();
  S.data.path = "";
  S.dsId = added[0].id;
  S.data.notice = added.length === 1 ? `Набор «${esc(added[0].title)}» добавлен: ${int(added[0].frames)} кадров.`
    : `Из архива добавлено ${added.length} набора: ${added.map((d) => "«" + esc(d.title) + "»").join(", ")}.`;
  render(); loadInfo(S.dsId).then(render);
}

async function act(el, e) {
  const a = el.dataset.act;
  try {
    switch (a) {
      case "select-ds":
        S.dsId = el.dataset.id; S.data.notice = null; render(); loadInfo(S.dsId).then(render); break;
      case "to-proc":
        S.tab = "proc"; S.proc.preview = null; render(); await loadInfo(S.dsId); render(); break;
      case "open-path": await call("open_path", el.dataset.path); break;
      case "remove-ds":
        if (!askConfirm("remove:" + el.dataset.id)) break;
        await call("remove_dataset", el.dataset.id); S.dsId = null; S.data.notice = null; await refreshState(); render(); break;
      case "add-zip": { const p = await call("pick_file", "zip"); if (p) await addSource(p); break; }
      case "add-folder": { const p = await call("pick_folder", ""); if (p) await addSource(p); break; }
      case "close-dialog": S.dialog = null; render(); break;
      case "close-dialog-bg": if (e.target === el) { S.dialog = null; render(); } break;
      case "pick-lib": { const p = await call("pick_folder", S.app.settings.library_dir); if (p) document.querySelector('[name="library_dir"]').value = p; break; }
      case "cancel": await call("cancel", el.dataset.id); await pollNow(); break;
      case "scale": {
        S.proc.scaleErr = null;
        if (S.app.native) {
          const p = await call("pick_file", "image"); if (!p) break;
          S.proc.scale = await call("measure_scale", p); paramsFor(S.dsId).mm_per_px = +S.proc.scale.mm_per_px.toFixed(5); saveParams();
        } else { S.proc.showScale = !S.proc.showScale; }
        render(); break;
      }
      case "frame-step": {
        const max = Math.max((S.info[S.dsId]?.frames || 2) - 2, 0);
        S.proc.index = Math.max(0, Math.min(max, S.proc.index + (+el.dataset.d))); await doPreview(); break;
      }
      case "preview": await doPreview(); break;
      case "busy": {
        S.proc.prevLoading = true; S.proc.prevErr = null; render();
        try { const r = await call("find_busy_frame", S.dsId, currentParams()); S.proc.index = r.index; }
        catch (err) { S.proc.prevErr = err.message; }
        S.proc.prevLoading = false; await doPreview(); break;
      }
      case "run": {
        S.proc.err = null;
        try { await call("start_processing", S.dsId, currentParams()); } catch (err) { S.proc.err = err.message; }
        render(); await pollNow(); break;
      }
      case "goto-run": S.tab = "stack"; S.confirm = null; await openStack(el.dataset.path); break;
      case "apply-sel": {
        S.st.notice = null; S.st.err = null;
        S.st.picking = false;
        await call("apply_selection", S.st.run, S.st.T, S.st.src); await pollNow(); break;
      }
      case "reset-sel": S.st.T = null; render(); break;
      case "pick-src": S.st.picking = !S.st.picking; S.st.drag = null; render(); break;
      case "clear-src": S.st.src = null; S.st.picking = false; S.st.drag = null; S.st.notice = null; render(); break;
      case "open-run": await openRun(el.dataset.path); break;
      case "delete-run":
        if (!askConfirm("run:" + el.dataset.path)) break;
        await call("delete_run", el.dataset.path);
        if (S.st.run === el.dataset.path) { S.st.run = null; S.st.data = null; }
        S.res.run = null; S.res.data = null; await openRuns(); break;
    }
  } catch (err) {
    const msg = err.message || String(err);
    if (S.tab === "proc") S.proc.err = msg; else if (S.tab === "res") S.res.err = msg;
    else if (S.tab === "stack") S.st.err = msg; else S.data.err = msg;
    render();
  }
}

// ---------------------------------------------------------------- события
document.addEventListener("click", (e) => {
  const tab = e.target.closest(".tab, [data-tab-go]");
  if (tab) { e.preventDefault(); goTab(tab.dataset.tab || tab.dataset.tabGo); return; }
  if (e.target.closest("#btn-settings")) { S.dialog = "settings"; S.setErr = null; render(); return; }
  const n = e.target.closest("[data-normal]");
  if (n) { paramsFor(S.dsId).normal_deg = +n.dataset.normal; saveParams(); render(); return; }
  const c = e.target.closest("[data-cone]");
  if (c) { paramsFor(S.dsId).speed_cone_deg = c.dataset.cone === "all" ? "all" : +c.dataset.cone; saveParams(); render(); return; }
  const ch = e.target.closest("[data-chart]");
  if (ch) { S.res.chart = ch.dataset.chart; render(); return; }
  const sh = e.target.closest("[data-show]");
  if (sh) {
    S.st.show = sh.dataset.show;
    document.querySelectorAll("[data-show]").forEach((b) => { const on = b === sh; b.classList.toggle("is-on", on); b.setAttribute("aria-pressed", on); });
    drawStack(); return;
  }
  const el = e.target.closest("[data-act]");
  if (el && el.tagName !== "SELECT" && el.type !== "range") act(el, e);
});
document.addEventListener("input", (e) => {
  const t = e.target;
  if (t.dataset.p) { paramsFor(S.dsId)[t.dataset.p] = t.value; saveParams(); }
  if (t.dataset.pb) { paramsFor(S.dsId)[t.dataset.pb] = t.checked; saveParams(); }
  if (t.name === "path" && t.closest('[data-form="scale"]')) S.proc.scalePath = t.value;
  if (t.name === "path" && t.closest('[data-form="add"]')) S.data.path = t.value;
  if (t.dataset.act === "frame-range") {
    S.proc.index = +t.value;
    const lbl = t.parentElement.querySelector(".px-16"); if (lbl) lbl.textContent = int(+t.value);
  }
  if (t.dataset.act === "blur-range") {
    const v = +t.value;
    S.st.T = v >= +t.max - 1e-9 ? null : Math.round(v * 100) / 100;
    S.st.notice = null;
    updateSelection();
  }
});
document.addEventListener("change", (e) => {
  const t = e.target;
  if (t.dataset.act === "choose-ds") { S.dsId = t.value; S.proc.preview = null; S.proc.index = 0; render(); loadInfo(S.dsId).then(render); }
  if (t.dataset.act === "frame-range") doPreview();
  if (t.dataset.act === "choose-run") openStack(t.value);
});
document.addEventListener("submit", async (e) => {
  const f = e.target;
  e.preventDefault();
  const kind = f.dataset.form;
  if (kind === "add") {
    if (!f.path.value.trim()) return;
    try { await addSource(f.path.value); } catch (err) { S.data.err = err.message; render(); }
    return;
  }
  if (kind === "scale") {
    S.proc.scaleErr = null;
    try { S.proc.scale = await call("measure_scale", f.path.value); paramsFor(S.dsId).mm_per_px = +S.proc.scale.mm_per_px.toFixed(5); saveParams(); S.proc.showScale = false; }
    catch (err) { S.proc.scaleErr = err.message; }
    return render();
  }
  if (kind === "settings") {
    S.setErr = null;
    const w = parseNum(f.workers.value);
    if (Number.isNaN(w)) { S.setErr = "Число процессов — целое число или пусто."; return render(); }
    try {
      S.app = await call("save_settings", { library_dir: f.library_dir.value, workers: w || 0 });
      S.dialog = null; S.res.runs = []; S.st.run = null; S.st.data = null; render();
      if (S.tab === "res") openRuns(); if (S.tab === "stack") openStack();
    } catch (err) { S.setErr = err.message; render(); }
  }
});
function canvasToImage(e) {
  const cv = document.getElementById("stack-canvas"), D = S.st.data;
  const rc = cv.getBoundingClientRect();
  const clamp = (v, hi) => Math.min(Math.max(v, 0), hi);
  return [clamp((e.clientX - rc.left) / rc.width * D.width - 0.5, D.width - 1),
          clamp((e.clientY - rc.top) / rc.height * D.height - 0.5, D.height - 1)];
}
document.addEventListener("pointerdown", (e) => {
  if (!S.st.picking || !S.st.data || e.target.id !== "stack-canvas") return;
  e.preventDefault();
  const p = canvasToImage(e);
  S.st.drag = [p[0], p[1], p[0], p[1]];
  e.target.setPointerCapture?.(e.pointerId);
});
document.addEventListener("pointermove", (e) => {
  if (!S.st.drag) return;
  const p = canvasToImage(e);
  S.st.drag[2] = p[0]; S.st.drag[3] = p[1];
  drawStack();
});
document.addEventListener("pointerup", (e) => {
  if (!S.st.drag) return;
  const [a, b, c, d] = S.st.drag;
  S.st.drag = null;
  const r = [Math.min(a, c), Math.min(b, d), Math.max(a, c), Math.max(b, d)].map((v) => Math.round(v * 10) / 10);
  if (r[2] - r[0] >= 2 && r[3] - r[1] >= 2) { S.st.src = r; S.st.picking = false; S.st.notice = null; render(); }
  else drawStack();
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && S.st.picking) { S.st.picking = false; S.st.drag = null; render(); return; }
  if (e.key === "Escape" && S.dialog) { S.dialog = null; render(); }
});

async function goTab(t) {
  S.tab = t; S.confirm = null; render();
  if (t === "proc") { await loadInfo(S.dsId || (S.app.datasets.find((d) => d.status === "ready") || {}).id); render(); }
  if (t === "stack") await openStack();
  if (t === "res") await openRuns(S.st.run);
  if (t === "data" && S.dsId) { await loadInfo(S.dsId); render(); }
}

// ---------------------------------------------------------------- опрос фоновых задач
let pollTimer = null;
const lastStates = {};
async function pollNow() {
  clearTimeout(pollTimer);
  try { S.jobs = await call("poll"); } catch { /* окно закрывается */ }
  let rerender = false;
  for (const j of S.jobs) {
    const prev = lastStates[j.id];
    if (prev === "running" && j.state !== "running") { await onJobFinished(j); rerender = true; }
    if (!prev) rerender = true;              // новая задача — нарисовать её блок прогресса
    lastStates[j.id] = j.state;
  }
  if (rerender) render(); else updateProgress();
  pollTimer = setTimeout(pollNow, runningJob() ? 500 : 2000);
}
function updateProgress() {
  renderFoot();
  for (const j of S.jobs) {
    const box = document.querySelector(`.progress[data-job="${j.id}"]`);
    if (box && j.state === "running") box.outerHTML = jobProgress(j, { segs: box.querySelectorAll(".meter__seg").length || 32 });
  }
}
async function onJobFinished(j) {
  if (j.kind === "process" && j.state === "done") {
    S.res.run = j.result.run;
    if (S.dsId) loadInfo(S.dsId);
    if (S.tab === "proc") {
      S.tab = "stack"; S.st.data = null;
      await openStack(j.result.run);
      S.st.notice = "Обработка закончена. Посмотри на веер разлёта и отсеки размытые частицы — графики перестроятся по резким.";
    }
  }
  if (j.kind === "plots" && j.state === "done") {
    const r = j.result;
    if (S.st.data && S.st.run === r.run) {
      S.st.data.selection = { max_blur_px: r.max_blur_px, kept: r.kept, total: r.total, source: r.source };
      S.st.notice = `Графики перестроены по ${int(r.kept)} частицам из ${int(r.total)}. <a href="#" data-tab-go="res">Открыть графики</a>`;
    }
    if (S.res.run === r.run) S.res.data = null;
    await loadRuns();
  }
  if (j.kind === "plots" && j.state === "error") S.st.err = j.error;
}

// ---------------------------------------------------------------- старт
(async function start() {
  render();
  try {
    await ready;
    await refreshState();
    S.dsId = (S.app.datasets.find((d) => d.status === "ready") || S.app.datasets[0] || {}).id || null;
    render();
    if (S.dsId) loadInfo(S.dsId).then(render);
    loadRuns();
    pollNow();
  } catch (e) {
    document.getElementById("main").innerHTML = note(`<p>Не удалось связаться с программой: ${esc(e.message)}</p>`, "error");
  }
})();
