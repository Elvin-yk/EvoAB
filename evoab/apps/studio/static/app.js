// EvoAB Studio v2 — Shell, sidebar, launch screen, popovers & settings views.
"use strict";

// ── Shared DOM & formatting helpers (also used by steps.js and stage.js) ────

const $ = (id) => document.getElementById(id);

function el(tag, attrs = {}, ...kids) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k === "html") node.innerHTML = v;
    else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
    else if (k === "style") node.style.cssText = v;
    else node.setAttribute(k, v === true ? "" : String(v));
  }
  for (const kid of kids.flat(Infinity)) {
    if (kid != null && kid !== false) node.append(kid instanceof Node ? kid : String(kid));
  }
  return node;
}

function put(node, ...kids) {
  if (!node) return;
  node.replaceChildren(...kids.flat(Infinity).filter((k) => k != null && k !== false));
}

async function api(path, options = {}) {
  const init = { cache: "no-store", ...options };
  if (options.json !== undefined) {
    init.body = JSON.stringify(options.json);
    init.headers = { "Content-Type": "application/json", ...(options.headers || {}) };
  }
  const res = await fetch(path, init);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}`);
  return body;
}

let _toastTimer = null;
function toast(message, errorOrOpts = false) {
  const node = $("toast");
  if (!node) return;
  const opts = typeof errorOrOpts === "object" && errorOrOpts !== null
    ? errorOrOpts
    : { error: Boolean(errorOrOpts) };
  const isError = Boolean(opts.error);
  put(
    node,
    el("span", { text: message }),
    opts.actionLabel && typeof opts.onAction === "function"
      ? el("button", {
          class: "toast-action",
          type: "button",
          onclick: () => {
            clearTimeout(_toastTimer);
            node.hidden = true;
            opts.onAction();
          },
          text: opts.actionLabel,
        })
      : null,
  );
  node.className = `toast${isError ? " error" : ""}`;
  node.hidden = false;
  clearTimeout(_toastTimer);
  const ms = opts.duration ?? (isError ? 6000 : opts.actionLabel ? 5200 : 2800);
  _toastTimer = setTimeout(() => { node.hidden = true; }, ms);
}

const ICONS = {
  sidebar: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="16" rx="2.5"/><path d="M9 4v16"/></svg>',
  plus: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 5v14M5 12h14"/></svg>',
  cube: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2 3 7l9 5 9-5-9-5z"/><path d="M3 17l9 5 9-5M3 12l9 5 9-5"/></svg>',
  map: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="8.5" cy="9.5" r="1.5"/><path d="m21 16-5-5-6 6-3-3-4 4"/></svg>',
  sliders: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M4 6h16M4 12h16M4 18h16"/><circle cx="9" cy="6" r="2" fill="var(--bg)"/><circle cx="15" cy="12" r="2" fill="var(--bg)"/><circle cx="11" cy="18" r="2" fill="var(--bg)"/></svg>',
  spark: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8L12 3z"/></svg>',
  chart: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 19h16M7 16v-5M12 16V7M17 16v-8"/></svg>',
  chevDown: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m6 9 6 6 6-6"/></svg>',
  arrowUp: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 19V5M6 11l6-6 6 6"/></svg>',
  arrowDown: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 5v14M6 13l6 6 6-6"/></svg>',
  copy: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>',
  shield: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>',
  filter: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M4 6h16M7 12h10M10 18h4"/></svg>',
  bell: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"/><path d="M13.73 21a2 2 0 0 1-3.46 0"/></svg>',
  bolt: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M13 2 3 14h8l-1 8 10-12h-8l1-8z"/></svg>',
  wrench: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/></svg>',
  code: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="m8 9-4 3 4 3M16 9l4 3-4 3M13 6l-2 12"/></svg>',
  eye: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M2 12s3.8-7 10-7 10 7 10 7-3.8 7-10 7-10-7-10-7z"/><circle cx="12" cy="12" r="3"/></svg>',
  note: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 11.5a8.38 8.38 0 0 1-.9 3.8 8.5 8.5 0 0 1-7.6 4.7 8.38 8.38 0 0 1-3.8-.9L3 21l1.9-5.7a8.38 8.38 0 0 1-.9-3.8 8.5 8.5 0 0 1 4.7-7.6 8.38 8.38 0 0 1 3.8-.9h.5a8.48 8.48 0 0 1 8 8v.5z"/></svg>',
  flag: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 22V4M4 4h12l-2 4 2 4H4"/></svg>',
  check: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m5 12 5 5L20 7"/></svg>',
  clock: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>',
  play: '<svg viewBox="0 0 24 24" fill="currentColor"><path d="M7 5v14l12-7z"/></svg>',
  pause: '<svg viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>',
  close: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M6 6l12 12M18 6 6 18"/></svg>',
  panel: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="16" rx="2.5"/><path d="M15 4v16"/></svg>',
  repeat: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M17 2l4 4-4 4"/><path d="M3 11V9a4 4 0 0 1 4-4h14"/><path d="M7 22l-4-4 4-4"/><path d="M21 13v2a4 4 0 0 1-4 4H3"/></svg>',
  archive: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="4" rx="1"/><path d="M5 8v10a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8"/><path d="M10 12h4"/></svg>',
  unarchive: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="4" rx="1"/><path d="M5 8v10a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8"/><path d="M12 16v-5M9.5 13.5 12 11l2.5 2.5"/></svg>',
  trash: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18"/><path d="M8 6V4a1 1 0 0 1 1-1h6a1 1 0 0 1 1 1v2"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6M14 11v6"/></svg>',
  expand: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7"/></svg>',
  refresh: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a9 9 0 1 1-2.64-6.36L21 8"/><path d="M21 3v5h-5"/></svg>',
  terminal: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="16" rx="2.5"/><path d="m7 10 3 2.5L7 15M13 15h4"/></svg>',
  doc: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6M8 13h8M8 17h5"/></svg>',
};

function ico(name) {
  const s = document.createElement("span");
  s.style.display = "inline-flex";
  s.innerHTML = ICONS[name] || "";
  return s;
}

const RUN_STATUS = {
  success: "成功", unverified: "未判定", failure: "未完成", error: "出错",
  running: "运行中", starting: "启动中", failed: "启动失败", interrupted: "已中断",
};
const BENCH_STATUS = { ready: "已就绪", not_prepared: "未部署", preparing: "部署中", setup_failed: "部署失败" };
const TOOL_GROUP_CN = {
  gripper: "运动与直控",
  code: "连续代码",
  scene: "场景与视觉感知",
  skills: "操作技能库",
  episode: "回合控制",
  jobs: "异步队列",
};
const TOOL_DESC_CN = {
  move: "笛卡尔末端位姿 + 夹爪移动控制",
  move_chunk: "直接预测连续动作块（Direct Control）",
  check_move_feasibility: "仅校验运动学 / IK 可行性（不移动）",
  write_code: "在持续工作区创建、追加或局部修改脚本",
  run_code: "在持久 Python 进程中运行脚本并调用 robot API",
  capture_scene: "采集多视角 RGB-D 画面与标定快照",
  view_env_state: "读取当前环境与机械臂状态",
  get_robot_status: "读取机械臂末端位姿与夹爪状态",
  locate: "根据自然语言描述定位场景物体 3D 坐标",
  list_skills: "列出可用操作技能清单",
  read_skill: "读取指定操作技能指南",
  finish: "提交任务完成/失败结果并结束回合",
  wait_for_tool: "等待后台异步工具执行完成",
  tool_status: "查询后台异步工具执行状态",
  cancel_tool: "取消排队中或执行中的异步工具",
};
const CHUNK_REP_OPTIONS = [
  { id: null, label: "沿用当前配方默认值", short: "默认" },
  { id: "abs_eef", label: "末端绝对位姿", short: "abs_eef" },
  { id: "delta_eef", label: "末端增量", short: "delta_eef" },
  { id: "joint_abs", label: "绝对关节角", short: "joint_abs" },
];

function extractChunkRepresentationParam(params) {
  if (!params || typeof params !== "object") return null;
  for (const [key, val] of Object.entries(params)) {
    if (key.endsWith(".capabilities.gripper.options.chunk_representation") && typeof val === "string" && val) {
      return val;
    }
  }
  return null;
}

function summarizeToolSet(tools, chunkRep = null) {
  const list = Array.isArray(tools) ? [...new Set(tools.filter(Boolean))] : [];
  if (!list.length) return null;
  const set = new Set(list);
  const nonFinish = list.filter((n) => n !== "finish");
  if (nonFinish.length === 1 && nonFinish[0] === "move_chunk") {
    return chunkRep ? `纯直控 · move_chunk (${chunkRep})` : "纯直控 · move_chunk";
  }
  if (nonFinish.length === 1 && nonFinish[0] === "move") {
    return "纯位姿直控 · move";
  }
  if (nonFinish.length > 0 && nonFinish.every((n) => n === "write_code" || n === "run_code")) {
    return "连续代码";
  }
  return `自定义 · ${set.size} 工具`;
}

function runToolsBadge(run, trace = null) {
  const chunkRep = extractChunkRepresentationParam(run?.params);
  if (Array.isArray(run?.visible_tools) && run.visible_tools.length) {
    return summarizeToolSet(run.visible_tools, chunkRep);
  }
  const traceTools = (trace?.stages || []).find((s) => s.id === "prompt")?.detail?.tool_names;
  if (Array.isArray(traceTools) && traceTools.length) {
    const nonFinish = traceTools.filter((n) => n !== "finish");
    if (nonFinish.length === 1 && nonFinish[0] === "move_chunk") return summarizeToolSet(traceTools, chunkRep);
    if (nonFinish.length === 1 && nonFinish[0] === "move") return "纯位姿直控 · move";
    if (nonFinish.length > 0 && nonFinish.every((n) => n === "write_code" || n === "run_code")) return "连续代码";
  }
  if (!run?.method_id || run.method_id === "agent") return "全部工具";
  return run.method_id;
}

const pad2 = (v) => String(v).padStart(2, "0");
const fmtInt = (n) => (n == null ? "—" : Number(n).toLocaleString("zh-CN"));

function fmtTokens(n) {
  if (n == null) return "—";
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return fmtInt(n);
}

function fmtChars(n) {
  if (n == null) return "—";
  if (n >= 1e4) return `${(n / 1e3).toFixed(1)}K 字`;
  return `${fmtInt(n)} 字`;
}

function fmtBytes(bytes) {
  if (bytes == null || !isFinite(bytes)) return "—";
  const b = Math.max(0, Number(bytes));
  if (b < 1024) return `${b} B`;
  if (b < 1024 ** 2) return `${(b / 1024).toFixed(1)} KB`;
  if (b < 1024 ** 3) return `${(b / 1024 ** 2).toFixed(1)} MB`;
  return `${(b / 1024 ** 3).toFixed(2)} GB`;
}

function fmtDuration(s) {
  if (s == null || !isFinite(s)) return "—";
  s = Math.max(0, Math.round(s));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${s % 60}s`;
  return `${Math.floor(m / 60)}h ${m % 60}m`;
}

function secsShort(s) {
  if (s == null || !isFinite(s)) return "—";
  if (s < 1) return `${Math.round(s * 1000)}ms`;
  if (s < 60) return `${Number(s).toFixed(1)}s`;
  return fmtDuration(s);
}

function fmtTime(epoch) {
  if (!epoch) return "—";
  const d = new Date(epoch * 1000);
  return `${d.getMonth() + 1}-${pad2(d.getDate())} ${pad2(d.getHours())}:${pad2(d.getMinutes())}`;
}

function fmtHourMin(epoch) {
  if (!epoch) return "";
  const d = new Date(epoch * 1000);
  return `${pad2(d.getHours())}:${pad2(d.getMinutes())}`;
}

function fmtClock(seconds) {
  if (seconds == null || !isFinite(seconds)) return "--:--";
  seconds = Math.max(0, Math.floor(seconds));
  return `${pad2(Math.floor(seconds / 60))}:${pad2(seconds % 60)}`;
}

function simClock(s) {
  if (s == null || !isFinite(s)) return "0:00.0";
  return `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}`;
}

function ago(epoch) {
  if (!epoch) return "";
  const s = Math.max(0, Date.now() / 1000 - epoch);
  if (s < 60) return "刚刚";
  if (s < 3600) return `${Math.floor(s / 60)} 分钟前`;
  if (s < 86400) return `${Math.floor(s / 3600)} 小时前`;
  return fmtTime(epoch);
}

function effortLabel(value) {
  return ({ none: "关", minimal: "最低", low: "低", medium: "中", high: "高", xhigh: "很高", max: "最高" })[value] || value || "";
}

function methodLabel(value) {
  return String(value || "").split(" · ").map((part) => ({
    native: "原生 Agent", codex: "Codex",
  })[part] || part).join(" · ");
}

function cameraLabel(name, idx) {
  return ({
    agentview: "全景视角", wrist: "腕部相机", gripper: "腕部相机", robot0_eye_in_hand: "腕部相机",
    static: "固定视角", frontview: "正面视角", sideview: "侧面视角",
  })[name] || `相机 ${idx + 1}`;
}

const taskShortName = (task) => String(task || "").split("/").pop().replace(/_/g, " ");
const suiteShortTag = (suite) => String(suite || "").replace(/^libero_/, "");

const OBJECT_CN = {
  akita_black_bowl: "黑碗",
  glazed_rim_porcelain_ramekin: "烤碗",
  wooden_cabinet: "三层木柜",
  white_cabinet: "白色木柜",
  flat_stove: "电磁灶",
  cookies: "饼干盒",
  cream_cheese: "奶油芝士",
  alphabet_soup: "字母汤罐头",
  tomato_sauce: "番茄酱",
  orange_juice: "橙汁",
  ketchup: "番茄沙司",
  chocolate_pudding: "巧克力布丁",
  bbq_sauce: "烧烤酱",
  salad_dressing: "沙拉酱",
  butter: "黄油",
  milk: "牛奶盒",
  basket: "编织篮",
  plate: "盘子",
  moka_pot: "摩卡壶",
  wine_bottle: "酒瓶",
  wine_rack: "酒架",
  microwave: "微波炉",
  wooden_tray: "木托盘",
  wooden_two_layer_shelf: "双层木架",
  yellow_book: "黄色书本",
  black_book: "黑色书本",
  red_coffee_mug: "红色马克杯",
  white_yellow_mug: "黄白马克杯",
  porcelain_mug: "白色马克杯",
  caddy: "收纳盒",
  sliding_door: "木质推拉门",
  drawer: "下方抽屉",
  red_block: "红色方块",
  blue_block: "蓝色方块",
  pink_block: "粉色方块",
  lightbulb_switch: "灯泡开关",
  led_button: "LED 按钮",
};

function objectPrimaryName(obj) {
  if (!obj) return "";
  return OBJECT_CN[obj.id] || obj.label || String(obj.id || "").replace(/_/g, " ");
}

function objectSummaryText(objects, limit = 6) {
  if (!Array.isArray(objects) || !objects.length) return "";
  return objects.slice(0, limit).map((o) => {
    const name = objectPrimaryName(o);
    return o.count > 1 ? `${name}×${o.count}` : name;
  }).join(" · ");
}

function taskMatchesQuery(task, q) {
  if (!q) return true;
  if (task.task.toLowerCase().includes(q)) return true;
  if ((task.instruction || "").toLowerCase().includes(q)) return true;
  if ((task.suite || "").toLowerCase().includes(q)) return true;
  if (Array.isArray(task.scene_objects)) {
    return task.scene_objects.some((o) =>
      String(o.id || "").toLowerCase().includes(q)
      || String(o.label || "").toLowerCase().includes(q)
      || objectPrimaryName(o).toLowerCase().includes(q));
  }
  return false;
}
const isLive = (run) => Boolean(run && (run.status === "running" || run.status === "starting"));
const traceFileUrl = (runId, relPath, width) =>
  `/api/trace/${encodeURIComponent(runId)}/files/${relPath}${width ? `?width=${width}` : ""}`;

function runTarget(run) {
  if (run.integration === "robot_sim") return `${run.profile} / MuJoCo`;
  if (run.robot) return `${run.robot} / ${run.backend}`;
  const custom = run.integration === "custom";
  const bench = S.benchmarks.find((b) => b.integration === run.integration && (!custom || b.name === run.profile));
  return bench?.title || (custom && run.profile) || run.integration || "—";
}

function runDisplayTitle(run) {
  if (run.instruction) return run.instruction;
  if (run.task) return taskShortName(run.task);
  if (run.recording_only) return `录像 #${run.short_id}`;
  return `运行 #${run.short_id || "—"}`;
}

function runSceneTag(run) {
  const target = runTarget(run);
  const suite = run.benchmark || (run.task && run.task.includes("/") ? run.task.split("/")[0] : "");
  return [target, suite].filter(Boolean).join(" · ");
}

// ── Lightbox & Modal helpers ────────────────────────────────────────────────

function openLightbox(src, title) {
  $("lightboxTitle").textContent = title || "相机原图";
  $("lightboxImg").src = src;
  $("lightbox").hidden = false;
}

function closeLightbox() {
  $("lightbox").hidden = true;
  $("lightboxImg").removeAttribute("src");
}

function openModal({ title, render, compact = false }) {
  const root = $("modalRoot");
  const tabs = el("div", { class: "modal-tabs", hidden: true });
  const body = el("div", { class: "modal-body" });
  const close = () => { root.hidden = true; put(root); };
  const sheet = el("div", { class: `modal-sheet${compact ? " compact" : ""}`, role: "dialog", "aria-label": title },
    el("div", { class: "modal-head" },
      el("span", { class: "modal-title", text: title }),
      el("button", { class: "icon-btn", type: "button", "aria-label": "关闭", onclick: close }, ico("close")),
    ),
    tabs,
    body,
  );
  root.onclick = (e) => { if (e.target === root) close(); };
  put(root, sheet);
  root.hidden = false;
  const result = render(body, tabs, close);
  const showTabs = () => { tabs.hidden = !tabs.childElementCount; };
  if (result && typeof result.then === "function") result.finally(showTabs);
  else showTabs();
}

async function openFileModal(run, relPath) {
  openModal({
    title: relPath,
    render: async (body) => {
      put(body, el("div", { class: "s-muted", text: "读取文件…" }));
      try {
        const res = await fetch(traceFileUrl(run.id, relPath));
        put(body, el("pre", { class: "modal-pre", text: res.ok ? await res.text() : `无法读取（HTTP ${res.status}）` }));
      } catch (err) {
        put(body, el("div", { class: "notice error", text: err.message }));
      }
    },
  });
}

// ── Application State ───────────────────────────────────────────────────────

const S = {
  sidebarCollapsed: false,
  sidebarQuery: "",
  sidebarFilter: "active", // "active" | "archived"
  config: null,
  benchmarks: [],
  runs: [],
  totals: null,
  models: null, // /api/models payload
  tasksCache: new Map(), // "integration/profile" -> Task[]
  methodsCache: new Map(), // integration -> Method[]
  toolsCache: new Map(), // "integration::method" -> { group: string[] }
  previewStatus: new Map(), // "integration/profile" -> status payload
  previewGen: new Map(), // "integration/profile" -> monotonic request generation
  previewRequested: new Set(), // "integration/profile::taskId" auto-triggered once
  previewPolls: new Map(), // "integration/profile" -> interval id
  inlineStageRefresh: null,
  scenePickerRefresh: null,
  popoverOnClose: null,
  draft: {
    mode: "benchmark", // "benchmark" | "robot"
    integration: null,
    profile: null,
    taskId: null,
    seed: null,
    method: "agent",
    visibleTools: null, // null = all default tools enabled; string[] = explicit subset
    chunkRepresentation: null, // null = inherit recipe default; string = explicit override (including "abs_eef")
    model: null,
    effort: "low",
    instruction: "",
    robot: null, // { robot, backend, integration, physical, url, info }
    showAdvanced: false,
    previewCamera: "scene",
    previewCollapsed: false,
    agentOptions: {},
  },
  route: { page: "new", arg: "" },
  pollTimer: null,
  buildWatch: null,
  newRunRev: 0,
  submitting: false,
};

function pruneAgentOptions(method) {
  const allowed = new Set((method?.agents?.[0]?.options || []).map((o) => o.name));
  const cleaned = {};
  for (const [k, v] of Object.entries(S.draft.agentOptions || {})) {
    if (allowed.has(k)) cleaned[k] = v;
  }
  S.draft.agentOptions = cleaned;
  return cleaned;
}

function launchableTargets() {
  const out = [];
  for (const b of S.benchmarks) {
    for (const p of b.profiles || []) {
      if (p.launchable) {
        out.push({
          integration: b.integration,
          profile: p.profile,
          title: p.profile === "default" ? b.title : `${b.title} / ${p.profile}`,
          bench: b,
          profileObj: p,
        });
      }
    }
  }
  return out;
}

async function ensureTasks(integration, profile, { refresh = false } = {}) {
  const key = `${integration}/${profile}`;
  if (refresh || !S.tasksCache.has(key)) {
    const tasks = await api(`/api/benchmarks/${encodeURIComponent(integration)}/${encodeURIComponent(profile)}/tasks`);
    S.tasksCache.set(key, tasks);
  }
  return S.tasksCache.get(key);
}

function bumpPreviewGen(key) {
  const next = (S.previewGen.get(key) || 0) + 1;
  S.previewGen.set(key, next);
  return next;
}

async function fetchPreviewStatus(integration, profile) {
  const key = `${integration}/${profile}`;
  const reqGen = S.previewGen.get(key) || 0;
  try {
    const st = await api(`/api/benchmarks/${encodeURIComponent(integration)}/${encodeURIComponent(profile)}/previews/status`);
    // Ignore stale GET responses superseded by a newer ensure request.
    if ((S.previewGen.get(key) || 0) !== reqGen) {
      return S.previewStatus.get(key) || st;
    }
    S.previewStatus.set(key, st);
    return st;
  } catch {
    return null;
  }
}

function stopPreviewPolling(key) {
  const timer = S.previewPolls.get(key);
  if (timer) {
    clearInterval(timer);
    S.previewPolls.delete(key);
  }
}

function startPreviewPolling(integration, profile) {
  const key = `${integration}/${profile}`;
  if (S.previewPolls.has(key)) return;
  let lastCached = S.previewStatus.get(key)?.cached ?? -1;
  let busy = false;
  const timer = setInterval(async () => {
    if (busy || document.hidden) return;
    if (S.route.page !== "new" && !S.scenePickerRefresh) {
      stopPreviewPolling(key);
      return;
    }
    busy = true;
    const tickGen = S.previewGen.get(key) || 0;
    try {
      const st = await fetchPreviewStatus(integration, profile);
      if ((S.previewGen.get(key) || 0) !== tickGen) {
        S.inlineStageRefresh?.();
        S.scenePickerRefresh?.();
        return;
      }
      if (!st) {
        // Transient network/status error: keep polling while a render job may still be active.
        return;
      }
      const changed = st.cached !== lastCached || !st.running;
      let tasksOk = true;
      if (changed) {
        try {
          await ensureTasks(integration, profile, { refresh: true });
          lastCached = st.cached;
        } catch {
          tasksOk = false;
        }
      }
      const latestGen = S.previewGen.get(key) || 0;
      const latestSt = S.previewStatus.get(key);
      if (tasksOk && latestGen === tickGen && !st.running && !latestSt?.running) {
        stopPreviewPolling(key);
      }
      S.inlineStageRefresh?.();
      S.scenePickerRefresh?.();
    } finally {
      busy = false;
    }
  }, 1500);
  S.previewPolls.set(key, timer);
}

async function requestScenePreviews(integration, profile, body = {}) {
  const key = `${integration}/${profile}`;
  const reqGen = bumpPreviewGen(key);
  try {
    const st = await api(`/api/benchmarks/${encodeURIComponent(integration)}/${encodeURIComponent(profile)}/previews/ensure`, {
      method: "POST",
      json: body,
    });
    if ((S.previewGen.get(key) || 0) === reqGen) {
      S.previewStatus.set(key, st);
    }
    if (st.running) {
      startPreviewPolling(integration, profile);
    } else {
      try {
        await ensureTasks(integration, profile, { refresh: true });
      } catch {
        // Retry refreshing tasks on next poll tick if the immediate refresh failed.
        startPreviewPolling(integration, profile);
      }
    }
    S.inlineStageRefresh?.();
    S.scenePickerRefresh?.();
    return st;
  } catch (err) {
    if ((S.previewGen.get(key) || 0) === reqGen) {
      const prev = S.previewStatus.get(key) || { integration, profile, supported: true };
      S.previewStatus.set(key, { ...prev, running: false, error: err.message });
    }
    S.inlineStageRefresh?.();
    S.scenePickerRefresh?.();
    return null;
  }
}

async function ensureMethods(integration) {
  if (!integration) return S.config?.methods || [];
  if (!S.methodsCache.has(integration)) {
    try {
      const list = await api(`/api/methods?integration=${encodeURIComponent(integration)}`);
      S.methodsCache.set(integration, list);
    } catch {
      return S.config?.methods || [];
    }
  }
  return S.methodsCache.get(integration);
}

async function ensureTools(integration, methodId = "agent", { force = false } = {}) {
  if (!integration) return { status: "idle", groups: {}, error: null };
  const key = `${integration}::${methodId}`;
  if (force) S.toolsCache.delete(key);
  if (!S.toolsCache.has(key)) {
    try {
      const groups = await api(`/api/targets/${encodeURIComponent(integration)}/tools?method=${encodeURIComponent(methodId)}`);
      S.toolsCache.set(key, {
        status: "ok",
        groups: groups && typeof groups === "object" ? groups : {},
        error: null,
      });
    } catch (err) {
      return { status: "error", groups: {}, error: err?.message || "工具清单加载失败" };
    }
  }
  return S.toolsCache.get(key) || { status: "ok", groups: {}, error: null };
}

function allToolsFromGroups(groups) {
  const out = [];
  const seen = new Set();
  for (const names of Object.values(groups || {})) {
    for (const name of names || []) {
      if (!seen.has(name)) {
        seen.add(name);
        out.push(name);
      }
    }
  }
  return out;
}

function evaluateToolSelection(toolCatalog) {
  const status = toolCatalog?.status || "idle";
  const groups = toolCatalog?.groups || {};
  const all = allToolsFromGroups(groups);
  const explicit = Array.isArray(S.draft.visibleTools);
  const explicitChunkRep = Boolean(S.draft.chunkRepresentation);
  if (!explicit) {
    if (status === "error" && explicitChunkRep) {
      return {
        status,
        groups,
        all,
        explicit: false,
        valid: false,
        narrowed: false,
        selected: [],
        missing: [],
        error: toolCatalog?.error || "工具清单加载失败，为避免丢失已选 move_chunk 动作表示已阻止启动",
      };
    }
    return {
      status,
      groups,
      all,
      explicit: false,
      valid: true,
      narrowed: false,
      selected: all,
      missing: [],
      error: status === "error" ? (toolCatalog?.error || "工具清单加载失败") : null,
    };
  }
  if (status === "error") {
    return {
      status,
      groups,
      all,
      explicit: true,
      valid: false,
      narrowed: false,
      selected: [],
      missing: [...S.draft.visibleTools],
      error: toolCatalog?.error || "工具清单加载失败，已阻止按默认工具集启动",
    };
  }
  const allowed = new Set(all);
  const kept = [];
  const missing = [];
  const seen = new Set();
  for (const name of S.draft.visibleTools) {
    if (seen.has(name)) continue;
    seen.add(name);
    if (allowed.has(name)) kept.push(name);
    else missing.push(name);
  }
  const valid = all.length > 0 && missing.length === 0 && kept.length > 0;
  return {
    status,
    groups,
    all,
    explicit: true,
    valid,
    narrowed: valid && kept.length < all.length,
    selected: kept,
    missing,
    error: valid
      ? null
      : (missing.length
        ? `当前目标/配方不包含已选工具：${missing.join(", ")}`
        : "至少需要保留一个可用工具"),
  };
}

async function loadWorkspace() {
  const [config, benchmarks, runsData, models] = await Promise.all([
    api("/api/config"),
    api("/api/benchmarks"),
    api("/api/runs"),
    api("/api/models").catch(() => ({ presets: [], providers: [] })),
  ]);
  S.config = config;
  S.benchmarks = benchmarks;
  S.runs = runsData.runs || [];
  S.totals = runsData.totals || null;
  S.models = models;
  showBuildBadge(config.build);
  watchBuild(config.build?.commit);
  applySavedDefaults();
}

function applySavedDefaults() {
  const settings = S.config?.settings || {};
  const targets = launchableTargets();
  if (!S.draft.integration && targets.length) {
    S.draft.integration = targets[0].integration;
    S.draft.profile = targets[0].profile;
  }
  const knownMethods = new Set((S.config?.methods || []).map((m) => m.id));
  if (settings.default_method && knownMethods.has(settings.default_method)) {
    S.draft.method = settings.default_method;
  } else {
    S.draft.method = knownMethods.has("agent") ? "agent" : (S.config?.methods?.[0]?.id || "agent");
  }
  if (settings.default_effort) S.draft.effort = settings.default_effort;
  if (settings.default_model && (S.models?.presets || []).some((p) => p.name === settings.default_model)) {
    S.draft.model = settings.default_model;
  } else if (!S.draft.model && S.models?.presets?.length) {
    S.draft.model = S.models.presets[0].name;
  }
}

async function refreshRuns() {
  try {
    const data = await api("/api/runs");
    S.runs = data.runs || [];
    S.totals = data.totals || null;
    renderSidebar();
    if (S.route.page === "run") {
      const match = findRun(S.route.arg);
      if (match) StageUI.syncRun(match);
    }
  } catch { /* retry on next tick */ }
}

function findRun(ref) {
  if (!ref) return null;
  const direct = S.runs.find((r) => r.key === ref || r.id === ref || (r.launch_id && ref === `launch/${r.launch_id}`));
  if (direct) return direct;
  const byDir = S.runs.filter((r) => r.directory?.split("/").pop() === ref);
  return byDir.length === 1 ? byDir[0] : null;
}

// ── Build Version Badge ─────────────────────────────────────────────────────

function showBuildBadge(build) {
  const badge = $("buildBadge");
  if (!badge) return;
  if (!build?.commit) { badge.hidden = true; return; }
  badge.textContent = build.commit.slice(0, 7) + (build.dirty ? "*" : "");
  badge.className = `build-badge${build.dirty ? " warn" : ""}`;
  badge.title = [build.branch, build.commit.slice(0, 12), build.subject].filter(Boolean).join("\n");
  badge.hidden = false;
}

function watchBuild(loaded) {
  if (!loaded || S.buildWatch) return;
  S.buildWatch = setInterval(async () => {
    try {
      const served = (await api("/api/config")).build?.commit;
      if (served && served !== loaded) {
        const badge = $("buildBadge");
        badge.textContent = `已更新 ${served.slice(0, 7)}`;
        badge.className = "build-badge warn";
        badge.title = "服务端代码已更新，点击刷新页面";
        badge.onclick = () => location.reload();
        clearInterval(S.buildWatch);
      }
    } catch { /* ignore */ }
  }, 60000);
}

// ── Left Sidebar ────────────────────────────────────────────────────────────

function groupRuns(runs) {
  const now = new Date();
  const startToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime() / 1000;
  const startYesterday = startToday - 86400;
  const groups = { live: [], today: [], yesterday: [], earlier: [] };
  for (const r of runs) {
    if (isLive(r)) groups.live.push(r);
    else if ((r.started_at || 0) >= startToday) groups.today.push(r);
    else if ((r.started_at || 0) >= startYesterday) groups.yesterday.push(r);
    else groups.earlier.push(r);
  }
  return [
    ["进行中", groups.live],
    ["今天", groups.today],
    ["昨天", groups.yesterday],
    ["更早", groups.earlier],
  ].filter(([, list]) => list.length > 0);
}

function matchesSidebarQuery(run, q) {
  if (!q) return true;
  return [run.instruction, run.task, run.short_id, runTarget(run), run.model, run.method_id, run.directory]
    .some((v) => String(v || "").toLowerCase().includes(q));
}

async function archiveRun(run, archived, { allowUndo = true } = {}) {
  if (!run?.key) return;
  if (archived && isLive(run)) {
    toast("运行中的任务不可归档，请先停止", true);
    return;
  }
  try {
    const res = await api("/api/runs/archive", {
      method: "POST",
      json: { key: run.key, archived: Boolean(archived) },
    });
    const local = S.runs.find((r) => r.key === run.key);
    if (local) {
      local.archived = Boolean(res.archived);
      local.archived_at = res.archived_at ?? null;
    }
    if (Stage.run && Stage.run.key === run.key) {
      Stage.run.archived = Boolean(res.archived);
      Stage.run.archived_at = res.archived_at ?? null;
      StageUI.syncRun(Stage.run);
    }
    renderSidebar();
    if (archived && allowUndo) {
      toast(`已归档 #${run.short_id}`, {
        actionLabel: "撤销",
        onAction: () => { archiveRun(run, false, { allowUndo: false }); },
      });
    } else {
      toast(archived ? `已归档 #${run.short_id}` : `已恢复 #${run.short_id}`);
    }
    await refreshRuns().catch(() => {});
  } catch (err) {
    toast(`${archived ? "归档" : "恢复"}失败：${err.message}`, true);
  }
}

function openDeleteRunModal(run) {
  if (!run?.key) return;
  if (isLive(run)) {
    toast("运行中的任务不可删除，请先停止", true);
    return;
  }
  openModal({
    title: "彻底删除运行记录",
    compact: true,
    render: async (body, _tabs, close) => {
      const sizeNode = el("span", { class: "delete-size", text: "计算中…" });
      const pathText = run.directory || run.key;
      const errSlot = el("div");
      const confirmBtn = el("button", {
        class: "chip-btn danger-solid",
        type: "button",
        onclick: async () => {
          confirmBtn.disabled = true;
          confirmBtn.textContent = "删除中…";
          put(errSlot);
          try {
            const res = await api(`/api/runs?key=${encodeURIComponent(run.key)}`, { method: "DELETE" });
            const wasOpen = Boolean(
              S.route.page === "run"
              && Stage.run
              && (Stage.run.key === run.key || (run.launch_id && Stage.run.launch_id === run.launch_id)),
            );
            close();
            if (wasOpen) {
              StageUI.closeRun();
              location.hash = "#new";
            }
            await refreshRuns().catch(() => {});
            toast(`已彻底删除 #${run.short_id}（释放 ${fmtBytes(res.freed_bytes)}）`);
          } catch (err) {
            put(errSlot, el("div", { class: "notice error", text: err.message }));
            confirmBtn.disabled = false;
            confirmBtn.textContent = "彻底删除";
          }
        },
        text: "彻底删除",
      });

      put(
        body,
        el("div", { class: "delete-summary" },
          el("div", { class: "delete-title", text: runDisplayTitle(run) }),
          el("div", { class: "delete-meta-row" },
            el("span", { class: "delete-path", title: pathText, text: pathText }),
            sizeNode,
          ),
        ),
        el("div", { class: "s-muted", text: "将永久删除该运行目录下的所有相机图片、轨迹记录、启动日志及缓存视频，删除后无法恢复。若仅想从活跃列表隐藏，可改用「归档」。" }),
        errSlot,
        el("div", { class: "modal-actions" },
          el("button", { class: "chip-btn", type: "button", onclick: close, text: "取消" }),
          confirmBtn,
        ),
      );

      try {
        const info = await api(`/api/runs/disk-usage?key=${encodeURIComponent(run.key)}`);
        if (!sizeNode.isConnected) return;
        sizeNode.textContent = `释放 ${fmtBytes(info.bytes)}`;
        if (info.running) {
          confirmBtn.disabled = true;
          put(errSlot, el("div", { class: "notice error", text: "该运行正在执行中，请先停止后再删除。" }));
        }
      } catch (err) {
        if (sizeNode.isConnected) sizeNode.textContent = "未知大小";
      }
    },
  });
}

function renderSidebar() {
  const sb = $("sidebar");
  sb.classList.toggle("collapsed", S.sidebarCollapsed);
  sb.inert = S.sidebarCollapsed;
  $("btnOpenSidebar").hidden = !S.sidebarCollapsed;
  $("btnNewRun").classList.toggle("active", S.route.page === "new");

  for (const link of document.querySelectorAll(".sb-nav-link")) {
    link.classList.toggle("active", S.route.page === "settings" && (S.route.arg || "overview") === link.dataset.nav);
  }

  const activeRuns = S.runs.filter((r) => !r.archived);
  const archivedRuns = S.runs.filter((r) => Boolean(r.archived));
  for (const btn of document.querySelectorAll(".sb-filter-btn")) {
    const mode = btn.dataset.filter;
    const isAct = S.sidebarFilter === mode;
    const count = mode === "archived" ? archivedRuns.length : activeRuns.length;
    btn.classList.toggle("active", isAct);
    btn.setAttribute("aria-selected", String(isAct));
    put(
      btn,
      el("span", { text: mode === "archived" ? "已归档" : "活跃" }),
      count > 0 ? el("span", { class: "sb-filter-count", text: String(count) }) : null,
    );
  }

  const q = S.sidebarQuery.trim().toLowerCase();
  const inArchived = S.sidebarFilter === "archived";
  const pool = inArchived ? archivedRuns : activeRuns;
  const otherPool = inArchived ? activeRuns : archivedRuns;
  const shown = pool.filter((r) => matchesSidebarQuery(r, q));
  const otherMatches = q ? otherPool.filter((r) => matchesSidebarQuery(r, q)).length : 0;

  const list = $("runList");
  const groups = groupRuns(shown);
  if (!groups.length) {
    const emptyText = q
      ? `当前「${inArchived ? "已归档" : "活跃"}」下没有匹配记录`
      : (inArchived
        ? "暂无已归档的运行记录\n悬停任意运行项点归档图标可收纳到这里"
        : (archivedRuns.length
          ? "活跃列表已清空\n可在「已归档」中查看历史记录，或点上方「+ 新运行」"
          : "还没有运行记录\n点上方「+ 新运行」启动"));
    put(
      list,
      el("div", { class: "sb-empty" },
        el("div", { text: emptyText }),
        otherMatches > 0 ? el("button", {
          class: "sb-empty-link",
          type: "button",
          onclick: () => { S.sidebarFilter = inArchived ? "active" : "archived"; renderSidebar(); },
          text: `${inArchived ? "活跃" : "已归档"}中有 ${otherMatches} 条匹配 · 点击查看`,
        }) : null,
      ),
    );
  } else {
    const nodes = [];
    const activeRun = S.route.page === "run" ? (findRun(S.route.arg) || Stage.run) : null;
    for (const [label, items] of groups) {
      nodes.push(el("div", { class: "sb-group-label", text: label }));
      for (const r of items) {
        const isAct = Boolean(activeRun && (activeRun.key === r.key || (r.launch_id && activeRun.launch_id === r.launch_id)));
        const live = isLive(r);
        const sub = [
          runTarget(r),
          runToolsBadge(r) || "—",
          r.verdict_source === "vlm" ? "VLM判定" : (r.custom_instruction ? "自定义" : null),
          r.model || "—",
        ].filter(Boolean).join(" · ");

        const btnArchive = el("button", {
          class: "sb-act-btn",
          type: "button",
          disabled: live && !r.archived,
          title: r.archived ? "取消归档（恢复到活跃列表）" : (live ? "运行中不可归档" : "归档（保留文件，从活跃列表隐藏）"),
          "aria-label": r.archived ? "取消归档" : "归档",
          onclick: (e) => {
            e.stopPropagation();
            archiveRun(r, !r.archived);
          },
        }, ico(r.archived ? "unarchive" : "archive"));

        const btnDelete = el("button", {
          class: "sb-act-btn danger",
          type: "button",
          disabled: live,
          title: live ? "运行中不可删除，请先停止" : "彻底删除（释放磁盘空间）",
          "aria-label": "彻底删除",
          onclick: (e) => {
            e.stopPropagation();
            openDeleteRunModal(r);
          },
        }, ico("trash"));

        nodes.push(el("div", {
          class: `sb-item${isAct ? " active" : ""}${r.archived ? " archived" : ""}`,
          role: "button",
          tabindex: "0",
          "data-run-key": r.key,
          onclick: () => { location.hash = `#${r.key}`; },
          onkeydown: (e) => {
            if (e.target !== e.currentTarget) return;
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              location.hash = `#${r.key}`;
            }
          },
        },
          el("div", { class: "sb-item-top" },
            el("span", { class: `status-dot ${r.status}` }),
            el("span", { class: "sb-item-title", text: runDisplayTitle(r) }),
          ),
          el("div", { class: "sb-item-sub", text: sub }),
          el("div", { class: "sb-item-actions" }, btnArchive, btnDelete),
        ));
      }
    }
    put(list, ...nodes);
  }

  const readyCount = launchableTargets().length;
  const archiveSuffix = archivedRuns.length ? ` · ${archivedRuns.length} 已归档` : "";
  $("sidebarMeta").textContent = `${readyCount} 个评测集就绪 · ${activeRuns.length} 活跃${archiveSuffix}`;
}

// ── New Run Launch Screen (#new) ────────────────────────────────────────────

function insertIntoPrompt(ta, sendBtn, canSubmit, text) {
  const token = String(text || "").trim();
  if (!token || !ta) return;
  const start = ta.selectionStart ?? ta.value.length;
  const end = ta.selectionEnd ?? ta.value.length;
  const before = ta.value.slice(0, start);
  const after = ta.value.slice(end);
  const needSpaceBefore = before && /[A-Za-z0-9]$/.test(before) && /^[A-Za-z0-9]/.test(token);
  const needSpaceAfter = after && /[A-Za-z0-9]$/.test(token) && /^[A-Za-z0-9]/.test(after);
  const inserted = `${needSpaceBefore ? " " : ""}${token}${needSpaceAfter ? " " : ""}`;
  ta.value = `${before}${inserted}${after}`;
  S.draft.instruction = ta.value;
  sendBtn.classList.toggle("ready", canSubmit());
  ta.focus();
  const cursor = before.length + inserted.length;
  ta.setSelectionRange(cursor, cursor);
}

function buildInlineStageCard(activeTarget, activeTask, { onInsertObject, onUseDefault, onRefreshStage }) {
  const cacheKey = `${activeTarget.integration}/${activeTarget.profile}`;
  const st = S.previewStatus.get(cacheKey) || null;
  const suiteText = activeTask?.suite || "";
  const defInstr = activeTask?.instruction || "";
  const objects = Array.isArray(activeTask?.scene_objects) ? activeTask.scene_objects : [];
  const hasScene = Boolean(activeTask?.preview_url);
  const hasWrist = Boolean(activeTask?.wrist_preview_url);

  // Collapsed compact bar (user explicitly chose to fold the stage card)
  if (S.draft.previewCollapsed) {
    return el("div", { class: "scene-preview-card isc-collapsed-bar" },
      hasScene
        ? el("img", {
            class: "isc-mini-thumb",
            src: activeTask.preview_url,
            alt: taskShortName(activeTask.task),
            onclick: () => openLightbox(activeTask.preview_url, `${activeTarget.title} · ${taskShortName(activeTask.task)}`),
          })
        : el("div", { class: "scene-emblem" }, ico("map")),
      el("div", { class: "scene-preview-info" },
        el("div", { class: "scene-preview-top" },
          el("span", { class: "scene-preview-name", text: `${activeTarget.title} · ${activeTask ? taskShortName(activeTask.task) : "无任务"}` }),
          suiteText ? el("span", { class: "scene-preview-tag", text: suiteText }) : null,
          activeTask?.max_steps ? el("span", { class: "scene-preview-tag", text: `${activeTask.max_steps} 步上限` }) : null,
        ),
        el("div", {
          class: "scene-preview-default",
          title: defInstr,
          text: objects.length
            ? `桌面物体：${objectSummaryText(objects, 8)}`
            : (defInstr ? `场景原生参考任务：${defInstr}` : "该场景未提供默认任务描述，请在下方直接输入自定义指令。"),
        }),
      ),
      el("div", { class: "scene-preview-actions" },
        el("button", {
          class: "chip-btn", type: "button",
          onclick: () => { S.draft.previewCollapsed = false; onRefreshStage(); },
          text: "展开预览",
        }),
        defInstr ? el("button", {
          class: "use-default-btn", type: "button",
          onclick: () => onUseDefault(defInstr),
          text: "填入默认指令",
        }) : null,
      ),
    );
  }

  // Auto-trigger on-demand single-scene preview rendering once preview status is known and supported.
  if (activeTask && !hasScene && st && st.supported !== false && !st.error) {
    const reqKey = `${cacheKey}::${activeTask.task}`;
    if (!S.previewRequested.has(reqKey)) {
      S.previewRequested.add(reqKey);
      requestScenePreviews(activeTarget.integration, activeTarget.profile, { tasks: [activeTask.task] });
    }
  }

  // Left media pane
  const showingWrist = S.draft.previewCamera === "wrist" && hasWrist;
  const mainSrc = showingWrist ? activeTask.wrist_preview_url : activeTask?.preview_url;
  const pipSrc = showingWrist ? activeTask?.preview_url : activeTask?.wrist_preview_url;
  const mainCamLabel = showingWrist ? "腕部视角" : "全景视角";

  let mediaNode;
  if (mainSrc) {
    mediaNode = el("div", { class: "isc-media" },
      el("img", {
        class: "main-cam",
        src: mainSrc,
        alt: `${activeTarget.title} · ${mainCamLabel}`,
        onclick: () => openLightbox(mainSrc, `${activeTarget.title} · ${taskShortName(activeTask.task)}（${mainCamLabel}）`),
      }),
      el("button", {
        class: "isc-zoom-btn", type: "button",
        title: "放大查看原图",
        onclick: () => openLightbox(mainSrc, `${activeTarget.title} · ${taskShortName(activeTask.task)}（${mainCamLabel}）`),
      }, ico("expand"), el("span", { text: "放大" })),
      hasWrist ? el("div", { class: "isc-cam-tabs" },
        el("button", {
          class: `isc-cam-tab${!showingWrist ? " active" : ""}`, type: "button",
          onclick: () => { S.draft.previewCamera = "scene"; onRefreshStage(); },
          text: "全景视角",
        }),
        el("button", {
          class: `isc-cam-tab${showingWrist ? " active" : ""}`, type: "button",
          onclick: () => { S.draft.previewCamera = "wrist"; onRefreshStage(); },
          text: "腕部视角",
        }),
      ) : null,
      pipSrc ? el("button", {
        class: "isc-pip", type: "button",
        title: showingWrist ? "切换回全景视角" : "切换到腕部视角",
        onclick: () => { S.draft.previewCamera = showingWrist ? "scene" : "wrist"; onRefreshStage(); },
      }, el("img", { src: pipSrc, alt: showingWrist ? "全景视角" : "腕部视角" })) : null,
    );
  } else {
    const isRendering = Boolean(st?.running);
    const unsupported = Boolean(st && st.supported === false);
    const errText = !isRendering && st?.error ? st.error : null;
    mediaNode = el("div", { class: "isc-media isc-media-empty" },
      isRendering
        ? el("div", { class: "isc-placeholder" },
            el("span", { class: "live-spinner" }),
            el("div", { class: "isc-ph-title", text: "正在渲染初始场景画面…" }),
            st.total > 1
              ? el("div", { class: "isc-ph-sub", text: `已完成 ${st.done} / ${st.total}` })
              : el("div", { class: "isc-ph-sub", text: "首次渲染将自动缓存到本地，后续秒开" }),
          )
        : unsupported
          ? el("div", { class: "isc-placeholder" },
              el("div", { class: "isc-ph-ico" }, ico("map")),
              el("div", { class: "isc-ph-title", text: "暂无法在当前主机渲染画面" }),
              el("div", { class: "isc-ph-sub", text: st.error || "需要 Docker 仿真环境才能自动渲染初始帧" }),
            )
          : el("div", { class: "isc-placeholder" },
              el("div", { class: "isc-ph-ico" }, ico("map")),
              el("div", { class: "isc-ph-title", text: errText ? "初始场景画面渲染失败" : "等待加载初始场景画面" }),
              errText ? el("div", { class: "isc-ph-sub", text: errText }) : null,
              activeTask ? el("button", {
                class: "isc-retry-btn", type: "button",
                onclick: () => {
                  S.previewRequested.add(`${cacheKey}::${activeTask.task}`);
                  requestScenePreviews(activeTarget.integration, activeTarget.profile, { tasks: [activeTask.task], force: true });
                },
              }, ico("refresh"), el("span", { text: errText ? "重试渲染" : "立即渲染画面" })) : null,
            ),
    );
  }

  // Right info pane
  const tags = [
    suiteText ? el("span", { class: "scene-preview-tag", text: suiteText }) : null,
    S.draft.seed != null ? el("span", { class: "scene-preview-tag", text: `种子 ${S.draft.seed}` }) : null,
    activeTask?.max_steps ? el("span", { class: "scene-preview-tag", text: `${activeTask.max_steps} 步上限` }) : null,
    activeTask?.embodiment ? el("span", { class: "scene-preview-tag", text: activeTask.embodiment }) : null,
  ].filter(Boolean);

  let objectsSection = null;
  if (objects.length) {
    objectsSection = el("div", { class: "isc-objects" },
      el("div", { class: "isc-sec-label", text: "场景内物体（自动识别 · 点击可插入输入框）" }),
      el("div", { class: "obj-chips" }, ...objects.slice(0, 12).map((obj) => {
        const cn = OBJECT_CN[obj.id];
        const primary = cn || obj.label || obj.id;
        const countTag = obj.count > 1 ? ` ×${obj.count}` : "";
        return el("button", {
          class: "obj-chip", type: "button",
          title: `点击插入「${primary}」到输入框`,
          onclick: () => onInsertObject(primary),
        },
          el("span", { text: `${primary}${countTag}` }),
          cn && obj.label ? el("span", { class: "en", text: obj.label }) : null,
        );
      })),
    );
  } else if (st?.running) {
    objectsSection = el("div", { class: "isc-sec-label", text: "正在解析场景内物体清单…" });
  }

  return el("div", { class: "inline-stage-card" },
    mediaNode,
    el("div", { class: "isc-info" },
      el("div", { class: "isc-top" },
        el("div", { class: "isc-title-block" },
          el("div", { class: "isc-title", text: `${activeTarget.title} · ${activeTask ? taskShortName(activeTask.task) : "无任务"}` }),
          tags.length ? el("div", { class: "isc-tags" }, ...tags) : null,
        ),
        el("button", {
          class: "chip-btn isc-collapse-btn", type: "button",
          onclick: () => { S.draft.previewCollapsed = true; onRefreshStage(); },
          text: "收起预览",
        }),
      ),
      objectsSection,
      el("div", { class: "isc-ref-box" },
        el("div", { class: "isc-ref-text", title: defInstr },
          defInstr
            ? [el("strong", { text: "原生参考任务：" }), defInstr]
            : "该场景未提供默认任务描述，可结合左侧画面直接输入自定义指令。",
        ),
        el("div", { class: "scene-preview-actions" },
          activeTask?.demo_url ? el("button", {
            class: "chip-btn", type: "button",
            onclick: () => openDemoModal(activeTask),
            text: "专家演示",
          }) : null,
          defInstr ? el("button", {
            class: "use-default-btn", type: "button",
            onclick: () => onUseDefault(defInstr),
            text: "填入默认指令",
          }) : null,
        ),
      ),
    ),
  );
}

async function renderNewRun({ focusPrompt = false, forceToolsReload = false } = {}) {
  const rev = ++S.newRunRev;
  S.inlineStageRefresh = null;
  StageUI.closeRun();
  $("inspector").hidden = true;
  const head = $("centerHeader");
  head.classList.add("borderless");
  put($("centerTitleWrap"), el("span", { class: "ch-title", text: "新运行" }));
  put($("centerHeaderRight"));

  const body = $("centerBody");
  body.classList.remove("flush");
  // Disable any previously mounted form controls while async catalogs load so stale
  // submit handlers can never fire with a half-switched recipe/target draft.
  for (const ctrl of body.querySelectorAll(".send-btn, .composer-input, .capsule-pill")) {
    ctrl.disabled = true;
    ctrl.classList.remove("ready");
  }

  const targets = launchableTargets();
  const isRobot = S.draft.mode === "robot";
  let activeTarget = null;
  let tasks = [];
  let activeTask = null;
  let availMethods = S.config?.methods || [];

  let toolCatalog = { status: "idle", groups: {}, error: null };

  if (!isRobot) {
    activeTarget = targets.find((t) => t.integration === S.draft.integration && t.profile === S.draft.profile) || targets[0] || null;
    if (activeTarget) {
      const reqIntegration = activeTarget.integration;
      const reqProfile = activeTarget.profile;
      S.draft.integration = reqIntegration;
      S.draft.profile = reqProfile;
      const cacheKey = `${reqIntegration}/${reqProfile}`;
      if (!S.tasksCache.has(cacheKey) || !S.methodsCache.has(reqIntegration)) {
        put(body, el("div", { class: "new-run-wrap" }, el("div", { class: "s-muted", text: "加载场景与工具清单…" })));
        await Promise.all([
          ensureTasks(reqIntegration, reqProfile).catch(() => []),
          ensureMethods(reqIntegration).catch(() => []),
        ]);
        if (rev !== S.newRunRev || S.route.page !== "new" || S.draft.mode !== "benchmark"
            || S.draft.integration !== reqIntegration || S.draft.profile !== reqProfile) {
          return;
        }
      }
      // Fetch preview status asynchronously without blocking editor/composer mount.
      if (!S.previewStatus.has(cacheKey)) {
        fetchPreviewStatus(reqIntegration, reqProfile).then((st) => {
          if (rev !== S.newRunRev || S.route.page !== "new" || S.draft.mode !== "benchmark"
              || S.draft.integration !== reqIntegration || S.draft.profile !== reqProfile) {
            return;
          }
          if (st?.running) startPreviewPolling(reqIntegration, reqProfile);
          S.inlineStageRefresh?.();
          S.scenePickerRefresh?.();
        });
      } else if (S.previewStatus.get(cacheKey)?.running) {
        startPreviewPolling(reqIntegration, reqProfile);
      }
      tasks = S.tasksCache.get(cacheKey) || [];
      activeTask = tasks.find((t) => t.task === S.draft.taskId) || tasks[0] || null;
      S.draft.taskId = activeTask?.task || null;
      if (activeTask?.seeds?.length) {
        if (!activeTask.seeds.includes(S.draft.seed)) S.draft.seed = activeTask.seeds[0];
      } else {
        S.draft.seed = null;
      }
      availMethods = (S.methodsCache.get(reqIntegration) || S.config?.methods || []).filter((m) => m.agents?.length);
    }
  } else if (S.draft.robot) {
    const reqIntegration = S.draft.robot.integration;
    availMethods = (await ensureMethods(reqIntegration)).filter((m) => m.agents?.length);
    if (rev !== S.newRunRev || S.route.page !== "new" || S.draft.mode !== "robot"
        || S.draft.robot?.integration !== reqIntegration) {
      return;
    }
  }

  if (availMethods.length && !availMethods.some((m) => m.id === S.draft.method)) {
    S.draft.method = (availMethods.find((m) => m.id === "agent") || availMethods[0]).id;
  }
  const activeMethod = availMethods.find((m) => m.id === S.draft.method) || availMethods[0] || null;
  pruneAgentOptions(activeMethod);
  const reqToolIntegration = isRobot ? S.draft.robot?.integration : activeTarget?.integration;
  if (reqToolIntegration && activeMethod && (activeMethod.roles?.length || 1) === 1) {
    toolCatalog = await ensureTools(reqToolIntegration, activeMethod.id, { force: forceToolsReload });
    if (rev !== S.newRunRev || S.route.page !== "new") return;
  }
  const toolSel = evaluateToolSelection(toolCatalog);
  const presets = S.models?.presets || [];
  if (presets.length && !presets.some((p) => p.name === S.draft.model)) {
    S.draft.model = presets[0].name;
  }
  const activePreset = presets.find((p) => p.name === S.draft.model) || null;

  // Free-form custom instruction textarea (built early so inline stage callbacks can focus/insert into it cleanly)
  const ta = el("textarea", {
    class: "composer-input",
    rows: 2,
    placeholder: "输入想让机器人在该场景中执行的任务指令（可自由改写，无需局限于默认任务），按 Enter 启动运行…",
  });
  ta.value = S.draft.instruction;

  const canSubmit = () => Boolean(
    !S.submitting
    && rev === S.newRunRev
    && ta.value.trim()
    && activeMethod
    && activePreset
    && toolSel.valid
    && (isRobot ? Boolean(S.draft.robot) : Boolean(activeTarget && activeTask)),
  );

  const sendBtn = el("button", {
    class: `send-btn${canSubmit() ? " ready" : ""}`,
    type: "button",
    disabled: S.submitting || !toolSel.valid,
    title: toolSel.valid ? "启动运行" : (toolSel.error || "工具配置需确认"),
    "aria-label": "启动运行",
    onclick: () => submitLaunch(sendBtn, activeTarget, activeTask, activeMethod, activePreset, toolCatalog, rev),
  }, ico("arrowUp"));

  ta.addEventListener("input", () => {
    S.draft.instruction = ta.value;
    sendBtn.classList.toggle("ready", canSubmit());
  });
  ta.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      submitLaunch(sendBtn, activeTarget, activeTask, activeMethod, activePreset, toolCatalog, rev);
    }
  });

  const showVisualStage = !isRobot && Boolean(activeTarget);
  const stageSlot = el("div", { class: "inline-stage-slot" });

  // Hero illustration (only when no visual benchmark stage is shown)
  const heroArt = !showVisualStage ? el("div", {
    class: "hero-art",
    html: `<svg viewBox="0 0 180 78" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
      <rect x="24" y="18" width="44" height="30" rx="5"/>
      <path d="M18 52h56"/><path d="M34 27h24M34 34h16M34 41h20" opacity="0.45"/>
      <path d="M68 33c18 0 18 10 38 10" stroke="var(--accent)" stroke-width="1.8"/>
      <circle cx="88" cy="38" r="2.2" fill="var(--accent)" stroke="none"/>
      <rect x="108" y="24" width="44" height="26" rx="13"/>
      <circle cx="122" cy="37" r="2.2" fill="currentColor" stroke="none"/>
      <circle cx="138" cy="37" r="2.2" fill="currentColor" stroke="none"/>
      <circle cx="144" cy="27" r="2" fill="var(--accent)" stroke="none"/>
    </svg>`,
  }) : null;

  const paintStageSlot = () => {
    if (isRobot) {
      const rb = S.draft.robot;
      put(stageSlot, rb
        ? el("div", { class: "scene-preview-card" },
            el("div", { class: "scene-emblem" }, ico("cube")),
            el("div", { class: "scene-preview-info" },
              el("div", { class: "scene-preview-top" },
                el("span", { class: "scene-preview-name", text: `${rb.robot} · ${rb.physical ? "真机" : "仿真"} (${rb.backend})` }),
                el("span", { class: "scene-preview-tag", text: rb.profile ? rb.info.title : rb.info.episode_id }),
              ),
              el("div", { class: "scene-preview-default", text: rb.profile ? rb.info.instruction : `服务 ${rb.url} · 相机：${(rb.info.cameras || []).join("、") || "无"}` }),
            ),
            el("div", { class: "scene-preview-actions" },
              el("button", { class: "use-default-btn", type: "button", onclick: openRobotConnectModal, text: rb.profile ? "选择场景" : "重新检测" }),
            ),
          )
        : el("div", { class: "scene-preview-card" },
            el("div", { class: "scene-emblem" }, ico("cube")),
            el("div", { class: "scene-preview-info" },
              el("div", { class: "scene-preview-top" }, el("span", { class: "scene-preview-name", text: "真机调试 / 仿真" })),
              el("div", { class: "scene-preview-default", text: "选择已配置的 MuJoCo 场景，或检测外部机器人服务。" }),
            ),
            el("button", { class: "use-default-btn", type: "button", onclick: openRobotConnectModal, text: "配置并检测" }),
          ));
      return;
    }
    if (!activeTarget) {
      put(stageSlot, el("div", { class: "scene-preview-card" },
        el("div", { class: "scene-emblem" }, ico("cube")),
        el("div", { class: "scene-preview-info" },
          el("div", { class: "scene-preview-top" }, el("span", { class: "scene-preview-name", text: "暂无已部署的 Benchmark 场景" })),
          el("div", { class: "scene-preview-default", text: "请先前往「评测集管理」部署或导入 Docker 镜像，也可以进入「真机调试 / 仿真」选择场景。" }),
        ),
        el("div", { class: "scene-preview-actions" },
          el("button", { class: "use-default-btn", type: "button", onclick: () => { location.hash = "#settings/benchmarks"; }, text: "前往部署评测集" }),
        ),
      ));
      return;
    }
    const latestTasks = S.tasksCache.get(`${activeTarget.integration}/${activeTarget.profile}`) || tasks;
    const latestTask = latestTasks.find((t) => t.task === S.draft.taskId) || activeTask;
    activeTask = latestTask;
    put(stageSlot, buildInlineStageCard(activeTarget, latestTask, {
      onInsertObject: (label) => insertIntoPrompt(ta, sendBtn, canSubmit, label),
      onUseDefault: (defInstr) => {
        ta.value = defInstr;
        S.draft.instruction = defInstr;
        sendBtn.classList.toggle("ready", canSubmit());
        ta.focus();
      },
      onRefreshStage: paintStageSlot,
    }));
  };
  paintStageSlot();
  if (showVisualStage) {
    S.inlineStageRefresh = () => {
      if (S.route.page === "new" && stageSlot.isConnected) paintStageSlot();
    };
  }

  // 4 Capsule Pickers
  const pillBench = el("button", {
    class: "capsule-pill", type: "button",
    onclick: (e) => openBenchmarkPopover(e.currentTarget, targets),
  },
    ico("cube"),
    el("span", { class: "pill-text", text: isRobot ? (S.draft.robot ? (S.draft.robot.profile || `${S.draft.robot.robot} (外部)`) : "真机调试 / 仿真") : (activeTarget?.title || "选择 Benchmark") }),
    el("span", { class: "pill-chev" }, ico("chevDown")),
  );

  const pillScene = !isRobot && activeTarget ? el("button", {
    class: "capsule-pill", type: "button",
    onclick: (e) => openScenePopover(e.currentTarget, activeTarget, activeTask),
  },
    ico("map"),
    el("span", { class: "pill-text", text: activeTask ? taskShortName(activeTask.task) : "选择场景" }),
    el("span", { class: "pill-chev" }, ico("chevDown")),
  ) : null;

  const pillSeed = !isRobot && activeTask?.seeds?.length ? el("button", {
    class: "capsule-pill", type: "button",
    onclick: (e) => openSimplePopover(e.currentTarget, "评测种子",
      activeTask.seeds.map((sd) => ({ id: String(sd), title: `种子 ${sd}`, sub: "固定初始摆放种子" })),
      String(S.draft.seed),
      (val) => { S.draft.seed = Number(val); renderNewRun(); }),
  },
    el("span", { class: "pill-text", text: `种子 ${S.draft.seed}` }),
    el("span", { class: "pill-chev" }, ico("chevDown")),
  ) : null;

  const allTools = toolSel.all;
  const chosenTools = toolSel.selected;
  const narrowed = toolSel.narrowed;
  let toolsPrimary = "全部工具";
  let toolsSub = allTools.length ? ` · ${allTools.length} 项` : "";
  if (!toolSel.valid) {
    toolsPrimary = toolSel.status === "error" ? "工具清单异常" : "工具选择失效";
    toolsSub = toolSel.missing.length ? ` · 缺 ${toolSel.missing.length} 项` : "";
  } else if (activeMethod && activeMethod.id !== "agent" && !narrowed) {
    toolsPrimary = activeMethod.id;
    toolsSub = activeMethod.label ? ` · ${activeMethod.label}` : "";
  } else if (narrowed) {
    const nonFinish = chosenTools.filter((n) => n !== "finish");
    if (nonFinish.length === 1 && nonFinish[0] === "move_chunk") {
      toolsPrimary = "纯直控";
      toolsSub = S.draft.chunkRepresentation
        ? ` · move_chunk (${S.draft.chunkRepresentation})`
        : " · move_chunk";
    } else if (nonFinish.length === 1 && nonFinish[0] === "move") {
      toolsPrimary = "纯位姿直控";
      toolsSub = " · move";
    } else if (nonFinish.length > 0 && nonFinish.every((n) => n === "write_code" || n === "run_code")) {
      toolsPrimary = "连续代码";
      toolsSub = ` · ${chosenTools.join(" + ")}`;
    } else {
      toolsPrimary = "自定义工具";
      toolsSub = ` · ${chosenTools.length}/${allTools.length} 项`;
    }
  }
  const pillTools = el("button", {
    class: `capsule-pill${!toolSel.valid ? " warn" : ""}`, type: "button",
    onclick: (e) => openToolsPopover(e.currentTarget, toolCatalog, activeMethod, availMethods),
  },
    ico("sliders"),
    el("span", { class: "pill-text" },
      toolsPrimary,
      toolsSub ? el("span", { class: "pill-muted", text: toolsSub }) : null,
    ),
    el("span", { class: "pill-chev" }, ico("chevDown")),
  );

  const pillModel = el("button", {
    class: `capsule-pill${!activePreset ? " warn" : ""}`, type: "button",
    onclick: (e) => openModelPopover(e.currentTarget, activeMethod),
  },
    ico("spark"),
    el("span", { class: "pill-text" },
      activePreset ? activePreset.name : "未配置模型预设",
      activePreset && !activeMethod?.fixed_effort
        ? el("span", { class: "pill-muted", text: ` · ${effortLabel(S.draft.effort)}` })
        : null,
    ),
    el("span", { class: "pill-chev" }, ico("chevDown")),
  );

  // Subtle footer row (advanced options & quick shortcuts)
  const foot = el("div", { class: "new-run-foot" },
    el("span", { text: "Benchmark 仅提供物理场景，指令完全由你决定；自定义指令结束后将自动触发 VLM 视觉判分。" }),
    el("div", { class: "new-run-foot-links" },
      el("button", {
        class: "text-link", type: "button",
        onclick: () => { S.draft.showAdvanced = !S.draft.showAdvanced; renderNewRun(); },
        text: S.draft.showAdvanced ? "收起高级选项" : "高级选项",
      }),
    ),
  );

  let advDrawer = null;
  if (S.draft.showAdvanced && activeMethod) {
    const agent = activeMethod.agents?.[0];
    const opts = agent?.options || [];
    advDrawer = el("div", { class: "advanced-drawer" },
      opts.length ? el("div", { class: "adv-row" }, ...opts.map((opt) => el("label", { class: "adv-field" },
        el("span", { class: "adv-label", text: `${opt.label}（${opt.flag}）` }),
        el("input", {
          class: "adv-input", type: "number", min: opt.minimum, step: 1,
          placeholder: opt.help || "",
          value: S.draft.agentOptions[opt.name] ?? "",
          oninput: (e) => {
            const v = e.target.value;
            if (!v) delete S.draft.agentOptions[opt.name];
            else if (Number.isSafeInteger(Number(v))) S.draft.agentOptions[opt.name] = Number(v);
          },
        }),
      ))) : el("div", { class: "s-muted", text: "当前执行器无额外数值选项。" }),
      activePreset && agent?.probes_presets ? el("div", { class: "adv-row" },
        el("span", { class: "s-muted", text: `验证 ${activePreset.name}（${effortLabel(S.draft.effort)}）的带图工具调用连通性` }),
        el("button", {
          class: "chip-btn", type: "button",
          onclick: async (e) => {
            const btn = e.currentTarget;
            btn.disabled = true;
            btn.textContent = "验证中…";
            try {
              const r = await api("/api/models/probe", {
                method: "POST",
                json: { agent: agent.id, preset: activePreset.name, reasoning_effort: activeMethod.fixed_effort || S.draft.effort },
              });
              toast(r.status === "passed" ? "模型带图工具调用验证通过" : (r.detail || `验证结果：${r.status}`), r.status !== "passed");
            } catch (err) {
              toast(`验证失败：${err.message}`, true);
            } finally {
              btn.disabled = false;
              btn.textContent = "验证模型";
            }
          },
          text: "验证模型",
        }),
      ) : null,
    );
  }

  put(body, el("div", { class: `new-run-wrap${showVisualStage ? " has-stage" : ""}` },
    heroArt,
    el("h1", { class: "hero-title", text: "想让机器人做什么？" }),
    el("p", {
      class: "hero-sub",
      text: showVisualStage
        ? "抬头对照当前初始场景与桌面物体，低头直接输入任务指令；启动后切换为多视角实时画面。"
        : "选择 Benchmark 场景与方法后直接输入任务指令；启动后中间展示多视角实时画面，右侧完整呈现每一步执行记录与用量。",
    }),
    stageSlot,
    el("div", { class: "capsule-row" }, pillBench, pillScene, pillSeed, pillTools, pillModel),
    el("div", { class: "composer-box" }, ta, sendBtn),
    foot,
    advDrawer,
  ));

  if (focusPrompt) {
    setTimeout(() => ta.focus(), 10);
  }
}

async function submitLaunch(
  button,
  activeTarget,
  activeTask,
  activeMethod,
  activePreset,
  toolCatalog = { status: "idle", groups: {}, error: null },
  formRev = null,
) {
  if (S.submitting) return;
  if (formRev != null && formRev !== S.newRunRev) return;
  const instruction = S.draft.instruction.trim();
  if (!instruction) { toast("请先输入任务指令，或点上方「填入默认指令」", true); return; }
  if (!activeMethod) { toast("请先选择有效的执行方法", true); return; }
  if (!activePreset) { toast("请先在「模型设置」中添加模型预设", true); return; }
  const isRobot = S.draft.mode === "robot";
  if (isRobot ? !S.draft.robot : (!activeTarget || !activeTask)) {
    toast("请先选择有效的场景或连接机器人服务", true);
    return;
  }

  const toolSel = evaluateToolSelection(toolCatalog);
  if (!toolSel.valid) {
    toast(toolSel.error || "所选工具暂不可用，请先在工具开关中重试或重新选择", true);
    return;
  }
  const chosenTools = toolSel.selected;
  const payload = {
    integration: isRobot ? S.draft.robot.integration : activeTarget.integration,
    profile: isRobot ? (S.draft.robot.profile || S.draft.robot.backend) : activeTarget.profile,
    task: isRobot ? (S.draft.robot.info.task || "") : activeTask.task,
    instruction,
    model: activePreset.name,
    reasoning_effort: activeMethod.fixed_effort || S.draft.effort,
    method: activeMethod.id,
  };
  if (toolSel.narrowed) {
    payload.visible_tools = chosenTools;
  }
  const entryRole = activeMethod.roles?.[0] || "main";
  if (chosenTools.includes("move_chunk") && S.draft.chunkRepresentation) {
    payload.params = {
      [`roles.${entryRole}.capabilities.gripper.options.chunk_representation`]: S.draft.chunkRepresentation,
    };
  }
  if (isRobot && !S.draft.robot.profile) {
    payload.env_url = S.draft.robot.url;
    payload.episode_id = S.draft.robot.info.episode_id;
    payload.episode_instance_id = S.draft.robot.info.episode_instance_id;
  } else if (!isRobot && S.draft.seed != null) {
    payload.seed = S.draft.seed;
  }
  const agentOpts = pruneAgentOptions(activeMethod);
  if (Object.keys(agentOpts).length) payload.agent_options = { ...agentOpts };

  S.submitting = true;
  button.disabled = true;
  button.classList.remove("ready");
  let launched = false;
  try {
    const res = await api("/api/runs", { method: "POST", json: payload });
    launched = true;
    toast(`已启动运行 #${res.short_id}`);
    await refreshRuns().catch(() => {});
    location.hash = `#launch/${res.launch_id}`;
  } catch (err) {
    toast(`启动失败：${err.message}`, true);
  } finally {
    S.submitting = false;
    if (!launched && S.route.page === "new") {
      if (button.isConnected) {
        button.disabled = false;
        button.classList.toggle("ready", Boolean(S.draft.instruction.trim()));
      } else {
        renderNewRun();
      }
    }
  }
}

// ── Popovers ────────────────────────────────────────────────────────────────

function closePopover() {
  const root = $("popoverRoot");
  if (S.popoverOnClose) {
    const fn = S.popoverOnClose;
    S.popoverOnClose = null;
    try { fn(); } catch { /* ignore */ }
  }
  root.hidden = true;
  put(root);
}

function showPopover(anchor, buildContent, { wide = false, className = "", width = null, maxHeight = 460, onClose = null } = {}) {
  closePopover();
  const root = $("popoverRoot");
  const cls = ["popover", wide ? "wide" : "", className].filter(Boolean).join(" ");
  const pop = el("div", { class: cls });
  S.popoverOnClose = onClose || null;
  buildContent(pop, closePopover);
  put(root, pop);
  root.hidden = false;
  root.onclick = (e) => { if (e.target === root) closePopover(); };

  const rect = anchor.getBoundingClientRect();
  const pw = width || (wide ? 420 : 328);
  const actualW = Math.min(pw, window.innerWidth - 24);
  if (width) pop.style.width = `${actualW}px`;
  const left = Math.max(12, Math.min(rect.left, window.innerWidth - actualW - 14));
  const estH = Math.min(maxHeight, pop.offsetHeight || pop.scrollHeight || 340);
  let top = rect.bottom + 6;
  if (top + estH > window.innerHeight - 12) {
    top = Math.max(12, rect.top - estH - 6);
  }
  if (top + estH > window.innerHeight - 12) {
    top = Math.max(12, window.innerHeight - estH - 12);
  }
  pop.style.left = `${left}px`;
  pop.style.top = `${top}px`;
}

function openSimplePopover(anchor, title, items, currentId, onPick, footerActions = []) {
  showPopover(anchor, (pop, close) => {
    pop.append(el("div", { class: "pop-title", text: title }));
    const list = el("div", { class: "pop-list" });
    for (const it of items) {
      list.append(el("button", {
        class: `pop-item${it.id === currentId ? " active" : ""}`, type: "button",
        onclick: () => { close(); onPick(it.id); },
      },
        el("div", { class: "pop-item-main" },
          el("span", { class: "pop-item-title", text: it.title }),
          it.sub ? el("span", { class: "pop-item-sub", text: it.sub }) : null,
        ),
        it.tag ? el("span", { class: "pop-item-tag", text: it.tag }) : null,
      ));
    }
    pop.append(list);
    if (footerActions.length) {
      pop.append(el("div", { class: "pop-foot" }, ...footerActions.map((a) => el("button", {
        class: "pop-action", type: "button",
        onclick: () => { close(); a.onClick(); },
        text: a.label,
      }))));
    }
  });
}

function openBenchmarkPopover(anchor, targets) {
  const items = targets.map((t) => ({
    id: `${t.integration}::${t.profile}`,
    title: t.title,
    sub: [t.bench.simulator, t.bench.embodiment].filter((v) => v && v !== "—").join(" · "),
    tag: `${t.profileObj.task_count} 场景`,
  }));
  const cur = S.draft.mode === "benchmark" ? `${S.draft.integration}::${S.draft.profile}` : null;
  const foot = [
    ...(S.config?.robots?.length ? [{ label: "真机调试 / 仿真…", onClick: openRobotConnectModal }] : []),
    { label: "管理 / 部署更多评测集…", onClick: () => { location.hash = "#settings/benchmarks"; } },
  ];
  openSimplePopover(anchor, "选择 Benchmark 场景库", items, cur, (val) => {
    const [integration, profile] = val.split("::");
    S.draft.mode = "benchmark";
    S.draft.integration = integration;
    S.draft.profile = profile;
    S.draft.taskId = null;
    S.draft.previewCamera = "scene";
    renderNewRun();
  }, foot);
}

function openScenePopover(anchor, target, activeTask) {
  const cacheKey = `${target.integration}/${target.profile}`;
  anchor.classList.add("focused");
  const onClose = () => {
    anchor.classList.remove("focused");
    S.scenePickerRefresh = null;
  };
  const popWidth = Math.min(760, window.innerWidth - 28);
  const popHeight = Math.min(520, window.innerHeight - 28);

  showPopover(anchor, (pop, close) => {
    let query = "";
    let suite = "all";
    let hoveredTaskId = activeTask?.task || null;

    const currentTasks = () => S.tasksCache.get(cacheKey) || [];
    const currentStatus = () => S.previewStatus.get(cacheKey) || null;

    const leftCol = el("div", { class: "vp-left" });
    const rightCol = el("div", { class: "vp-right" });

    const headTop = el("div", { class: "vp-head-row" });
    const errorBar = el("div", { class: "vp-error-bar", hidden: true });
    const search = el("input", {
      class: "pop-search", type: "search",
      placeholder: "搜索场景名、原生任务或物体（如 bowl / milk / drawer）…",
      oninput: (e) => { query = e.target.value; renderList(); renderHeader(); },
    });
    const chipsWrap = el("div", { class: "pop-chips vp-chips" });
    const listWrap = el("div", { class: "vp-list" });
    leftCol.append(el("div", { class: "vp-left-head" }, headTop, errorBar, search, chipsWrap), listWrap);
    pop.append(leftCol, rightCol);

    const getFiltered = () => {
      const q = query.trim().toLowerCase();
      return currentTasks().filter((t) =>
        (suite === "all" || t.suite === suite) && taskMatchesQuery(t, q));
    };

    const renderHeader = () => {
      const all = currentTasks();
      const cached = all.filter((t) => Boolean(t.preview_url)).length;
      const st = currentStatus();
      const filtered = getFiltered();
      const uncachedInView = filtered.filter((t) => !t.preview_url);
      let actionNode = null;
      if (st?.running) {
        actionNode = el("span", { class: "vp-render-pill" },
          el("span", { class: "live-spinner" }),
          el("span", { text: `生成中 ${st.done}/${st.total}` }),
        );
      } else if (uncachedInView.length > 0 && st?.supported !== false) {
        const batchCount = target.integration === "calvin" ? uncachedInView.length : Math.min(uncachedInView.length, 20);
        const btnLabel = st?.error
          ? `重试生成 (${batchCount})`
          : (suite !== "all" ? `生成本套件缩略图 (${batchCount})` : `生成缩略图 (${batchCount})`);
        actionNode = el("button", {
          class: "vp-batch-btn", type: "button",
          title: "在后台容器批量渲染当前列表未缓存的场景初始帧",
          onclick: () => {
            const batchIds = uncachedInView.slice(0, batchCount).map((t) => t.task);
            requestScenePreviews(target.integration, target.profile, { tasks: batchIds });
          },
        }, ico("refresh"), el("span", { text: btnLabel }));
      } else if (all.length > 0 && cached === all.length) {
        actionNode = el("span", { class: "vp-cached-badge", text: "已全部缓存" });
      }
      put(headTop,
        el("div", { class: "vp-head-title", text: `${target.title} · 选择场景（${all.length} 个 · 已缓存 ${cached}）` }),
        actionNode,
      );
      if (!st?.running && st?.error && st?.supported !== false) {
        errorBar.textContent = `缩略图生成失败：${st.error}`;
        errorBar.title = st.error;
        errorBar.hidden = false;
      } else {
        errorBar.hidden = true;
      }
    };

    const renderChips = () => {
      const suites = [...new Set(currentTasks().map((t) => t.suite).filter(Boolean))];
      if (suites.length <= 1) { chipsWrap.hidden = true; return; }
      chipsWrap.hidden = false;
      put(chipsWrap,
        el("button", {
          class: `pop-chip${suite === "all" ? " active" : ""}`, type: "button",
          onclick: () => { suite = "all"; renderChips(); renderList(); renderHeader(); },
          text: "全部",
        }),
        ...suites.slice(0, 12).map((s) => el("button", {
          class: `pop-chip${suite === s ? " active" : ""}`, type: "button",
          onclick: () => { suite = s; renderChips(); renderList(); renderHeader(); },
          text: s,
        })),
      );
    };

    const renderPreviewPane = (task) => {
      const st = currentStatus();
      if (!task) {
        put(rightCol,
          el("div", { class: "vp-right-head" }, el("span", { text: "悬停实时预览" })),
          el("div", { class: "vp-big-img-wrap vp-big-empty" }, el("span", { class: "s-muted", text: "没有可预览的场景" })),
        );
        return;
      }
      const objects = Array.isArray(task.scene_objects) ? task.scene_objects : [];
      const canRenderThis = !task.preview_url && !st?.running && st?.supported !== false;
      const errText = !st?.running && st?.error && st?.supported !== false ? st.error : null;
      let mediaBox;
      if (task.preview_url) {
        mediaBox = el("div", { class: "vp-big-img-wrap" },
          el("img", { src: task.preview_url, alt: taskShortName(task.task) }),
          el("span", { class: "vp-big-badge", text: [target.title, task.suite].filter(Boolean).join(" · ") }),
        );
      } else {
        mediaBox = el("div", { class: "vp-big-img-wrap vp-big-empty" },
          st?.running
            ? [el("span", { class: "live-spinner" }), el("span", { class: "vp-empty-lbl", text: "正在渲染初始画面…" })]
            : errText
              ? [el("div", { class: "isc-ph-ico" }, ico("map")),
                 el("span", { class: "vp-empty-lbl", text: "预览生成失败" }),
                 el("span", { class: "vp-empty-sub vp-empty-err", text: errText, title: errText })]
              : [el("div", { class: "isc-ph-ico" }, ico("map")),
                 el("span", { class: "vp-empty-lbl", text: st?.supported === false ? "当前主机无法自动渲染" : "暂未缓存该场景画面" }),
                 st?.supported !== false ? el("span", { class: "vp-empty-sub", text: "选中后将自动渲染，或点右上角立即生成" }) : null],
          el("span", { class: "vp-big-badge", text: [target.title, task.suite].filter(Boolean).join(" · ") }),
        );
      }

      const objSection = objects.length
        ? el("div", { class: "obj-chips vp-right-objs" }, ...objects.slice(0, 8).map((o) => {
            const name = objectPrimaryName(o);
            return el("span", { class: "obj-chip static", text: o.count > 1 ? `${name} ×${o.count}` : name });
          }))
        : (task.instruction ? el("div", { class: "vp-right-instr", text: `原生参考任务：${task.instruction}` }) : null);

      put(rightCol,
        el("div", { class: "vp-right-head" },
          el("span", { text: "悬停实时预览" }),
          canRenderThis ? el("button", {
            class: "text-link", type: "button",
            onclick: () => requestScenePreviews(target.integration, target.profile, { tasks: [task.task] }),
            text: errText ? "重试渲染此场景" : "立即渲染此场景",
          }) : null,
        ),
        mediaBox,
        el("div", { class: "vp-right-title", text: taskShortName(task.task) }),
        objSection,
        el("div", { class: "vp-preview-hint", text: "点击左侧场景后收起列表，该初始画面将固定展示在输入框上方。" }),
      );
    };

    const rowNodes = new Map();
    let lastListSig = null;
    const setHovered = (task) => {
      if (!task) return;
      const prev = rowNodes.get(hoveredTaskId);
      if (prev) prev.classList.remove("hovered");
      hoveredTaskId = task.task;
      const next = rowNodes.get(hoveredTaskId);
      if (next) next.classList.add("hovered");
      renderPreviewPane(task);
    };

    const renderList = ({ force = true } = {}) => {
      const filtered = getFiltered();
      const sig = `${suite}\0${query.trim().toLowerCase()}\0${filtered.slice(0, 120).map((t) =>
        `${t.task}:${t.preview_url || ""}:${(t.scene_objects || []).length}`).join("|")}`;
      if (!force && sig === lastListSig) {
        const curHovered = filtered.find((t) => t.task === hoveredTaskId) || filtered[0] || null;
        renderPreviewPane(curHovered);
        return;
      }
      lastListSig = sig;

      const activeEl = document.activeElement;
      const focusedTaskId = (activeEl && activeEl !== search && listWrap.contains(activeEl))
        ? (activeEl.dataset?.task || null)
        : null;

      rowNodes.clear();
      if (!filtered.length) {
        put(listWrap, el("div", { class: "sb-empty", text: "没有匹配的场景" }));
        renderPreviewPane(null);
        return;
      }
      const hoveredObj = filtered.find((t) => t.task === hoveredTaskId)
        || filtered.find((t) => t.task === activeTask?.task)
        || filtered[0];
      hoveredTaskId = hoveredObj.task;

      put(listWrap, ...filtered.slice(0, 120).map((t) => {
        const isSel = activeTask?.task === t.task;
        const isHov = hoveredTaskId === t.task;
        const objText = objectSummaryText(t.scene_objects, 5);
        const subText = objText || t.instruction || t.task;
        const row = el("button", {
          class: `vp-row${isSel ? " selected" : ""}${isHov ? " hovered" : ""}`,
          type: "button",
          "data-task": t.task,
          onmouseenter: () => setHovered(t),
          onfocus: () => setHovered(t),
          onclick: () => {
            S.draft.taskId = t.task;
            S.draft.previewCamera = "scene";
            close();
            renderNewRun({ focusPrompt: true });
          },
        },
          t.preview_url
            ? el("img", { class: "vp-thumb", src: t.preview_url, alt: "", loading: "lazy" })
            : el("div", { class: "vp-thumb vp-thumb-empty" }, ico("map")),
          el("div", { class: "vp-row-meta" },
            el("div", { class: "vp-row-title", text: taskShortName(t.task) }),
            el("div", { class: "vp-row-sub", text: subText, title: subText }),
          ),
          t.suite ? el("span", { class: "scene-preview-tag", text: suiteShortTag(t.suite), title: t.suite }) : null,
        );
        rowNodes.set(t.task, row);
        return row;
      }));
      if (focusedTaskId && document.activeElement !== search) {
        rowNodes.get(focusedTaskId)?.focus({ preventScroll: true });
      }
      renderPreviewPane(hoveredObj);
    };

    S.scenePickerRefresh = () => {
      if (!pop.isConnected) return;
      renderHeader();
      renderList({ force: false });
    };

    renderHeader();
    renderChips();
    renderList();
    setTimeout(() => search.focus(), 10);
  }, { className: "visual-popover", width: popWidth, maxHeight: popHeight, onClose });
}

function openToolsPopover(anchor, toolCatalog, activeMethod, availMethods) {
  const groups = toolCatalog?.groups || {};
  const all = allToolsFromGroups(groups);
  const groupOrder = ["gripper", "code", "scene", "skills", "episode", "jobs"];
  const orderedEntries = [
    ...groupOrder.filter((g) => Array.isArray(groups[g]) && groups[g].length).map((g) => [g, groups[g]]),
    ...Object.entries(groups || {}).filter(([g, list]) => !groupOrder.includes(g) && Array.isArray(list) && list.length),
  ];

  showPopover(anchor, (pop, close) => {
    const draw = () => {
      const toolSel = evaluateToolSelection(toolCatalog);
      const selected = new Set(toolSel.selected);
      const allSelected = toolSel.valid && all.length > 0 && selected.size === all.length;
      const nonFinish = [...selected].filter((n) => n !== "finish");
      const isChunkOnly = toolSel.valid && nonFinish.length === 1 && nonFinish[0] === "move_chunk";
      const isMoveOnly = toolSel.valid && nonFinish.length === 1 && nonFinish[0] === "move";
      const isCodeOnly = toolSel.valid && nonFinish.length > 0 && nonFinish.every((n) => n === "write_code" || n === "run_code");
      const hasMoveChunk = selected.has("move_chunk");
      const hasFinish = all.includes("finish");

      const applyTools = (nextList) => {
        if (nextList === null) {
          S.draft.visibleTools = null;
        } else {
          const valid = nextList.filter((n) => all.includes(n));
          S.draft.visibleTools = valid.length === all.length ? null : valid;
        }
        draw();
        renderNewRun();
      };

      const statusBanner = (!toolSel.valid || toolSel.status === "error") ? el("div", { class: "notice error", style: "margin:0 0 8px;font-size:12px;" },
        el("div", { text: toolSel.error || "工具清单加载失败或所选工具暂不可用" }),
        el("div", { style: "display:flex;gap:6px;margin-top:6px;flex-wrap:wrap;" },
          toolSel.status === "error"
            ? el("button", {
                class: "chip-btn", type: "button",
                onclick: () => { close(); renderNewRun({ forceToolsReload: true }); },
                text: "重新加载工具清单",
              })
            : null,
          toolSel.status === "error" && !toolSel.explicit && S.draft.chunkRepresentation
            ? el("button", {
                class: "chip-btn", type: "button",
                onclick: () => { S.draft.chunkRepresentation = null; draw(); renderNewRun(); },
                text: "改用配方默认动作表示",
              })
            : null,
          toolSel.selected.length > 0 && toolSel.explicit
            ? el("button", {
                class: "chip-btn", type: "button",
                onclick: () => applyTools(toolSel.selected),
                text: `仅保留可用工具 (${toolSel.selected.length})`,
              })
            : null,
          all.length > 0 && toolSel.explicit
            ? el("button", {
                class: "chip-btn", type: "button",
                onclick: () => applyTools(null),
                text: "恢复全部默认工具",
              })
            : null,
        ),
      ) : null;

      const presetsRow = all.length ? el("div", { class: "tools-presets" },
        el("button", {
          class: `pop-chip${allSelected ? " active" : ""}`, type: "button",
          onclick: () => applyTools(null),
          text: "全部工具",
        }),
        all.includes("move_chunk") ? el("button", {
          class: `pop-chip${isChunkOnly ? " active" : ""}`, type: "button",
          onclick: () => {
            if (S.draft.chunkRepresentation === null && activeMethod?.id === "agent") {
              S.draft.chunkRepresentation = "abs_eef";
            }
            applyTools(["move_chunk"]);
          },
          text: "纯直控 (move_chunk)",
        }) : null,
        all.includes("move") ? el("button", {
          class: `pop-chip${isMoveOnly ? " active" : ""}`, type: "button",
          onclick: () => applyTools(["move"]),
          text: "纯位姿直控 (move)",
        }) : null,
        all.includes("write_code") && all.includes("run_code") ? el("button", {
          class: `pop-chip${isCodeOnly ? " active" : ""}`, type: "button",
          onclick: () => applyTools(["write_code", "run_code", ...(hasFinish ? ["finish"] : [])]),
          text: "连续代码",
        }) : null,
      ) : null;

      const chunkBar = hasMoveChunk ? el("div", { class: "pop-effort-bar tools-chunk-bar" },
        el("span", { class: "s-muted", text: "move_chunk 表示" }),
        el("div", { class: "pop-effort-btns" }, ...CHUNK_REP_OPTIONS.map((opt) => el("button", {
          class: `pop-effort-btn${S.draft.chunkRepresentation === opt.id ? " active" : ""}`,
          type: "button",
          title: opt.label,
          onclick: () => {
            S.draft.chunkRepresentation = opt.id;
            draw();
            renderNewRun();
          },
          text: opt.short,
        }))),
      ) : null;

      const list = el("div", { class: "pop-list tools-list" });
      if (!orderedEntries.length) {
        list.append(el("div", {
          class: "sb-empty",
          text: toolSel.status === "error" ? "工具清单加载失败，请重试" : "当前配方不支持单独勾选工具",
        }));
      } else {
        for (const [groupName, names] of orderedEntries) {
          list.append(el("div", { class: "pop-group", text: TOOL_GROUP_CN[groupName] || groupName }));
          for (const toolName of names) {
            const checked = selected.has(toolName);
            const isLastOne = checked && selected.size <= 1;
            const row = el("label", { class: `tool-check-row${checked ? " checked" : ""}${isLastOne ? " locked" : ""}` },
              el("input", {
                type: "checkbox",
                checked,
                disabled: isLastOne,
                onchange: (e) => {
                  const next = new Set(toolSel.selected);
                  if (e.target.checked) next.add(toolName);
                  else if (next.size > 1) next.delete(toolName);
                  applyTools([...next]);
                },
              }),
              el("div", { class: "tool-check-main" },
                el("span", { class: "tool-check-name", text: toolName }),
                TOOL_DESC_CN[toolName] ? el("span", { class: "tool-check-desc", text: TOOL_DESC_CN[toolName] }) : null,
              ),
            );
            list.append(row);
          }
        }
      }

      const needsInitialObs = toolSel.valid && !selected.has("capture_scene") && !selected.has("view_env_state") && !selected.has("run_code");
      const hintText = !toolSel.valid
        ? "显式工具限制未生效时不会退回默认工具集；请重试加载或调整勾选。"
        : needsInitialObs
          ? "未勾选观测工具：系统将在组装提示词后自动采集并注入 Step 0 视觉画面，动作完成后即时返回。"
          : isCodeOnly
            ? "连续代码模式：工作区脚本（main.py）与 Python 进程状态整次持续保留，robot 客户端自动连接底层能力。"
            : "自由组合任意工具：关闭其他工具仅保留 move_chunk / move 即为 Direct Control。";

      const methodFoot = (availMethods || []).length > 1 ? el("div", { class: "pop-foot" },
        el("div", { class: "pop-group", style: "padding-top:2px;", text: "自定义配方（Recipe）" }),
        ...availMethods.map((m) => el("button", {
          class: `pop-item${m.id === activeMethod?.id ? " active" : ""}`, type: "button",
          onclick: () => {
            S.draft.method = m.id;
            S.draft.visibleTools = null;
            S.draft.chunkRepresentation = null;
            pruneAgentOptions(m);
            close();
            renderNewRun();
          },
        },
          el("div", { class: "pop-item-main" },
            el("span", { class: "pop-item-title", text: `${m.id} · ${m.label}` }),
            m.summary ? el("span", { class: "pop-item-sub", text: m.summary }) : null,
          ),
        )),
      ) : null;

      put(pop,
        el("div", { class: "pop-title", text: `工具开关（已选 ${selected.size}/${all.length}）` }),
        statusBanner,
        presetsRow,
        chunkBar,
        list,
        el("div", { class: "tools-hint", text: hintText }),
        methodFoot,
      );
    };
    draw();
  }, { className: "tools-popover", width: 456, maxHeight: 540 });
}

function openModelPopover(anchor, activeMethod) {
  const presets = S.models?.presets || [];
  const providers = S.models?.providers || [];
  const efforts = S.config?.reasoning_efforts || ["low", "medium", "high"];
  const provLabel = (name) => providers.find((p) => p.name === name)?.label || name;

  showPopover(anchor, (pop, close) => {
    pop.append(el("div", { class: "pop-title", text: "模型预设与推理强度" }));

    if (!activeMethod?.fixed_effort) {
      const effBtns = el("div", { class: "pop-effort-btns" });
      const drawEff = () => put(effBtns, ...efforts.map((ef) => el("button", {
        class: `pop-effort-btn${S.draft.effort === ef ? " active" : ""}`, type: "button",
        onclick: () => { S.draft.effort = ef; drawEff(); renderNewRun(); },
        text: effortLabel(ef),
      })));
      drawEff();
      pop.append(el("div", { class: "pop-effort-bar" }, el("span", { class: "s-muted", text: "思考档位" }), effBtns));
    }

    const list = el("div", { class: "pop-list" });
    if (!presets.length) {
      list.append(el("div", { class: "sb-empty", text: "尚未配置模型预设，请先前往模型设置添加。" }));
    } else {
      const grouped = new Map();
      for (const p of presets) {
        const key = p.resolved_provider || p.provider || "其他";
        if (!grouped.has(key)) grouped.set(key, []);
        grouped.get(key).push(p);
      }
      for (const [prov, items] of grouped) {
        list.append(el("div", { class: "pop-group", text: provLabel(prov) }));
        for (const p of items) {
          list.append(el("button", {
            class: `pop-item${S.draft.model === p.name ? " active" : ""}`, type: "button",
            onclick: () => {
              S.draft.model = p.name;
              if (p.reasoning_effort && efforts.includes(p.reasoning_effort)) S.draft.effort = p.reasoning_effort;
              close();
              renderNewRun();
            },
          },
            el("div", { class: "pop-item-main" },
              el("span", { class: "pop-item-title", text: p.name }),
              el("span", { class: "pop-item-sub", text: `${p.model}${p.context_window_tokens ? ` · ${fmtTokens(p.context_window_tokens)} 上下文` : ""}` }),
            ),
            p.reasoning_effort ? el("span", { class: "pop-item-tag", text: effortLabel(p.reasoning_effort) }) : null,
          ));
        }
      }
    }
    pop.append(list);
    pop.append(el("div", { class: "pop-foot" },
      el("button", { class: "pop-action", type: "button", onclick: () => { close(); location.hash = "#settings/models"; }, text: "管理模型提供商与预设…" }),
    ));
  }, { wide: true });
}

function openDemoModal(task) {
  openModal({
    title: `专家演示 · ${taskShortName(task.task)}`,
    render: (body) => {
      put(body,
        task.instruction ? el("div", { class: "s-muted", text: task.instruction }) : null,
        el("video", { class: "stage-video", src: task.demo_url, controls: true, playsinline: true, autoplay: true }),
      );
    },
  });
}

function openRobotConnectModal() {
  const robots = S.config?.robots || [];
  openModal({
    title: "真机调试 / 仿真",
    render: (body, tabs, close) => {
      const show = (managed) => {
        put(tabs, ...["本地 MuJoCo 仿真", "连接外部服务"].map((label, index) =>
          el("button", { class: "chip-btn" + (managed === (index === 0) ? " primary" : ""),
            type: "button", text: label, onclick: () => show(index === 0) })));
        if (managed) renderRobotSimPicker(body, close);
        else renderExternalRobotPicker(body, close, robots);
      };
      show(!S.draft.robot || Boolean(S.draft.robot.profile));
    },
  });
}

function robotSimSelection(profile, task) {
  return { profile: profile.id, integration: "robot_sim", robot: profile.robot, backend: "mujoco",
    info: { task: task.id, title: task.title, instruction: task.instruction, cameras: profile.cameras } };
}

function renderRobotSimPicker(body, close) {
  const rows = S.config?.robot_sims || [];
  const profiles = rows.filter((row) => !row.error);
  const errors = rows.filter((row) => row.error).map((row) =>
    el("div", { class: "notice error", text: row.id + " · " + row.error }));
  if (!profiles.length) {
    put(body, ...errors, el("p", { text: "请在仿真主机的 ~/.config/evoab/robots/ 放入 TOML 配置，再刷新页面。示例见 examples/robot_sim/openarm_debug.toml。" }));
    return;
  }
  const profile = el("select", { class: "field-input" }, ...profiles.map((p) => el("option", { value: p.id, text: p.title })));
  const task = el("select", { class: "field-input" });
  const instruction = el("p");
  const current = () => profiles.find((p) => p.id === profile.value);
  const scene = () => current().tasks.find((t) => t.id === task.value);
  const refreshTask = () => { instruction.textContent = scene().instruction; };
  const refreshProfile = () => {
    put(task, ...current().tasks.map((t) => el("option", { value: t.id, text: t.title })));
    if (current().id === S.draft.robot?.profile && current().tasks.some((t) => t.id === S.draft.robot.info.task)) {
      task.value = S.draft.robot.info.task;
    }
    refreshTask();
  };
  if (profiles.some((p) => p.id === S.draft.robot?.profile)) profile.value = S.draft.robot.profile;
  profile.onchange = refreshProfile;
  task.onchange = refreshTask;
  refreshProfile();
  put(body, ...errors,
    el("label", { class: "field" }, el("span", { text: "机器人配置" }), profile),
    el("label", { class: "field" }, el("span", { text: "任务场景" }), task), instruction,
    el("button", { class: "chip-btn primary", type: "button", text: "使用此场景", onclick: () => {
      const p = current(), t = scene();
      S.draft.robot = robotSimSelection(p, t);
      S.draft.mode = "robot";
      S.draft.instruction = t.instruction;
      close();
      renderNewRun();
    } }));
}

function renderExternalRobotPicker(body, close, robots) {
  const external = S.draft.robot?.url ? S.draft.robot : null;
  const robotNames = [...new Set(robots.map((r) => r.robot))];
  const selRobot = el("select", { class: "field-input" }, ...robotNames.map((n) => el("option", { value: n, text: n })));
  if (external) selRobot.value = external.robot;
  const selBackend = el("select", { class: "field-input" });
  const syncBackends = () => put(selBackend, ...robots.filter((r) => r.robot === selRobot.value).map((r) =>
    el("option", { value: r.backend, text: `${r.physical ? "真机" : "仿真"}（${r.backend}）` })));
  syncBackends();
  if (external) selBackend.value = external.backend;
  const selectedBackend = () => robots.find((r) => r.robot === selRobot.value && r.backend === selBackend.value);
  const urlInput = el("input", { class: "field-input", type: "url" });
  let useDefaultUrl = !external || external.url === selectedBackend().default_url;
  urlInput.value = external?.url || selectedBackend().default_url;
  const syncUrl = () => {
    urlInput.placeholder = selectedBackend().default_url;
    if (useDefaultUrl) urlInput.value = urlInput.placeholder;
  };
  urlInput.oninput = () => { useDefaultUrl = !urlInput.value.trim(); };
  selRobot.onchange = () => { syncBackends(); syncUrl(); };
  selBackend.onchange = syncUrl;
  syncUrl();
  const statusBox = el("div");
  const probeBtn = el("button", {
    class: "chip-btn primary", type: "button",
    onclick: async () => {
      const entry = selectedBackend();
      const url = urlInput.value.trim();
      if (!entry || !url) return;
      probeBtn.disabled = true;
      put(statusBox, el("div", { class: "s-muted", text: "正在只读检测回合服务…" }));
      try {
        const info = await api("/api/episodes/probe", {
          method: "POST", json: { integration: entry.integration, profile: entry.backend, env_url: url },
        });
        if (!statusBox.isConnected) return;
        if (info.lifecycle !== "active") throw new Error("此回合已结束，请先准备新回合。");
        if (!S.draft.instruction || S.draft.robot?.profile) S.draft.instruction = info.instruction || "";
        S.draft.mode = "robot";
        S.draft.robot = { ...entry, url, info };
        close();
        toast(`已连接 ${entry.robot} 回合 ${info.episode_id}`);
        renderNewRun();
      } catch (err) {
        if (!statusBox.isConnected) return;
        put(statusBox, el("div", { class: "notice error", text: `检测失败：${err.message}` }));
        probeBtn.disabled = false;
      }
    },
    text: "只读检测并连接",
  });

  put(body,
    el("div", { class: "form-grid" },
      el("label", { class: "field" }, el("span", { class: "field-label", text: "机器人" }), selRobot),
      el("label", { class: "field" }, el("span", { class: "field-label", text: "后端" }), selBackend),
    ),
    el("label", { class: "field" },
      el("span", { class: "field-label", text: "环境服务 URL（须在 EVOAB_STUDIO_ROBOT_URLS 白名单内）" }),
      urlInput,
    ),
    el("div", { style: "display:flex;justify-content:flex-end;gap:8px;" }, probeBtn),
    statusBox,
  );
}

// ── Settings Views (#settings/models | benchmarks | overview) ───────────────

function renderSettings(tab) {
  StageUI.closeRun();
  $("inspector").hidden = true;
  const head = $("centerHeader");
  head.classList.remove("borderless");
  const titles = { models: "模型与提供商设置", benchmarks: "Docker 评测集管理", overview: "模型用量概览" };
  put($("centerTitleWrap"), el("span", { class: "ch-title", text: titles[tab] || "工作台设置" }));
  put($("centerHeaderRight"),
    el("button", { class: "chip-btn", type: "button", onclick: () => { location.hash = "#new"; }, text: "返回新运行" }),
  );

  const body = $("centerBody");
  if (tab === "models") {
    body.classList.add("flush");
    put(body, el("iframe", { class: "model-settings-frame", title: "模型设置", src: "/model-ui/" }));
    return;
  }
  body.classList.remove("flush");
  if (tab === "benchmarks") renderSettingsBenchmarks(body);
  else renderSettingsOverview(body);
}

function renderSettingsBenchmarks(body) {
  const CHECK_LABELS = {
    docker: "Docker", docker_access: "Docker 权限", gpu_containers: "GPU 容器",
    disk: "磁盘空间", agent_runtime: "Agent 运行时", model_presets: "模型预设", network: "下载源",
  };

  const checkCard = el("div", { class: "s-card" }, el("div", { class: "s-muted", text: "检查部署条件…" }));
  api("/api/system/check").then((r) => {
    if (!checkCard.isConnected) return;
    put(checkCard,
      el("div", { class: "s-card-title", text: r.ok ? "部署条件：全部满足" : "部署条件：存在待处理项" }),
      el("div", { class: "check-list" }, ...(r.checks || []).map((c) => el("div", { class: `check-row ${c.ok ? "ok" : "bad"}` },
        el("span", { class: "check-mark", text: c.ok ? "✓" : "✗" }),
        el("strong", { text: CHECK_LABELS[c.key] || c.key }),
        el("span", { class: "s-muted", text: c.detail }),
        c.fix ? el("div", { class: "check-fix", text: c.fix }) : null,
      ))),
    );
  }).catch((e) => put(checkCard, el("div", { class: "notice error", text: e.message })));

  const importCard = buildImageImportCard();
  const cardsHolder = el("div", { id: "settingsBenchCards", style: "display:flex;flex-direction:column;gap:12px;" });
  drawBenchmarkCards(cardsHolder);

  put(body, el("div", { class: "settings-page" },
    el("div", { class: "settings-head" },
      el("div", {}, el("h1", { text: "Docker 评测集管理" }), el("p", { text: "一键部署、离线导入镜像或卸载评测集容器；就绪后即可在「新运行」中选择场景。" })),
    ),
    checkCard,
    importCard,
    cardsHolder,
  ));
}

function buildImageImportCard() {
  const card = el("div", { class: "s-card" },
    el("div", { class: "s-card-title", text: "本地镜像导入" }),
    el("div", { class: "s-muted", text: "读取导入目录…" }),
  );
  async function load() {
    try {
      const imp = await api("/api/benchmarks/image-imports");
      if (!card.isConnected) return;
      const targets = S.benchmarks.filter((b) => b.deploy === "container").flatMap((b) =>
        (b.profiles || []).map((p) => ({ bench: b, profile: p })));
      const dirInput = el("input", {
        class: "field-input", type: "text", spellcheck: "false",
        value: imp.configured || "", placeholder: imp.default_directory,
      });
      const selTarget = el("select", { class: "field-input", disabled: !targets.length },
        ...(targets.length
          ? targets.map((t, i) => el("option", { value: i, text: t.profile.profile === "default" ? t.bench.title : `${t.bench.title} / ${t.profile.profile}` }))
          : [el("option", { value: "", text: "无可用 Docker 评测集" })]),
      );
      const selFile = el("select", { class: "field-input", disabled: !imp.files.length },
        el("option", { value: "", text: imp.files.length ? "选择镜像归档…" : "目录中暂无归档文件" }),
        ...imp.files.map((f) => el("option", { value: f.name, text: `${f.name} (${(f.size / 2 ** 30).toFixed(2)} GiB)` })),
      );
      const importBtn = el("button", {
        class: "chip-btn primary", type: "button", disabled: true,
        onclick: async () => {
          const picked = targets[Number(selTarget.value)];
          if (!picked || !selFile.value) return;
          const lic = picked.bench.container?.license;
          if (!confirm(`导入 ${selFile.value} 并校验 ${picked.bench.title}？${lic ? `\n需要接受 ${lic}。` : ""}`)) return;
          importBtn.disabled = true;
          try {
            const qs = new URLSearchParams({ image_archive: selFile.value });
            if (lic) qs.set("accept_license", lic);
            await api(`/api/benchmarks/${picked.bench.integration}/${picked.profile.profile}/setup?${qs}`, { method: "POST" });
            toast("已开始导入并校验，进度见下方评测集日志");
            S.benchmarks = await api("/api/benchmarks");
            renderSidebar();
            if (S.route.page === "settings" && S.route.arg === "benchmarks") renderSettings("benchmarks");
          } catch (err) {
            toast(`无法导入：${err.message}`, true);
            importBtn.disabled = false;
          }
        },
        text: "导入并验证",
      });
      selFile.onchange = () => { importBtn.disabled = !selFile.value || !targets.length; };

      const saveDir = async (val) => {
        try {
          const saved = await api("/api/settings", { method: "PUT", json: { image_import_dir: val } });
          S.config.settings = { ...(S.config.settings || {}), ...saved };
          toast(val ? "镜像目录已保存" : "已恢复默认目录");
          load();
        } catch (err) { toast(`保存失败：${err.message}`, true); }
      };

      put(card,
        el("div", { class: "s-card-title", text: "本地镜像导入" }),
        el("div", { class: "s-muted", text: `当前服务器目录：${imp.directory}（支持 .tar / .tar.gz / .tgz）` }),
        el("div", { style: "display:flex;gap:8px;align-items:center;" },
          el("div", { style: "flex:1;" }, dirInput),
          el("button", { class: "chip-btn", type: "button", onclick: () => saveDir(dirInput.value.trim()), text: "保存目录" }),
          imp.configured ? el("button", { class: "chip-btn", type: "button", onclick: () => saveDir(""), text: "恢复默认" }) : null,
        ),
        el("div", { class: "form-grid" },
          el("label", { class: "field" }, el("span", { class: "field-label", text: "目标评测集" }), selTarget),
          el("label", { class: "field" }, el("span", { class: "field-label", text: "镜像文件" }), selFile),
        ),
        el("div", { style: "display:flex;gap:8px;" },
          importBtn,
          el("button", { class: "chip-btn", type: "button", onclick: load, text: "刷新文件" }),
        ),
      );
    } catch (err) {
      put(card, el("div", { class: "s-card-title", text: "本地镜像导入" }), el("div", { class: "notice error", text: err.message }));
    }
  }
  load();
  return card;
}

function drawBenchmarkCards(holder) {
  const nodes = S.benchmarks.map((b) => el("article", { class: "s-card" },
    el("div", { class: "bench-card-head" },
      el("div", {},
        el("div", { class: "bench-title", text: b.title }),
        el("div", { class: "bench-specs" },
          b.simulator && b.simulator !== "—" ? el("span", { text: `仿真器：${b.simulator}` }) : null,
          b.embodiment && b.embodiment !== "—" ? el("span", { text: `本体：${b.embodiment}` }) : null,
        ),
      ),
      b.setup === "custom" ? el("span", { class: "pill", text: "自定义" }) : null,
    ),
    ...(b.profiles || []).map((p) => {
      const status = p.status === "ready" && !p.launchable ? "setup_failed" : p.status;
      const dockerMissing = b.deploy === "container" && !b.container?.docker;
      return el("div", { style: "display:flex;flex-direction:column;gap:8px;" },
        el("div", { class: "profile-row" },
          el("strong", { text: p.profile === "default" ? "运行环境" : `环境 · ${p.profile}` }),
          el("span", { class: `pill ${status}`, text: BENCH_STATUS[status] || status }),
          status === "ready" ? el("button", {
            class: "text-link", type: "button",
            onclick: () => openTaskCatalogModal(b, p),
            text: `${p.task_count} 个场景`,
          }) : null,
          p.image ? el("span", { class: "s-muted", style: "font-family:var(--font-mono);font-size:11.5px;", text: p.image }) : null,
          el("span", { class: "acts" },
            status === "ready"
              ? el("button", { class: "chip-btn", type: "button", disabled: true, text: "已部署" })
              : el("button", {
                  class: "chip-btn primary", type: "button",
                  disabled: dockerMissing || status === "preparing",
                  onclick: async (e) => {
                    const btn = e.currentTarget;
                    const lic = b.container?.license;
                    if (!confirm(`部署 ${b.title}？${lic ? `\n需要接受 ${lic}。` : ""}`)) return;
                    btn.disabled = true;
                    try {
                      const qs = lic ? `?accept_license=${encodeURIComponent(lic)}` : "";
                      await api(`/api/benchmarks/${b.integration}/${p.profile}/setup${qs}`, { method: "POST" });
                      toast(`已开始部署 ${b.title}`);
                      S.benchmarks = await api("/api/benchmarks");
                      if (holder.isConnected) drawBenchmarkCards(holder);
                      renderSidebar();
                    } catch (err) { toast(`无法部署：${err.message}`, true); btn.disabled = false; }
                  },
                  text: status === "preparing" ? "部署中…" : "部署 (Docker)",
                }),
            b.deploy === "container" ? el("button", {
              class: "chip-btn", type: "button",
              disabled: !p.installed || dockerMissing || status === "preparing",
              onclick: async (e) => {
                const btn = e.currentTarget;
                if (!confirm(`卸载 ${b.title} 的 Docker 运行镜像？\n已有运行记录、轨迹和导入归档都会保留。`)) return;
                btn.disabled = true;
                try {
                  await api(`/api/benchmarks/${b.integration}/${p.profile}/setup`, { method: "DELETE" });
                  toast(`已卸载 ${b.title}`);
                  S.benchmarks = await api("/api/benchmarks");
                  S.tasksCache.delete(`${b.integration}/${p.profile}`);
                  if (holder.isConnected) drawBenchmarkCards(holder);
                  renderSidebar();
                } catch (err) { toast(`卸载失败：${err.message}`, true); btn.disabled = false; }
              },
              text: "卸载",
            }) : null,
          ),
        ),
        p.setup_log && (status === "preparing" || status === "setup_failed" || p.last_setup_failed)
          ? el("pre", { class: "tp-code", text: p.setup_log })
          : null,
      );
    }),
  ));
  put(holder, ...nodes);
}

function openTaskCatalogModal(bench, profileObj) {
  openModal({
    title: `${bench.title} · 场景清单（${profileObj.task_count}）`,
    render: async (body, _tabs, close) => {
      put(body, el("div", { class: "s-muted", text: "加载场景列表…" }));
      let tasks;
      try {
        tasks = await ensureTasks(bench.integration, profileObj.profile);
      } catch (err) {
        put(body, el("div", { class: "notice error", text: err.message }));
        return;
      }
      let q = "";
      const list = el("div", { style: "display:flex;flex-direction:column;gap:6px;" });
      const render = () => {
        const ql = q.trim().toLowerCase();
        const rows = tasks.filter((t) => !ql || t.task.toLowerCase().includes(ql) || (t.instruction || "").toLowerCase().includes(ql));
        put(list, ...rows.slice(0, 150).map((t) => el("div", { class: "modal-item" },
          el("div", { class: "modal-item-head" },
            el("strong", { text: taskShortName(t.task) }),
            el("div", { style: "display:flex;gap:6px;align-items:center;" },
              t.suite ? el("span", { class: "pill", text: t.suite }) : null,
              t.demo_url ? el("button", { class: "tp-action-btn", type: "button", onclick: () => openDemoModal(t), text: "专家演示" }) : null,
              profileObj.launchable ? el("button", {
                class: "tp-action-btn", type: "button",
                onclick: () => {
                  S.draft.mode = "benchmark";
                  S.draft.integration = bench.integration;
                  S.draft.profile = profileObj.profile;
                  S.draft.taskId = t.task;
                  close();
                  location.hash = "#new";
                },
                text: "在此场景发起",
              }) : null,
            ),
          ),
          t.instruction ? el("div", { class: "s-muted", text: t.instruction }) : null,
        )));
      };
      put(body,
        el("input", { class: "field-input", type: "search", placeholder: "搜索场景或任务说明…", oninput: (e) => { q = e.target.value; render(); } }),
        list,
      );
      render();
    },
  });
}

async function renderSettingsOverview(body) {
  const page = el("div", { class: "settings-page" }, el("div", { class: "s-muted", text: "读取用量统计…" }));
  put(body, page);
  let u;
  try { u = await api("/api/usage"); } catch (err) {
    put(page, el("div", { class: "notice error", text: err.message }));
    return;
  }

  const kpis = [
    ["近 30 天词元", fmtTokens(u.total_tokens_30d || 0)],
    ["请求次数", fmtInt(u.requests_30d || 0)],
    ["失败请求", fmtInt(u.failed_requests_30d || 0)],
    ["缓存命中率", `${Math.round((u.cache_read_rate_30d || 0) * 100)}%`],
    ["活跃天数", fmtInt(u.active_days_30d || 0)],
  ];

  const end = new Date();
  const dates = Array.from({ length: 30 }, (_, i) => new Date(end.getTime() - (29 - i) * 86400000).toISOString().slice(0, 10));
  const byDate = new Map((u.days || []).map((d) => [d.date, d]));
  const peak = Math.max(1, ...dates.map((d) => byDate.get(d)?.total_tokens || 0));
  const bars = dates.map((d) => {
    const day = byDate.get(d);
    const cached = day?.cache_read_tokens || 0;
    const miss = Math.max(0, (day?.input_tokens || 0) - cached);
    const out = day?.output_tokens || 0;
    return el("div", { class: "day-col", title: `${d} · ${fmtTokens(day?.total_tokens || 0)} tokens · ${day?.requests || 0} 请求` },
      miss > 0 ? el("i", { class: "miss", style: `height:${(100 * miss) / peak}%` }) : null,
      cached > 0 ? el("i", { class: "cached", style: `height:${(100 * cached) / peak}%` }) : null,
      out > 0 ? el("i", { class: "out", style: `height:${(100 * out) / peak}%` }) : null,
    );
  });

  const makeTable = (title, cols, rows, nameCols) => el("div", { class: "s-card" },
    el("div", { class: "s-card-title", text: title }),
    rows.length
      ? el("table", { class: "data-table" },
          el("thead", {}, el("tr", {}, ...cols.map((c, i) => el("th", { class: i >= nameCols ? "num" : "", text: c })))),
          el("tbody", {}, ...rows.map((r) => el("tr", {}, ...r.map((v, i) => el("td", { class: i >= nameCols ? "num" : "", text: String(v) }))))),
        )
      : el("div", { class: "s-muted", text: "暂无记录。" }),
  );

  put(page,
    el("div", { class: "settings-head" }, el("div", {}, el("h1", { text: "模型用量概览" }), el("p", { text: "近 30 天提供商调用与全部评测运行 Token 统计。" }))),
    el("div", { class: "usage-kpis" }, ...kpis.map(([lbl, val]) => el("div", { class: "kpi-card" },
      el("span", { class: "kpi-val", text: val }), el("span", { class: "kpi-lbl", text: lbl })))),
    el("div", { class: "s-card" },
      el("div", { class: "s-card-title", text: "近 30 天每日词元趋势" }),
      el("div", { class: "day-columns" }, ...bars),
      el("div", { class: "usage-legend" }, el("span", { class: "miss", text: "未缓存输入" }), el("span", { class: "cached", text: "缓存命中" }), el("span", { class: "out", text: "输出" })),
    ),
    makeTable("提供商与模型调用（近 30 天）", ["提供商", "模型", "请求", "输入", "缓存", "输出", "失败"],
      (u.providers_30d || []).map((r) => [r.provider, r.model, fmtInt(r.requests), fmtTokens(r.input_tokens), fmtTokens(r.cache_read_tokens), fmtTokens(r.output_tokens), fmtInt(r.failed_requests)]), 2),
    makeTable("按模型汇总运行", ["模型", "运行数", "成功", "请求", "输入", "输出"],
      (S.totals?.by_model || []).map((r) => [r.key, fmtInt(r.runs), fmtInt(r.success), fmtInt(r.requests), fmtTokens(r.input_tokens), fmtTokens(r.output_tokens)]), 1),
  );
}

// ── Routing & Boot ──────────────────────────────────────────────────────────

function parseHash() {
  const full = location.hash.slice(1) || "new";
  const [raw, qs = ""] = full.split("?");
  const params = new URLSearchParams(qs);
  const tab = params.get("tab");
  if (tab === "details") Stage.detailsOpen = true;
  else if (tab === "steps") Stage.detailsOpen = false;
  const [head, ...rest] = raw.split("/");
  if (head === "run" || head === "launch") {
    return { page: "run", arg: head === "launch" ? raw : rest.join("/") };
  }
  if (head === "settings") {
    return { page: "settings", arg: rest[0] || "overview" };
  }
  if (head === "benchmarks") return { page: "settings", arg: "benchmarks" };
  return { page: "new", arg: "" };
}

async function route() {
  const prev = S.route;
  S.route = parseHash();
  const routeChanged = prev.page !== S.route.page || prev.arg !== S.route.arg;
  if (routeChanged) {
    closePopover();
    const mr = $("modalRoot");
    if (mr && !mr.hidden) {
      mr.hidden = true;
      put(mr);
    }
  }
  const leavingModels = prev.page === "settings" && prev.arg === "models"
    && !(S.route.page === "settings" && S.route.arg === "models");
  if (leavingModels) {
    S.models = await api("/api/models").catch(() => S.models);
  }
  renderSidebar();
  if (S.route.page === "new") {
    await renderNewRun();
  } else if (S.route.page === "settings") {
    renderSettings(S.route.arg);
  } else if (S.route.page === "run") {
    const run = findRun(S.route.arg);
    if (!run) {
      StageUI.closeRun();
      $("inspector").hidden = true;
      put($("centerTitleWrap"), el("span", { class: "ch-title", text: "找不到运行记录" }));
      put($("centerHeaderRight"));
      put($("centerBody"), el("div", { class: "new-run-wrap" },
        el("div", { class: "notice error", text: `未找到运行记录「${S.route.arg}」` }),
        el("button", { class: "chip-btn", style: "margin-top:12px;", type: "button", onclick: () => { location.hash = "#new"; }, text: "返回新运行" }),
      ));
    } else {
      StageUI.openRun(run);
    }
  }
}

function prefillFromRun(run) {
  if (run.integration === "robot_sim") {
    const p = S.config?.robot_sims?.find((row) => row.id === run.profile);
    const t = p?.tasks?.find((task) => task.id === run.task);
    if (!t) { toast("此机器人配置或任务已不可用，请重新选择场景", true); return; }
    S.draft.mode = "robot";
    S.draft.robot = robotSimSelection(p, t);
  } else {
    S.draft.mode = "benchmark";
  }
  S.draft.integration = run.integration;
  S.draft.profile = run.profile || "default";
  S.draft.taskId = run.task || null;
  S.draft.seed = run.seed ?? null;
  S.draft.agentOptions = {};
  S.draft.method = run.method_id || "agent";
  S.draft.visibleTools = Array.isArray(run.visible_tools) && run.visible_tools.length ? [...run.visible_tools] : null;
  S.draft.chunkRepresentation = extractChunkRepresentationParam(run.params);
  if (run.model) S.draft.model = run.model;
  if (run.reasoning_effort) S.draft.effort = run.reasoning_effort;
  S.draft.instruction = run.instruction || "";
  location.hash = "#new";
}

function bindShellEvents() {
  $("btnToggleSidebar").innerHTML = ICONS.sidebar;
  $("btnOpenSidebar").innerHTML = ICONS.sidebar;
  $("btnNewRun").querySelector(".btn-ico").innerHTML = ICONS.plus;
  $("btnFilterKey").querySelector(".chip-ico").innerHTML = ICONS.filter;
  $("btnToggleDetails").querySelector(".chip-chev").innerHTML = ICONS.chevDown;
  $("btnToLatest").innerHTML = ICONS.arrowDown;
  $("lightboxClose").innerHTML = ICONS.close;
  for (const elIcon of document.querySelectorAll(".nav-ico[data-icon]")) {
    elIcon.innerHTML = ICONS[elIcon.dataset.icon] || "";
  }

  $("btnToggleSidebar").onclick = () => { S.sidebarCollapsed = true; renderSidebar(); };
  $("btnOpenSidebar").onclick = () => { S.sidebarCollapsed = false; renderSidebar(); };
  $("btnNewRun").onclick = () => { location.hash = "#new"; };
  $("sidebarSearch").oninput = (e) => { S.sidebarQuery = e.target.value; renderSidebar(); };
  for (const btn of document.querySelectorAll(".sb-filter-btn")) {
    btn.onclick = () => {
      S.sidebarFilter = btn.dataset.filter || "active";
      renderSidebar();
    };
  }

  $("btnToggleDetails").onclick = () => { Stage.detailsOpen = !Stage.detailsOpen; StageUI.renderInspector(); };
  $("btnFilterKey").onclick = () => { Stage.filterKey = !Stage.filterKey; StageUI.renderInspector(); };
  $("btnToLatest").onclick = () => {
    const body = $("inspectorBody");
    if (body) body.scrollTo({ top: body.scrollHeight, behavior: "smooth" });
  };
  $("inspectorBody").addEventListener("scroll", () => {
    const body = $("inspectorBody");
    const btn = $("btnToLatest");
    if (!body || !btn) return;
    const fromBottom = body.scrollHeight - body.scrollTop - body.clientHeight;
    btn.hidden = fromBottom < 140;
  });

  $("lightboxClose").onclick = closeLightbox;
  $("lightbox").onclick = (e) => { if (e.target === $("lightbox")) closeLightbox(); };
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeLightbox();
      closePopover();
      const mr = $("modalRoot");
      if (mr && !mr.hidden) { mr.hidden = true; put(mr); }
    }
  });
}

window.App = { refreshRuns, prefillFromRun, archiveRun, openDeleteRunModal };

window.addEventListener("DOMContentLoaded", async () => {
  bindShellEvents();
  try {
    await loadWorkspace();
  } catch (err) {
    put($("centerBody"), el("div", { class: "new-run-wrap" },
      el("div", { class: "notice error", text: `无法连接 EvoAB Studio 服务：${err.message}` })));
    return;
  }
  window.addEventListener("hashchange", route);
  await route();

  S.pollTimer = setInterval(async () => {
    if (document.hidden) return;
    if (S.route.page === "settings" && S.route.arg === "benchmarks") {
      try {
        S.benchmarks = await api("/api/benchmarks");
        const h = $("settingsBenchCards");
        if (h) drawBenchmarkCards(h);
        renderSidebar();
      } catch { /* ignore */ }
    } else {
      await refreshRuns();
    }
  }, 5000);
}, { once: true });
