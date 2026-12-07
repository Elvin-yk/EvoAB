// EvoAB Studio v2 — Semantic step timeline projection & deep inspection modals.
"use strict";

(function () {
  const OBSERVE_TOOLS = new Set([
    "capture_scene", "view_env_state", "get_robot_status", "locate",
    "tool_status",
  ]);
  const ACT_TOOLS = new Set([
    "move", "move_chunk", "check_move_feasibility", "grasp", "release", "hold",
    "actor_act", "wait_for_tool", "cancel_tool",
  ]);
  const PROMPT_SECTION_CN = {
    benchmark: "1. Benchmark 提示词",
    embodiment: "2. 本体提示词",
    sensors: "3. 传感器提示词",
    tools: "4. 已启用工具说明",
  };
  const CHUNK_REP_CN = {
    abs_eef: "末端绝对位姿 (abs_eef)",
    delta_eef: "末端增量 (delta_eef)",
    joint_abs: "绝对关节角 (joint_abs)",
  };

  function nearestAgentImages(trace, targetTime) {
    const frames = trace.frames || [];
    if (!frames.length) return [];
    let best = frames[0];
    for (const f of frames) {
      if (targetTime != null && f.t <= targetTime + 0.5) best = f;
      else if (targetTime != null) break;
    }
    return best?.cameras ? Object.values(best.cameras) : [];
  }

  function formatVec(values, digits = 3) {
    if (!Array.isArray(values) || !values.length) return "—";
    return `[${values.map((v) => (typeof v === "number" ? v.toFixed(digits) : String(v))).join(", ")}]`;
  }

  function codePathFromArgs(args) {
    const raw = typeof args?.path === "string" && args.path.trim() ? args.path.trim() : "main.py";
    return raw.replace(/^\/+/, "");
  }

  function writeCodePreview(args) {
    const mode = args?.mode || "write";
    if (mode === "edit" && (args?.old_text != null || args?.new_text != null || args?.code != null)) {
      const oldLines = String(args.old_text || "").split("\n").map((l) => `- ${l}`);
      const newLines = String(args.new_text ?? args.code ?? "").split("\n").map((l) => `+ ${l}`);
      return [...oldLines, ...newLines].join("\n").trim() || null;
    }
    const text = String(args?.code ?? args?.new_text ?? "").trim();
    return text || null;
  }

  function toolSummaryLine(call) {
    const args = call.arguments && typeof call.arguments === "object" ? call.arguments : {};
    const name = call.name || "tool";
    if (name === "locate") {
      const target = args.query || args.target || args.object || args.label || "";
      return target ? `locate · 定位「${target}」` : "locate · 定位目标物体";
    }
    if (name === "capture_scene") return "capture_scene · 采集多视角画面与本体状态";
    if (name === "view_env_state") return "view_env_state · 读取环境与关节状态";
    if (name === "get_robot_status") return "get_robot_status · 读取机械臂实时状态";
    if (name === "wait_for_tool") return "wait_for_tool · 等待后台机器人动作完成";
    if (name === "tool_status") return "tool_status · 查询后台动作进度";
    if (name === "cancel_tool") return "cancel_tool · 取消后台机器人动作";
    if (name === "move") {
      const pos = args.position || args.target_position || args.pos;
      const g = args.gripper != null ? ` · 夹爪 ${args.gripper}` : "";
      if (Array.isArray(pos)) return `move · 移至 ${formatVec(pos, 3)}${g}`;
      return `move · 机械臂移动${g}`;
    }
    if (name === "move_chunk") {
      const rows = Array.isArray(args.actions) ? args.actions.length : (call.robot?.executed_rows ?? null);
      const rep = call.robot?.representation;
      const parts = [rows != null ? `${rows} 步动作块` : "动作块"];
      if (rep) parts.push(rep);
      return `move_chunk · ${parts.join(" · ")}`;
    }
    if (name === "check_move_feasibility") return "check_move_feasibility · 校验运动学可行性";
    if (name === "grasp") return "grasp · 闭合夹爪抓取";
    if (name === "release") return "release · 张开夹爪释放";
    if (name === "hold") return `hold · 保持当前位姿${args.steps ? ` (${args.steps} 步)` : ""}`;
    if (name === "actor_act") {
      const rawSub = args.instruction ?? args.subgoal ?? args.goal ?? "";
      const sub = String(rawSub).trim();
      return sub ? `actor_act · ${sub.slice(0, 44)}` : "actor_act · 执行底层动作策略";
    }
    if (name === "write_code") {
      const modeLabel = ({ write: "写入", append: "追加至", edit: "局部修改" })[args.mode || "write"] || "编辑";
      return `write_code · ${modeLabel} ${codePathFromArgs(args)}`;
    }
    if (name === "run_code") {
      const target = args.entry
        ? `${args.entry}()`
        : (args.path ? codePathFromArgs(args) : (args.code ? "内联片段" : "main.py"));
      const n = (call.nested || []).length;
      return n ? `run_code · 运行 ${target} · 含 ${n} 次机器人调用` : `run_code · 运行 ${target}`;
    }
    if (name === "finish") {
      const status = args.status || (args.success === false ? "failed" : "success");
      return `finish(${status}) · 提交任务结果`;
    }
    return name;
  }

  function buildRobotFacts(robot) {
    if (!robot) return [];
    const facts = [];
    if (robot.representation) {
      facts.push({ k: "动作表示", v: CHUNK_REP_CN[robot.representation] || String(robot.representation) });
    }
    if (robot.executed_rows != null && robot.requested_rows != null) {
      facts.push({
        k: "动作块",
        v: `${robot.executed_rows}/${robot.requested_rows} 步`,
        tone: robot.executed_rows < robot.requested_rows ? "warn" : "ok",
      });
    } else if (robot.steps_executed != null) {
      facts.push({ k: "执行步数", v: `${robot.steps_executed} 步` });
    }
    if (robot.native_steps != null) facts.push({ k: "累计步数", v: `${robot.native_steps}` });
    if (robot.safety_clamped) facts.push({ k: "安全限幅", v: "触发步长限制", tone: "warn" });
    if (robot.pose_reached != null) {
      facts.push({ k: "到达目标", v: robot.pose_reached ? "是" : "否", tone: robot.pose_reached ? "ok" : "warn" });
    }
    if (robot.stop_reason) facts.push({ k: "停止原因", v: String(robot.stop_reason) });
    if (robot.error) facts.push({ k: "错误", v: String(robot.error).slice(0, 80), tone: "err" });
    return facts;
  }

  function buildRobotKV(call) {
    const kv = [];
    const args = call.arguments && typeof call.arguments === "object" ? call.arguments : {};
    const robot = call.robot || {};
    if (call.name === "move_chunk") {
      if (args.note) kv.push(["动作意图", String(args.note)]);
      if (Array.isArray(args.actions)) kv.push(["规划步数", `${args.actions.length} 步`]);
    }
    if (call.name === "write_code") {
      kv.push(["工作区文件", `scratch/${codePathFromArgs(args)}`]);
      const modeLabel = ({ write: "覆盖写入 (write)", append: "增量追加 (append)", edit: "局部替换 (edit)" })[args.mode || "write"] || String(args.mode || "write");
      kv.push(["修改方式", modeLabel]);
    }
    if (call.name === "run_code") {
      const target = args.entry
        ? `${codePathFromArgs(args)} :: ${args.entry}()`
        : (args.path ? `scratch/${codePathFromArgs(args)}` : (args.code ? "内联代码片段" : "scratch/main.py"));
      kv.push(["执行目标", target]);
      kv.push(["会话状态", args.reset ? "已重置命名空间" : "持续保留变量与连接"]);
    }
    if (args.query || args.target || args.object) kv.push(["目标对象", String(args.query || args.target || args.object)]);
    if (Array.isArray(args.position || args.target_position)) {
      kv.push(["目标位姿", formatVec(args.position || args.target_position, 3)]);
    }
    for (const [armName, fb] of Object.entries(robot.arm_feedback || {})) {
      if (fb?.position_error_m != null) {
        kv.push([armName === "default" ? "位置误差" : `${armName} 误差`, `${(fb.position_error_m * 1000).toFixed(1)} mm`]);
      }
      if (fb?.actual_position) {
        kv.push([armName === "default" ? "实测位置" : `${armName} 实测`, formatVec(fb.actual_position, 3)]);
      }
    }
    for (const [armName, arm] of Object.entries(robot.arms || {})) {
      if (arm?.position && !kv.some(([k]) => k.includes("实测"))) {
        kv.push([armName === "default" ? "末端位置" : `${armName} 末端`,
          `${formatVec(arm.position, 3)}${arm.gripper != null ? ` · 夹爪 ${Number(arm.gripper).toFixed(2)}` : ""}`]);
      }
    }
    if (call.queue_wait_s != null && call.queue_wait_s > 0.01) {
      kv.push(["排队等待", secsShort(call.queue_wait_s)]);
    }
    if (!kv.length && Object.keys(args).length && args.code == null && args.actions == null) {
      const compact = Object.entries(args).slice(0, 4).map(([k, v]) =>
        [k, typeof v === "string" ? (v.length > 100 ? `${v.slice(0, 99)}…` : v) : JSON.stringify(v)]);
      kv.push(...compact);
    }
    return kv;
  }

  function clockOffsetFor(trace) {
    if (!trace || typeof trace.server_now !== "number") return 0;
    if (typeof trace._clockOffset !== "number") {
      trace._clockOffset = Date.now() / 1000 - trace.server_now;
    }
    return trace._clockOffset;
  }

  function liveElapsedSec(sinceEpoch, clockOffset = 0) {
    if (sinceEpoch == null || !isFinite(sinceEpoch)) return null;
    return Math.max(0, Math.round((Date.now() / 1000 - clockOffset) - Number(sinceEpoch)));
  }

  function formatLiveTimer(sinceEpoch, prefix, clockOffset = 0) {
    const sec = liveElapsedSec(sinceEpoch, clockOffset);
    if (sec == null) return "";
    return `${prefix || ""}${fmtDuration(sec)}`;
  }

  function tickLiveTimers(root, trace) {
    if (!root) return;
    const offset = clockOffsetFor(trace);
    root.querySelectorAll("[data-live-since]").forEach((node) => {
      const since = Number(node.getAttribute("data-live-since"));
      const prefix = node.getAttribute("data-live-prefix") || "";
      if (isFinite(since)) node.textContent = formatLiveTimer(since, prefix, offset);
    });
  }

  function makeLiveTimerNode(sinceEpoch, prefix = "已等待 ", clockOffset = 0) {
    if (sinceEpoch == null || !isFinite(sinceEpoch)) return null;
    return el("span", {
      class: "tl-live-timer",
      "data-live-since": String(sinceEpoch),
      "data-live-prefix": prefix,
      text: formatLiveTimer(sinceEpoch, prefix, clockOffset),
    });
  }

  function formatArmPoseSummary(arms) {
    if (!arms || typeof arms !== "object") return null;
    const parts = [];
    for (const [name, arm] of Object.entries(arms)) {
      if (!arm || !Array.isArray(arm.position)) continue;
      const prefix = Object.keys(arms).length > 1 ? `${name}: ` : "";
      const grip = arm.gripper != null ? ` · 夹爪 ${Number(arm.gripper).toFixed(2)}` : "";
      parts.push(`${prefix}${formatVec(arm.position, 3)}${grip}`);
    }
    return parts.join("；") || null;
  }

  function stageById(trace, id) {
    return (trace?.stages || []).find((s) => s.id === id) || null;
  }

  function describeLiveActivity(run, trace) {
    if (!run || !isLive(run)) return null;
    if (run.verifying) {
      return {
        short: "VLM 视觉验证中",
        headline: "VLM 视觉验证中：正在审阅采样画面与执行记录",
        detail: "运行已结束并封存轨迹，共用 VLM 验证器正在逐批审阅多视角画面并生成判定结论。",
        since: null,
      };
    }
    const isRobotRun = Boolean(run && (run.integration === "robot_sim" || run.robot));
    if (!run.id) {
      return {
        short: isRobotRun ? (run.robot ? "连接机器人" : "启动仿真环境") : "拉起容器与进程",
        headline: isRobotRun
          ? (run.robot ? `启动中：正在连接 ${runTarget(run)}` : `启动中：正在启动 ${runTarget(run)}`)
          : `启动中：正在拉起 ${runTarget(run)} 仿真容器与运行进程`,
        detail: isRobotRun
          ? (run.robot ? "正在连接机器人服务并初始化运行记录。" : "正在初始化运行目录并启动仿真环境，右侧实时同步启动日志。")
          : "正在初始化运行目录并启动环境容器，右侧实时同步启动日志。",
        since: run.started_at,
        prefix: "已耗时 ",
      };
    }
    const deploy = stageById(trace, "deploy");
    const prompt = stageById(trace, "prompt");
    const observe = stageById(trace, "observe");
    if (deploy?.status === "running") {
      const img = deploy.detail?.image;
      return {
        short: isRobotRun ? "启动仿真环境" : "启动仿真容器",
        headline: isRobotRun ? `启动中：正在启动 ${runTarget(run)}` : `启动中：正在拉起 ${runTarget(run)} 仿真容器`,
        detail: img ? `Docker 镜像 ${img} 启动中，等待环境服务就绪。` : "正在启动环境服务并校验场景。",
        since: deploy.at || run.started_at,
        prefix: "已耗时 ",
      };
    }
    if (prompt?.status === "running") {
      return {
        short: "准备指令与工具",
        headline: "初始化中：正在准备任务指令与控制工具",
        detail: "正在组装系统提示词，并绑定当前已启用的控制工具。",
        since: deploy?.end || run.started_at,
        prefix: "已耗时 ",
      };
    }
    if (observe?.status === "running") {
      return {
        short: "采集 Step 0 初始观测",
        headline: `初始化中：正在采集 ${runTarget(run)} Step 0 初始观测`,
        detail: "提示词与工具已就绪，正在采集 Step 0 多视角相机画面与机械臂初始位姿。",
        since: prompt?.at || deploy?.end || run.started_at,
        prefix: "已耗时 ",
      };
    }

    const rounds = trace?.rounds || [];
    const liveRound = rounds.find((r) => r.complete === false);
    const doneRounds = rounds.filter((r) => r.complete !== false).length;
    if (liveRound) {
      const n = liveRound.index + 1;
      const model = liveRound.model || trace?.model || run.model || "模型";
      const callsById = new Map((trace?.calls || []).map((c) => [c.call_id, c]));
      if (liveRound.phase === "executing_tools") {
        const roundCalls = (liveRound.calls || []).map((id) => callsById.get(id)).filter(Boolean);
        const activeCall = roundCalls.find((c) => c.status === "running")
          || roundCalls.find((c) => c.status === "queued")
          || roundCalls.find((c) => c.status === "pending")
          || roundCalls[roundCalls.length - 1];
        const doneCount = roundCalls.filter((c) => c.status === "completed" || c.status === "failed").length;
        return {
          short: activeCall ? `第 ${n} 轮 · 执行 ${activeCall.name}` : `第 ${n} 轮 · 执行工具`,
          headline: activeCall
            ? `运行中：第 ${n} 轮 · 正在执行 ${toolSummaryLine(activeCall)}`
            : `运行中：第 ${n} 轮 · 正在执行工具调用`,
          detail: roundCalls.length > 1
            ? `本轮共 ${roundCalls.length} 个工具调用，已完成 ${doneCount} 个。`
            : "工具正在与仿真环境交互，结果将实时回传给模型。",
          since: activeCall?.started_at || liveRound.tools_started_at || liveRound.started_at,
          prefix: "执行中 ",
        };
      }
      if (liveRound.phase === "compacting") {
        return {
          short: `第 ${n} 轮 · 压缩上下文`,
          headline: `运行中：第 ${n} 轮 · 正在压缩过长对话上下文`,
          detail: "对话历史接近上下文窗口上限，正在自动生成交接摘要。",
          since: liveRound.started_at,
          prefix: "已耗时 ",
        };
      }
      if (liveRound.retry?.state === "waiting") {
        const r = liveRound.retry;
        return {
          short: `第 ${n} 轮 · 重试 ${r.attempt || ""}${r.max_attempts ? `/${r.max_attempts}` : ""}`,
          headline: `运行中：第 ${n} 轮 · 接口重试等待中（${r.error_kind || "transient"}）`,
          detail: `模型接口出现瞬态错误，正在自动退避重试（第 ${r.attempt || 1}${r.max_attempts ? `/${r.max_attempts}` : ""} 次）。`,
          since: liveRound.model_started_at || liveRound.started_at,
          prefix: "已等待 ",
        };
      }
      if (liveRound.phase === "streaming_reasoning" && liveRound.streaming_reasoning_chars > 0) {
        return {
          short: `第 ${n} 轮 · 思考中 (${fmtChars(liveRound.streaming_reasoning_chars)})`,
          headline: `运行中：第 ${n} 轮 · ${model} 正在思考（已生成 ${fmtChars(liveRound.streaming_reasoning_chars)}）`,
          detail: "模型正在流式输出内部推理，右侧可实时查看最新思考进展。",
          since: liveRound.model_started_at || liveRound.started_at,
          prefix: "已思考 ",
        };
      }
      if (liveRound.phase === "streaming" && liveRound.streaming_content_chars > 0) {
        return {
          short: `第 ${n} 轮 · 输出中 (${fmtChars(liveRound.streaming_content_chars)})`,
          headline: `运行中：第 ${n} 轮 · ${model} 正在流式输出回复`,
          detail: "右侧执行记录正在实时同步模型回复内容。",
          since: liveRound.model_started_at || liveRound.started_at,
          prefix: "已耗时 ",
        };
      }
      return {
        short: `第 ${n} 轮 · 等待模型响应`,
        headline: `运行中：第 ${n} 轮 · 正在等待 ${model} 响应`,
        detail: n === 1
          ? "已将三层系统提示词、用户任务指令、工具清单与初始观测发给模型，等待首字返回。"
          : `已完成前 ${doneRounds} 轮调用，正在等待第 ${n} 轮模型决策。`,
        since: liveRound.model_started_at || liveRound.started_at,
        prefix: "已等待 ",
      };
    }
    return {
      short: doneRounds ? `已完成 ${doneRounds} 轮 · 准备下一轮` : "正在启动第 1 轮模型请求",
      headline: doneRounds
        ? `运行中：已完成 ${doneRounds} 轮模型调用，正在准备第 ${doneRounds + 1} 轮请求`
        : "运行中：提示词、工具与初始观测已就绪，正在发起第 1 轮模型请求",
      detail: "页面每秒级自动同步最新画面、模型思考与工具调用状态。",
      since: observe?.at || prompt?.at || trace?.t0 || run.started_at,
      prefix: "已耗时 ",
    };
  }

  function buildStartupTimelineItems(run, trace, isActuallyLive, completedCount, clockOffset, { toolsActive = false } = {}) {
    const items = [];
    const deploy = stageById(trace, "deploy");
    const prompt = stageById(trace, "prompt");
    const observe = stageById(trace, "observe");
    const depDetail = deploy?.detail || {};
    const exp = depDetail.expected || {};

    // 1. Environment container / service startup
    const deployRunning = deploy?.status === "running" && isActuallyLive;
    const deployFailed = deploy?.status === "failed";
    const deployInterrupted = deploy?.status === "interrupted";
    const deployDur = (deploy?.at != null && deploy?.end != null && deploy.end >= deploy.at)
      ? secsShort(deploy.end - deploy.at)
      : null;
    const deployKV = [];
    if (depDetail.image) deployKV.push(["容器镜像", depDetail.image]);
    if (depDetail.container) deployKV.push(["容器实例", depDetail.container]);
    if (depDetail.url) deployKV.push(["服务地址", depDetail.url]);
    if (exp["metadata.suite"] || exp["metadata.task_id"]) {
      deployKV.push(["加载场景", [exp["metadata.suite"], exp["metadata.task_id"]].filter(Boolean).join(" / ")]);
    }
    if (exp["metadata.seed"] != null) {
      deployKV.push(["随机种子", `seed ${exp["metadata.seed"]}${exp["metadata.init_state_index"] != null ? ` · init #${exp["metadata.init_state_index"]}` : ""}`]);
    }
    if (deployDur) deployKV.push(["启动耗时", deployDur]);
    if (depDetail.error) deployKV.push(["错误信息", depDetail.error]);

    const isRobotRun = Boolean(run && (run.integration === "robot_sim" || run.robot));
    const deployActions = [];
    if (depDetail.has_service_log) {
      deployActions.push({ label: depDetail.image ? "查看容器日志 (service.log)" : "查看仿真日志 (service.log)", onClick: () => openFileModal(run, "service.log") });
    }
    if (run.launch_id && window.StageUI?.openLaunchLogModal) {
      deployActions.push({ label: "查看启动日志", onClick: () => window.StageUI.openLaunchLogModal(run) });
    }
    const envTargetText = isRobotRun ? runTarget(run) : `${runTarget(run)} 仿真容器`;
    const deployTitle = deployRunning
      ? `正在启动 ${envTargetText}`
      : deployFailed
        ? `${envTargetText} 启动失败`
        : deployInterrupted
          ? `${envTargetText} 启动已中断`
          : depDetail.image
            ? `启动 ${runTarget(run)} 仿真容器`
            : (run.integration === "robot_sim" ? `启动 ${runTarget(run)}` : `连接 ${runTarget(run)} 环境服务`);

    items.push({
      id: "s-deploy",
      timeSep: trace.t0 ? fmtHourMin(trace.t0) : null,
      kind: "step",
      work: false,
      live: deployRunning,
      autoExpand: deployRunning || deployFailed || deployInterrupted,
      icon: deployRunning ? "spinner" : (deployFailed || deployInterrupted) ? "bolt" : "terminal",
      gutterTone: deployFailed ? "red" : deployInterrupted ? "amber" : deployRunning ? "accent" : "green",
      timeAt: deploy?.at ?? trace.t0,
      summary: deployTitle,
      meta: !deployRunning ? deployDur : null,
      liveSince: deployRunning ? (deploy?.at ?? trace.t0) : null,
      livePrefix: "已耗时 ",
      badge: deployRunning
        ? { text: "启动中", tone: "accent" }
        : deployFailed
          ? { text: "失败", tone: "red" }
          : deployInterrupted
            ? { text: "已中断", tone: "warn" }
            : null,
      detail: {
        kv: deployKV.length ? deployKV : null,
        code: depDetail.service_log_tail || null,
        actions: deployActions.length ? deployActions : null,
      },
    });

    // 2. Three-layer static prompt & tools assembly (BEFORE Step 0 observation)
    if (prompt && (prompt.status === "done" || (prompt.status === "running" && isActuallyLive))) {
      const promptRunning = prompt.status === "running" && isActuallyLive;
      const pd = prompt.detail || {};
      const toolNames = pd.tool_names || [];
      const toolCount = pd.tool_count || (trace.rounds?.[0]?.context?.tools) || 0;
      const sections = Array.isArray(pd.sections) ? pd.sections : [];
      const promptFile = pd.prompt_file || "effective_prompt.md";
      const metaParts = [];
      if (sections.length) metaParts.push(`${sections.length} 层提示词`);
      if (toolCount) metaParts.push(`${toolCount} 个工具`);
      if (pd.prompt_chars) metaParts.push(fmtChars(pd.prompt_chars));

      const promptKV = [];
      const activeInstr = trace.instruction || run.instruction;
      if (activeInstr) {
        promptKV.push([run.custom_instruction ? "用户输入指令" : "任务指令", activeInstr]);
      }
      const modelName = trace.model || run.model;
      if (modelName) {
        promptKV.push(["推理模型", `${modelName}${run.reasoning_effort ? ` · 思考 ${effortLabel(run.reasoning_effort)}` : ""}`]);
      }
      if (pd.prompt_chars) {
        promptKV.push(["提示词规模", `${fmtInt(pd.prompt_chars)} 字符${pd.prompt_lines ? ` · ${fmtInt(pd.prompt_lines)} 行` : ""}`]);
      }

      const fileLabels = {
        "effective_prompt.md": "查看完整 Prompt",
        "prompt_sections.json": "三层结构 JSON",
        "tools.json": "查看工具定义",
      };
      const fileList = (prompt.files || []).filter((f) => f !== "initial_observation.json");
      const promptActions = fileList.slice(0, 4).map((f) => ({
        label: fileLabels[f] || f,
        onClick: () => openFileModal(run, f),
      }));

      items.push({
        id: "s-prompt",
        kind: "step",
        work: false,
        live: promptRunning,
        autoExpand: isActuallyLive && completedCount === 0 && !toolsActive,
        icon: promptRunning ? "spinner" : "doc",
        gutterTone: promptRunning ? "accent" : "green",
        timeAt: prompt.at,
        summary: promptRunning ? "正在组装三层系统提示词与工具清单…" : "组装提示词与工具",
        meta: !promptRunning && metaParts.length ? metaParts.join(" · ") : null,
        liveSince: promptRunning ? (deploy?.end || trace.t0) : null,
        livePrefix: "已耗时 ",
        badge: run.custom_instruction ? { text: "自定义指令", tone: "accent" } : null,
        detail: !promptRunning ? {
          kv: promptKV.length ? promptKV : null,
          promptSections: sections.length ? sections : null,
          promptPreview: !sections.length ? (pd.prompt_preview || null) : null,
          toolChips: toolNames.length ? toolNames : null,
          actions: promptActions.length ? promptActions : (promptFile ? [{ label: "查看完整 Prompt", onClick: () => openFileModal(run, promptFile) }] : null),
        } : null,
      });
    }

    // 3. Initial observation capture (Step 0, AFTER prompt & tools assembly)
    if (observe && (observe.status === "done" || (observe.status === "running" && isActuallyLive))) {
      const obsRunning = observe.status === "running" && isActuallyLive;
      const cams = observe.detail?.cameras || Object.keys(observe.frame?.cameras || {});
      const poseText = formatArmPoseSummary(observe.frame?.arms);
      const thumbs = observe.frame?.cameras ? Object.values(observe.frame.cameras).slice(0, 3) : null;
      const obsKV = [];
      if (cams.length) obsKV.push(["相机视角", cams.join(" · ")]);
      if (poseText) obsKV.push(["初始位姿", poseText]);
      items.push({
        id: "s-observe",
        kind: "step",
        work: !obsRunning && completedCount > 0,
        live: obsRunning,
        icon: obsRunning ? "spinner" : "eye",
        gutterTone: obsRunning ? "accent" : "green",
        timeAt: observe.at,
        stepNum: 0,
        summary: obsRunning ? "正在采集 Step 0 初始观测…" : "采集 Step 0 初始观测",
        meta: !obsRunning && cams.length ? `${cams.length} 路相机` : null,
        liveSince: obsRunning ? (prompt?.at || deploy?.end || trace.t0) : null,
        livePrefix: "已耗时 ",
        detail: !obsRunning ? {
          kv: obsKV.length ? obsKV : null,
          thumbs: thumbs?.length ? thumbs : null,
          actions: observe.file ? [{ label: "查看初始观测 JSON", onClick: () => openFileModal(run, observe.file) }] : null,
        } : null,
      });
    }

    return items;
  }

  // ── Unified Agent Timeline Projection ────────────────────────────────────
  function projectAgentTimeline(run, trace, uiState) {
    const items = [];
    const callsById = new Map((trace.calls || []).map((c) => [c.call_id, c]));
    const rounds = trace.rounds || [];
    const completedRounds = rounds.filter((r) => r.complete !== false);
    const liveRound = rounds.find((r) => r.complete === false) || null;
    const isActuallyLive = isLive(run) && Boolean(trace.live);
    const clockOffset = clockOffsetFor(trace);

    items.push(...buildStartupTimelineItems(run, trace, isActuallyLive, completedRounds.length, clockOffset, {
      toolsActive: liveRound?.phase === "executing_tools" && Boolean(liveRound.calls?.length),
    }));

    const rawEntries = [];
    for (const r of completedRounds) {
      const textParts = (r.output || [])
        .filter((o) => o.type === "message" && o.text && o.text.trim())
        .map((o) => o.text.trim());
      const reasoningParts = (r.output || [])
        .filter((o) => o.type === "reasoning" && o.text && o.text.trim())
        .map((o) => o.text.trim());

      if (textParts.length && !r.calls.length) {
        rawEntries.push({
          rawKind: "note",
          id: `a-note-${r.index}`,
          timeAt: r.finished_at || r.started_at,
          text: textParts.join("\n"),
          roundIndex: r.index,
          isLast: r.index === rounds.length - 1,
        });
      } else if (reasoningParts.length && r.calls.length) {
        rawEntries.push({
          rawKind: "note",
          id: `a-rsn-${r.index}`,
          timeAt: r.started_at,
          text: reasoningParts[0],
          roundIndex: r.index,
          isLast: false,
        });
      }

      if (r.error && !r.calls.length) {
        rawEntries.push({
          rawKind: "standalone",
          item: {
            id: `a-err-${r.index}`,
            kind: "step",
            work: false,
            icon: "bolt",
            gutterTone: "red",
            timeAt: r.finished_at || r.started_at,
            lead: `第 ${r.index + 1} 轮模型请求出错`,
            meta: secsShort(r.duration_s),
            badge: { text: "异常", tone: "red" },
            note: String(r.error).slice(0, 110),
            detail: {
              actions: [{ label: `查看第 ${r.index + 1} 轮完整记录`, onClick: () => openRoundModal(run, trace, r.index) }],
            },
          },
        });
      }

      for (const cid of r.calls || []) {
        const c = callsById.get(cid);
        if (!c) continue;
        const callTime = c.finished_at || c.started_at || c.issued_at || r.finished_at;
        const thumbs = nearestAgentImages(trace, callTime).slice(0, 3);

        if (c.name === "finish") {
          const reason = c.arguments?.summary || c.arguments?.reason || c.arguments?.message || "";
          const status = c.arguments?.status || (c.arguments?.success === false ? "failed" : "success");
          rawEntries.push({
            rawKind: "standalone",
            item: {
              id: `a-finish-${cid}`,
              kind: "post",
              work: false,
              icon: "flag",
              gutterTone: status === "success" ? "green" : "amber",
              timeAt: callTime,
              dest: "执行结论",
              preview: `finish(${status})${reason ? `: ${reason}` : ""}`,
              detail: {
                actions: [{ label: `查看第 ${r.index + 1} 轮完整记录`, onClick: () => openRoundModal(run, trace, r.index) }],
              },
            },
          });
          continue;
        }

        if (c.name === "write_code") {
          const path = codePathFromArgs(c.arguments);
          const mode = c.arguments?.mode || "write";
          const modeLabel = ({ write: "写入", append: "追加至", edit: "局部修改" })[mode] || mode;
          const code = writeCodePreview(c.arguments);
          const kv = buildRobotKV(c);
          rawEntries.push({
            rawKind: "standalone",
            item: {
              id: `a-call-${cid}`,
              kind: "step",
              work: false,
              icon: "code",
              gutterTone: c.success === false ? "red" : "accent",
              timeAt: callTime,
              lead: "write_code",
              tail: ` · ${modeLabel} ${path}`,
              meta: secsShort(c.duration_s),
              badge: c.success === false ? { text: "语法错误", tone: "red" } : { text: mode, tone: "step" },
              detail: {
                kv: kv.length ? kv : null,
                code,
                actions: [
                  { label: `查看脚本 (scratch/${path})`, onClick: () => openFileModal(run, `scratch/${path}`) },
                  { label: `查看第 ${r.index + 1} 轮完整记录`, onClick: () => openRoundModal(run, trace, r.index) },
                ],
              },
            },
          });
          continue;
        }

        if (c.name === "run_code" || c.executor === "script" || (c.nested && c.nested.length > 0)) {
          const args = c.arguments && typeof c.arguments === "object" ? c.arguments : {};
          const code = args.code ? String(args.code).trim() : null;
          const path = !args.code || args.path ? codePathFromArgs(args) : null;
          const nested = c.nested || [];
          const facts = [];
          if (nested.length) facts.push({ k: "子调用", v: nested.map((n) => n.name).join(" → ") });
          if (c.duration_s != null) facts.push({ k: "耗时", v: secsShort(c.duration_s) });
          if (args.reset) facts.push({ k: "会话", v: "已重置", tone: "warn" });
          if (c.success === false) facts.push({ k: "状态", v: "代码执行失败", tone: "err" });
          const kv = buildRobotKV(c);
          const attempts = nested.map((n, ni) => ({
            tone: n.success === false ? "err" : "ok",
            text: `${ni + 1}. ${n.name}${n.robot?.steps_executed != null ? ` (${n.robot.steps_executed} 步)` : ""}`,
            dur: secsShort(n.duration_s),
          }));
          const lastNestedStep = [...nested].reverse().find((n) => n.robot?.native_steps != null)?.robot?.native_steps ?? null;
          const actions = [];
          if (path) actions.push({ label: `查看脚本 (scratch/${path})`, onClick: () => openFileModal(run, `scratch/${path}`) });
          actions.push({ label: `查看第 ${r.index + 1} 轮完整记录`, onClick: () => openRoundModal(run, trace, r.index) });
          rawEntries.push({
            rawKind: "standalone",
            item: {
              id: `a-call-${cid}`,
              kind: "step",
              work: false,
              icon: "code",
              gutterTone: c.success === false ? "red" : "accent",
              timeAt: callTime,
              stepNum: c.robot?.native_steps ?? lastNestedStep,
              lead: c.name,
              tail: nested.length
                ? ` · 运行 ${args.entry ? `${args.entry}()` : (path || "片段")} · 含 ${nested.length} 次机器人调用`
                : ` · 运行 ${args.entry ? `${args.entry}()` : (path || "片段")}`,
              meta: secsShort(c.duration_s),
              badge: c.success === false ? { text: "失败", tone: "red" } : null,
              detail: {
                facts: facts.length ? facts : null,
                kv: kv.length ? kv : null,
                code,
                attempts: attempts.length ? attempts : null,
                thumbs: thumbs.length ? thumbs : null,
                actions,
              },
            },
          });
          continue;
        }

        if (c.name === "move_chunk") {
          const facts = buildRobotFacts(c.robot);
          const kv = buildRobotKV(c);
          const badge = c.success === false
            ? { text: "失败", tone: "red" }
            : c.robot?.safety_clamped
              ? { text: "安全限幅", tone: "warn" }
              : null;
          rawEntries.push({
            rawKind: "standalone",
            item: {
              id: `a-call-${cid}`,
              kind: "step",
              work: false,
              icon: "bolt",
              gutterTone: c.success === false ? "red" : "accent",
              timeAt: callTime,
              stepNum: c.robot?.native_steps ?? null,
              summary: toolSummaryLine(c),
              meta: secsShort(c.duration_s),
              badge,
              note: c.arguments?.note ? `"${String(c.arguments.note).slice(0, 96)}"` : null,
              detail: {
                facts: facts.length ? facts : null,
                kv: kv.length ? kv : null,
                thumbs: thumbs.length ? thumbs : null,
                actions: [{ label: `查看第 ${r.index + 1} 轮完整记录`, onClick: () => openRoundModal(run, trace, r.index) }],
              },
            },
          });
          continue;
        }

        const groupBucket = OBSERVE_TOOLS.has(c.name) ? "observe" : ACT_TOOLS.has(c.name) ? "act" : null;
        const facts = buildRobotFacts(c.robot);
        const kv = buildRobotKV(c);
        const stepObj = {
          id: `a-call-${cid}`,
          icon: groupBucket === "observe" ? "eye" : groupBucket === "act" ? "wrench" : "bolt",
          gutterTone: c.success === false ? "red" : "",
          timeAt: callTime,
          stepNum: c.robot?.native_steps ?? null,
          name: toolSummaryLine(c),
          dur: secsShort(c.duration_s),
          durationSec: c.duration_s || 0,
          failed: c.success === false,
          detail: {
            facts: facts.length ? facts : null,
            kv: kv.length ? kv : null,
            thumbs: thumbs.length ? thumbs : null,
            actions: [{ label: `第 ${r.index + 1} 轮完整记录`, onClick: () => openRoundModal(run, trace, r.index) }],
          },
        };

        if (groupBucket) {
          rawEntries.push({ rawKind: "groupable", bucket: groupBucket, step: stepObj });
        } else {
          rawEntries.push({
            rawKind: "standalone",
            item: {
              id: stepObj.id,
              kind: "step",
              work: false,
              icon: stepObj.icon,
              gutterTone: stepObj.gutterTone,
              timeAt: stepObj.timeAt,
              stepNum: stepObj.stepNum,
              summary: stepObj.name,
              meta: stepObj.dur,
              badge: stepObj.failed ? { text: "失败", tone: "red" } : null,
              detail: stepObj.detail,
            },
          });
        }
      }
    }

    // Coalesce consecutive groupable entries of the same bucket
    let idx = 0;
    let groupCounter = 0;
    while (idx < rawEntries.length) {
      const cur = rawEntries[idx];
      if (cur.rawKind === "note") {
        items.push({
          id: cur.id,
          kind: "note",
          work: !cur.isLast,
          icon: "note",
          timeAt: cur.timeAt,
          text: cur.text,
        });
        idx++;
        continue;
      }
      if (cur.rawKind === "standalone") {
        items.push(cur.item);
        idx++;
        continue;
      }
      const bucket = cur.bucket;
      const runSteps = [cur.step];
      let j = idx + 1;
      while (j < rawEntries.length && rawEntries[j].rawKind === "groupable" && rawEntries[j].bucket === bucket) {
        runSteps.push(rawEntries[j].step);
        j++;
      }
      if (runSteps.length === 1) {
        const s = runSteps[0];
        items.push({
          id: s.id,
          kind: "step",
          work: bucket === "observe" && !s.failed,
          icon: s.icon,
          gutterTone: s.gutterTone,
          timeAt: s.timeAt,
          stepNum: s.stepNum,
          summary: s.name,
          meta: s.dur,
          badge: s.failed ? { text: "失败", tone: "red" } : null,
          detail: s.detail,
        });
      } else {
        groupCounter++;
        const totalDur = runSteps.reduce((acc, s) => acc + (s.durationSec || 0), 0);
        const anyFailed = runSteps.some((s) => s.failed);
        const lastStepNum = [...runSteps].reverse().find((s) => s.stepNum != null)?.stepNum ?? null;
        items.push({
          id: `a-grp-${bucket}-${groupCounter}`,
          kind: "group",
          work: bucket === "observe" && !anyFailed,
          icon: bucket === "observe" ? "eye" : "wrench",
          gutterTone: anyFailed ? "red" : "",
          timeAt: runSteps[runSteps.length - 1].timeAt,
          stepNum: lastStepNum,
          summary: bucket === "observe"
            ? `观察场景与定位 · 共 ${runSteps.length} 项`
            : `执行机械臂动作 · 共 ${runSteps.length} 次`,
          meta: totalDur > 0 ? secsShort(totalDur) : null,
          badge: anyFailed ? { text: "含失败项", tone: "red" } : null,
          children: runSteps,
        });
      }
      idx = j;
    }

    // Live in-flight round (thinking / streaming / executing tools)
    if (liveRound) {
      const roundNum = liveRound.index + 1;
      const modelName = liveRound.model || trace.model || run.model || "模型";
      const roundCalls = (liveRound.calls || []).map((cid) => callsById.get(cid)).filter(Boolean);
      const rsnText = String(liveRound.streaming_reasoning || "").trim();
      const contentText = String(liveRound.streaming_content || "").trim();

      if (!isActuallyLive) {
        items.push({
          id: `a-live-aborted-${liveRound.index}`,
          kind: "step",
          work: false,
          icon: "clock",
          gutterTone: "amber",
          timeAt: liveRound.updated_at || liveRound.started_at,
          lead: `第 ${roundNum} 轮未完成`,
          tail: liveRound.phase === "executing_tools" ? " · 工具执行期间中断" : " · 等待模型响应期间中断",
          badge: { text: "已中断", tone: "warn" },
          detail: {
            actions: [{ label: `查看第 ${roundNum} 轮记录`, onClick: () => openRoundModal(run, trace, liveRound.index) }],
          },
        });
      } else if (liveRound.phase === "executing_tools" && roundCalls.length) {
        if (rsnText) {
          items.push({
            id: `a-live-rsn-${liveRound.index}`,
            kind: "note",
            work: false,
            icon: "note",
            timeAt: liveRound.started_at,
            text: rsnText,
          });
        } else if (contentText) {
          items.push({
            id: `a-live-txt-${liveRound.index}`,
            kind: "note",
            work: false,
            icon: "note",
            timeAt: liveRound.started_at,
            text: contentText,
          });
        }
        for (const c of roundCalls) {
          const isRunning = c.status === "running";
          const isQueued = c.status === "queued";
          const isPending = c.status === "pending";
          const isFailed = c.status === "failed" || c.success === false;
          const isCode = c.name === "write_code" || c.name === "run_code" || c.executor === "script"
            || (c.nested && c.nested.length > 0);
          const facts = buildRobotFacts(c.robot);
          const kv = buildRobotKV(c);
          const nested = c.nested || [];
          const attempts = isCode && nested.length
            ? nested.map((n, ni) => ({
                tone: n.success === false ? "err" : (n.status === "running" || n.live) ? "" : "ok",
                text: `${ni + 1}. ${n.name}${n.live ? " · 执行中…" : (n.robot?.steps_executed != null ? ` (${n.robot.steps_executed} 步)` : "")}`,
                dur: n.duration_s != null ? secsShort(n.duration_s) : (n.live ? "…" : ""),
              }))
            : null;
          const code = c.name === "write_code"
            ? writeCodePreview(c.arguments)
            : (c.name === "run_code" && c.arguments?.code ? String(c.arguments.code).trim() : null);
          const statusBadge = isRunning
            ? { text: "执行中", tone: "accent" }
            : isQueued
              ? { text: "排队中", tone: "warn" }
              : isPending
                ? { text: "待执行", tone: "step" }
                : isFailed
                  ? { text: "失败", tone: "red" }
                  : null;
          const callTime = c.finished_at || c.started_at || c.issued_at || liveRound.tools_started_at;
          const thumbs = !isRunning && !isPending && !isQueued ? nearestAgentImages(trace, callTime).slice(0, 3) : null;
          items.push({
            id: `a-live-call-${c.call_id}`,
            kind: "step",
            work: false,
            live: isRunning || isQueued,
            autoExpand: isRunning && (isCode || kv.length > 0),
            icon: isRunning ? "spinner" : isQueued || isPending ? "clock" : isFailed ? "bolt" : isCode ? "code" : "check",
            gutterTone: isFailed ? "red" : isRunning ? "accent" : isQueued ? "amber" : isPending ? "" : "green",
            timeAt: callTime,
            stepNum: c.robot?.native_steps ?? null,
            summary: toolSummaryLine(c),
            meta: !isRunning && !isQueued && !isPending && c.duration_s != null ? secsShort(c.duration_s) : null,
            liveSince: isRunning ? (c.started_at || liveRound.tools_started_at) : isQueued ? (c.queued_at || liveRound.tools_started_at) : null,
            livePrefix: isRunning ? "执行中 " : isQueued ? "排队 " : "",
            badge: statusBadge,
            note: c.error ? String(c.error).slice(0, 120) : null,
            detail: (facts.length || kv.length || code || attempts?.length || thumbs?.length) ? {
              facts: facts.length ? facts : null,
              kv: kv.length ? kv : null,
              code,
              attempts,
              thumbs: thumbs?.length ? thumbs : null,
              actions: [{ label: `查看第 ${roundNum} 轮记录`, onClick: () => openRoundModal(run, trace, liveRound.index) }],
            } : {
              actions: [{ label: `查看第 ${roundNum} 轮记录`, onClick: () => openRoundModal(run, trace, liveRound.index) }],
            },
          });
        }
      } else {
        const retrying = liveRound.retry?.state === "waiting";
        const compacting = liveRound.phase === "compacting";
        const streamingRsn = liveRound.phase === "streaming_reasoning" || (rsnText.length > 0 && !contentText);
        const streamingTxt = liveRound.phase === "streaming" || contentText.length > 0;
        const promptDetail = stageById(trace, "prompt")?.detail || {};
        const inp = liveRound.input_summary || {};
        let lead = `第 ${roundNum} 轮`;
        let tail = ` · 正在等待 ${modelName} 响应`;
        let badge = { text: "请求中", tone: "accent" };
        let livePrefix = "已等待 ";
        if (compacting) {
          tail = " · 正在压缩对话上下文";
          badge = { text: "压缩中", tone: "warn" };
          livePrefix = "已耗时 ";
        } else if (retrying) {
          const r = liveRound.retry;
          tail = ` · 接口重试等待（第 ${r.attempt || 1}${r.max_attempts ? `/${r.max_attempts}` : ""} 次）`;
          badge = { text: "重试中", tone: "warn" };
        } else if (streamingTxt) {
          tail = ` · ${modelName} 正在输出回复`;
          badge = { text: `输出中 · ${fmtChars(liveRound.streaming_content_chars || contentText.length)}`, tone: "accent" };
          livePrefix = "已耗时 ";
        } else if (streamingRsn) {
          tail = ` · ${modelName} 正在思考`;
          badge = { text: `思考中 · ${fmtChars(liveRound.streaming_reasoning_chars || rsnText.length)}`, tone: "accent" };
          livePrefix = "已思考 ";
        }

        let subtext = "";
        if (roundNum === 1) {
          const parts = [];
          if (promptDetail.prompt_chars) parts.push(`三层系统提示词（${fmtChars(promptDetail.prompt_chars)}）`);
          if (promptDetail.initial_cameras?.length || inp.images) {
            parts.push(`初始 ${promptDetail.initial_cameras?.length || inp.images} 路画面`);
          }
          if (promptDetail.tool_count || liveRound.context?.tools) {
            parts.push(`${promptDetail.tool_count || liveRound.context.tools} 个工具定义`);
          }
          subtext = parts.length
            ? `已发送 ${parts.join(" + ")}，等待模型返回思考与工具调用…`
            : "已发送任务提示词与工具清单，等待模型首字响应…";
        } else {
          const parts = [];
          if (inp.tool_results) parts.push(`${inp.tool_results} 条工具结果`);
          if (inp.images) parts.push(`${inp.images} 张新观测画面`);
          subtext = parts.length
            ? `已回传上一轮 ${parts.join(" + ")}，等待模型下一步决策…`
            : `已完成前 ${completedRounds.length} 轮，等待第 ${roundNum} 轮模型响应…`;
        }

        items.push({
          id: `a-live-round-${liveRound.index}`,
          kind: "live_activity",
          work: false,
          live: true,
          icon: "spinner",
          gutterTone: retrying || compacting ? "amber" : "accent",
          timeAt: liveRound.started_at,
          lead,
          tail,
          badge,
          liveSince: liveRound.model_started_at || liveRound.started_at,
          livePrefix,
          retryText: retrying
            ? `模型接口出现 ${liveRound.retry.error_kind || "瞬态异常"}，正在自动退避重试（第 ${liveRound.retry.attempt || 1}${liveRound.retry.max_attempts ? `/${liveRound.retry.max_attempts}` : ""} 次）`
            : null,
          streamLabel: streamingTxt ? "实时输出" : (rsnText ? "实时思考" : null),
          streamText: streamingTxt ? contentText : (rsnText || null),
          subtext: (!rsnText && !contentText) ? subtext : null,
          actions: [
            { label: `查看第 ${roundNum} 轮输入与工具`, onClick: () => openRoundModal(run, trace, liveRound.index) },
          ],
        });
      }
    }

    // VLM visual verifier card (when completed or failed)
    const v = trace.ending?.verification;
    if (v && ((v.status === "completed" && v.backend === "vlm") || v.status === "failed")) {
      items.push({
        id: "a-verdict",
        kind: "verdict",
        work: false,
        icon: "shield",
        gutterTone: v.result === "success" ? "green" : v.status === "failed" ? "red" : "amber",
        timeAt: trace.t_end,
        stepNum: trace.ending?.steps ?? null,
        verification: v,
      });
    }

    const hasFinishPost = items.some((it) => it.kind === "post");
    if (trace.ending && !hasFinishPost) {
      items.push({
        id: "a-end-card",
        kind: "post",
        work: false,
        icon: "flag",
        gutterTone: run.status === "success" ? "green" : run.status === "error" ? "red" : "amber",
        timeAt: trace.t_end,
        stepNum: trace.ending?.steps ?? null,
        dest: "结束判定",
        preview: (trace.ending.chain || []).join("\n") || trace.ending.agent_message || "运行已结束。",
      });
    }

    if (trace.ending) {
      const tok = run.usage?.total_tokens;
      items.push({
        id: "a-done",
        kind: "status",
        work: false,
        icon: run.status === "error" || run.status === "failure" ? "clock" : "check",
        gutterTone: run.status === "success" ? "green" : run.status === "error" || run.status === "failure" ? "red" : "amber",
        timeAt: trace.t_end,
        summary: `${RUN_STATUS[run.status] || "已结束"} · 总耗时 ${fmtDuration(run.elapsed_s)} · ${completedRounds.length} 轮模型${tok ? ` · ${fmtTokens(tok)} tokens` : ""}`,
      });
    } else if (isActuallyLive && !liveRound && !items.some((it) => it.live)) {
      const obsStage = stageById(trace, "observe");
      const promptStage = stageById(trace, "prompt");
      items.push({
        id: "a-live-gap",
        kind: "live_activity",
        work: false,
        live: true,
        icon: "spinner",
        gutterTone: "accent",
        lead: run.verifying
          ? "VLM 视觉验证中"
          : (completedRounds.length === 0 ? "第 1 轮 · 正在发起模型请求" : `正在准备第 ${completedRounds.length + 1} 轮模型请求`),
        tail: run.verifying
          ? " · 正在审阅采样画面与轨迹"
          : (completedRounds.length === 0 ? ` · ${trace.model || run.model || "模型"}` : ` · 已完成 ${completedRounds.length} 轮`),
        liveSince: obsStage?.at || promptStage?.at || trace.t0 || run.started_at,
        livePrefix: "已等待 ",
        subtext: run.verifying
          ? "轨迹已保存，VLM 验证器正在生成最终判定结果…"
          : "提示词、工具与初始观测已就绪，正在等待 Agent 运行时写入本轮实时状态…",
      });
    }
    return items;
  }

  // ── Render semantic drawer ───────────────────────────────────────────────
  function renderToolDrawer(run, detail) {
    const box = el("div", { class: "tool-drawer" });
    if (detail.facts?.length) {
      box.append(el("div", { class: "tp-facts" },
        ...detail.facts.map((f) => el("span", { class: `tp-fact ${f.tone || ""}` }, el("b", { text: f.k }), f.v)),
      ));
    }
    if (detail.kv?.length) {
      const kvGrid = el("div", { class: "tp-kv" });
      for (const [k, v] of detail.kv) {
        kvGrid.append(el("span", { class: "tp-kv-k", text: k }), el("span", { class: "tp-kv-v", text: String(v) }));
      }
      box.append(kvGrid);
    }
    if (detail.promptSections?.length) {
      box.append(el("div", { class: "tp-sections" },
        ...detail.promptSections.map((sec) => el("div", { class: "tp-section-card" },
          el("div", { class: "tp-section-head" },
            el("span", { class: "tp-section-title", text: PROMPT_SECTION_CN[sec.id] || sec.title || sec.id }),
            el("span", { class: "tp-section-chars", text: fmtChars(sec.chars) }),
          ),
          sec.preview ? el("div", { class: "tp-section-preview", text: sec.preview }) : null,
        )),
      ));
    }
    if (detail.promptPreview) {
      box.append(el("pre", { class: "tp-prompt-preview", text: detail.promptPreview }));
    }
    if (detail.toolChips?.length) {
      const shown = detail.toolChips.slice(0, 14);
      const rest = detail.toolChips.length - shown.length;
      box.append(el("div", { class: "tp-tool-chips" },
        ...shown.map((name) => el("span", { class: "tp-tool-chip", text: name })),
        rest > 0 ? el("span", { class: "tp-tool-chip more", text: `+${rest} 个` }) : null,
      ));
    }
    if (detail.attempts?.length) {
      box.append(el("div", { class: "tp-attempts" },
        ...detail.attempts.map((a) => el("div", { class: `tp-attempt ${a.tone || ""}` },
          el("span", { text: a.text }),
          el("span", { style: "font-family:var(--font-mono);font-size:11px;flex-shrink:0;", text: a.dur || "" }),
        )),
      ));
    }
    if (detail.code) {
      box.append(el("pre", { class: "tp-code", text: detail.code }));
    }
    if (detail.thumbs?.length) {
      box.append(el("div", { class: "tp-thumbs" },
        ...detail.thumbs.map((path, i) => {
          const thumbUrl = traceFileUrl(run.id, path, 320);
          const fullUrl = traceFileUrl(run.id, path);
          return el("img", {
            src: thumbUrl,
            alt: `步骤参考帧 ${i + 1}`,
            loading: "lazy",
            onclick: (e) => { e.stopPropagation(); openLightbox(fullUrl, `步骤参考帧 ${i + 1}`); },
          });
        }),
      ));
    }
    if (detail.actions?.length) {
      box.append(el("div", { class: "tp-actions" },
        ...detail.actions.map((act) => el("button", {
          class: "tp-action-btn",
          type: "button",
          onclick: (e) => { e.stopPropagation(); act.onClick(); },
          text: act.label,
        })),
      ));
    }
    return box;
  }

  function renderGutterIcon(iconName) {
    if (iconName === "spinner") return el("span", { class: "live-spinner" });
    return ico(iconName || "bolt");
  }

  function renderStartingTimeline(container, run, launchLog, uiState) {
    const isRobotRun = Boolean(run && (run.integration === "robot_sim" || run.robot));
    const tl = el("div", { class: "timeline" });
    tl.append(el("div", { class: "tl-hint", text: isRobotRun ? "实时启动追踪 · 正在准备机器人运行环境" : "实时启动追踪 · 正在拉起仿真容器与运行环境" }));
    if (run.started_at) tl.append(el("div", { class: "tl-time-sep", text: fmtHourMin(run.started_at) }));

    const failed = run.status === "failed";
    const toolsText = typeof runToolsBadge === "function" ? runToolsBadge(run) : (run.method_id || "统一工具");
    const kv = [
      ["目标场景", runSceneTag(run) || runTarget(run)],
      run.task ? ["场景任务", run.task] : null,
      run.model ? ["模型配置", `${run.model}${run.reasoning_effort ? ` · ${effortLabel(run.reasoning_effort)}` : ""}`] : null,
      toolsText ? ["工具模式", toolsText] : null,
      run.instruction ? [run.custom_instruction ? "用户输入指令" : "任务指令", run.instruction] : null,
    ].filter(Boolean);

    const logLines = String(launchLog || "").trim().split("\n").filter(Boolean).slice(-14).join("\n");
    const row = el("div", {
      class: `tl-item tl-last${failed ? " is-failed" : " is-live"}`,
      "data-step-id": "start-boot",
    });
    row.append(el("div", { class: `tl-gutter ${failed ? "red" : "accent"}` }, renderGutterIcon(failed ? "bolt" : "spinner")));
    const main = el("div", { class: "tl-main" });
    const right = el("span", { class: "tl-right" });
    if (!failed && run.started_at) right.append(makeLiveTimerNode(run.started_at, "已耗时 ", 0));
    right.append(el("span", { class: `tl-badge ${failed ? "red" : "accent"}`, text: failed ? "启动失败" : "启动中" }));

    main.append(
      el("div", { class: "tl-row-btn" },
        el("div", { class: "tl-summary-wrap" },
          el("div", { class: "tl-summary" },
            el("span", {
              class: "tl-lead",
              text: failed
                ? `${runTarget(run)} 启动失败`
                : (isRobotRun ? `正在启动 ${runTarget(run)}` : `正在启动 ${runTarget(run)} 评测进程与容器`),
            }),
          ),
          el("div", {
            class: "tl-note-line",
            text: failed
              ? (run.error || "请查看启动日志排查原因")
              : (isRobotRun ? "正在创建运行目录、启动机器人环境并等待画面就绪…" : "正在创建运行目录、拉起容器并等待仿真服务就绪…"),
          }),
        ),
        right,
      ),
      renderToolDrawer(run, {
        kv,
        code: logLines || (failed ? run.error : "正在等待进程输出启动日志…"),
        actions: run.launch_id && window.StageUI?.openLaunchLogModal
          ? [{ label: "查看完整启动日志", onClick: () => window.StageUI.openLaunchLogModal(run) }]
          : null,
      }),
    );
    row.append(main);
    tl.append(row);
    put(container, tl);
  }

  function renderTimeline(container, run, trace, uiState, onSelectItem) {
    const items = projectAgentTimeline(run, trace, uiState);
    const visible = uiState.filterKey ? items.filter((it) => !it.work || it.live) : items;
    const clockOffset = clockOffsetFor(trace);
    const tl = el("div", { class: "timeline" });
    tl.append(el("div", { class: "tl-hint", text: "执行记录 · 点击任意步骤可展开细节并同步左侧大视窗" }));

    if (!visible.length) {
      tl.append(el("div", { class: "s-muted", style: "text-align:center;padding:24px 0;", text: "暂无步骤记录" }));
      put(container, tl);
      return;
    }

    const userToggled = uiState.userToggled || (uiState.userToggled = new Set());
    const toggleExpand = (id, currentlyOpen) => {
      userToggled.add(id);
      if (currentlyOpen) uiState.expanded.delete(id);
      else uiState.expanded.add(id);
    };

    visible.forEach((it, idx) => {
      if (it.timeSep) tl.append(el("div", { class: "tl-time-sep", text: it.timeSep }));
      const isLast = idx === visible.length - 1;
      const isOpen = userToggled.has(it.id)
        ? uiState.expanded.has(it.id)
        : (uiState.expanded.has(it.id) || Boolean(it.autoExpand));
      const isSel = uiState.selectedStepId === it.id;

      const row = el("div", {
        class: `tl-item${isLast ? " tl-last" : ""}${isSel ? " is-selected" : ""}${it.live ? " is-live" : ""}${it.gutterTone === "red" ? " is-failed" : ""}`,
        "data-step-id": it.id,
      });
      row.append(el("div", { class: `tl-gutter ${it.gutterTone || ""}` }, renderGutterIcon(it.icon)));
      const main = el("div", { class: "tl-main" });

      if (it.kind === "verdict") {
        const vBox = window.StageUI?.buildVerificationBox?.(it.verification, run);
        if (vBox) main.append(vBox);
      } else if (it.kind === "live_activity") {
        const sumEl = el("div", { class: "tl-summary" },
          el("span", { class: "tl-lead", text: it.lead || it.summary || "" }),
          it.tail ? document.createTextNode(it.tail) : null,
        );
        const right = el("span", { class: "tl-right" });
        if (it.liveSince != null) right.append(makeLiveTimerNode(it.liveSince, it.livePrefix || "已等待 ", clockOffset));
        if (it.badge) right.append(el("span", { class: `tl-badge ${it.badge.tone || ""}`, text: it.badge.text }));
        main.append(el("div", { class: "tl-row-btn" }, el("div", { class: "tl-summary-wrap" }, sumEl), right));

        if (it.retryText || it.streamText || it.subtext || it.actions?.length) {
          const liveBox = el("div", { class: "tl-live-box" });
          if (it.retryText) liveBox.append(el("div", { class: "tl-live-retry", text: it.retryText }));
          if (it.streamText) {
            const clipped = it.streamText.length > 900 ? `…${it.streamText.slice(-900)}` : it.streamText;
            const pre = el("pre", { class: "tl-stream-pre", text: clipped });
            liveBox.append(pre);
            queueMicrotask(() => { pre.scrollTop = pre.scrollHeight; });
          }
          if (it.subtext) liveBox.append(el("div", { class: "tl-live-sub", text: it.subtext }));
          if (it.actions?.length) {
            liveBox.append(el("div", { class: "tp-actions" },
              ...it.actions.map((act) => el("button", {
                class: "tp-action-btn", type: "button",
                onclick: (e) => { e.stopPropagation(); act.onClick(); },
                text: act.label,
              })),
            ));
          }
          main.append(liveBox);
        }
      } else if (it.kind === "post") {
        const lines = String(it.preview || "").split("\n");
        const long = lines.length > 3 || String(it.preview || "").length > 160;
        const folded = long && !isOpen;
        main.append(
          el("div", { class: "tl-post-head" },
            el("span", { class: "tl-post-dest", text: it.dest || "摘要" }),
            long ? el("button", {
              class: "tl-right",
              type: "button",
              "aria-expanded": String(isOpen),
              onclick: () => {
                toggleExpand(it.id, isOpen);
                onSelectItem(it, false);
              },
            }, el("span", { text: isOpen ? "收起" : "展开" }), el("span", { class: `chev${isOpen ? " open" : ""}` }, ico("chevDown"))) : null,
          ),
          el("div", {
            class: `tl-post-card${folded ? " folded" : ""}`,
            onclick: () => {
              if (long) toggleExpand(it.id, isOpen);
              onSelectItem(it, true);
            },
            text: it.preview,
          }),
        );
        if (it.detail?.actions?.length) {
          main.append(el("div", { class: "tp-actions", style: "margin-top:6px;" },
            ...it.detail.actions.map((act) => el("button", {
              class: "tp-action-btn", type: "button",
              onclick: (e) => { e.stopPropagation(); act.onClick(); },
              text: act.label,
            })),
          ));
        }
      } else if (it.kind === "note") {
        const raw = String(it.text || "").trim();
        const firstLine = raw.split("\n")[0];
        const longNote = raw.length > 120 || raw.includes("\n");
        const preview = firstLine.length > 110 ? `${firstLine.slice(0, 109)}…` : firstLine;
        if (!longNote) {
          main.append(el("div", {
            class: "tl-summary muted",
            style: "cursor:pointer;",
            onclick: () => onSelectItem(it, true),
            text: raw,
          }));
        } else {
          main.append(el("button", {
            class: "tl-row-btn",
            type: "button",
            "aria-expanded": String(isOpen),
            onclick: () => {
              toggleExpand(it.id, isOpen);
              onSelectItem(it, true);
            },
          },
            el("div", { class: "tl-summary-wrap" }, el("div", { class: "tl-summary muted", text: preview })),
            el("span", { class: "tl-right" }, el("span", { class: `chev${isOpen ? " open" : ""}` }, ico("chevDown"))),
          ));
          if (isOpen) main.append(el("div", { class: "tl-note-card", text: raw }));
        }
      } else if (it.kind === "status") {
        main.append(el("div", {
          class: "tl-summary",
          style: "font-weight:500;cursor:pointer;",
          onclick: () => onSelectItem(it, true),
          text: it.summary,
        }));
      } else {
        const expandable = Boolean(it.detail || (it.children && it.children.length));
        const sumEl = el("div", { class: "tl-summary" });
        if (it.lead) {
          sumEl.append(el("span", { class: "tl-lead", text: it.lead }));
          if (it.tail) sumEl.append(document.createTextNode(it.tail));
        } else {
          sumEl.append(document.createTextNode(it.summary || ""));
        }
        if (it.meta) sumEl.append(el("span", { class: "tl-meta", text: ` · ${it.meta}` }));

        const summaryWrap = el("div", { class: "tl-summary-wrap" }, sumEl);
        if (it.note) summaryWrap.append(el("div", { class: "tl-note-line", text: it.note }));

        const right = el("span", { class: "tl-right" });
        if (it.liveSince != null) right.append(makeLiveTimerNode(it.liveSince, it.livePrefix || "", clockOffset));
        if (it.stepNum != null && !["a-start", "s-deploy", "s-observe", "s-prompt"].includes(it.id)) {
          right.append(el("span", { class: "tl-step-chip", text: `步 ${it.stepNum}` }));
        }
        if (it.badge) right.append(el("span", { class: `tl-badge ${it.badge.tone || ""}`, text: it.badge.text }));
        if (expandable) right.append(el("span", { class: `chev${isOpen ? " open" : ""}` }, ico("chevDown")));

        main.append(el("button", {
          class: "tl-row-btn",
          type: "button",
          "aria-expanded": expandable ? String(isOpen) : null,
          onclick: () => {
            if (expandable) toggleExpand(it.id, isOpen);
            onSelectItem(it, true);
          },
        }, summaryWrap, right));

        if (isOpen && it.detail) main.append(renderToolDrawer(run, it.detail));
        if (isOpen && it.children?.length) {
          const kids = el("div", { class: "tl-children" });
          for (const ch of it.children) {
            const cOpen = uiState.expanded.has(ch.id);
            const cSel = uiState.selectedStepId === ch.id;
            const sub = el("div", { class: "tl-substep" });
            sub.append(el("button", {
              class: `tl-sub-head${cSel ? " selected" : ""}`,
              type: "button",
              onclick: () => {
                toggleExpand(ch.id, cOpen);
                onSelectItem(ch, true);
              },
            },
              el("span", { class: "tl-sub-left" }, ico(ch.icon || "wrench"), el("span", { class: "tl-sub-name", text: ch.name })),
              el("span", { class: "tl-right" },
                ch.failed ? el("span", { class: "tl-badge red", text: "失败" }) : null,
                ch.dur ? el("span", { class: "tl-sub-dur", text: ch.dur }) : null,
                el("span", { class: `chev${cOpen ? " open" : ""}` }, ico("chevDown")),
              ),
            ));
            if (cOpen && ch.detail) sub.append(renderToolDrawer(run, ch.detail));
            kids.append(sub);
          }
          main.append(kids);
        }
      }

      row.append(main);
      tl.append(row);
    });

    put(container, tl);
  }

  // ── Deep Inspection Modal (Lossless round view) ──────────────────────────
  async function openRoundModal(run, trace, index) {
    const isLiveRound = Boolean((trace?.rounds || []).find((r) => r.index === index && r.complete === false));
    openModal({
      title: isLiveRound ? `第 ${index + 1} 轮 · 实时模型记录（进行中）` : `第 ${index + 1} 轮 · 完整模型记录`,
      render: async (body, tabs) => {
        put(body, el("div", { class: "s-muted", text: "正在读取本轮记录…" }));
        let d;
        try {
          d = await api(`/api/trace/${encodeURIComponent(run.id)}/rounds/${index}`);
        } catch (err) {
          put(body, el("div", { class: "notice error", text: err.message }));
          return;
        }
        const renderItem = (item) => el("div", { class: "modal-item" },
          el("div", { class: "modal-item-head" },
            el("strong", { text: item.name ? `${item.type} · ${item.name}` : `${item.role || item.type}` }),
            el("span", { class: "s-muted", text: `${fmtInt(item.chars)} 字${item.images?.length ? ` · ${item.images.length} 图` : ""}` }),
          ),
          item.text ? el("pre", { class: "modal-pre", text: item.text }) : null,
          item.images?.length ? el("div", { class: "tp-thumbs" }, ...item.images.map((p) => el("img", {
            src: traceFileUrl(run.id, p, 320), onclick: () => openLightbox(traceFileUrl(run.id, p), p),
          }))) : null,
        );

        const views = {
          input: ["输入消息", () => [
            d.instructions ? el("details", {}, el("summary", { class: "s-muted", text: `系统指令（${fmtInt(d.instructions.length)} 字）` }), el("pre", { class: "modal-pre", text: d.instructions })) : null,
            ...(d.input || []).map(renderItem),
          ]],
          output: ["模型输出", () => (d.output || []).map(renderItem)],
          tools: ["可用工具", () => [el("pre", { class: "modal-pre", text: JSON.stringify(d.tools || [], null, 2) })]],
          meta: ["原始元数据", () => [el("pre", { class: "modal-pre", text: JSON.stringify(d.meta || {}, null, 2) })]],
        };

        const showTab = (key) => {
          put(tabs, ...Object.entries(views).map(([k, [label]]) => el("button", {
            class: `modal-tab${k === key ? " active" : ""}`, type: "button", onclick: () => showTab(k), text: label,
          })));
          const content = views[key][1]();
          put(body, ...(Array.isArray(content) ? content : [content]));
          body.scrollTop = 0;
        };
        showTab("input");
      },
    });
  }

  window.Steps = {
    renderTimeline,
    renderStartingTimeline,
    describeLiveActivity,
    tickLiveTimers,
    openRoundModal,
    nearestAgentImages,
  };
})();
