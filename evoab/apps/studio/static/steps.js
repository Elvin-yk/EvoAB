// EvoAB Studio v2 — Semantic step timeline projection & deep inspection modals.
"use strict";

(function () {
  const OBSERVE_TOOLS = new Set([
    "capture_scene", "view_env_state", "get_robot_status", "locate",
    "list_skills", "read_skill", "tool_status",
  ]);
  const ACT_TOOLS = new Set(["move", "grasp", "release", "hold", "actor_act", "wait_for_tool", "cancel_tool"]);

  function nearestDirectImages(trace, targetStep) {
    const frames = trace.frames || [];
    let best = null;
    for (const f of frames) {
      if (f.images && Object.keys(f.images).length) {
        if (f.step <= targetStep) best = f;
        else if (!best) { best = f; break; }
      }
    }
    return best ? Object.values(best.images) : [];
  }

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

  function shortAttemptReason(attempt) {
    if (attempt.error) {
      const msg = String(attempt.error).replace(/\s+/g, " ").trim();
      return msg.length > 76 ? `${msg.slice(0, 75)}…` : msg;
    }
    const map = {
      error: "接口请求出错",
      tool_calls: "返回工具调用",
      stop: "正常结束",
      length: "输出被截断（length）",
      content_filter: "内容过滤",
    };
    return map[attempt.finish_reason] || attempt.finish_reason || "完成";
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
    if (name === "list_skills") return "list_skills · 查看可用操作技能清单";
    if (name === "read_skill") {
      const sk = args.name || args.skill || args.id || "";
      return sk ? `read_skill · 阅读技能「${String(sk).slice(0, 40)}」` : "read_skill · 阅读操作技能";
    }
    if (name === "wait_for_tool") return "wait_for_tool · 等待后台机器人动作完成";
    if (name === "tool_status") return "tool_status · 查询后台动作进度";
    if (name === "cancel_tool") return "cancel_tool · 取消后台机器人动作";
    if (name === "move") {
      const pos = args.position || args.target_position || args.pos;
      const g = args.gripper != null ? ` · 夹爪 ${args.gripper}` : "";
      if (Array.isArray(pos)) return `move · 移至 ${formatVec(pos, 3)}${g}`;
      return `move · 机械臂移动${g}`;
    }
    if (name === "grasp") return "grasp · 闭合夹爪抓取";
    if (name === "release") return "release · 张开夹爪释放";
    if (name === "hold") return `hold · 保持当前位姿${args.steps ? ` (${args.steps} 步)` : ""}`;
    if (name === "actor_act") {
      const rawSub = args.instruction ?? args.subgoal ?? args.goal ?? "";
      const sub = String(rawSub).trim();
      return sub ? `actor_act · ${sub.slice(0, 44)}` : "actor_act · 执行底层动作策略";
    }
    if (name === "run_program") {
      const n = (call.nested || []).length;
      return n ? `run_program · 运行控制脚本 · 含 ${n} 次机器人调用` : "run_program · 运行控制脚本";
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
    if (robot.steps_executed != null) facts.push({ k: "执行步数", v: `${robot.steps_executed} 步` });
    if (robot.native_steps != null) facts.push({ k: "累计步数", v: `${robot.native_steps}` });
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
    if (!kv.length && Object.keys(args).length && args.script == null) {
      const compact = Object.entries(args).slice(0, 4).map(([k, v]) =>
        [k, typeof v === "string" ? (v.length > 100 ? `${v.slice(0, 99)}…` : v) : JSON.stringify(v)]);
      kv.push(...compact);
    }
    return kv;
  }

  function clockOffsetFor(trace) {
    if (!trace || typeof trace.server_now !== "number") return 0;
    // Pin client-vs-server offset once per trace snapshot so 1s ticks keep advancing
    // smoothly even between trace fetches or if a poll is slow.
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
    if (!run.id) {
      return {
        short: "拉起容器与进程",
        headline: `启动中：正在拉起 ${runTarget(run)} 仿真容器与运行进程`,
        detail: "正在初始化运行目录并启动环境容器，右侧实时同步启动日志。",
        since: run.started_at,
        prefix: "已耗时 ",
      };
    }
    const deploy = stageById(trace, "deploy");
    const observe = stageById(trace, "observe");
    const prompt = stageById(trace, "prompt");
    if (deploy?.status === "running") {
      const img = deploy.detail?.image;
      return {
        short: "启动仿真容器",
        headline: `启动中：正在拉起 ${runTarget(run)} 仿真容器`,
        detail: img ? `Docker 镜像 ${img} 启动中，等待环境 RPC 服务就绪。` : "正在启动环境服务并校验场景身份。",
        since: deploy.at || run.started_at,
        prefix: "已耗时 ",
      };
    }
    if (observe?.status === "running") {
      return {
        short: "采集初始观测",
        headline: `初始化中：正在复位 ${runTarget(run)} 场景并采集 Step 0 画面`,
        detail: "环境服务已就绪，正在渲染并采集初始多视角图像与机械臂本体状态。",
        since: deploy?.end || run.started_at,
        prefix: "已耗时 ",
      };
    }
    if (prompt?.status === "running") {
      return {
        short: "组装提示词与工具",
        headline: "初始化中：正在组装系统提示词与工具清单",
        detail: "正在注入任务指令、初始观测与可用机器人工具定义。",
        since: observe?.at || run.started_at,
        prefix: "已耗时 ",
      };
    }
    if (trace?.kind === "direct") {
      const lc = trace.live_call;
      const doneCalls = (trace.calls || []).length;
      if (lc) {
        const model = lc.model || trace.policy?.model?.model || run.model || "模型";
        if (lc.phase === "executing") {
          return {
            short: `推理 #${lc.index} · 执行 ${lc.executed_steps || 0}/${lc.horizon || "?"} 步`,
            headline: `运行中：推理 #${lc.index} · 正在执行动作块（${lc.executed_steps || 0}/${lc.horizon || "?"} 步）`,
            detail: lc.note ? `模型意图：${lc.note}` : "正在按控制频率向仿真器发送连续动作指令。",
            since: lc.execution_started_at || lc.started_at,
            prefix: "执行中 ",
          };
        }
        if (lc.phase === "retrying") {
          return {
            short: `推理 #${lc.index} · 修复重试 ${lc.attempt}/${lc.max_attempts}`,
            headline: `运行中：推理 #${lc.index} · 正在修复重试（第 ${lc.attempt}/${lc.max_attempts} 次）`,
            detail: lc.last_error ? `上次输出未通过校验：${String(lc.last_error).slice(0, 140)}` : "正在重新请求合法动作块。",
            since: lc.attempt_started_at || lc.started_at,
            prefix: "已等待 ",
          };
        }
        return {
          short: `推理 #${lc.index} · 等待模型`,
          headline: `运行中：推理 #${lc.index} · 正在等待 ${model} 预测动作块`,
          detail: lc.observed_steps?.length
            ? `已发送历史观测帧 [${lc.observed_steps.join(", ")}]，等待返回动作块。`
            : "已发送当前多视角观测与本体状态，等待模型返回动作块。",
          since: lc.attempt_started_at || lc.started_at,
          prefix: "已等待 ",
        };
      }
      return {
        short: `已完成 ${doneCalls} 轮推理`,
        headline: `运行中：已完成 ${doneCalls} 轮推理 · ${trace.totals?.steps || 0} 控制步`,
        detail: "正在采集最新观测并准备下一轮视觉闭环推理。",
        since: null,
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
          ? "已将系统提示词、任务指令、初始多视角画面与工具清单发给模型，等待首字返回。"
          : `已完成前 ${doneRounds} 轮调用，正在等待第 ${n} 轮模型决策。`,
        since: liveRound.model_started_at || liveRound.started_at,
        prefix: "已等待 ",
      };
    }
    return {
      short: doneRounds ? `已完成 ${doneRounds} 轮 · 准备下一轮` : "正在启动第 1 轮模型请求",
      headline: doneRounds
        ? `运行中：已完成 ${doneRounds} 轮模型调用，正在准备第 ${doneRounds + 1} 轮请求`
        : `运行中：提示词与工具已就绪，正在发起第 1 轮模型请求`,
      detail: "页面每秒级自动同步最新画面、模型思考与工具调用状态。",
      since: prompt?.at || trace?.t0 || run.started_at,
      prefix: "已耗时 ",
    };
  }

  function buildStartupTimelineItems(run, trace, isActuallyLive, completedCount, clockOffset, { toolsActive = false } = {}) {
    const items = [];
    const deploy = stageById(trace, "deploy");
    const observe = stageById(trace, "observe");
    const prompt = stageById(trace, "prompt");
    const depDetail = deploy?.detail || {};
    const exp = depDetail.expected || {};
    const isDirect = trace.kind === "direct";
    const policy = trace.policy || {};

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

    const deployActions = [];
    if (depDetail.has_service_log) {
      deployActions.push({ label: "查看容器日志 (service.log)", onClick: () => openFileModal(run, "service.log") });
    }
    if (run.launch_id && window.StageUI?.openLaunchLogModal) {
      deployActions.push({ label: "查看启动日志", onClick: () => window.StageUI.openLaunchLogModal(run) });
    }
    const deployTitle = deployRunning
      ? `正在启动 ${runTarget(run)} 仿真容器`
      : deployFailed
        ? `${runTarget(run)} 仿真容器启动失败`
        : deployInterrupted
          ? `${runTarget(run)} 仿真容器启动已中断`
          : depDetail.image
            ? `启动 ${runTarget(run)} 仿真容器`
            : `连接 ${runTarget(run)} 环境服务`;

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

    // 2. Initial observation capture (Step 0)
    if (observe && (observe.status === "done" || (observe.status === "running" && isActuallyLive))) {
      const obsRunning = observe.status === "running" && isActuallyLive;
      const cams = observe.detail?.cameras || Object.keys(observe.frame?.cameras || observe.frame?.images || {});
      const poseText = formatArmPoseSummary(observe.frame?.arms);
      const thumbs = observe.frame?.cameras
        ? Object.values(observe.frame.cameras).slice(0, 3)
        : observe.frame?.images
          ? Object.values(observe.frame.images).slice(0, 3)
          : null;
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
        summary: obsRunning ? "正在复位场景并采集 Step 0 初始观测…" : "采集 Step 0 初始观测",
        meta: !obsRunning && cams.length ? `${cams.length} 路相机` : null,
        liveSince: obsRunning ? (deploy?.end || trace.t0) : null,
        livePrefix: "已耗时 ",
        detail: !obsRunning ? {
          kv: obsKV.length ? obsKV : null,
          thumbs: thumbs?.length ? thumbs : null,
          actions: observe.file ? [{ label: "查看初始观测 JSON", onClick: () => openFileModal(run, observe.file) }] : null,
        } : null,
      });
    }

    // 3. Prompt & Tools assembly — transparent immediately once on disk!
    if (prompt && (prompt.status === "done" || (prompt.status === "running" && isActuallyLive))) {
      const promptRunning = prompt.status === "running" && isActuallyLive;
      const pd = prompt.detail || {};
      const toolNames = pd.tool_names || [];
      const toolCount = pd.tool_count || (trace.rounds?.[0]?.context?.tools) || 0;
      const promptFile = pd.prompt_file || (isDirect ? "direct/prompt.md" : "effective_prompt.md");
      const metaParts = [];
      if (isDirect) {
        if (policy.representation) metaParts.push(policy.representation);
        if (policy.control_hz) metaParts.push(`${policy.control_hz} Hz`);
      } else if (toolCount) {
        metaParts.push(`${toolCount} 个工具`);
      }
      if (pd.prompt_chars) metaParts.push(fmtChars(pd.prompt_chars));

      const promptKV = [];
      const activeInstr = trace.instruction || run.instruction;
      if (activeInstr) {
        promptKV.push([run.custom_instruction ? "自定义指令" : "任务指令", activeInstr]);
      }
      if (run.custom_instruction && (trace.default_instruction || run.default_instruction)) {
        promptKV.push(["场景原指令", trace.default_instruction || run.default_instruction]);
      }
      if (isDirect) {
        promptKV.push(["动作表示", ({ abs_eef: "末端绝对位姿 (abs_eef)", delta_eef: "末端增量 (delta_eef)" })[policy.representation] || policy.representation_label || "Direct"]);
        if (Array.isArray(policy.horizon)) promptKV.push(["动作块长度", `${policy.horizon.join("–")} 步`]);
        if (policy.history_length) promptKV.push(["历史窗口", `${policy.history_length} 帧 · 步长 ${policy.history_stride || 1}`]);
      } else {
        const modelName = trace.model || run.model;
        if (modelName) {
          promptKV.push(["推理模型", `${modelName}${run.reasoning_effort ? ` · 思考 ${effortLabel(run.reasoning_effort)}` : ""}`]);
        }
        if (pd.initial_cameras?.length) {
          promptKV.push(["首轮附图", pd.initial_cameras.join(" · ")]);
        }
      }
      if (pd.prompt_chars) {
        promptKV.push(["提示词规模", `${fmtInt(pd.prompt_chars)} 字符${pd.prompt_lines ? ` · ${fmtInt(pd.prompt_lines)} 行` : ""}`]);
      }

      const fileLabels = {
        "effective_prompt.md": "查看完整 Prompt",
        "direct/prompt.md": "查看完整 Prompt",
        "tools.json": "查看工具定义",
        "direct/policy.json": "策略配置",
        "robot_resources.json": "机器人资源",
        "initial_observation.json": "初始观测 JSON",
      };
      const fileList = (prompt.files || []).filter((f) => f !== "initial_observation.json");
      if (isDirect && !fileList.length) fileList.push("direct/prompt.md", "direct/policy.json");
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
        summary: promptRunning ? "正在组装系统提示词与工具清单…" : "组装提示词与工具",
        meta: !promptRunning && metaParts.length ? metaParts.join(" · ") : null,
        badge: run.custom_instruction ? { text: "自定义指令", tone: "accent" } : null,
        detail: !promptRunning ? {
          kv: promptKV.length ? promptKV : null,
          promptPreview: pd.prompt_preview || null,
          toolChips: !isDirect && toolNames.length ? toolNames : null,
          actions: promptActions.length ? promptActions : (promptFile ? [{ label: "查看完整 Prompt", onClick: () => openFileModal(run, promptFile) }] : null),
        } : null,
      });
    }

    return items;
  }

  // ── Direct Control projection ────────────────────────────────────────────
  function projectDirectTimeline(run, trace, uiState) {
    const items = [];
    const policy = trace.policy || {};
    const calls = trace.calls || [];
    const firstArm = (policy.arms || []).length > 1 ? (Stage.arm || policy.arms[0]) : null;
    const isJoint = policy.representation === "joint" || (policy.columns || [])[0]?.startsWith("j");
    const isActuallyLive = isLive(run) && Boolean(trace.live);
    const clockOffset = clockOffsetFor(trace);

    // 1. Transparent startup milestones (container, Step 0 observation, Direct prompt)
    if (trace.stages?.length) {
      items.push(...buildStartupTimelineItems(run, trace, isActuallyLive, calls.length, clockOffset));
    } else {
      const startupKV = [
        ["动作表示", ({ abs_eef: "末端绝对位姿 (abs_eef)", delta_eef: "末端增量 (delta_eef)" })[policy.representation] || policy.representation_label || "Direct"],
        ["动作块长度", Array.isArray(policy.horizon) ? policy.horizon.join("–") + " 步" : "—"],
        ["历史窗口", policy.history_length ? `${policy.history_length} 帧 · 步长 ${policy.history_stride || 1}` : "—"],
        ["控制频率", policy.control_hz ? `${policy.control_hz} Hz` : "—"],
      ];
      if (run.custom_instruction) startupKV.unshift(["指令来源", "用户自定义（--instruction）"]);
      items.push({
        id: "d-start",
        timeSep: trace.t0 ? fmtHourMin(trace.t0) : null,
        kind: "step",
        work: false,
        icon: "bell",
        stepNum: 0,
        summary: `启动 ${runTarget(run)} 场景容器${run.custom_instruction ? "，注入自定义指令" : ""}`,
        meta: policy.control_hz ? `${policy.control_hz} Hz` : null,
        detail: {
          kv: startupKV,
          actions: [
            { label: "查看完整提示词", onClick: () => openFileModal(run, "direct/prompt.md") },
            { label: "策略配置", onClick: () => openFileModal(run, "direct/policy.json") },
          ],
        },
      });
    }

    // 2. Each inference call
    calls.forEach((c, idx) => {
      const executed = c.executed || [];
      const repairs = Math.max(0, (c.output_attempts || 1) - 1);
      const badge = c.safe_hold
        ? { text: "原地保持", tone: "red" }
        : (!executed.length && c.error)
          ? { text: "推理失败", tone: "red" }
          : repairs > 0
            ? { text: `自动修复 ${repairs} 次`, tone: "warn" }
            : c.safety_clamped
              ? { text: "安全限幅", tone: "warn" }
              : null;

      const facts = [
        { k: "动作步数", v: executed.length ? `${executed.length} 步 (${c.start_step}→${c.end_step})` : "未执行", tone: executed.length ? "" : "err" },
        { k: "API 耗时", v: secsShort(c.api_latency_s) },
        { k: "物理执行", v: secsShort(c.execution_s) },
      ];
      if (c.usage?.total_tokens != null) facts.push({ k: "Tokens", v: fmtTokens(c.usage.total_tokens) });
      if (c.safety_clamped) facts.push({ k: "安全限幅", v: "触发幅度限制", tone: "warn" });
      if (c.safe_hold) facts.push({ k: "原地保持", v: "无合法动作块", tone: "err" });

      const attempts = (c.attempts || []).map((a, aIdx) => {
        const isLast = aIdx === (c.attempts || []).length - 1;
        const ok = !a.error && a.finish_reason !== "error" && (isLast ? executed.length > 0 : false);
        const text = a.error || a.finish_reason === "error"
          ? `尝试 ${a.attempt} · ${shortAttemptReason(a)}`
          : ok
            ? `尝试 ${a.attempt} · 通过校验并执行 ${executed.length} 步动作块`
            : `尝试 ${a.attempt} · ${shortAttemptReason(a)}`;
        return { tone: (a.error || a.finish_reason === "error") ? "err" : ok ? "ok" : "", text, dur: secsShort(a.latency_s) };
      });

      const execByRow = new Map(executed.map((e) => [e.row, e]));
      const targets = c.targets || [];
      let table = null;
      if (!isJoint && targets.length) {
        const rows = targets.map((rawTarget, rIdx) => {
          const t = firstArm ? rawTarget?.[firstArm] : rawTarget;
          if (!Array.isArray(t) || t.length < 3) return null;
          const e = execByRow.get(rIdx);
          const m = (firstArm ? e?.measured?.arms?.[firstArm] : e?.measured)?.ee_pos;
          const errMm = m ? Math.hypot(t[0] - m[0], t[1] - m[1], t[2] - m[2]) * 1000 : null;
          return {
            step: e ? e.step : `r${rIdx + 1}`,
            x: Number(t[0]).toFixed(3),
            y: Number(t[1]).toFixed(3),
            z: Number(t[2]).toFixed(3),
            g: t[7] != null ? Number(t[7]).toFixed(2) : "—",
            err: errMm != null ? `${errMm.toFixed(1)}mm` : "—",
            clamped: Boolean(c.clamped?.[rIdx]),
          };
        }).filter(Boolean);
        if (rows.length) table = { headers: ["Step", "X (m)", "Y (m)", "Z (m)", "Grip", "误差"], rows };
      }

      const thumbs = nearestDirectImages(trace, c.end_step ?? c.start_step ?? 0);
      items.push({
        id: `d-call-${c.index}`,
        kind: "step",
        work: false,
        icon: "bolt",
        gutterTone: c.safe_hold || (!executed.length && c.error) ? "red" : "accent",
        stepNum: c.end_step ?? c.start_step ?? 0,
        lead: `推理 #${c.index}`,
        tail: executed.length
          ? ` · ${c.tool || "action"} · 执行 ${executed.length} 步 (${c.start_step}→${c.end_step})`
          : ` · 推理未执行 (${c.error ? "异常" : "空动作"})`,
        meta: secsShort(c.api_latency_s),
        badge,
        note: c.note ? `"${c.note}"` : (c.error ? String(c.error).slice(0, 96) : null),
        detail: {
          facts,
          attempts: attempts.length ? attempts : null,
          table,
          thumbs: thumbs.slice(0, 3),
          actions: [
            { label: "完整请求与回复", onClick: () => openInferenceModal(run, trace, idx) },
          ],
        },
      });

      const next = calls[idx + 1];
      if (next) {
        const obs = (next.observed_steps || []).join(", ");
        items.push({
          id: `d-wait-${c.index}`,
          kind: "step",
          work: true,
          icon: "clock",
          stepNum: next.start_step ?? c.end_step ?? 0,
          summary: obs ? `采集历史窗口帧 [${obs}] 并等待模型推理` : "等待下一轮视觉闭环推理",
          meta: `物理 ${secsShort(c.execution_s)} · 等待 ${secsShort(next.api_latency_s)}`,
        });
      }
    });

    // 3. Ending milestone & VLM verification card
    if (trace.ending) {
      const chain = trace.ending.chain || [];
      const v = trace.ending.verification;
      if (v && ((v.status === "completed" && v.backend === "vlm") || v.status === "failed")) {
        items.push({
          id: "d-verdict",
          kind: "verdict",
          work: false,
          icon: "shield",
          gutterTone: v.result === "success" ? "green" : v.status === "failed" ? "red" : "amber",
          stepNum: trace.totals?.steps ?? 0,
          verification: v,
        });
      }
      items.push({
        id: "d-end",
        timeSep: trace.t_end ? fmtHourMin(trace.t_end) : null,
        kind: "post",
        work: false,
        icon: "flag",
        gutterTone: run.status === "success" ? "green" : run.status === "error" ? "red" : "amber",
        stepNum: trace.totals?.steps ?? 0,
        dest: "运行摘要",
        preview: chain.join("\n") || "运行已结束。",
      });
    } else if (isActuallyLive) {
      const lc = trace.live_call;
      const anyStartupActive = items.some((it) => it.live);
      if (lc) {
        const modelName = lc.model || policy.model?.model || run.model || "模型";
        if (lc.phase === "executing") {
          items.push({
            id: `d-live-${lc.index}`,
            kind: "live_activity",
            work: false,
            live: true,
            icon: "spinner",
            gutterTone: "accent",
            stepNum: lc.current_step ?? lc.start_step ?? 0,
            lead: `推理 #${lc.index}`,
            tail: ` · 正在执行动作块（${lc.executed_steps || 0}/${lc.horizon || "?"} 步）`,
            badge: lc.api_latency_s != null ? { text: `API ${secsShort(lc.api_latency_s)}`, tone: "ok" } : { text: "执行中", tone: "accent" },
            liveSince: lc.execution_started_at || lc.started_at,
            livePrefix: "执行中 ",
            subtext: lc.note ? `模型意图：${lc.note}` : `从第 ${lc.start_step ?? 0} 步开始连续控制执行…`,
          });
        } else {
          const retrying = lc.phase === "retrying";
          items.push({
            id: `d-live-${lc.index}`,
            kind: "live_activity",
            work: false,
            live: true,
            icon: "spinner",
            gutterTone: retrying ? "amber" : "accent",
            stepNum: lc.start_step ?? 0,
            lead: `推理 #${lc.index}`,
            tail: retrying
              ? ` · 输出校验修复重试（第 ${lc.attempt}/${lc.max_attempts} 次）`
              : ` · 正在等待 ${modelName} 预测动作块`,
            badge: retrying ? { text: "重试中", tone: "warn" } : { text: "推理中", tone: "accent" },
            liveSince: lc.attempt_started_at || lc.started_at,
            livePrefix: "已等待 ",
            retryText: retrying && lc.last_error ? `上次回复未通过校验：${String(lc.last_error).slice(0, 140)}` : null,
            subtext: lc.observed_steps?.length
              ? `已发送历史观测帧 [${lc.observed_steps.join(", ")}] 与本体状态，等待模型输出 ${lc.tool || "action"} 动作块…`
              : "已发送当前多视角画面与本体状态，等待模型返回动作块…",
          });
        }
      } else if (!anyStartupActive) {
        items.push({
          id: "d-live",
          kind: "live_activity",
          work: false,
          live: true,
          icon: "spinner",
          gutterTone: "accent",
          lead: calls.length ? `已完成 ${calls.length} 轮推理` : "准备第 1 轮视觉闭环推理",
          tail: ` · 当前 ${trace.totals?.steps || 0} 控制步`,
          liveSince: trace.t0,
          livePrefix: "已耗时 ",
        });
      }
    }
    return items;
  }

  // ── Agent Runs projection (tools & code & teams) ─────────────────────────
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

    // Flatten completed round items into raw semantic records, then group consecutive observe/act calls.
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
        const isScript = c.name === "run_program" || c.executor === "script"
          || (c.nested && c.nested.length > 0) || c.arguments?.script != null || c.arguments?.code != null;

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

        if (isScript) {
          const code = c.arguments?.script || c.arguments?.code || (typeof c.arguments === "string" ? c.arguments : JSON.stringify(c.arguments, null, 2));
          const nested = c.nested || [];
          const facts = [];
          if (nested.length) facts.push({ k: "子调用", v: nested.map((n) => n.name).join(" → ") });
          if (c.duration_s != null) facts.push({ k: "耗时", v: secsShort(c.duration_s) });
          if (c.success === false) facts.push({ k: "状态", v: "脚本执行失败", tone: "err" });
          const attempts = nested.map((n, ni) => ({
            tone: n.success === false ? "err" : "ok",
            text: `${ni + 1}. ${n.name}${n.robot?.steps_executed != null ? ` (${n.robot.steps_executed} 步)` : ""}`,
            dur: secsShort(n.duration_s),
          }));
          const lastNestedStep = [...nested].reverse().find((n) => n.robot?.native_steps != null)?.robot?.native_steps ?? null;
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
              tail: nested.length ? ` · 运行控制脚本 · 含 ${nested.length} 次机器人调用` : " · 运行控制脚本",
              meta: secsShort(c.duration_s),
              badge: c.success === false ? { text: "失败", tone: "red" } : null,
              detail: {
                facts: facts.length ? facts : null,
                code: String(code || "").trim() || null,
                attempts: attempts.length ? attempts : null,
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
      // Collect run of same bucket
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

    // Live in-flight round (thinking / streaming / executing tools) — aligned in real time!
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
          const isScript = c.name === "run_program" || c.executor === "script"
            || (c.nested && c.nested.length > 0) || c.arguments?.script != null || c.arguments?.code != null;
          const facts = buildRobotFacts(c.robot);
          const kv = buildRobotKV(c);
          const nested = c.nested || [];
          const attempts = isScript && nested.length
            ? nested.map((n, ni) => ({
                tone: n.success === false ? "err" : (n.status === "running" || n.live) ? "" : "ok",
                text: `${ni + 1}. ${n.name}${n.live ? " · 执行中…" : (n.robot?.steps_executed != null ? ` (${n.robot.steps_executed} 步)` : "")}`,
                dur: n.duration_s != null ? secsShort(n.duration_s) : (n.live ? "…" : ""),
              }))
            : null;
          const code = isScript
            ? String(c.arguments?.script || c.arguments?.code || "").trim() || null
            : null;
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
            autoExpand: isRunning && (isScript || kv.length > 0),
            icon: isRunning ? "spinner" : isQueued || isPending ? "clock" : isFailed ? "bolt" : isScript ? "code" : "check",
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
          if (promptDetail.prompt_chars) parts.push(`系统提示词（${fmtChars(promptDetail.prompt_chars)}）`);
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

    // Final ending card (if not already emitted via finish, or when errors/verdicts exist)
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
        liveSince: promptStage?.at || trace.t0 || run.started_at,
        livePrefix: "已等待 ",
        subtext: run.verifying
          ? "轨迹已保存，VLM 验证器正在生成最终判定结果…"
          : "提示词与工具已就绪，正在等待 Agent 运行时写入本轮实时状态…",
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
    if (detail.table) {
      const tbl = el("table", { class: "tp-table" },
        el("thead", {}, el("tr", {}, ...detail.table.headers.map((hd) => el("th", { text: hd })))),
        el("tbody", {}, ...detail.table.rows.map((r) => el("tr", { class: r.clamped ? "clamped" : "" },
          el("td", { text: `#${r.step}${r.clamped ? " · 限幅" : ""}` }),
          el("td", { text: r.x }),
          el("td", { text: r.y }),
          el("td", { text: r.z }),
          el("td", { text: r.g }),
          el("td", { text: r.err }),
        ))),
      );
      box.append(el("div", { class: "tp-table-wrap" }, tbl));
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
    const tl = el("div", { class: "timeline" });
    tl.append(el("div", { class: "tl-hint", text: "实时启动追踪 · 正在拉起仿真容器与运行环境" }));
    if (run.started_at) tl.append(el("div", { class: "tl-time-sep", text: fmtHourMin(run.started_at) }));

    const failed = run.status === "failed";
    const kv = [
      ["目标场景", runSceneTag(run) || runTarget(run)],
      run.task ? ["场景任务", run.task] : null,
      run.model ? ["模型配置", `${run.model}${run.reasoning_effort ? ` · ${effortLabel(run.reasoning_effort)}` : ""}`] : null,
      run.method_id ? ["执行方式", run.method_id] : null,
      run.instruction ? [run.custom_instruction ? "自定义指令" : "任务指令", run.instruction] : null,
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
            el("span", { class: "tl-lead", text: failed ? `${runTarget(run)} 启动失败` : `正在启动 ${runTarget(run)} 评测进程与容器` }),
          ),
          el("div", { class: "tl-note-line", text: failed ? (run.error || "请查看启动日志排查原因") : "正在创建运行目录、拉起容器并等待仿真服务就绪…" }),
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
    const items = trace.kind === "direct"
      ? projectDirectTimeline(run, trace, uiState)
      : projectAgentTimeline(run, trace, uiState);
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
        if (it.stepNum != null && !["d-start", "a-start", "s-deploy", "s-observe", "s-prompt"].includes(it.id)) {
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

  // ── Deep Inspection Modals (Lossless round / inference view) ─────────────
  async function openInferenceModal(run, trace, idx) {
    const call = trace.calls[idx];
    openModal({
      title: `推理 #${call.index} · 控制步 ${call.start_step}→${call.end_step}`,
      render: async (body, tabs) => {
        put(body, el("div", { class: "s-muted", text: "正在读取完整推理记录…" }));
        let d;
        try {
          d = await api(`/api/trace/${encodeURIComponent(run.id)}/rounds/${idx}`);
        } catch (err) {
          put(body, el("div", { class: "notice error", text: err.message }));
          return;
        }
        const renderPart = (p) => p.type === "image"
          ? el("img", {
              src: traceFileUrl(run.id, p.path, 320),
              style: "width:140px;height:105px;object-fit:cover;border-radius:8px;border:1px solid var(--line);cursor:zoom-in;",
              onclick: () => openLightbox(traceFileUrl(run.id, p.path), p.path),
            })
          : el("pre", { class: "modal-pre", text: p.text ?? JSON.stringify(p, null, 2) });

        const views = {
          attempts: ["尝试与耗时", () => (d.attempts || []).map((a) => el("div", { class: `modal-item${a.error ? " bad" : ""}` },
            el("div", { class: "modal-item-head" },
              el("strong", { text: `第 ${a.attempt} 次尝试` }),
              el("span", { class: "s-muted", text: `${secsShort(a.latency_s)} · ${shortAttemptReason(a)} · ${fmtTokens(a.usage?.total_tokens)} tokens` }),
            ),
            a.error ? el("div", { style: "color:var(--red);font-size:12.5px;", text: String(a.error) }) : null,
            a.reasoning ? el("details", {}, el("summary", { class: "s-muted", text: `思考过程（${fmtInt(a.reasoning.length)} 字）` }), el("pre", { class: "modal-pre", text: a.reasoning })) : null,
            a.content && a.finish_reason !== "error" ? el("pre", { class: "modal-pre", text: a.content }) : null,
            a.tool_calls?.length ? el("pre", { class: "modal-pre", text: JSON.stringify(a.tool_calls, null, 2) }) : null,
          ))],
          input: ["模型输入", () => (d.messages || []).map((m) => el("div", { class: "modal-item" },
            el("div", { class: "modal-item-head" }, el("strong", { text: m.role || "message" })),
            typeof m.content === "string"
              ? el("pre", { class: "modal-pre", text: m.content })
              : el("div", { style: "display:flex;flex-direction:column;gap:8px;" }, ...(m.content || []).map(renderPart)),
          ))],
          output: ["原始参数与执行", () => [
            el("div", { class: "s-muted", text: "模型输出的原始参数：" }),
            el("pre", { class: "modal-pre", text: JSON.stringify(d.arguments, null, 2) }),
            el("div", { class: "s-muted", text: "每步目标与实测状态：" }),
            el("pre", { class: "modal-pre", text: JSON.stringify((d.executed || []).map((e) => ({ row: e.row + 1, step: e.step, target: d.targets?.[e.row], measured: e.measured })), null, 2) }),
          ]],
          tools: ["工具定义", () => [el("pre", { class: "modal-pre", text: JSON.stringify({ model: d.model, tool_choice: d.tool_choice, tools: d.tools }, null, 2) })]],
        };

        const showTab = (key) => {
          put(tabs, ...Object.entries(views).map(([k, [label]]) => el("button", {
            class: `modal-tab${k === key ? " active" : ""}`, type: "button", onclick: () => showTab(k), text: label,
          })));
          const content = views[key][1]();
          put(body, ...(Array.isArray(content) ? content : [content]));
          body.scrollTop = 0;
        };
        showTab("attempts");
      },
    });
  }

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
    openInferenceModal,
    openRoundModal,
    nearestDirectImages,
    nearestAgentImages,
  };
})();
