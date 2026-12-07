// EvoAB Studio v2 — Active run stage (center viewport + telemetry + outcome) & right inspector.
"use strict";

(function () {
  const Stage = {
    run: null,
    trace: null,
    videos: null,
    videoTrack: "",
    frameIdx: 0,
    follow: true,
    playing: false,
    speed: 1,
    playTimer: null,
    pollTimer: null,
    startPollTimer: null,
    tickTimer: null,
    arm: null,
    motionOpen: true,
    motionTab: "eef",
    detailsOpen: false,
    filterKey: false,
    inspectorOpen: true,
    expanded: new Set(),
    userToggled: new Set(),
    selectedStepId: null,
    launchLog: "",
    traceSeq: 0,
    traceLoadingId: null,
    traceReloadRequested: false,
    finalTraceFetchedKey: null,
  };

  function clearTracePoll() {
    if (Stage.pollTimer) {
      clearTimeout(Stage.pollTimer);
      Stage.pollTimer = null;
    }
  }

  function clearStartPoll() {
    if (Stage.startPollTimer) {
      clearTimeout(Stage.startPollTimer);
      Stage.startPollTimer = null;
    }
  }

  function clearLiveTick() {
    if (Stage.tickTimer) {
      clearInterval(Stage.tickTimer);
      Stage.tickTimer = null;
    }
  }

  function syncLiveTick() {
    if (Stage.run && isLive(Stage.run)) {
      if (!Stage.tickTimer) {
        Stage.tickTimer = setInterval(() => {
          if (!Stage.run || !isLive(Stage.run)) {
            clearLiveTick();
            return;
          }
          if (document.hidden) return;
          Steps.tickLiveTimers($("inspector"), Stage.trace);
          Steps.tickLiveTimers($("centerBody"), Stage.trace);
        }, 1000);
      }
    } else {
      clearLiveTick();
    }
  }

  function stopPlayback() {
    if (Stage.playTimer) {
      clearInterval(Stage.playTimer);
      Stage.playTimer = null;
    }
    Stage.playing = false;
  }

  function closeRun() {
    stopPlayback();
    clearTracePoll();
    clearStartPoll();
    clearLiveTick();
    Stage.traceSeq += 1;
    Stage.traceLoadingId = null;
    Stage.traceReloadRequested = false;
    Stage.finalTraceFetchedKey = null;
    Stage.run = null;
    Stage.trace = null;
    Stage.videos = null;
    Stage.videoTrack = "";
    Stage.launchLog = "";
  }

  function openRun(run) {
    const sameKey = Stage.run && (Stage.run.key === run.key || (Stage.run.launch_id && Stage.run.launch_id === run.launch_id));
    if (!sameKey) {
      closeRun();
      Stage.run = run;
      Stage.frameIdx = 0;
      Stage.follow = true;
      Stage.arm = null;
      Stage.expanded = new Set();
      Stage.userToggled = new Set();
      Stage.selectedStepId = null;
      Stage.inspectorOpen = true;
      Stage.videos = null;
      Stage.videoTrack = "";
    } else {
      const promoted = !Stage.run.id && Boolean(run.id);
      Stage.run = run;
      if (promoted) {
        clearStartPoll();
        Stage.trace = null;
        Stage.follow = true;
      }
    }

    syncLiveTick();
    renderActiveRun();
    if (run.id) {
      clearStartPoll();
      loadTraceForRun(run);
      loadVideosForRun(run);
    } else if (run.launch_id) {
      loadLaunchLogText(run);
      scheduleStartPoll(run);
    }
  }

  function syncRun(run) {
    if (!Stage.run) return;
    const same = Stage.run.key === run.key || (Stage.run.launch_id && Stage.run.launch_id === run.launch_id);
    if (!same) return;
    const promoted = !Stage.run.id && Boolean(run.id);
    const wasLive = isLive(Stage.run);
    const prevCleanupFailed = Boolean(Stage.run.cleanup_failed);
    const prevCleanupError = Stage.run.cleanup_error || null;
    Stage.run = run;
    syncLiveTick();
    if (promoted) {
      clearStartPoll();
      if (location.hash !== `#${run.key}`) history.replaceState(null, "", `#${run.key}`);
      Stage.trace = null;
      Stage.finalTraceFetchedKey = null;
      Stage.follow = true;
      loadTraceForRun(run);
      loadVideosForRun(run);
    } else if (!run.id && run.launch_id) {
      // Always re-render on status changes (e.g. starting -> failed) even if launchLog text is unchanged.
      renderActiveRun(true);
      loadLaunchLogText(run);
      scheduleStartPoll(run);
    } else {
      const becameTerminal = wasLive && !isLive(run);
      const staleLiveTrace = !isLive(run) && Boolean(Stage.trace?.live) && Stage.finalTraceFetchedKey !== run.key;
      const stalePendingVerif = Stage.trace?.ending?.verification?.status === "pending"
        && run.verification && run.verification.status !== "pending";
      const cleanupChanged = prevCleanupFailed !== Boolean(run.cleanup_failed)
        || prevCleanupError !== (run.cleanup_error || null);
      if (becameTerminal || staleLiveTrace || stalePendingVerif) {
        clearTracePoll();
        loadTraceForRun(run, { force: true, finalRefresh: !isLive(run) });
      } else if (cleanupChanged) {
        const existingCard = $("centerBody")?.querySelector(".outcome-card");
        if (existingCard && existingCard.parentNode) {
          existingCard.replaceWith(buildOutcomeCard(run, Stage.trace));
        } else {
          renderCenterStage();
        }
      }
      loadVideosForRun(run);
      renderHeaderAndInspector(true);
    }
  }

  function scheduleStartPoll(run) {
    clearStartPoll();
    if (!run || run.id || !run.launch_id || !isLive(run)) return;
    Stage.startPollTimer = setTimeout(async () => {
      Stage.startPollTimer = null;
      if (!Stage.run || Stage.run.id || Stage.run.launch_id !== run.launch_id || !isLive(Stage.run)) return;
      if (!document.hidden) {
        await Promise.all([
          loadLaunchLogText(Stage.run),
          App.refreshRuns().catch(() => {}),
        ]);
      }
      if (Stage.run && !Stage.run.id && Stage.run.launch_id === run.launch_id && isLive(Stage.run)) {
        scheduleStartPoll(Stage.run);
      }
    }, 1200);
  }

  async function loadLaunchLogText(run) {
    if (!run.launch_id) return;
    try {
      const data = await api(`/api/runs/${encodeURIComponent(run.launch_id)}/log`);
      if (Stage.run?.launch_id !== run.launch_id) return;
      const nextLog = data.log || "";
      if (nextLog === Stage.launchLog && Stage.launchLog !== "") return;
      Stage.launchLog = nextLog;
      renderHeaderAndInspector(true);
      renderCenterStage();
    } catch { /* ignore transient log fetch error */ }
  }

  async function loadVideosForRun(run) {
    if (!run.id || isLive(run) || run.simulated === false || Stage.videos !== null) return;
    try {
      const list = await api(`/api/trace/${encodeURIComponent(run.id)}/videos`);
      if (Stage.run?.id !== run.id) return;
      Stage.videos = Array.isArray(list) ? list : [];
      if (run.recording_only && Stage.videos.length && !(Stage.trace?.frames?.length)) {
        Stage.videoTrack = Stage.videos[0];
      }
      renderCenterStage();
    } catch {
      // Leave Stage.videos null so a later refresh can retry transient failures.
    }
  }

  function scheduleTracePoll(run) {
    clearTracePoll();
    if (Stage.run?.id !== run.id) return;
    if (isLive(Stage.run)) {
      Stage.pollTimer = setTimeout(() => {
        Stage.pollTimer = null;
        if (Stage.run?.id !== run.id || !isLive(Stage.run)) return;
        if (document.hidden) {
          scheduleTracePoll(Stage.run);
          return;
        }
        loadTraceForRun(Stage.run);
      }, 1200);
    }
  }

  async function loadTraceForRun(run, { force = false, finalRefresh = false } = {}) {
    if (Stage.traceLoadingId === run.id) {
      if (force) Stage.traceReloadRequested = true;
      return;
    }
    clearTracePoll();
    const seq = ++Stage.traceSeq;
    Stage.traceLoadingId = run.id;
    Stage.traceReloadRequested = false;
    const first = !Stage.trace;
    let data = null;
    try {
      data = await api(`/api/trace/${encodeURIComponent(run.id)}`);
    } catch (err) {
      if (seq === Stage.traceSeq) Stage.traceLoadingId = null;
      if (seq !== Stage.traceSeq || Stage.run?.id !== run.id) return;
      const body = $("centerBody");
      if (body && !Stage.trace) {
        put(body, el("div", { class: "run-stage" },
          el("div", { class: "notice error", text: `运行记录读取失败：${err.message}` })));
      }
      if (Stage.traceReloadRequested) {
        Stage.traceReloadRequested = false;
        loadTraceForRun(Stage.run, { finalRefresh: !isLive(Stage.run) });
        return;
      }
      scheduleTracePoll(run);
      return;
    }
    if (seq === Stage.traceSeq) Stage.traceLoadingId = null;
    if (seq !== Stage.traceSeq || Stage.run?.id !== run.id) return;
    if (typeof data.server_now === "number") {
      data._clockOffset = Date.now() / 1000 - data.server_now;
    }
    if (finalRefresh && !isLive(Stage.run)) {
      Stage.finalTraceFetchedKey = Stage.run.key;
    }
    Stage.trace = data;
    const frames = data.frames || [];
    if (first || (Stage.follow && !Stage.playing)) {
      Stage.frameIdx = Math.max(0, frames.length - 1);
    } else if (Stage.frameIdx >= frames.length) {
      Stage.frameIdx = Math.max(0, frames.length - 1);
    }

    renderActiveRun(true);
    if (!data.live && isLive(Stage.run)) {
      App.refreshRuns().catch(() => {});
    }
    if (Stage.traceReloadRequested) {
      Stage.traceReloadRequested = false;
      loadTraceForRun(Stage.run, { finalRefresh: !isLive(Stage.run) });
      return;
    }
    if (!isLive(Stage.run) && data.live && Stage.finalTraceFetchedKey !== Stage.run.key) {
      // Request started while live and settled after run turned terminal: fetch final trace once.
      loadTraceForRun(Stage.run, { finalRefresh: true });
      return;
    }
    scheduleTracePoll(run);
  }

  function renderActiveRun(autoFollow = false) {
    renderHeaderAndInspector(autoFollow);
    renderCenterStage();
  }

  function renderHeaderAndInspector(autoFollow = false) {
    const run = Stage.run;
    if (!run) return;
    const head = $("centerHeader");
    const titleWrap = $("centerTitleWrap");
    const headRight = $("centerHeaderRight");
    head.classList.remove("borderless");

    const title = runDisplayTitle(run);
    const sceneLabel = runSceneTag(run);
    const toolsBadge = typeof runToolsBadge === "function" ? runToolsBadge(run, Stage.trace) : run.method_id;

    put(titleWrap,
      el("span", { class: "ch-title", title, text: title }),
      sceneLabel ? el("span", { class: "ch-badge", text: sceneLabel }) : null,
      toolsBadge ? el("span", { class: "ch-badge", text: toolsBadge }) : null,
      run.custom_instruction ? el("span", { class: "ch-badge custom", text: "自定义指令" }) : null,
      run.archived ? el("span", { class: "ch-badge archived", text: "已归档" }) : null,
    );

    const canRerun = Boolean(run.integration && run.task && !run.robot);
    const live = isLive(run);
    put(headRight,
      canRerun ? el("button", {
        class: "chip-btn",
        type: "button",
        title: "保留当前环境、场景、方法与模型，重新编辑指令再运行一次",
        onclick: () => {
          stopPlayback();
          App.prefillFromRun(run);
        },
      }, ico("repeat"), el("span", { text: "同场景重跑" })) : null,
      !live ? el("button", {
        class: "icon-btn",
        type: "button",
        title: run.archived ? "取消归档（恢复到活跃列表）" : "归档该运行（保留磁盘文件）",
        "aria-label": run.archived ? "取消归档" : "归档",
        onclick: () => App.archiveRun(run, !run.archived),
      }, ico(run.archived ? "unarchive" : "archive")) : null,
      !live ? el("button", {
        class: "icon-btn danger",
        type: "button",
        title: "彻底删除该运行（释放磁盘空间）",
        "aria-label": "彻底删除",
        onclick: () => App.openDeleteRunModal(run),
      }, ico("trash")) : null,
      el("button", {
        class: `chip-btn${Stage.inspectorOpen ? " active" : ""}`,
        type: "button",
        onclick: () => {
          Stage.inspectorOpen = !Stage.inspectorOpen;
          renderHeaderAndInspector();
        },
      }, ico("panel"), el("span", { text: "执行记录" })),
    );

    renderInspector(autoFollow);
  }

  // ── Center Stage (User Instruction + Dual Cameras + Telemetry + Outcome) ──
  function resolveAgentFrame(trace, idx) {
    const frames = trace.frames || [];
    if (!frames.length) return null;
    const cur = frames[Math.max(0, Math.min(idx, frames.length - 1))];
    const relS = trace.t0 != null && cur.t != null ? Math.max(0, cur.t - trace.t0) : null;
    const callNow = (trace.calls || []).flatMap((c) => [c, ...(c.nested || [])]).find(
      (c) => c.started_at != null && cur.t != null && c.started_at <= cur.t + 0.5 && (c.finished_at == null || c.finished_at >= cur.t - 0.5),
    );
    const armEntries = Object.entries(cur.arms || {});
    let posText = "—";
    let gripText = "—";
    if (armEntries.length) {
      const [, arm] = armEntries.find(([n]) => n === Stage.arm) || armEntries[0];
      if (Array.isArray(arm?.position)) {
        posText = `(${arm.position.slice(0, 3).map((v) => Number(v).toFixed(3)).join(", ")}) m`;
      }
      if (arm?.gripper != null) {
        const g = Number(arm.gripper);
        gripText = `${g.toFixed(2)} (${g < 0.35 ? "闭合" : "张开"})`;
      }
    }
    return {
      cameras: cur.cameras || {},
      caption: cur.steps != null ? `Step ${cur.steps}` : `帧 ${idx + 1}`,
      clock: `${relS != null ? `+${fmtClock(relS)}` : "—"} · 帧 ${idx + 1}/${frames.length}`,
      phase: callNow ? `${callNow.name}` : (trace.ending ? "执行完成" : "场景采样"),
      pos: posText,
      grip: gripText,
    };
  }

  function renderCenterStage() {
    const run = Stage.run;
    const tr = Stage.trace;
    const body = $("centerBody");
    body.classList.remove("flush");
    if (!run) return;

    const instruction = run.instruction || tr?.instruction || (run.recording_only ? "归档录像回放" : runDisplayTitle(run));
    const toolsText = typeof runToolsBadge === "function" ? runToolsBadge(run, tr) : methodLabel(run.method);

    // 1. User Task Instruction Banner
    const banner = el("div", { class: "task-banner" },
      el("div", { class: "task-banner-top" },
        el("span", { class: "task-banner-label" },
          el("span", { text: "用户任务指令" }),
          run.custom_instruction
            ? el("span", { class: "ch-badge custom", text: "自定义指令" })
            : (!run.recording_only ? el("span", { class: "ch-badge", text: "场景默认任务" }) : null),
        ),
        el("span", {
          class: "task-banner-ref",
          text: `${run.started_at ? `发起于 ${fmtTime(run.started_at)}` : ""}${toolsText ? ` · ${toolsText}` : ""}`,
        }),
      ),
      el("div", { class: "task-banner-text", text: instruction }),
      !run.recording_only ? el("div", {
        class: "task-banner-ref",
        text: `场景初始环境：${runTarget(run)}${run.task ? ` / ${runTaskTitle(run)}` : ""}`,
      }) : null,
    );

    // 2. Large Multi-Camera Live / Replay Stage
    const frames = tr?.frames || [];
    const viewFrame = tr ? resolveAgentFrame(tr, Stage.frameIdx) : null;

    const stageHeadRight = el("div", { class: "stage-head-right" });
    if (Stage.videos?.length) {
      const sel = el("select", {
        class: "stage-select",
        "aria-label": "回放来源",
        onchange: (e) => {
          Stage.videoTrack = e.target.value;
          stopPlayback();
          renderCenterStage();
        },
      },
        (!run.recording_only || frames.length > 0) ? el("option", { value: "", selected: !Stage.videoTrack, text: "帧序列回放" }) : null,
        ...Stage.videos.map((v) => el("option", { value: v, selected: Stage.videoTrack === v, text: `录像 · ${v}` })),
      );
      stageHeadRight.append(sel);
    } else if (tr && frames.length) {
      stageHeadRight.append(el("span", { class: "task-banner-ref", text: "点击右侧「步骤」任意一步，画面同步跳转" }));
    }

    const stageCard = el("div", { class: "stage-card" },
      el("div", { class: "stage-head" },
        el("div", { class: "stage-head-left" },
          ico("eye"),
          el("span", { text: isLive(run) ? "场景实时视窗" : "场景实时 / 回放视窗" }),
          viewFrame ? el("span", { class: "stage-step-pill", text: viewFrame.caption }) : null,
        ),
        stageHeadRight,
      ),
    );

    if (Stage.videoTrack && run.id) {
      const videoUrl = `/api/trace/${encodeURIComponent(run.id)}/video?track=${encodeURIComponent(Stage.videoTrack)}`;
      stageCard.append(el("video", {
        class: "stage-video",
        src: videoUrl,
        controls: true,
        playsinline: true,
        preload: "metadata",
      }));
    } else if (viewFrame && Object.keys(viewFrame.cameras).length) {
      const camRank = (n) => ({ agentview: 0, static: 0, frontview: 1, sideview: 2, wrist: 5, gripper: 5, robot0_eye_in_hand: 5 }[n] ?? 3);
      const camEntries = Object.entries(viewFrame.cameras).sort(([a], [b]) => camRank(a) - camRank(b));
      const camsGrid = el("div", { class: "stage-cams", style: `--cams:${Math.min(camEntries.length, 3)}` });
      camEntries.forEach(([camName, relPath], idx) => {
        const previewSrc = traceFileUrl(run.id, relPath, 960);
        const fullSrc = traceFileUrl(run.id, relPath);
        const label = cameraLabel(camName, idx);
        camsGrid.append(el("div", {
          class: "stage-cam",
          onclick: () => openLightbox(fullSrc, `${runTarget(run)} · ${label} (${viewFrame.caption})`),
        },
          el("img", { src: previewSrc, alt: label }),
          el("span", { class: "stage-cam-label", text: `${camName} · ${label}` }),
        ));
      });
      stageCard.append(camsGrid);

      if (frames.length > 1) {
        const playBtn = el("button", {
          class: "vp-play",
          type: "button",
          title: Stage.playing ? "暂停回放" : "播放帧序列",
          onclick: togglePlayback,
        }, ico(Stage.playing ? "pause" : "play"));

        const range = el("input", {
          type: "range",
          class: "vp-range",
          min: 0,
          max: frames.length - 1,
          value: Stage.frameIdx,
          "aria-label": "回放进度",
          oninput: (e) => {
            stopPlayback();
            Stage.follow = false;
            Stage.frameIdx = Number(e.target.value);
            renderCenterStage();
          },
        });

        const speedBtn = el("button", {
          class: "vp-speed",
          type: "button",
          title: "切换播放倍速",
          onclick: () => {
            const order = [1, 2, 4];
            Stage.speed = order[(order.indexOf(Stage.speed) + 1) % order.length];
            if (Stage.playing) {
              stopPlayback();
              togglePlayback();
            } else {
              renderCenterStage();
            }
          },
          text: `${Stage.speed}×`,
        });

        stageCard.append(el("div", { class: "stage-scrubber" },
          playBtn, range, speedBtn,
          el("span", { class: "vp-clock", text: viewFrame.clock }),
        ));
      }

      // Physical Telemetry Bar
      const armsList = Object.keys(tr?.frames?.[Stage.frameIdx]?.arms || {});
      stageCard.append(el("div", { class: "telemetry-bar" },
        el("span", { class: "tel-item" }, el("span", { class: "tel-k", text: "当前阶段" }), el("span", { class: "tel-v", text: viewFrame.phase })),
        el("span", { class: "tel-item" }, el("span", { class: "tel-k", text: "末端 XYZ" }), el("span", { class: "tel-v", text: viewFrame.pos })),
        el("span", { class: "tel-item" }, el("span", { class: "tel-k", text: "夹爪" }), el("span", { class: "tel-v", text: viewFrame.grip })),
        armsList.length > 1 ? el("select", {
          class: "stage-select",
          style: "margin-left:auto;",
          onchange: (e) => { Stage.arm = e.target.value; renderCenterStage(); renderInspector(); },
        }, ...armsList.map((a) => el("option", { value: a, selected: Stage.arm === a, text: a === "left" ? "左臂" : a === "right" ? "右臂" : a }))) : null,
      ));
    } else if (run.live?.frame_url) {
      stageCard.append(
        el("div", { class: "stage-cams", style: "--cams:1" },
          el("div", { class: "stage-cam", onclick: () => openLightbox(run.live.frame_url, "实时预览画面") },
            el("img", { src: run.live.frame_url, alt: "实时预览画面" }),
            el("span", { class: "stage-cam-label", text: "实时监控预览" }),
          ),
        ),
        el("div", { class: "telemetry-bar" },
          el("span", { class: "tel-item" }, el("span", { class: "tel-k", text: "实时状态" }), el("span", { class: "tel-v", text: run.live.phase || "运行中" })),
          run.live.steps != null ? el("span", { class: "tel-item" }, el("span", { class: "tel-k", text: "已执行步数" }), el("span", { class: "tel-v", text: `${run.live.steps}${run.live.max_steps ? ` / ${run.live.max_steps}` : ""}` })) : null,
        ),
      );
    } else {
      const emptyMsg = !run.id
        ? (run.status === "starting" ? "正在启动场景容器与环境服务，首个观测帧就绪后会自动出现…" : "此次运行未生成运行目录，请查看下方启动日志。")
        : isLive(run)
          ? "仿真容器启动与场景复位中，Step 0 相机画面就绪后会自动出现…"
          : (tr ? "该运行没有可展示的相机图像帧。" : "正在读取场景画面与运行记录…");
      stageCard.append(el("div", { class: "stage-empty", text: emptyMsg }));
    }

    // 2.5. Robot Motion Trajectory & Joint Angles Chart (Target vs Actual)
    const motionCard = buildMotionCard(run, tr);

    // 3. Clean Outcome / Live Status Card
    const outcomeCard = buildOutcomeCard(run, tr);

    put(body, el("div", { class: "run-stage" }, banner, stageCard, motionCard, outcomeCard));
  }

  const MOTION_COLORS = ["#2563eb", "#d97706", "#16a34a", "#7c3aed", "#0891b2", "#db2777", "#4f46e5", "#0d9488"];

  function shortJointLabel(raw, idx) {
    if (!raw) return `J${idx + 1}`;
    const m = String(raw).match(/joint[_-]?(\d+)$/i);
    if (m) return `J${m[1]}`;
    return raw.length <= 10 ? raw : `J${idx + 1}`;
  }

  function fmtVec3(arr) {
    if (!Array.isArray(arr) || arr.length < 3) return "—";
    return `(${arr.slice(0, 3).map((v) => Number(v).toFixed(3)).join(", ")})`;
  }

  function fmtJointsShort(arr) {
    if (!Array.isArray(arr) || !arr.length) return "—";
    return `[${arr.map((v) => Number(v).toFixed(2)).join(", ")}]`;
  }

  function buildMotionCard(run, tr) {
    const motion = tr?.motion;
    if (!motion) return null;
    const armNames = motion.arms || [];
    const arm = (Stage.arm && armNames.includes(Stage.arm)) ? Stage.arm : (armNames[0] || "arm");
    const samples = (motion.samples || []).filter((s) => s.arms && s.arms[arm]);
    const targets = (motion.targets || []).filter((t) => t.arm === arm);

    const eefSamples = samples.filter((s) => Array.isArray(s.arms[arm]?.position) && s.arms[arm].position.length >= 3);
    const jointSamples = samples.filter((s) => Array.isArray(s.arms[arm]?.joints) && s.arms[arm].joints.length > 0);
    const eefTargets = targets.filter((t) =>
      (Array.isArray(t.target_position) && t.target_position.length >= 3)
      || (Array.isArray(t.requested_position) && t.requested_position.length >= 3),
    );
    const jointTargets = targets.filter((t) =>
      (Array.isArray(t.target_joints) && t.target_joints.length > 0)
      || (Array.isArray(t.requested_joints) && t.requested_joints.length > 0),
    );
    const hasEef = eefSamples.length >= 1 || eefTargets.length >= 1;
    const hasJoints = jointSamples.length >= 1 || jointTargets.length >= 1;
    if (!hasEef && !hasJoints && !targets.length) return null;

    // Auto-select an available tab when current tab has no data.
    let tab = Stage.motionTab || "eef";
    if (tab === "eef" && !hasEef) tab = hasJoints ? "joints" : "table";
    if (tab === "joints" && !hasJoints) tab = hasEef ? "eef" : "table";
    if (tab === "table" && !targets.length) tab = hasEef ? "eef" : "joints";

    const curFrame = (tr.frames || [])[Math.max(0, Math.min(Stage.frameIdx, (tr.frames || []).length - 1))];
    const curStep = curFrame?.steps ?? null;

    const posErrors = targets.map((t) => t.position_error_m).filter((v) => typeof v === "number" && Number.isFinite(v));
    const maxErrMm = posErrors.length ? Math.max(...posErrors) * 1000 : null;
    const avgErrMm = posErrors.length ? (posErrors.reduce((a, b) => a + b, 0) / posErrors.length) * 1000 : null;

    const card = el("div", { class: `stage-card motion-card${Stage.motionOpen ? "" : " collapsed"}` });

    const tabBtns = el("div", { class: "motion-tabs", role: "tablist" },
      hasEef ? el("button", {
        class: `motion-tab${tab === "eef" ? " active" : ""}`,
        type: "button",
        onclick: () => { Stage.motionTab = "eef"; Stage.motionOpen = true; renderCenterStage(); },
        text: "末端位姿 (XYZ + 夹爪)",
      }) : null,
      hasJoints ? el("button", {
        class: `motion-tab${tab === "joints" ? " active" : ""}`,
        type: "button",
        onclick: () => { Stage.motionTab = "joints"; Stage.motionOpen = true; renderCenterStage(); },
        text: `关节角 (${(jointSamples[0]?.arms[arm]?.joints || jointTargets[0]?.target_joints || jointTargets[0]?.requested_joints || []).length} DoF)`,
      }) : null,
      targets.length ? el("button", {
        class: `motion-tab${tab === "table" ? " active" : ""}`,
        type: "button",
        onclick: () => { Stage.motionTab = "table"; Stage.motionOpen = true; renderCenterStage(); },
        text: `目标 vs 实测 (${targets.length})`,
      }) : null,
    );

    const head = el("div", { class: "stage-head motion-head" },
      el("button", {
        class: "motion-title-btn",
        type: "button",
        onclick: () => { Stage.motionOpen = !Stage.motionOpen; renderCenterStage(); },
      },
        el("span", { class: `chev${Stage.motionOpen ? " open" : ""}` }, ico("chevron")),
        el("span", { text: "机械臂运动轨迹 · 目标 vs 实测" }),
        armNames.length > 1 ? el("span", { class: "stage-step-pill", text: arm === "left" ? "左臂" : arm === "right" ? "右臂" : arm }) : null,
      ),
      el("div", { class: "stage-head-right" },
        avgErrMm != null ? el("span", {
          class: `motion-kpi${maxErrMm > 15 ? " warn" : ""}`,
          title: `平均位置误差 ${avgErrMm.toFixed(1)} mm · 最大 ${maxErrMm.toFixed(1)} mm`,
          text: `均误差 ${avgErrMm.toFixed(1)} mm · 最大 ${maxErrMm.toFixed(1)} mm`,
        }) : null,
        tabBtns,
      ),
    );
    card.append(head);

    if (!Stage.motionOpen) return card;

    const body = el("div", { class: "motion-body" });
    if (tab === "table") {
      body.append(renderMotionTable(targets, curStep));
    } else {
      const readout = el("div", { class: "motion-readout" },
        el("span", { class: "motion-legend" },
          el("span", { class: "ml-item" }, el("i", { class: "ml-line" }), el("span", { text: "实测轨迹" })),
          el("span", { class: "ml-item" }, el("i", { class: "ml-dot" }), el("span", { text: "期望目标" })),
          el("span", { class: "ml-item" }, el("i", { class: "ml-dot warn" }), el("span", { text: "误差偏大 / 限幅" })),
          el("span", { class: "ml-item" }, el("i", { class: "ml-cursor" }), el("span", { text: "当前画面" })),
        ),
        el("span", { class: "motion-hover-info", text: "点击曲线可跳转到对应控制步画面" }),
      );
      body.append(readout);
      const hoverInfo = readout.querySelector(".motion-hover-info");
      if (tab === "eef") {
        body.append(renderEefChartSvg(eefSamples, targets, curStep, arm, hoverInfo));
      } else {
        const jointNames = (motion.joint_names || {})[arm] || [];
        body.append(renderJointChartSvg(jointSamples, targets, jointNames, curStep, arm, hoverInfo));
      }
    }
    card.append(body);
    return card;
  }

  function renderEefChartSvg(samples, targets, curStep, arm, hoverInfo) {
    const allSteps = [
      ...samples.map((s) => s.step),
      ...targets.map((t) => t.step),
      ...(curStep != null ? [curStep] : []),
    ].filter((v) => typeof v === "number" && Number.isFinite(v));
    const maxStep = Math.max(1, ...allSteps);
    const W = 720, padL = 82, padR = 14, padT = 8, padB = 20;
    const laneH = 56, gripH = 42;
    const lanes = [
      { label: "X (m)", idx: 0, color: MOTION_COLORS[0] },
      { label: "Y (m)", idx: 1, color: MOTION_COLORS[1] },
      { label: "Z (m)", idx: 2, color: MOTION_COLORS[2] },
    ];
    const H = padT + lanes.length * laneH + gripH + padB;
    const X = (step) => padL + ((W - padL - padR) * Math.max(0, Math.min(maxStep, step))) / maxStep;
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.setAttribute("class", "motion-svg");
    const add = (tag, attrs, text) => {
      const node = document.createElementNS(ns, tag);
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
      if (text != null) node.textContent = text;
      svg.appendChild(node);
      return node;
    };

    // Subtle call markers for each target step.
    const seenMarks = new Set();
    for (const t of targets) {
      if (t.start_step != null && t.start_step < t.step) {
        const x1 = X(t.start_step), x2 = X(t.step);
        add("rect", { x: x1.toFixed(1), y: padT, width: Math.max(1, x2 - x1).toFixed(1), height: H - padT - padB, class: "mc-span" });
      }
      if (!seenMarks.has(t.step)) {
        seenMarks.add(t.step);
        const x = X(t.step).toFixed(1);
        add("line", { x1: x, x2: x, y1: padT, y2: H - padB, class: "mc-callmark" });
      }
    }

    // X / Y / Z lanes.
    lanes.forEach((lane, li) => {
      const top = padT + li * laneH;
      const vals = [
        ...samples.map((s) => s.arms[arm].position[lane.idx]),
        ...targets.filter((t) => Array.isArray(t.target_position)).map((t) => t.target_position[lane.idx]),
        ...targets.filter((t) => Array.isArray(t.requested_position)).map((t) => t.requested_position[lane.idx]),
        ...targets.filter((t) => Array.isArray(t.actual_position)).map((t) => t.actual_position[lane.idx]),
      ].filter((v) => typeof v === "number" && Number.isFinite(v));
      let lo = vals.length ? Math.min(...vals) : -0.1;
      let hi = vals.length ? Math.max(...vals) : 0.1;
      if (hi - lo < 0.02) { const mid = (lo + hi) / 2; lo = mid - 0.015; hi = mid + 0.015; }
      else { const pad = (hi - lo) * 0.12; lo -= pad; hi += pad; }
      const Y = (v) => top + laneH - 7 - ((laneH - 14) * (v - lo)) / (hi - lo);

      add("line", { x1: padL, x2: W - padR, y1: top + laneH, y2: top + laneH, class: "mc-grid" });
      add("text", { x: 6, y: top + 14, class: "mc-lbl", fill: lane.color }, lane.label);
      add("text", { x: padL - 5, y: top + 14, class: "mc-tick", "text-anchor": "end" }, hi.toFixed(2));
      add("text", { x: padL - 5, y: top + laneH - 5, class: "mc-tick", "text-anchor": "end" }, lo.toFixed(2));

      const laneSamples = samples.filter((s) => typeof s.arms[arm].position[lane.idx] === "number" && Number.isFinite(s.arms[arm].position[lane.idx]));
      if (laneSamples.length >= 2) {
        add("polyline", {
          points: laneSamples.map((s) => `${X(s.step).toFixed(1)},${Y(s.arms[arm].position[lane.idx]).toFixed(1)}`).join(" "),
          class: "mc-meas",
          stroke: lane.color,
        });
      }
      if (laneSamples.length <= 40) {
        for (const s of laneSamples) {
          add("circle", {
            cx: X(s.step).toFixed(1),
            cy: Y(s.arms[arm].position[lane.idx]).toFixed(1),
            r: 2.1,
            fill: lane.color,
            class: "mc-meas-pt",
          });
        }
      }
      for (const t of targets) {
        const plotPos = Array.isArray(t.target_position) ? t.target_position : (Array.isArray(t.requested_position) ? t.requested_position : null);
        if (!plotPos) continue;
        const reqOnly = !Array.isArray(t.target_position) && Array.isArray(t.requested_position);
        const tx = X(t.step);
        const ty = Y(plotPos[lane.idx]);
        const isWarn = reqOnly || t.clamped || (t.position_error_m != null && t.position_error_m > 0.015) || t.pose_reached === false;
        const actArr = Array.isArray(t.actual_position) ? t.actual_position : null;
        if (actArr && !reqOnly) {
          const ay = Y(actArr[lane.idx]);
          if (Math.abs(ty - ay) > 1.5) {
            add("line", {
              x1: tx.toFixed(1), x2: tx.toFixed(1),
              y1: ay.toFixed(1), y2: ty.toFixed(1),
              class: `mc-err-link${isWarn ? " warn" : ""}`,
              stroke: isWarn ? "#dc2626" : lane.color,
            });
          }
        }
        add("circle", {
          cx: tx.toFixed(1), cy: ty.toFixed(1), r: isWarn ? 3.8 : 3.3,
          class: `mc-tgt${isWarn ? " warn" : ""}${reqOnly ? " requested" : ""}`,
          stroke: isWarn ? "#dc2626" : lane.color,
        });
      }
    });

    // Gripper lane (0 = closed, 1 = open).
    const gTop = padT + lanes.length * laneH;
    const gColor = MOTION_COLORS[3];
    const gY = (v) => gTop + gripH - 6 - (gripH - 14) * Math.max(0, Math.min(1, v));
    add("line", { x1: padL, x2: W - padR, y1: gTop + gripH, y2: gTop + gripH, class: "mc-grid" });
    add("text", { x: 6, y: gTop + 14, class: "mc-lbl", fill: gColor }, "夹爪");
    add("text", { x: padL - 5, y: gTop + 14, class: "mc-tick", "text-anchor": "end" }, "1 开");
    add("text", { x: padL - 5, y: gTop + gripH - 5, class: "mc-tick", "text-anchor": "end" }, "0 闭");
    const gSamples = samples.filter((s) => s.arms[arm]?.gripper != null);
    if (gSamples.length >= 2) {
      add("polyline", {
        points: gSamples.map((s) => `${X(s.step).toFixed(1)},${gY(s.arms[arm].gripper).toFixed(1)}`).join(" "),
        class: "mc-meas",
        stroke: gColor,
      });
    }
    for (const t of targets) {
      if (t.target_gripper == null) continue;
      add("circle", {
        cx: X(t.step).toFixed(1),
        cy: gY(t.target_gripper).toFixed(1),
        r: 3.1,
        class: "mc-tgt",
        stroke: gColor,
      });
    }

    // X-axis step ticks + active playhead cursor + hover crosshair.
    add("text", { x: padL, y: H - 5, class: "mc-tick" }, "Step 0");
    if (maxStep >= 4) {
      add("text", { x: X(Math.round(maxStep / 2)).toFixed(1), y: H - 5, class: "mc-tick", "text-anchor": "middle" }, `Step ${Math.round(maxStep / 2)}`);
    }
    add("text", { x: W - padR, y: H - 5, class: "mc-tick", "text-anchor": "end" }, `Step ${maxStep}`);

    if (curStep != null) {
      const cx = X(curStep).toFixed(1);
      add("line", { x1: cx, x2: cx, y1: padT, y2: H - padB, class: "mc-cursor" });
    }
    const hoverLine = add("line", { x1: 0, x2: 0, y1: padT, y2: H - padB, class: "mc-hover-line", visibility: "hidden" });

    attachMotionSvgEvents(svg, {
      W, padL, padR, maxStep, hoverLine, hoverInfo,
      describeStep: (step) => {
        const s = nearestByStep(samples, step);
        const t = nearestByStep(
          targets.filter((x) => Array.isArray(x.target_position) || Array.isArray(x.requested_position)),
          step,
          8,
        );
        const parts = [`Step ${s ? s.step : step}`];
        if (s?.arms[arm]?.position) parts.push(`实测 ${fmtVec3(s.arms[arm].position)} m`);
        if (t?.target_position) {
          parts.push(`目标 ${fmtVec3(t.target_position)} m`);
          if (t.position_error_m != null) parts.push(`误差 ${(t.position_error_m * 1000).toFixed(1)} mm`);
        } else if (t?.requested_position) {
          parts.push(`请求目标(限幅前) ${fmtVec3(t.requested_position)} m`);
        }
        if (s?.arms[arm]?.gripper != null) parts.push(`夹爪 ${Number(s.arms[arm].gripper).toFixed(2)}`);
        return parts.join(" · ");
      },
    });
    return svg;
  }

  function renderJointChartSvg(samples, targets, jointNames, curStep, arm, hoverInfo) {
    const nJoints = Math.max(
      samples[0]?.arms[arm]?.joints?.length || 0,
      targets.find((t) => Array.isArray(t.target_joints))?.target_joints?.length || 0,
      targets.find((t) => Array.isArray(t.requested_joints))?.requested_joints?.length || 0,
    );
    if (!nJoints) return el("div", { class: "s-muted", style: "padding:12px;", text: "暂无关节角记录。" });

    const allSteps = [
      ...samples.map((s) => s.step),
      ...targets.map((t) => t.step),
      ...(curStep != null ? [curStep] : []),
    ].filter((v) => typeof v === "number" && Number.isFinite(v));
    const maxStep = Math.max(1, ...allSteps);
    const W = 720, padL = 62, padR = 14, padT = 8, padB = 20;
    const laneH = 44;
    const H = padT + nJoints * laneH + padB;
    const X = (step) => padL + ((W - padL - padR) * Math.max(0, Math.min(maxStep, step))) / maxStep;
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.setAttribute("class", "motion-svg");
    const add = (tag, attrs, text) => {
      const node = document.createElementNS(ns, tag);
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
      if (text != null) node.textContent = text;
      svg.appendChild(node);
      return node;
    };

    const seenMarks = new Set();
    for (const t of targets) {
      if (!seenMarks.has(t.step)) {
        seenMarks.add(t.step);
        const x = X(t.step).toFixed(1);
        add("line", { x1: x, x2: x, y1: padT, y2: H - padB, class: "mc-callmark" });
      }
    }

    for (let ji = 0; ji < nJoints; ji++) {
      const top = padT + ji * laneH;
      const color = MOTION_COLORS[ji % MOTION_COLORS.length];
      const lbl = shortJointLabel(jointNames[ji], ji);
      const vals = [
        ...samples.map((s) => s.arms[arm].joints[ji]),
        ...targets.filter((t) => Array.isArray(t.target_joints) && t.target_joints.length > ji).map((t) => t.target_joints[ji]),
        ...targets.filter((t) => Array.isArray(t.requested_joints) && t.requested_joints.length > ji).map((t) => t.requested_joints[ji]),
        ...targets.filter((t) => Array.isArray(t.actual_joints) && t.actual_joints.length > ji).map((t) => t.actual_joints[ji]),
      ].filter((v) => typeof v === "number" && Number.isFinite(v));
      let lo = vals.length ? Math.min(...vals) : -1;
      let hi = vals.length ? Math.max(...vals) : 1;
      if (hi - lo < 0.08) { const mid = (lo + hi) / 2; lo = mid - 0.06; hi = mid + 0.06; }
      else { const pad = (hi - lo) * 0.14; lo -= pad; hi += pad; }
      const Y = (v) => top + laneH - 6 - ((laneH - 12) * (v - lo)) / (hi - lo);

      add("line", { x1: padL, x2: W - padR, y1: top + laneH, y2: top + laneH, class: "mc-grid" });
      add("text", { x: 6, y: top + 14, class: "mc-lbl", fill: color }, lbl);
      add("text", { x: padL - 5, y: top + 13, class: "mc-tick", "text-anchor": "end" }, `${hi.toFixed(2)}`);
      add("text", { x: padL - 5, y: top + laneH - 4, class: "mc-tick", "text-anchor": "end" }, `${lo.toFixed(2)}`);

      const jSamples = samples.filter((s) => typeof s.arms[arm]?.joints?.[ji] === "number" && Number.isFinite(s.arms[arm].joints[ji]));
      if (jSamples.length >= 2) {
        add("polyline", {
          points: jSamples.map((s) => `${X(s.step).toFixed(1)},${Y(s.arms[arm].joints[ji]).toFixed(1)}`).join(" "),
          class: "mc-meas",
          stroke: color,
        });
      }
      if (jSamples.length <= 40) {
        for (const s of jSamples) {
          add("circle", { cx: X(s.step).toFixed(1), cy: Y(s.arms[arm].joints[ji]).toFixed(1), r: 1.9, fill: color, class: "mc-meas-pt" });
        }
      }
      for (const t of targets) {
        const plotJ = Array.isArray(t.target_joints) ? t.target_joints : (Array.isArray(t.requested_joints) ? t.requested_joints : null);
        if (!plotJ || plotJ.length <= ji) continue;
        const reqOnly = !Array.isArray(t.target_joints) && Array.isArray(t.requested_joints);
        const tx = X(t.step);
        const ty = Y(plotJ[ji]);
        const isWarn = reqOnly || t.clamped || (t.joint_error_rad != null && t.joint_error_rad > 0.05);
        if (!reqOnly && Array.isArray(t.actual_joints) && t.actual_joints.length > ji) {
          const ay = Y(t.actual_joints[ji]);
          if (Math.abs(ty - ay) > 1.5) {
            add("line", {
              x1: tx.toFixed(1), x2: tx.toFixed(1),
              y1: ay.toFixed(1), y2: ty.toFixed(1),
              class: `mc-err-link${isWarn ? " warn" : ""}`,
              stroke: isWarn ? "#dc2626" : color,
            });
          }
        }
        add("circle", {
          cx: tx.toFixed(1), cy: ty.toFixed(1), r: 3.2,
          class: `mc-tgt${isWarn ? " warn" : ""}${reqOnly ? " requested" : ""}`,
          stroke: isWarn ? "#dc2626" : color,
        });
      }
    }

    add("text", { x: padL, y: H - 5, class: "mc-tick" }, "Step 0 (单位 rad)");
    if (maxStep >= 4) {
      add("text", { x: X(Math.round(maxStep / 2)).toFixed(1), y: H - 5, class: "mc-tick", "text-anchor": "middle" }, `Step ${Math.round(maxStep / 2)}`);
    }
    add("text", { x: W - padR, y: H - 5, class: "mc-tick", "text-anchor": "end" }, `Step ${maxStep}`);

    if (curStep != null) {
      const cx = X(curStep).toFixed(1);
      add("line", { x1: cx, x2: cx, y1: padT, y2: H - padB, class: "mc-cursor" });
    }
    const hoverLine = add("line", { x1: 0, x2: 0, y1: padT, y2: H - padB, class: "mc-hover-line", visibility: "hidden" });

    attachMotionSvgEvents(svg, {
      W, padL, padR, maxStep, hoverLine, hoverInfo,
      describeStep: (step) => {
        const s = nearestByStep(samples, step);
        const jArr = s?.arms[arm]?.joints;
        if (!jArr) return `Step ${step}`;
        const summary = jArr.map((v, i) => `${shortJointLabel(jointNames[i], i)}=${v.toFixed(2)}`).join(" ");
        return `Step ${s.step} (rad) · ${summary}`;
      },
    });
    return svg;
  }

  function nearestByStep(list, step, maxDist = Infinity) {
    let best = null, bestDist = Infinity;
    for (const item of list) {
      const d = Math.abs(item.step - step);
      if (d < bestDist && d <= maxDist) { bestDist = d; best = item; }
    }
    return best;
  }

  function attachMotionSvgEvents(svg, { W, padL, padR, maxStep, hoverLine, hoverInfo, describeStep }) {
    const stepFromEvent = (e) => {
      const box = svg.getBoundingClientRect();
      if (!box.width) return { step: 0, vx: padL };
      const vx = ((e.clientX - box.left) / box.width) * W;
      const frac = Math.max(0, Math.min(1, (vx - padL) / (W - padL - padR)));
      return { step: Math.round(frac * maxStep), vx: padL + frac * (W - padL - padR) };
    };
    svg.addEventListener("mousemove", (e) => {
      const { step, vx } = stepFromEvent(e);
      hoverLine.setAttribute("x1", vx.toFixed(1));
      hoverLine.setAttribute("x2", vx.toFixed(1));
      hoverLine.setAttribute("visibility", "visible");
      if (hoverInfo) hoverInfo.textContent = describeStep(step);
    });
    svg.addEventListener("mouseleave", () => {
      hoverLine.setAttribute("visibility", "hidden");
      if (hoverInfo) hoverInfo.textContent = "点击曲线可跳转到对应控制步画面";
    });
    svg.addEventListener("click", (e) => {
      const { step } = stepFromEvent(e);
      jumpToStep(step);
    });
  }

  function renderMotionTable(targets, curStep) {
    if (!targets.length) {
      return el("div", { class: "s-muted", style: "padding:12px;", text: "本次运行暂无运动目标记录。" });
    }
    const rows = targets.map((t, i) => {
      const hasPos = Array.isArray(t.target_position);
      const hasReqPos = !hasPos && Array.isArray(t.requested_position);
      const hasJ = Array.isArray(t.target_joints);
      const hasReqJ = !hasJ && Array.isArray(t.requested_joints);
      const tgtText = hasPos
        ? fmtVec3(t.target_position)
        : (hasReqPos
          ? `请求 ${fmtVec3(t.requested_position)}`
          : (hasJ
            ? fmtJointsShort(t.target_joints)
            : (hasReqJ
              ? `请求 ${fmtJointsShort(t.requested_joints)}`
              : (t.target_gripper != null ? `夹爪 ${t.target_gripper.toFixed(2)}` : "—"))));
      const tgtTitle = (hasReqPos || hasReqJ)
        ? `限幅前请求目标（历史记录未保存限幅后实际下发值）：${tgtText}`
        : tgtText;
      const actText = (hasPos || hasReqPos)
        ? fmtVec3(t.actual_position)
        : ((hasJ || hasReqJ)
          ? fmtJointsShort(t.actual_joints)
          : (t.actual_gripper != null ? `夹爪 ${t.actual_gripper.toFixed(2)}` : "—"));
      const errText = t.position_error_m != null
        ? `${(t.position_error_m * 1000).toFixed(1)} mm`
        : (t.joint_error_rad != null ? `${t.joint_error_rad.toFixed(3)} rad` : "—");
      const warn = t.clamped || (t.position_error_m != null && t.position_error_m > 0.015) || (t.joint_error_rad != null && t.joint_error_rad > 0.05) || t.pose_reached === false;
      const statusLabel = (hasReqPos || hasReqJ)
        ? "已限幅(请求值)"
        : (t.clamped
          ? "已限幅"
          : (t.pose_reached === false ? "未到位" : (t.pose_reached === true ? "已到位" : (t.stop_reason === "chunk_completed" ? "已执行" : (t.stop_reason || "—")))));
      const active = curStep != null && Math.abs(t.step - curStep) <= 1;
      const cmdLabel = t.representation ? `${t.name} (${t.representation})` : t.name;
      const stepLabel = t.start_step != null && t.start_step !== t.step ? `${t.start_step}→${t.step}` : String(t.step);
      return el("tr", {
        class: `${active ? "current" : ""}${warn ? " warn-row" : ""}`,
        title: "点击跳转到该控制步的相机画面",
        onclick: () => jumpToStep(t.step),
      },
        el("td", { text: String(i + 1) }),
        el("td", {}, el("button", {
          type: "button",
          class: "motion-step-btn",
          title: `跳转到 Step ${t.step} 的相机画面`,
          onclick: (e) => { e.stopPropagation(); jumpToStep(t.step); },
          text: stepLabel,
        })),
        el("td", { text: cmdLabel }),
        el("td", { class: warn ? "warn-cell" : "", text: errText }),
        el("td", {}, el("span", { class: `tl-badge ${warn ? "warn" : "ok"}`, text: statusLabel })),
        el("td", { class: "vec-cell", title: tgtTitle, text: tgtText }),
        el("td", { class: "vec-cell", title: actText, text: actText }),
      );
    });
    return el("div", { class: "motion-table-wrap" },
      el("table", { class: "motion-table" },
        el("thead", {}, el("tr", {},
          el("th", { text: "#" }),
          el("th", { text: "步数" }),
          el("th", { text: "命令" }),
          el("th", { text: "误差" }),
          el("th", { text: "状态" }),
          el("th", { text: "期望目标" }),
          el("th", { text: "实际位置" }),
        )),
        el("tbody", {}, ...rows),
      ),
    );
  }

  function jumpToStep(stepNum, eventSeq = null) {
    const tr = Stage.trace;
    const frames = tr?.frames || [];
    if (!frames.length) return;
    stopPlayback();
    Stage.follow = false;
    Stage.videoTrack = "";
    let bestIdx = -1;
    if (eventSeq != null) {
      bestIdx = frames.findIndex((f) => f.event_seq === eventSeq);
    }
    if (bestIdx < 0 && stepNum != null) {
      bestIdx = frames.findIndex((f) => f.steps != null && f.steps >= stepNum);
      if (bestIdx < 0) bestIdx = frames.length - 1;
    }
    if (bestIdx >= 0) {
      Stage.frameIdx = bestIdx;
      renderCenterStage();
    }
  }

  function buildVerificationBox(v, run = null) {
    if (!v) return null;
    if (v.status === "pending") {
      if (run?.verifying) return null;
      return el("div", { class: "verdict-box warn" },
        el("div", { class: "verdict-box-head" },
          el("span", { class: "verdict-title" }, ico("shield"), el("span", { text: "VLM 视觉验证未完成" })),
        ),
        el("div", { class: "verdict-lesson", text: "验证任务尚未写入结论，运行进程已退出。" }),
      );
    }
    if (v.status !== "completed" && v.status !== "failed") return null;
    if (v.status === "completed" && v.backend === "skipped") return null;
    const labelMap = { success: "判定通过", failure: "判定未完成", insufficient_evidence: "证据不足" };
    const title = v.status === "failed"
      ? "VLM 视觉验证失败"
      : `VLM 视觉验证 · ${labelMap[v.result] || v.result || "已完成"}`;
    const boxTone = v.status === "failed" || v.result === "failure"
      ? "bad"
      : (v.result === "success" ? "ok" : "warn");
    const meta = [
      v.model || v.preset || null,
      v.images_reviewed ? `审阅 ${v.images_reviewed} 图` : null,
      v.latency_s != null ? `${Number(v.latency_s).toFixed(1)}s` : null,
    ].filter(Boolean).join(" · ");

    const box = el("div", { class: `verdict-box ${boxTone}` },
      el("div", { class: "verdict-box-head" },
        el("span", { class: "verdict-title" }, ico("shield"), el("span", { text: title })),
        meta ? el("span", { class: "verdict-meta", text: meta }) : null,
      ),
      v.failure_reason ? el("div", { class: "verdict-reason", text: v.failure_reason }) : null,
      v.lesson && v.lesson !== "No lesson generated."
        ? el("div", { class: "verdict-lesson", text: `建议：${v.lesson}` })
        : null,
    );

    const evidence = Array.isArray(v.evidence) ? v.evidence : [];
    const chips = evidence
      .filter((ev) => ev && (ev.native_step != null || ev.tool_name || ev.event_seq != null))
      .filter((ev) => ev.field !== "outcome.task_success")
      .slice(0, 8);
    if (chips.length) {
      box.append(el("div", { class: "verdict-evidence-row" },
        ...chips.map((ev) => {
          const isCam = ev.native_step != null;
          const text = isCam
            ? `证据帧 · 步 ${ev.native_step}`
            : (ev.tool_name ? `${ev.tool_name} #${ev.event_seq}` : `事件 #${ev.event_seq}`);
          if (isCam) {
            return el("button", {
              class: "evidence-chip is-frame",
              type: "button",
              title: `点击跳转左侧多视角视窗至步 ${ev.native_step}`,
              onclick: () => jumpToStep(ev.native_step, ev.event_seq),
            }, ico("eye"), el("span", { text }));
          }
          return el("span", {
            class: "evidence-chip is-static",
            title: `引用的轨迹事件 #${ev.event_seq}`,
          }, ico("bolt"), el("span", { text }));
        }),
      ));
    }
    return box;
  }

  function buildOutcomeCard(run, tr) {
    const ending = tr?.ending;
    const traceVerif = ending?.verification || null;
    const runVerif = run.verification || null;
    const verification = (traceVerif?.status === "pending" && runVerif && runVerif.status !== "pending")
      ? runVerif
      : (traceVerif || runVerif);
    const vlmVerdict = run.verdict_source === "vlm"
      || (verification?.status === "completed" && verification?.backend === "vlm" && run.task_success == null);
    let tone = "neutral";
    let headline = RUN_STATUS[run.status] || run.status;
    let verdictTag = "";
    const lines = [];

    if (isLive(run)) {
      tone = "running";
      const liveAct = Steps.describeLiveActivity(run, tr);
      if (run.verifying) {
        headline = liveAct?.headline || "VLM 视觉验证中：正在审阅采样画面与执行记录";
        verdictTag = "自动判分中";
        lines.push(liveAct?.detail || "运行已结束并封存轨迹，共用 VLM 验证器正在根据你的任务指令逐批审阅多视角画面并生成判定结论。");
      } else {
        headline = liveAct?.headline || (run.status === "starting"
          ? "启动中：正在准备 Benchmark 场景容器与环境服务"
          : `运行中：已进行 ${(tr?.rounds || []).filter((r) => r.complete !== false).length} 轮模型调用`);
        verdictTag = run.live?.steps != null
          ? `步数 ${run.live.steps}${run.live.max_steps ? `/${run.live.max_steps}` : ""}`
          : (liveAct?.short || "实时同步中");
        if (liveAct?.detail) lines.push(liveAct.detail);
        if (run.simulated === false) {
          lines.push("「停止」仅中断本地运行进程，真机请使用硬件停止控件并确认机器人已停止运动。");
        }
      }
    } else if (run.status === "success") {
      tone = "ok";
      headline = vlmVerdict ? "执行完成：任务成功（VLM 视觉判定）" : "执行完成：任务成功";
      verdictTag = vlmVerdict ? "VLM 视觉判定通过" : "环境原生验证通过";
    } else if (run.status === "unverified") {
      tone = verification?.status === "failed" ? "warn" : (run.custom_instruction ? "neutral" : "warn");
      headline = verification?.status === "failed"
        ? "执行结束（VLM 验证失败）"
        : (vlmVerdict ? "执行结束（VLM 判定证据不足）" : (run.custom_instruction ? "执行结束（自定义指令 · 未判定）" : "执行结束（未判定）"));
      verdictTag = verification?.status === "failed"
        ? "VLM 验证异常"
        : (vlmVerdict ? "VLM 判定证据不足" : (run.custom_instruction ? "自定义指令 · 无自动判分" : "无环境判分"));
    } else if (run.status === "error" || run.status === "failed") {
      tone = "bad";
      headline = run.status === "failed" ? "启动失败" : "运行出错";
      verdictTag = "异常终止";
    } else if (run.status === "interrupted") {
      tone = "warn";
      headline = "已中断";
      verdictTag = vlmVerdict
        ? (verification?.result === "success" ? "已中断 · VLM 判定通过"
          : verification?.result === "failure" ? "已中断 · VLM 判定未通过"
            : "已中断 · VLM 证据不足")
        : "人工停止或中断";
    } else {
      tone = "warn";
      headline = ending?.stop_reason === "call_limit"
        ? `已停止：达到推理次数上限（${tr?.calls?.length || 0} 轮）`
        : (vlmVerdict ? "执行结束：任务未完成（VLM 视觉判定）" : "执行结束：任务未完成");
      verdictTag = vlmVerdict
        ? "VLM 视觉判定未通过"
        : (run.custom_instruction ? "自定义指令 · 原生判分仅供参考" : "环境原生验证未通过");
    }

    if (!run.verifying && ending?.chain?.length) lines.push(...ending.chain);
    if (!run.verifying && run.agent_message && !lines.some((l) => l.includes(run.agent_message))) {
      lines.push(run.agent_message);
    }
    if (run.error && (!run.cleanup_failed || run.error !== run.cleanup_error) && !lines.some((l) => l.includes(run.error))) {
      lines.push(run.error);
    }
    if (!lines.length && !isLive(run)) {
      lines.push(`总耗时 ${fmtDuration(run.elapsed_s)}，消耗 ${fmtTokens(run.usage?.total_tokens)} tokens。`);
    }

    const card = el("div", { class: "outcome-card" },
      el("div", { class: "outcome-head" },
        el("div", { class: `outcome-status ${tone}` },
          tone === "running"
            ? el("span", { class: "live-spinner" })
            : ico(tone === "ok" ? "check" : "clock"),
          el("span", { text: headline }),
        ),
        verdictTag ? el("span", { class: "outcome-verdict-tag", text: verdictTag }) : null,
      ),
      buildVerificationBox(verification, run),
      run.cleanup_failed
        ? el("div", {
            class: "notice error",
            style: "margin:8px 0;",
            text: `环境清理失败：${run.cleanup_error || "进程组未确认退出，请检查主机残留进程"}`,
          })
        : null,
      el("div", { class: "outcome-body" }, ...lines.map((l) => el("p", { text: l }))),
    );

    if (!run.id && Stage.launchLog) {
      card.append(el("pre", { class: "tp-code", text: Stage.launchLog }));
    } else if (run.launch_id && (run.status === "failed" || run.status === "error" || run.cleanup_failed || isLive(run))) {
      card.append(el("div", { class: "outcome-foot" },
        el("button", {
          class: "tp-action-btn", type: "button",
          onclick: () => openLaunchLogModal(run),
          text: "查看启动日志",
        }),
      ));
    }
    return card;
  }

  function togglePlayback() {
    const frames = Stage.trace?.frames || [];
    if (frames.length <= 1) return;
    if (Stage.playing) {
      stopPlayback();
      renderCenterStage();
      return;
    }
    Stage.follow = false;
    if (Stage.frameIdx >= frames.length - 1) Stage.frameIdx = 0;
    Stage.playing = true;
    renderCenterStage();
    const stepMs = Math.max(150, Math.round(700 / Stage.speed));
    Stage.playTimer = setInterval(() => {
      const len = (Stage.trace?.frames || []).length;
      if (!len || Stage.frameIdx >= len - 1) {
        stopPlayback();
        renderCenterStage();
        return;
      }
      Stage.frameIdx += 1;
      renderCenterStage();
    }, stepMs);
  }

  // ── Right Inspector (100% Full Height: 步骤 | 详情) ──────────────────────
  function renderInspector(autoFollow = false) {
    const insp = $("inspector");
    const run = Stage.run;
    const tr = Stage.trace;
    if (!run || !Stage.inspectorOpen) {
      insp.hidden = true;
      return;
    }
    insp.hidden = false;

    const modelName = tr?.model || run.model || "未指定模型";
    const effort = run.reasoning_effort;
    const avatarChar = String(modelName).replace(/^[^A-Za-z0-9]+/, "").charAt(0).toUpperCase() || "E";

    put($("inspectorTitleWrap"),
      el("span", { class: "model-avatar", text: avatarChar }),
      el("span", {
        class: "insp-model-name",
        title: modelName,
        text: `${modelName}${effort ? ` · ${effortLabel(effort)}` : ""}`,
      }),
    );

    const stopWrap = $("inspectorStopWrap");
    if (isLive(run) && run.launch_id) {
      put(stopWrap, el("button", {
        class: "stop-btn",
        type: "button",
        onclick: async (e) => {
          const btn = e.currentTarget;
          const hwNote = run.simulated === false ? "\n注意：此操作仅中断本地运行进程，请使用硬件控件确认真机已停止运动。" : "";
          if (!confirm(`中断运行 #${run.short_id}？\n将向运行进程发送中断信号，已记录的轨迹和画面会保留。${hwNote}`)) return;
          btn.disabled = true;
          try {
            await api(`/api/runs/${encodeURIComponent(run.launch_id)}/stop`, { method: "POST" });
            toast("已发送停止信号");
            await App.refreshRuns();
          } catch (err) {
            toast(`停止失败：${err.message}`, true);
            btn.disabled = false;
          }
        },
      }, el("span", { class: "stop-sq" }), "停止"));
    } else {
      put(stopWrap);
    }

    const fBtn = $("btnFilterKey");
    fBtn.classList.toggle("active", Stage.filterKey);
    fBtn.setAttribute("aria-pressed", String(Stage.filterKey));
    fBtn.title = Stage.filterKey ? "当前：只看关键步骤（点击显示全部）" : "只看关键步骤";

    const dBtn = $("btnToggleDetails");
    dBtn.classList.toggle("active", Stage.detailsOpen);
    dBtn.setAttribute("aria-expanded", String(Stage.detailsOpen));

    const liveAct = isLive(run) ? Steps.describeLiveActivity(run, tr) : null;
    const stepsCount = run.environment_steps ?? null;
    const statusParts = [
      run.verifying ? "VLM 验证中" : (RUN_STATUS[run.status] || run.status),
      liveAct?.short && !run.verifying ? liveAct.short : null,
      run.verdict_source === "vlm" ? "VLM 判定" : null,
      stepsCount != null ? `${stepsCount} 步` : null,
      run.elapsed_s != null ? fmtDuration(run.elapsed_s) : null,
      !isLive(run) && run.started_at ? ago(run.started_at) : null,
    ].filter(Boolean);
    put($("inspectorStatus"),
      el("span", { class: `status-dot ${run.status}` }),
      el("span", { text: statusParts.join(" · ") }),
    );

    const detailsEl = $("inspectorDetails");
    if (Stage.detailsOpen) {
      detailsEl.hidden = false;
      renderDetailsTab(detailsEl, run, tr);
    } else {
      detailsEl.hidden = true;
      put(detailsEl);
    }

    const body = $("inspectorBody");
    const keepScroll = body.scrollTop;
    const wasNearBottom = body.scrollHeight <= body.clientHeight + 24
      || (body.scrollHeight - body.scrollTop - body.clientHeight) < 88;
    if (!run.id) {
      Steps.renderStartingTimeline(body, run, Stage.launchLog, Stage);
    } else if (!tr) {
      put(body, el("div", { class: "s-muted", style: "text-align:center;padding:32px 12px;", text: "正在读取执行轨迹…" }));
    } else {
      Steps.renderTimeline(body, run, tr, Stage, (item, syncStage) => {
        Stage.selectedStepId = item.id;
        if (syncStage && tr.frames?.length) {
          stopPlayback();
          Stage.follow = false;
          Stage.videoTrack = "";
          if (item.stepNum != null) {
            jumpToStep(item.stepNum, item.eventSeq ?? null);
          } else if (item.timeAt != null) {
            let bestIdx = 0;
            tr.frames.forEach((f, idx) => { if (f.t <= item.timeAt + 0.5) bestIdx = idx; });
            Stage.frameIdx = bestIdx;
            renderCenterStage();
          }
        }
        renderInspector(false);
      });
    }
    if (autoFollow && isLive(run) && wasNearBottom) {
      body.scrollTop = body.scrollHeight;
    } else {
      body.scrollTop = keepScroll;
    }
    const toLatest = $("btnToLatest");
    if (toLatest) {
      const fromBottom = body.scrollHeight - body.scrollTop - body.clientHeight;
      toLatest.hidden = fromBottom < 140;
    }
  }

  function renderDetailsTab(container, run, tr) {
    const u = run.usage || {};
    const tm = run.timing || {};

    const steps = run.environment_steps ?? null;
    const maxSteps = tr?.max_steps ?? run.max_steps;
    const totalTok = u.total_tokens || 0;
    const inputTok = u.input_tokens || 0;
    const cachedTok = u.cached_input_tokens || 0;
    const cacheWriteTok = u.cache_write_tokens || 0;
    const outputTok = u.output_tokens || 0;
    const reasoningTok = u.reasoning_tokens || 0;
    const liveNow = isLive(run);
    const completedAgentRounds = (tr?.rounds || []).filter((r) => r.complete !== false).length;
    const hasLiveAgentRound = liveNow && Boolean((tr?.rounds || []).some((r) => r.complete === false));
    const requests = u.requests || completedAgentRounds || 0;

    // 1. 3 KPI cards
    const kpiStepsSub = maxSteps ? `上限 ${maxSteps} 步` : "环境控制步";
    const kpiTokSub = run.usage_complete === false ? "记录不完整" : `${requests} 次调用`;
    const kpiTimeSub = `${completedAgentRounds} 轮模型${hasLiveAgentRound ? ` · 第 ${completedAgentRounds + 1} 轮进行中` : ""}`;

    const kpiGrid = el("div", { class: "kpi-grid" },
      el("div", { class: "kpi-card" },
        el("span", { class: "kpi-val", text: steps != null ? `${steps} 步` : "—" }),
        el("span", { class: "kpi-lbl", text: kpiStepsSub }),
      ),
      el("div", { class: "kpi-card" },
        el("span", { class: "kpi-val", text: totalTok ? fmtTokens(totalTok) : "—" }),
        el("span", { class: "kpi-lbl", text: kpiTokSub }),
      ),
      el("div", { class: "kpi-card" },
        el("span", { class: "kpi-val", text: fmtDuration(run.elapsed_s) }),
        el("span", { class: "kpi-lbl", text: kpiTimeSub }),
      ),
    );

    // 2. Config & Gauge Card
    const modelLabel = [
      tr?.model || run.model || "—",
      run.reasoning_effort ? effortLabel(run.reasoning_effort) : null,
      run.provider || null,
    ].filter(Boolean).join(" · ");

    const gauges = [];
    if (outputTok > 0 && reasoningTok > 0) {
      const pct = Math.min(100, Math.round((100 * reasoningTok) / outputTok));
      gauges.push({ label: "思考占比", val: `${pct}%`, pct });
    }
    if (steps != null && maxSteps) {
      const pct = Math.min(100, Math.round((100 * steps) / maxSteps));
      gauges.push({ label: "步数进度", val: `${steps} / ${maxSteps}`, pct });
    }
    if (inputTok > 0 && cachedTok > 0) {
      const pct = Math.min(100, Math.round((100 * cachedTok) / inputTok));
      gauges.push({ label: "缓存命中", val: `${pct}%`, pct });
    }

    const badgeText = typeof runToolsBadge === "function" ? runToolsBadge(run, tr) : (run.method_id || "agent");
    const configCard = el("div", { class: "config-card" },
      el("div", { class: "config-top" },
        el("span", { class: "config-model", text: modelLabel }),
        el("span", { class: "config-badge", text: badgeText }),
      ),
      gauges.length ? el("div", { class: "gauge-row" },
        ...gauges.map((g) => el("span", { class: "gauge-chip" },
          g.pct > 0 ? el("span", { class: "gauge-fill", style: `width:${g.pct}%` }) : null,
          el("span", { class: "g-lbl", text: g.label }),
          el("span", { class: "g-val", text: g.val }),
        )),
      ) : null,
    );

    // 3. Borderless KV Ledger
    const kvSection = (heading, rows) => {
      const filtered = rows.filter(([, v]) => v != null && v !== "" && v !== false);
      if (!filtered.length) return null;
      return el("div", { class: "kv-section" },
        heading ? el("div", { class: "kv-heading", text: heading }) : null,
        ...filtered.map(([k, v, mono]) => el("div", { class: "kv-row" },
          el("span", { class: "kv-k", text: k }),
          el("span", { class: `kv-v${mono ? " mono" : ""}`, text: String(v) }),
        )),
      );
    };

    const robotActionCount = !tr ? null
      : (tr.calls || []).filter((c) => c.executor === "robot").length
        + (tr.calls || []).reduce((n, c) => n + (c.nested?.length || 0), 0);
    const promptTools = (tr?.stages || []).find((s) => s.id === "prompt")?.detail?.tool_names || run.visible_tools || [];

    const runtimeRows = [
      ["工具模式", badgeText],
      promptTools.length ? ["启用工具", promptTools.join(", "), true] : null,
      ["执行状态", `${RUN_STATUS[run.status] || run.status}${tr?.ending?.stop_reason ? `（${tr.ending.stop_reason}）` : ""}`],
      tm.llm_s != null || tm.tools_s != null
        ? ["耗时拆分", [tm.llm_s != null && `模型 ${secsShort(tm.llm_s)}`, tm.tools_s != null && `工具 ${secsShort(tm.tools_s)}`].filter(Boolean).join(" · ")]
        : null,
      robotActionCount != null ? ["机器人动作", `${robotActionCount} 次调用`] : null,
      ["运行编号", `#${run.short_id}${run.attempt ? ` · 同配置第 ${run.attempt} 次` : ""}`, true],
    ].filter(Boolean);

    const cacheRate = inputTok > 0 ? `${Math.round((100 * cachedTok) / inputTok)}%` : null;
    const verifierPhase = (tr?.usage_by_phase || run.usage_by_phase || {}).verifier;
    const usageRows = [
      ["模型调用", requests ? `${requests} 次` : "—"],
      ["输入", inputTok ? fmtTokens(inputTok) : "—"],
      cachedTok ? ["其中缓存", fmtTokens(cachedTok)] : null,
      cacheWriteTok ? ["缓存写入", fmtTokens(cacheWriteTok)] : null,
      ["输出", outputTok ? fmtTokens(outputTok) : "—"],
      reasoningTok ? ["其中思考", `${fmtTokens(reasoningTok)}（reasoning）`] : null,
      cacheRate ? ["缓存命中率", cacheRate] : null,
      verifierPhase?.total_tokens ? ["VLM 验证消耗", `${fmtTokens(verifierPhase.total_tokens)} (${verifierPhase.requests || 1} 次)`] : null,
      ...Object.entries(run.usage_by_model || {}).length > 1
        ? Object.entries(run.usage_by_model).map(([m, mu]) => [m, `${fmtTokens(mu.total_tokens)} (${mu.requests} 次)`])
        : [],
    ].filter(Boolean);

    const camList = Object.keys(tr?.frames?.[0]?.cameras || {});
    const hz = tr?.control_hz;

    const envRows = [
      [(run.integration === "robot_sim" || run.robot) ? "机器人环境" : "标准评测集", `${runTarget(run)}${run.benchmark ? ` · ${run.benchmark}` : ""}`],
      run.task ? ["场景任务", runTaskTitle(run), runTaskTitle(run) === run.task] : null,
      run.embodiment ? ["机器人本体", run.embodiment] : null,
      tr?.deployment?.image ? ["容器镜像", tr.deployment.image, true] : null,
      hz ? ["控制频率", `${hz} Hz`] : null,
      camList.length ? ["相机视角", `${camList.map((c, i) => cameraLabel(c, i)).join(" · ")}（共 ${tr?.frames?.length || 0} 帧）`] : null,
      run.directory ? ["运行目录", run.directory, true] : null,
    ].filter(Boolean);

    const actionBtns = el("div", { class: "details-actions" });
    if (run.id) {
      actionBtns.append(el("button", {
        class: "tp-action-btn", type: "button",
        onclick: () => openRecipeGraphModal(run),
        text: "查看方案组件图",
      }));
    }
    if (run.launch_id) {
      actionBtns.append(el("button", {
        class: "tp-action-btn", type: "button",
        onclick: () => openLaunchLogModal(run),
        text: "查看启动日志",
      }));
    }
    if (run.directory) {
      actionBtns.append(el("button", {
        class: "tp-action-btn", type: "button",
        onclick: async () => {
          try {
            await navigator.clipboard.writeText(run.directory);
            toast("已复制运行目录名");
          } catch {
            toast(run.directory);
          }
        },
        text: "复制目录",
      }));
    }

    put(container, el("div", { class: "details-wrap" },
      kpiGrid,
      configCard,
      kvSection("", runtimeRows),
      kvSection("用量", usageRows),
      kvSection("场景与环境", envRows),
      actionBtns.childElementCount ? actionBtns : null,
    ));
  }

  // ── Auxiliary Modals (Launch log & Recipe Graph) ─────────────────────────
  async function openLaunchLogModal(run) {
    openModal({
      title: `启动日志 · #${run.short_id}`,
      render: async (body) => {
        put(body, el("div", { class: "s-muted", text: "读取日志…" }));
        try {
          const { log } = await api(`/api/runs/${encodeURIComponent(run.launch_id)}/log`);
          put(body, el("pre", { class: "modal-pre", text: log || "（空）" }));
        } catch (err) {
          put(body, el("div", { class: "notice error", text: err.message }));
        }
      },
    });
  }

  function renderRecipeGraphSvg(graph) {
    const NS = "http://www.w3.org/2000/svg";
    const mk = (tag, attrs, ...kids) => {
      const n = document.createElementNS(NS, tag);
      for (const [k, v] of Object.entries(attrs || {})) if (v != null) n.setAttribute(k, v);
      for (const kid of kids.flat()) if (kid != null) n.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
      return n;
    };
    const W = 160, H = 44, GAP_X = 56, GAP_Y = 12, BAND_GAP = 24;
    const col = { brain: 0, context: 0, role: 1, channel: 2, capability: 3, body: 4, loop: 1 };
    const roles = (graph.nodes || []).filter((n) => n.kind === "role");
    const pos = new Map();
    let y = 10;
    const loop = (graph.nodes || []).find((n) => n.kind === "loop");
    if (loop) { pos.set(loop.id, { x: 10 + col.loop * (W + GAP_X), y }); y += H + BAND_GAP; }
    for (const role of roles) {
      const name = role.id.slice(5);
      const mine = (kind) => graph.nodes.filter((n) => n.kind === kind && n.id.startsWith(`${name}:`));
      const caps = mine("capability");
      const rows = Math.max(2, caps.length, 1);
      const bandH = rows * H + (rows - 1) * GAP_Y;
      const center = y + bandH / 2 - H / 2;
      const place = (node, c, top) => pos.set(node.id, { x: 10 + c * (W + GAP_X), y: top });
      const [brain] = mine("brain"); const [ctx] = mine("context"); const [ch] = mine("channel");
      if (brain) place(brain, col.brain, center - (H + GAP_Y) / 2);
      if (ctx) place(ctx, col.context, center + (H + GAP_Y) / 2);
      place(role, col.role, center);
      if (ch) place(ch, col.channel, center);
      caps.forEach((cap, i) => place(cap, col.capability, y + i * (H + GAP_Y)));
      y += bandH + BAND_GAP;
    }
    const bodyNode = (graph.nodes || []).find((n) => n.kind === "body");
    const top = loop ? H + BAND_GAP + 10 : 10;
    if (bodyNode) pos.set(bodyNode.id, { x: 10 + col.body * (W + GAP_X), y: Math.max(top, (top + y - BAND_GAP) / 2 - H / 2) });
    const width = 10 + 5 * W + 4 * GAP_X + 10;
    const height = Math.max(120, y - BAND_GAP + 10);
    const svg = mk("svg", { viewBox: `0 0 ${width} ${height}`, class: "recipe-graph" });
    svg.append(mk("defs", {}, mk("marker", { id: "rg-arrow", viewBox: "0 0 8 8", refX: "7", refY: "4", markerWidth: "7", markerHeight: "7", orient: "auto-start-reverse" },
      mk("path", { d: "M0,0 L8,4 L0,8 z", class: "edge-head" }))));
    for (const e of graph.edges || []) {
      const a = pos.get(e.from), b = pos.get(e.to);
      if (!a || !b) continue;
      const fwd = b.x > a.x;
      const x1 = fwd ? a.x + W : a.x, y1 = a.y + H / 2;
      const x2 = fwd ? b.x : b.x + W, y2 = b.y + H / 2;
      const bend = Math.max(28, Math.abs(x2 - x1) / 2);
      const d = e.kind === "delegates"
        ? `M${a.x + W / 2},${a.y + H} C${a.x + W / 2},${b.y - 26} ${b.x + W / 2},${a.y + H + 26} ${b.x + W / 2},${b.y}`
        : `M${x1},${y1} C${x1 + (fwd ? bend : -bend)},${y1} ${x2 - (fwd ? bend : -bend)},${y2} ${x2},${y2}`;
      svg.append(mk("path", { d, class: `edge edge-${e.kind.replace(/\s+/g, "-")}`, "marker-end": "url(#rg-arrow)" }));
    }
    const kindLabels = { brain: "模型", role: "角色", channel: "通道", context: "上下文", capability: "能力", body: "环境", loop: "循环" };
    for (const n of graph.nodes || []) {
      const p = pos.get(n.id);
      if (!p) continue;
      const g = mk("g", { class: `node node-${n.kind}${n.entry ? " entry" : ""}${n.calls === 0 ? " idle" : ""}`, transform: `translate(${p.x},${p.y})` });
      g.append(mk("rect", { width: W, height: H, rx: 9 }));
      g.append(mk("text", { x: 9, y: 16, class: "node-kind" }, kindLabels[n.kind] || n.kind));
      const lbl = String(n.label || "");
      g.append(mk("text", { x: 9, y: 33, class: "node-label" }, lbl.length > 20 ? `${lbl.slice(0, 19)}…` : lbl));
      if (n.calls != null) g.append(mk("text", { x: W - 9, y: 16, class: "node-calls", "text-anchor": "end" }, `${n.calls} 次`));
      svg.append(g);
    }
    return el("div", { class: "graph-wrap" }, svg);
  }

  async function openRecipeGraphModal(run) {
    openModal({
      title: `方案组件图 · #${run.short_id}`,
      render: async (body) => {
        put(body, el("div", { class: "s-muted", text: "读取方案配置…" }));
        try {
          const graph = await api(`/api/trace/${encodeURIComponent(run.id)}/graph`);
          const overrides = Object.entries(graph.overrides || {});
          put(body,
            renderRecipeGraphSvg(graph),
            overrides.length
              ? el("div", { class: "s-muted", text: `本次覆盖：${overrides.map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(" · ")}` })
              : null,
          );
        } catch (err) {
          put(body, el("div", { class: "notice error", text: err.message }));
        }
      },
    });
  }

  window.Stage = Stage;
  window.StageUI = {
    openRun,
    syncRun,
    closeRun,
    stopPlayback,
    jumpToStep,
    buildVerificationBox,
    renderInspector,
    renderHeaderAndInspector,
    openLaunchLogModal,
  };
})();
