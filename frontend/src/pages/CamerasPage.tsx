import { useState, useEffect, useCallback, useRef } from "react";
import CameraFormModal from "../components/CameraFormModal";
import CameraGrid from "../components/CameraGrid";
import SegmentedToggle from "../components/SegmentedToggle";
import ModelManagerModal from "../components/ModelManagerModal";
import ModelSettingsModal, { type ModelSettings } from "../components/ModelSettingsModal";
import PromptBar from "../components/PromptBar";
import type { EngineSpec } from "../components/EngineTabs";
import {
  GpuUtilInitialTargetGate,
  GpuUtilTargetUpdater,
  normalizeGpuUtilConfig,
  type GpuUtilConfigStatus,
} from "../utils/gpuUtilControl";

export interface Cam {
  id: number;
  name: string;
  rtsp_url: string;
  stream_key: string;
  created_at: string;
  version: number; // 낙관적 락 — 수정 요청에 실어 보낸다. 다른 사람이 먼저 저장했으면 409.
}

interface Stat {
  active: boolean;
  readers: number;
}

const MAX_IPCAMS_FALLBACK = 16; // spec F4 — /api/config 로딩 전 기본값. 실제 cap 은 백엔드 env.
const DEFAULT_CONF = 0.5; // deepeye 정본 (YOLO_CONF_THRESHOLD).
const DEFAULT_GPU_UTIL_TARGET_PCT = 85;

// 실패 응답에서 backend detail(비어있지 않은 문자열)만 노출, 없거나 비문자열·공백이면 fallback.
// detail 은 <p>{error}</p> 로 렌더되므로 문자열 보장 필수 — 객체/배열 detail 렌더 크래시 차단.
async function errorDetail(resp: Response, fallback: string): Promise<string> {
  // .catch(null) + ?. — 본문이 JSON `null` 이거나 파싱 실패여도 안전(널 역참조 크래시 차단).
  const body = await resp.json().catch(() => null);
  const detail = (body as { detail?: unknown } | null)?.detail;
  return typeof detail === "string" && detail.trim() ? detail : fallback;
}

interface Props {
  engine: string;
  spec: EngineSpec;
}

function sameModels(saved: unknown, selected: string[]) {
  return Array.isArray(saved) && saved.length === selected.length &&
    selected.every((name) => saved.includes(name));
}

export default function CamerasPage({ engine, spec }: Props) {
  const [cams, setCams] = useState<Cam[]>([]);
  const [stats, setStats] = useState<Record<string, Stat>>({});
  // 실측 FPS — 그리드의 WhepPlayer 가 WebRTC getStats 로 올려주는 카메라별 디코딩 프레임레이트.
  const [fps, setFps] = useState<Record<string, number>>({});
  // 실측 det fps — 그리드의 detection WS(useDetectionWs) 가 올려주는 카메라별 메시지 도착률.
  const [detFps, setDetFps] = useState<Record<string, number>>({});
  // 등록 cap — 백엔드 /api/config(MAX_IPCAMS env)에서 받음. 프론트 하드코딩 제거(P2-1).
  const [maxIpcams, setMaxIpcams] = useState(MAX_IPCAMS_FALLBACK);
  const [formOpen, setFormOpen] = useState(false);
  const [editCam, setEditCam] = useState<Cam | null>(null);
  const [error, setError] = useState("");
  // 카메라별 remount epoch — RTSP 변경 편집 성공 시 bump(→ CameraGrid key 변경 → 셀 remount).
  // 응답 rtsp_url 은 마스킹(:***@)이라 비번-only 변경을 서버 응답으론 못 잡으므로 이 신호를 쓴다.
  const [playerEpoch, setPlayerEpoch] = useState<Record<number, number>>({});
  const [gpuUtilTargetPct, setGpuUtilTargetPct] = useState(
    DEFAULT_GPU_UTIL_TARGET_PCT
  );
  const [gpuUtilDutyPct, setGpuUtilDutyPct] = useState(0);
  const [gpuDevice, setGpuDevice] = useState("");
  const gpuUtilUpdaterRef = useRef<GpuUtilTargetUpdater | null>(null);
  const gpuUtilInitialTargetGateRef = useRef<GpuUtilInitialTargetGate | null>(
    null
  );
  if (gpuUtilInitialTargetGateRef.current === null) {
    gpuUtilInitialTargetGateRef.current = new GpuUtilInitialTargetGate();
  }

  // ── detection 추론 컨트롤 (deepeye IpcamPage 차용, react-router 제외) ──
  // 카메라별 추론 ON/OFF.
  const [enabled, setEnabled] = useState<Record<string, boolean>>({});
  const [toggling, setToggling] = useState<Record<string, boolean>>({});
  // 카메라별 conf fallback (모델 설정 모달의 기본값).
  const [confs, setConfs] = useState<Record<string, number>>({});
  // 카메라별 선택 모델 목록. null=미설정 / []=추론안함 / [m..]=활성.
  const [modelsByCam, setModelsByCam] = useState<Record<string, string[] | null>>({});
  // 카메라별 — 모델별 통합 설정(conf override + class filter + class colors). frontend overlay 적용.
  const [modelSettingsByCam, setModelSettingsByCam] = useState<
    Record<string, Record<string, ModelSettings>>
  >({});
  const [modalCamKey, setModalCamKey] = useState<string | null>(null); // 모델 관리 모달
  const [confModalCamKey, setConfModalCamKey] = useState<string | null>(null); // 모델 설정 모달
  const [prompt, setPrompt] = useState("");
  const [promptReady, setPromptReady] = useState(false);

  // 목록을 다시 받아 화면에 반영하고, 받은 목록을 돌려준다(수정 충돌 때 최신 값을 찾는 데 쓴다).
  const fetchCams = useCallback(async (): Promise<Cam[] | null> => {
    const resp = await fetch(`/api/ipcams`);
    if (!resp.ok) return null;
    const list: Cam[] = await resp.json();
    setCams(list);
    return list;
  }, []);

  useEffect(() => {
    fetchCams();
  }, [fetchCams]);

  // 등록 cap 을 백엔드에서 1회 로딩 (없으면 fallback 유지).
  useEffect(() => {
    fetch(`/api/config`)
      .then((r) => (r.ok ? r.json() : null))
      .then((cfg) => {
        if (cfg?.max_ipcams) setMaxIpcams(cfg.max_ipcams);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    let cancelled = false;
    setPromptReady(false);
    fetch(`/api/inference/config`)
      .then(async (response) => {
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return (await response.json()) as { prompt?: string };
      })
      .then((config) => {
        if (!cancelled) setPrompt(typeof config.prompt === "string" ? config.prompt : "");
      })
      .catch(() => {
        if (!cancelled) setError("프롬프트 설정을 불러오지 못했습니다.");
      })
      .finally(() => {
        if (!cancelled) setPromptReady(true);
      });
    return () => {
      cancelled = true;
    };
  }, [engine]);

  useEffect(() => {
    const updater = new GpuUtilTargetUpdater({
      endpoint: `/api/inference/config`,
      initialTarget: DEFAULT_GPU_UTIL_TARGET_PCT / 100,
      onAccepted: (config) => {
        setGpuUtilTargetPct(Math.round(config.gpu_util_target * 100));
        setGpuUtilDutyPct(config.gpu_util_duty * 100);
      },
      onRejected: (lastTarget) => {
        setError("GPU 사용률 설정을 저장하지 못했습니다.");
        setGpuUtilTargetPct(Math.round(lastTarget * 100));
      },
    });
    gpuUtilUpdaterRef.current = updater;
    return () => {
      updater.dispose();
      gpuUtilUpdaterRef.current = null;
    };
  }, []);

  // 모델 lane 전체의 실제 busy duty를 1초마다 표시. target은 최초 1회만 서버값으로
  // 초기화해 polling이 사용자가 드래그 중인 slider를 덮어쓰지 않게 한다.
  useEffect(() => {
    let cancelled = false;
    async function pollGpuUtil() {
      try {
        const response = await fetch(`/api/inference/config`);
        if (!response.ok) return;
        const rawConfig = (await response.json()) as Partial<GpuUtilConfigStatus> & { device?: string };
        if (cancelled) return;
        setGpuDevice(rawConfig.device?.startsWith("GPU ") ? rawConfig.device : "");
        const config = normalizeGpuUtilConfig(
          rawConfig,
          DEFAULT_GPU_UTIL_TARGET_PCT / 100
        );
        setGpuUtilDutyPct(config.gpu_util_duty * 100);
        const initialTarget =
          gpuUtilInitialTargetGateRef.current?.acceptInitialServerTarget(
            config.gpu_util_target
          ) ?? null;
        if (initialTarget !== null) {
          gpuUtilUpdaterRef.current?.acceptServerTarget(
            initialTarget
          );
          setGpuUtilTargetPct(Math.round(initialTarget * 100));
        }
      } catch {
        // 기존 카메라/추론 화면은 GPU 상태 endpoint 일시 실패와 독립적으로 유지한다.
      }
    }
    pollGpuUtil();
    const timer = window.setInterval(pollGpuUtil, 1000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, []);

  // 요청 수명주기는 순수 updater에 위임해 DOM 없이 debounce/abort/rollback을 회귀 테스트한다.
  useEffect(() => {
    gpuUtilUpdaterRef.current?.schedule(gpuUtilTargetPct / 100);
  }, [gpuUtilTargetPct]);

  // 카메라 상태 SSE — 연결하면 snapshot 으로 전체를 받고, 그 뒤로 바뀐 카메라만 update 로 받는다.
  // 끊겨도 따로 표시하지 않고 마지막 상태를 유지한다 — 네트워크 오류는 브라우저가 알아서 다시 연결한다.
  // 200 이 아닌 응답 등으로 CLOSED 가 되면 브라우저가 다시 연결하지 않아 3초 뒤 새로 연다.
  useEffect(() => {
    let source: EventSource;
    let retry: ReturnType<typeof setTimeout> | undefined;
    function open() {
      source = new EventSource(`/api/ipcams/events`);
      source.addEventListener("snapshot", (e) => setStats(JSON.parse(e.data)));
      source.addEventListener("update", (e) => {
        // 목록에 없는 카메라의 키는 저장만 되고 화면에는 나오지 않는다.
        const { stream_key, ...stat } = JSON.parse(e.data) as Stat & { stream_key: string };
        setStats((prev) => ({ ...prev, [stream_key]: stat }));
      });
      source.onerror = () => {
        if (source.readyState === EventSource.CLOSED) retry = setTimeout(open, 3000);
      };
    }
    open();
    return () => {
      clearTimeout(retry);
      source.close();
    };
  }, []);

  // 카메라별 추론(enabled + conf + models) 상태 초기 fetch + normalize.
  //   UX 규칙: ON + 빈 모델 조합 금지 → models 가 비면 enabled=false 로 normalize, backend 와도 동기화.
  useEffect(() => {
    if (cams.length === 0) return;
    let cancelled = false;
    async function fetchAll() {
      const results = await Promise.all(
        cams.map(async (cam) => {
          try {
            const r = await fetch(`/api/ipcams/${cam.stream_key}/inference`);
            if (!r.ok) throw new Error();
            const data = await r.json();
            if (typeof data?.enabled !== "boolean" || !(data.models === null ||
                (Array.isArray(data.models) && data.models.every((name: string) => spec.presets.includes(name))))) {
              throw new Error();
            }
            return [cam.stream_key, data] as const;
          } catch {
            // 조회 실패를 미설정으로 처리하면 초기화 PUT이 사용자의 선택을 지운다.
            if (!cancelled) setError("추론 설정을 불러오지 못했습니다.");
            return [cam.stream_key, { enabled: false, conf_threshold: null, models: [] }] as const;
          }
        })
      );
      if (cancelled) return;
      const normalized = results.map(([k, v]) => {
        const modelsArr = (v.models ?? []) as string[];
        const en = !!v.enabled && modelsArr.length > 0;
        return [k, { enabled: en, conf: v.conf_threshold ?? DEFAULT_CONF, models: modelsArr }] as const;
      });
      // backend state 와 normalize 결과가 다르면 즉시 PUT 으로 동기화.
      await Promise.all(
        results.map(([k, v]) => {
          const modelsArr = (v.models ?? []) as string[];
          const desiredEn = !!v.enabled && modelsArr.length > 0;
          const needsModelPut = v.models === null || v.models === undefined;
          const needsEnabledPut = !!v.enabled !== desiredEn;
          if (!needsModelPut && !needsEnabledPut) return Promise.resolve();
          const body: Record<string, unknown> = {};
          if (needsModelPut) body.models = [];
          if (needsEnabledPut) body.enabled = desiredEn;
          return fetch(`/api/ipcams/${k}/inference`, {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
          }).catch(() => {});
        })
      );
      if (cancelled) return;
      setEnabled(Object.fromEntries(normalized.map(([k, v]) => [k, v.enabled])));
      setConfs(Object.fromEntries(normalized.map(([k, v]) => [k, v.conf])));
      setModelsByCam(Object.fromEntries(normalized.map(([k, v]) => [k, v.models])));
    }
    fetchAll();
    return () => {
      cancelled = true;
    };
  }, [cams, engine, spec]);

  const online = cams.filter((c) => stats[c.stream_key]?.active).length;
  const atCap = cams.length >= maxIpcams;

  const handleFps = useCallback((key: string, f: number) => {
    setFps((prev) => ({ ...prev, [key]: f }));
  }, []);

  const handleDetFps = useCallback((key: string, f: number) => {
    setDetFps((prev) => ({ ...prev, [key]: f }));
  }, []);

  const toggleInference = async (streamKey: string, on: boolean) => {
    const models = modelsByCam[streamKey];
    if (toggling[streamKey] || (on && !models?.length)) return;
    setToggling((prev) => ({ ...prev, [streamKey]: true }));
    try {
      const r = await fetch(`/api/ipcams/${streamKey}/inference`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        // 모델 선택 PUT과 순서가 바뀌어도 서버가 선택을 확인한 뒤 검출 WS를 연다.
        body: JSON.stringify(on ? { enabled: true, models } : { enabled: false }),
      });
      if (!r.ok) throw new Error();
      const data = await r.json();
      if (data.enabled !== on || (on && !sameModels(data.models, models ?? []))) throw new Error();
      setError("");
      setEnabled((prev) => ({ ...prev, [streamKey]: on }));
    } catch {
      setError("추론 설정을 저장하지 못했습니다.");
    } finally {
      setToggling((prev) => ({ ...prev, [streamKey]: false }));
    }
  };

  const handleModelsChange = async (streamKey: string, list: string[]) => {
    if (toggling[streamKey]) return;
    setToggling((prev) => ({ ...prev, [streamKey]: true }));
    try {
      const r = await fetch(`/api/ipcams/${streamKey}/inference`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(list.length ? { models: list } : { models: [], enabled: false }),
      });
      if (!r.ok) throw new Error();
      const data = await r.json();
      if (!sameModels(data.models, list)) throw new Error();
      setModelsByCam((prev) => ({ ...prev, [streamKey]: list }));
      setEnabled((prev) => ({ ...prev, [streamKey]: data.enabled && list.length > 0 }));
      setError("");
    } catch {
      setError("모델 선택을 저장하지 못했습니다.");
    } finally {
      setToggling((prev) => ({ ...prev, [streamKey]: false }));
    }
  };

  // 모델 설정 변경 — 클라 settings 갱신 + per-source conf_threshold(워커 conf)를 동기화 PUT.
  // 모달 conf 슬라이더는 BboxOverlay 표시필터(per-model)만이 아니라 워커 추론 conf 도 낮춰야 한다:
  // 워커가 서버에서 conf 미만을 이미 버리면 클라 필터를 내려도 보여줄 검출이 없기 때문(글로벌 0.5 고정 버그).
  // 워커 conf = 선택 모델 conf 의 최솟값(모든 모델이 원하는 최저 임계값까지 emit) → 표시는 per-model 필터가 정제.
  const handleSettingsChange = (streamKey: string, next: Record<string, ModelSettings>) => {
    setModelSettingsByCam((prev) => ({ ...prev, [streamKey]: next }));
    const models = modelsByCam[streamKey] ?? [];
    const confVals = models.map((m) => next[m]?.conf ?? DEFAULT_CONF);
    const workerConf = confVals.length ? Math.min(...confVals) : DEFAULT_CONF;
    setConfs((prev) => ({ ...prev, [streamKey]: workerConf }));
    fetch(`/api/ipcams/${streamKey}/inference`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ conf_threshold: workerConf }),
    }).catch(() => {});
  };

  // 등록/수정 — 성공 시 null, 실패 시 에러메시지 반환(모달이 표시 + 로딩상태 제어, #124).
  async function handleSave(name: string, rtspUrl: string): Promise<string | null> {
    if (editCam) {
      // 사용자가 입력한 url 이 기존값(마스킹 :***@ 포함)과 다르면 스트림 변경(비번·주소 등).
      // 이름만 바꾼 편집은 여기서 false → remount 하지 않는다(불필요한 WHEP 재연결/깜빡임 방지).
      const urlChanged = rtspUrl !== editCam.rtsp_url;
      const resp = await fetch(`/api/ipcams/${editCam.id}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, rtsp_url: rtspUrl, version: editCam.version }),
      });
      if (resp.status === 409) {
        // 409 는 둘 중 하나다 — 다른 사람이 먼저 저장함(버전 충돌), 같은 카메라에 다른 작업이 진행 중.
        // 창은 그대로 두고, 안내는 backend detail 을 보여 준다.
        const message = await errorDetail(resp, "다른 사람이 먼저 수정했습니다 — 바뀐 값을 확인하고 다시 저장하세요");
        const latest = (await fetchCams())?.find((c) => c.id === editCam.id);
        // 버전이 바뀌었을 때만 입력란을 최신 값으로 채운다 (모달이 editCam 변경을 보고 채움).
        // 버전이 그대로면 아직 아무도 저장하지 않은 것이라 내 입력을 둔다 — 덮으면 다시 저장할 때 내 수정이 사라진다.
        if (latest && latest.version !== editCam.version) setEditCam(latest);
        return message;
      }
      if (!resp.ok) {
        // 백엔드 detail(예: 마스킹 *** 인 채 주소 변경 → 실비번 재입력 안내)을 그대로 노출.
        return await errorDetail(resp, "카메라 수정에 실패했습니다.");
      }
      // RTSP 변경 성공 시에만 셀 remount 신호 bump(비번-only 편집도 새 자격증명으로 WHEP 재연결).
      if (urlChanged) {
        const id = editCam.id;
        setPlayerEpoch((prev) => ({ ...prev, [id]: (prev[id] ?? 0) + 1 }));
      }
    } else {
      const resp = await fetch(`/api/ipcams`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, rtsp_url: rtspUrl }),
      });
      if (resp.status === 409) {
        return await errorDetail(resp, `최대 ${maxIpcams}대까지 등록할 수 있습니다`);
      }
      // 409 외 실패(예: 503 mediamtx 미가용, 400 URL 검증)도 backend detail 노출 — PUT 경로와 일관.
      if (!resp.ok) return await errorDetail(resp, "카메라 등록에 실패했습니다.");
    }
    await fetchCams();
    return null;
  }

  async function deleteCam(cam: Cam) {
    if (!window.confirm(`${cam.name} 삭제?`)) return;
    const resp = await fetch(`/api/ipcams/${cam.id}`, { method: "DELETE" });
    if (!resp.ok) {
      // 백엔드 detail(예: 다른 작업 진행 중 409)을 그대로 노출 — PUT 경로와 일관.
      setError(await errorDetail(resp, "카메라 삭제에 실패했습니다."));
      return;
    }
    await fetchCams();
  }

  // 카메라별 추론 실활성 여부 (추론 ON && 모델 ≥ 1) — 그리드 오버레이/ WS 가 이걸로 켜고 끔.
  const inferenceActive: Record<string, boolean> = Object.fromEntries(
    cams.map((c) => [
      c.stream_key,
      (enabled[c.stream_key] ?? false) && (modelsByCam[c.stream_key]?.length ?? 0) > 0,
    ])
  );

  return (
    <main className="app">
      {spec.prompt && promptReady && (
        <PromptBar value={prompt} onChange={setPrompt} />
      )}

      <header className="page-head">
        <div>
          <h1>RTSP Detection v2</h1>
          <p className="subtitle">카메라 관리 · YOLO 객체탐지</p>
        </div>
        <button
          className="primary"
          disabled={atCap}
          onClick={() => {
            setEditCam(null);
            setFormOpen(true);
          }}
        >
          + 카메라 등록
        </button>
      </header>

      {error && <p className="form-error">{error}</p>}

      <section className="summary">
        <div className="summary-cell">
          <div className="summary-label">전체 카메라</div>
          <div className="summary-value">{cams.length}</div>
        </div>
        <div className="summary-cell">
          <div className="summary-label">온라인</div>
          <div className="summary-value">
            {online}
            <span className="summary-sub"> / {cams.length}</span>
          </div>
        </div>
      </section>

      <table>
        <thead>
          <tr>
            <th style={{ width: 180 }}>카메라</th>
            <th>RTSP URL</th>
            <th style={{ width: 110 }}>상태</th>
            <th style={{ width: 95 }}>FPS(det)</th>
            <th style={{ width: 260 }}>추론</th>
            <th style={{ width: 140, textAlign: "right" }}>관리</th>
          </tr>
        </thead>
        <tbody>
          {cams.map((cam) => {
            const st = stats[cam.stream_key];
            const active = st?.active ?? false;
            const sel = modelsByCam[cam.stream_key] ?? [];
            const hasModels = sel.length > 0;
            const camEnabled = enabled[cam.stream_key] ?? false;
            const modelText = !hasModels
              ? "모델 없음"
              : sel.length === 1
              ? sel[0]
              : `${sel[0]} +${sel.length - 1}`;
            return (
              <tr key={cam.id}>
                <td>
                  <div className="cam-id">CAM-{String(cam.id).padStart(2, "0")}</div>
                  <div className="cam-name">{cam.name}</div>
                </td>
                <td className="url-cell">{cam.rtsp_url}</td>
                <td>
                  <span className={active ? "status status-on" : "status status-off"}>
                    {active ? "● 온라인" : "● 오프라인"}
                  </span>
                </td>
                <td>{active && fps[cam.stream_key] != null
                  ? `${fps[cam.stream_key].toFixed(1)}${
                      !inferenceActive[cam.stream_key] ? ""
                        : detFps[cam.stream_key] > 0 ? ` (${detFps[cam.stream_key].toFixed(1)})`
                        : " (준비 중)"}`
                  : "—"}</td>
                <td>
                  {/* 모델 선택 → 모델 설정 → 추론 토글 (deepeye 컨트롤 순서) */}
                  <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                    <button
                      onClick={() => setModalCamKey(cam.stream_key)}
                      title={modelText}
                      disabled={modelsByCam[cam.stream_key] === undefined || toggling[cam.stream_key]}
                    >
                      모델{hasModels ? ` (${sel.length})` : ""}
                    </button>
                    <button
                      onClick={() => setConfModalCamKey(cam.stream_key)}
                      disabled={!hasModels}
                    >
                      설정
                    </button>
                    <SegmentedToggle
                      enabled={camEnabled}
                      onChange={(on) => toggleInference(cam.stream_key, on)}
                      disabled={!hasModels || toggling[cam.stream_key]}
                    />
                  </div>
                </td>
                <td style={{ textAlign: "right", whiteSpace: "nowrap" }}>
                  <button
                    onClick={() => {
                      setEditCam(cam);
                      setFormOpen(true);
                    }}
                  >
                    수정
                  </button>{" "}
                  <button className="danger" onClick={() => deleteCam(cam)}>
                    삭제
                  </button>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>

      <section className="gpu-util-control" aria-labelledby="gpu-util-label">
        <div className="gpu-util-copy">
          <label id="gpu-util-label" htmlFor="gpu-util-target">
            최대 GPU 사용 %
          </label>
          <p>카메라 수와 모델 부하에 맞춰 det FPS를 자동 배분합니다.</p>
        </div>
        <div className="gpu-util-slider">
          <input
            id="gpu-util-target"
            type="range"
            min="10"
            max="100"
            step="1"
            value={gpuUtilTargetPct}
            onPointerDown={() =>
              gpuUtilInitialTargetGateRef.current?.markUserTouched()
            }
            onKeyDown={() =>
              gpuUtilInitialTargetGateRef.current?.markUserTouched()
            }
            onChange={(event) => {
              gpuUtilInitialTargetGateRef.current?.markUserTouched();
              setError("");
              setGpuUtilTargetPct(Number(event.target.value));
            }}
          />
          <output htmlFor="gpu-util-target">{gpuUtilTargetPct}%</output>
        </div>
        <div className="gpu-util-duty" aria-live="polite">
          <span>{gpuDevice || "현재 측정"}</span>
          <strong>{gpuUtilDutyPct.toFixed(0)}%</strong>
        </div>
      </section>

      <section className="live-section">
        <h2 className="grid-heading">실시간 그리드</h2>
        <CameraGrid
          cams={cams}
          onFps={handleFps}
          onDetFps={handleDetFps}
          inferenceActive={inferenceActive}
          settingsByCam={modelSettingsByCam}
          epochs={playerEpoch}
        />
      </section>

      <CameraFormModal
        open={formOpen}
        editCam={editCam}
        onClose={() => setFormOpen(false)}
        onSave={handleSave}
      />

      {/* 모델 관리 모달 (preset 선택 + custom .pt 업로드/삭제) */}
      {modalCamKey !== null && (
        <ModelManagerModal
          open={modalCamKey !== null}
          onClose={() => setModalCamKey(null)}
          cameraName={cams.find((c) => c.stream_key === modalCamKey)?.name ?? "카메라"}
          engine={engine}
          selected={modelsByCam[modalCamKey] ?? []}
          saving={toggling[modalCamKey]}
          onSelectedChange={(list) => handleModelsChange(modalCamKey, list)}
        />
      )}

      {/* 모델 설정 모달 (conf + 클래스 필터 + 클래스 색상) */}
      {confModalCamKey !== null && (
        <ModelSettingsModal
          open={confModalCamKey !== null}
          onClose={() => setConfModalCamKey(null)}
          cameraName={cams.find((c) => c.stream_key === confModalCamKey)?.name ?? "카메라"}
          closedSetCoco={spec.closed_set_coco}
          fallbackConf={confs[confModalCamKey] ?? DEFAULT_CONF}
          selectedModels={modelsByCam[confModalCamKey] ?? []}
          settings={modelSettingsByCam[confModalCamKey] ?? {}}
          onSettingsChange={(next) => handleSettingsChange(confModalCamKey, next)}
        />
      )}
    </main>
  );
}
