"""모델별 YOLO worker pool.

같은 모델을 쓰는 카메라는 한 subprocess에서 micro-batch하고, 서로 다른 모델은
모델별 subprocess로 병렬 실행한다. 메인 FastAPI 프로세스는 torch/ultralytics를
import하지 않으며 capture thread는 source별 최신 frame 한 장만 pending에 남긴다.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import platform
import queue
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from app import config
from app.inference.engines import DEFAULT_ENGINE, ENGINES, engine_of
from app.inference.models_dir import is_preset

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """단일 객체 탐지 결과."""

    class_id: int
    class_name: str
    confidence: float
    xyxy: tuple[int, int, int, int]
    model: str = ""


@dataclass
class FrameRequest:
    """capture thread에서 worker pool로 보내는 프레임."""

    source_id: str
    frame: np.ndarray
    timestamp: float
    conf_threshold: Optional[float] = None
    model_names: Optional[list[str]] = None
    request_id: int = 0
    imgsz: int = config.INFERENCE_IMGSZ_STAGES[-1]


@dataclass(frozen=True)
class ControlMessage:
    """parent에서 detector session으로 전달하는 picklable 제어 메시지."""

    kind: str
    payload: tuple[str, ...]


@dataclass
class InferenceResult:
    """worker pool 결과."""

    source_id: str
    timestamp: float
    detections: list[Detection] = field(default_factory=list)
    # WS SEAM: detections 좌표가 기준으로 삼는 실제 request frame 치수.
    frame_w: int = 0
    frame_h: int = 0
    # batch 전체 시간이 아니라 item당 유효 service time. autotuner가 batching 이득을 본다.
    infer_ms: float = 0.0
    idle_ms: float = 0.0
    request_id: int = 0
    model: str = ""
    batch_size: int = 1
    effective_imgsz: int = 0
    oom_recovered: bool = False
    device: str = ""


@dataclass
class _PendingAggregate:
    request: "_AggregateRequest"
    expected_models: set[str]
    created_at: float
    partials: dict[str, InferenceResult] = field(default_factory=dict)


@dataclass(frozen=True)
class _AggregateRequest:
    """결과 조립에 필요한 작은 metadata. 원본 frame을 붙잡아 메모리를 키우지 않는다."""

    source_id: str
    timestamp: float
    request_id: int
    imgsz: int
    model_names: tuple[str, ...]
    frame_w: int
    frame_h: int


def _group_requests_by_imgsz(requests: list[FrameRequest]) -> list[list[FrameRequest]]:
    """같은 imgsz만 한 tensor batch에 넣되 최초 bucket 순서를 보존한다."""
    grouped: dict[int, list[FrameRequest]] = {}
    for request in requests:
        grouped.setdefault(int(request.imgsz), []).append(request)
    return list(grouped.values())


def _merge_partial_results(
    request: FrameRequest | _AggregateRequest,
    partials: list[InferenceResult],
) -> InferenceResult:
    """모델별 partial을 하나의 기존 WS 결과 계약으로 합친다."""
    if isinstance(request, FrameRequest):
        frame_h, frame_w = request.frame.shape[:2]
    else:
        frame_h, frame_w = request.frame_h, request.frame_w
    effective_sizes = [item.effective_imgsz for item in partials if item.effective_imgsz > 0]
    devices = {item.device for item in partials if item.device}
    return InferenceResult(
        source_id=request.source_id,
        timestamp=request.timestamp,
        detections=[detection for item in partials for detection in item.detections],
        frame_w=int(frame_w),
        frame_h=int(frame_h),
        infer_ms=sum(item.infer_ms for item in partials),
        idle_ms=sum(item.idle_ms for item in partials),
        request_id=request.request_id,
        batch_size=max((item.batch_size for item in partials), default=1),
        effective_imgsz=min(effective_sizes, default=int(request.imgsz)),
        oom_recovered=any(item.oom_recovered for item in partials),
        device=next(iter(devices)) if len(devices) == 1 else ",".join(sorted(devices)),
    )


class _ModelLane:
    """한 모델을 한 번만 로드하는 parent-side subprocess lane."""

    def __init__(
        self,
        ctx,
        engine: str,
        model_name: str,
        device: Optional[str],
        *,
        batch_max: int,
        batch_timeout_sec: float,
        min_imgsz: int,
        gpu=None,
        initial_control: ControlMessage | None = None,
    ) -> None:
        self.engine = engine
        self.model_name = model_name
        self.device = device
        self._ctx = ctx
        self._gpu = gpu
        self._batch_max = max(1, int(batch_max))
        self._batch_timeout_sec = max(0.0, float(batch_timeout_sec))
        self._min_imgsz = max(32, int(min_imgsz))
        self._initial_control = initial_control
        self._ready = None
        self._pending_lock = threading.Lock()
        self._pending: OrderedDict[str, FrameRequest] = OrderedDict()
        self.in_q = None
        self.out_q = None
        self._stop_event = None
        self._proc = None

    def start(self) -> None:
        if self.is_alive():
            return
        self.in_q = self._ctx.Queue(maxsize=max(self._batch_max * 2, self._batch_max + 1))
        self.out_q = self._ctx.Queue(maxsize=max(self._batch_max * 4, 16))
        self._stop_event = self._ctx.Event()
        self._ready = self._ctx.Event()
        self._proc = self._ctx.Process(
            target=_model_worker_main,
            args=(
                self.engine,
                self.model_name,
                self.in_q,
                self.out_q,
                self._stop_event,
                self.device,
                self._batch_max,
                self._batch_timeout_sec,
                self._min_imgsz,
                self._ready,
                self._gpu.add(self) if self._gpu else None,
            ),
            daemon=True,
            name=f"inference-{self.engine}-{self.model_name.rsplit('.', 1)[0]}",
        )
        try:
            self._proc.start()
        except Exception:
            if self._gpu:
                self._gpu.discard(self)
            self._proc = None
            raise
        initial_control = getattr(self, "_initial_control", None)
        if initial_control is not None and not self.send_control(initial_control):
            logger.warning(
                "Initial detector control delivery failed: model=%s kind=%s",
                self.model_name,
                initial_control.kind,
            )
        logger.info(
            "Model worker started: model=%s pid=%s device=%s batch=%d/%dms",
            self.model_name,
            self._proc.pid,
            self.device or "auto",
            self._batch_max,
            round(self._batch_timeout_sec * 1000),
        )

    def stop(self) -> None:
        with self._pending_lock:
            self._pending.clear()
        if self._proc is None:
            return
        if self._stop_event is not None:
            self._stop_event.set()
        if self.in_q is not None:
            try:
                self.in_q.put_nowait(None)
            except (queue.Full, OSError, ValueError):
                pass
        self._proc.join(timeout=5)
        if self._proc.is_alive():
            logger.warning("Model worker did not exit gracefully: %s", self.model_name)
            self._proc.terminate()
            self._proc.join(timeout=1)
        if self._gpu:
            self._gpu.discard(self)
        self._proc = None
        self.in_q = None
        self.out_q = None
        self._stop_event = None

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.is_alive()

    def enqueue(self, request: FrameRequest) -> Optional[int]:
        """source별 pending 한 장. 기존 source 위치는 유지해 busy source 독점을 막는다."""
        with self._pending_lock:
            displaced = self._pending.get(request.source_id)
            self._pending[request.source_id] = request
        return displaced.request_id if displaced is not None else None

    def send_control(self, message: ControlMessage) -> bool:
        """frame queue 순서를 보존한 채 session 제어 메시지를 전달한다."""
        if self.in_q is None:
            return False
        try:
            self.in_q.put_nowait(message)
        except (queue.Full, OSError, ValueError):
            return False
        return True

    def set_initial_control(self, message: ControlMessage | None) -> None:
        """다음 start/respawn 직후 frame보다 먼저 적용할 제어 상태."""
        self._initial_control = message

    def flush(self, blocked: set[str]) -> int:
        """round-robin pending을 IPC queue로 이동. queue가 차면 최신값을 parent에 보존한다."""
        # 모델 로딩 중에는 오래된 프레임을 쌓지 않고 소스별 최신 한 장만 남긴다.
        if self.in_q is None or (self._ready is not None and not self._ready.is_set()):
            return 0
        flushed = 0
        with self._pending_lock:
            for source_id in list(self._pending):
                # 결과 큐가 있어야 완료를 기다릴 수 있다.
                if self.out_q is not None and source_id in blocked:
                    continue
                request = self._pending[source_id]
                try:
                    self.in_q.put_nowait(request)
                except queue.Full:
                    break
                except (OSError, ValueError):
                    break
                self._pending.pop(source_id, None)
                flushed += 1
        return flushed

    def drain(self) -> list[InferenceResult]:
        if self.out_q is None:
            return []
        results: list[InferenceResult] = []
        while True:
            try:
                results.append(self.out_q.get_nowait())
            except queue.Empty:
                break
        return results


class InferenceWorker:
    """모델별 process pool facade.

    기존 StreamManager/API가 사용하던 start/stop/submit/drain/config 계약은 유지한다.
    """

    _IN_QUEUE_SIZE = config.INFERENCE_BATCH_MAX * 2
    _OUT_QUEUE_SIZE = max(config.INFERENCE_BATCH_MAX * 4, 16)
    _BATCH_MAX = config.INFERENCE_BATCH_MAX
    _BATCH_TIMEOUT_SEC = config.INFERENCE_BATCH_TIMEOUT_SEC
    _AGGREGATE_TIMEOUT_SEC = config.INFERENCE_AGGREGATE_TIMEOUT_SEC
    _MAX_INFLIGHT_PER_SOURCE = 4

    def __init__(
        self,
        model_name: Optional[str] = None,
        conf_threshold: Optional[float] = None,
        device: Optional[str] = None,
        engine: str = DEFAULT_ENGINE,
    ) -> None:
        if engine not in ENGINES:
            raise ValueError(f"알 수 없는 추론 엔진: {engine!r}")
        self._engine = engine
        engine_default = ENGINES[engine].default
        configured_default = (
            config.YOLO_DEFAULT_MODEL if engine == DEFAULT_ENGINE else engine_default
        )
        if model_name is None and engine_of(configured_default) != engine:
            logger.warning(
                "Configured default model %r does not belong to engine %r; "
                "falling back to %r",
                configured_default,
                engine,
                engine_default,
            )
            configured_default = engine_default
        self.model_name = model_name or configured_default
        if engine_of(self.model_name) != self._engine:
            raise ValueError(
                f"엔진 {self._engine!r}이 소유하지 않는 preset 모델: {self.model_name!r}"
            )
        self.conf_threshold = float(
            conf_threshold if conf_threshold is not None else config.YOLO_CONF_THRESHOLD
        )
        self.device = device or os.getenv("YOLO_DEVICE") or None
        self._ctx = mp.get_context("spawn")
        self._gpu = None
        if self.device != "cpu" and (platform.node().partition(".")[0] == "deepi-a6000" or os.getenv("HARNESS_PINNED_GPU")):
            import runpy

            self._gpu = runpy.run_path("/home/kim/harness/engine/host.py")["GpuPool"](self._ctx)
        self._pool_lock = threading.RLock()
        self._lanes: dict[str, _ModelLane] = {}
        self._desired_models: set[str] = {self.model_name}
        self._running = False
        self._enabled = True
        self._prompt_classes: tuple[str, ...] = ()

        self._aggregate_lock = threading.Lock()
        self._aggregates: dict[int, _PendingAggregate] = {}
        self._aggregate_ids_by_source: dict[str, deque[int]] = {}
        self._ready_results: deque[InferenceResult] = deque()
        self._next_request_id = 1

        self._stats_lock = threading.Lock()
        self._submit_count = 0
        self._drop_count = 0
        # 모델 lane별 실제 service duty EWMA. 합성값은 별도 GPU 조회 없이
        # 1 - product(1 - lane_duty)로 계산해 병렬 lane의 busy union을 근사한다.
        self._duty_lock = threading.Lock()
        self._lane_duty_ewma: dict[str, float] = {}

    def _make_lane(self, model_name: str) -> _ModelLane:
        return _ModelLane(
            self._ctx,
            self._engine,
            model_name,
            self.device,
            gpu=self._gpu,
            batch_max=self._BATCH_MAX,
            batch_timeout_sec=self._BATCH_TIMEOUT_SEC,
            min_imgsz=config.INFERENCE_IMGSZ_STAGES[0],
            initial_control=(
                ControlMessage("set_classes", self._prompt_classes)
                if self._prompt_classes
                else None
            ),
        )

    def _ensure_lane_locked(self, model_name: str) -> _ModelLane:
        lane = self._lanes.get(model_name)
        if lane is None:
            lane = self._make_lane(model_name)
            self._lanes[model_name] = lane
        if self._running and self._enabled:
            lane.start()
        return lane

    # ── lifecycle ────────────────────────────────────────────────

    def start(self) -> None:
        with self._pool_lock:
            self._running = True
            if not self._enabled:
                return
            for model_name in sorted(self._desired_models):
                self._ensure_lane_locked(model_name)

    def stop(self) -> None:
        with self._pool_lock:
            self._running = False
            lanes = list(self._lanes.values())
        for lane in lanes:
            lane.stop()
        with self._aggregate_lock:
            self._aggregates.clear()
            self._aggregate_ids_by_source.clear()
            self._ready_results.clear()
        duty_lock = getattr(self, "_duty_lock", None)
        if duty_lock is not None:
            with duty_lock:
                self._lane_duty_ewma.clear()
        logger.info("Inference worker pool stopped")

    def is_alive(self) -> bool:
        with self._pool_lock:
            if not self._running or not self._enabled or not self._desired_models:
                return True
            return all(
                (lane := self._lanes.get(model_name)) is not None and lane.is_alive()
                for model_name in self._desired_models
            )

    def configure_models(self, model_names: set[str]) -> None:
        """active source가 실제로 요구하는 model lane만 유지해 VRAM을 회수한다."""
        desired = {
            name
            for name in model_names
            if is_preset(name) and engine_of(name) == self._engine
        }
        with self._pool_lock:
            self._desired_models = desired
            if self._running and self._enabled:
                for model_name in sorted(desired):
                    self._ensure_lane_locked(model_name)
            stale = [
                self._lanes.pop(name)
                for name in list(self._lanes)
                if name not in desired
            ]
            if stale:
                with self._aggregate_lock:
                    for key, aggregate in list(self._aggregates.items()):
                        if not aggregate.expected_models.issubset(desired):
                            self._remove_aggregate_locked(key)
        for lane in stale:
            lane.stop()
        duty_lock = getattr(self, "_duty_lock", None)
        if duty_lock is not None:
            with duty_lock:
                self._lane_duty_ewma = {
                    name: duty
                    for name, duty in self._lane_duty_ewma.items()
                    if name in desired
                }

    # ── 제출/결과 ───────────────────────────────────────────────

    def _remove_aggregate_locked(self, request_id: int) -> Optional[_PendingAggregate]:
        aggregate = self._aggregates.pop(request_id, None)
        if aggregate is None:
            return None
        source_ids = self._aggregate_ids_by_source.get(aggregate.request.source_id)
        if source_ids is not None:
            try:
                source_ids.remove(request_id)
            except ValueError:
                pass
            if not source_ids:
                self._aggregate_ids_by_source.pop(aggregate.request.source_id, None)
        return aggregate

    def _cancel_aggregate(self, request_id: int) -> bool:
        with self._aggregate_lock:
            return self._remove_aggregate_locked(request_id) is not None

    def submit(self, req: FrameRequest) -> bool:
        """요청을 모델별 lane에 fan-out. 각 lane pending은 source별 latest-wins."""
        with self._pool_lock:
            if not self._enabled:
                return False
            requested = req.model_names if req.model_names else [self.model_name]
            model_names = list(
                dict.fromkeys(
                    name
                    for name in requested
                    if is_preset(name) and engine_of(name) == self._engine
                )
            )
            if not model_names:
                return False
            request_id = self._next_request_id
            self._next_request_id += 1
            imgsz = min(
                config.INFERENCE_IMGSZ_STAGES,
                key=lambda stage: abs(stage - max(1, int(req.imgsz))),
            )
            aggregate_request = replace(
                req,
                request_id=request_id,
                model_names=model_names,
                imgsz=imgsz,
            )
            frame_h, frame_w = aggregate_request.frame.shape[:2]
            aggregate_meta = _AggregateRequest(
                source_id=aggregate_request.source_id,
                timestamp=aggregate_request.timestamp,
                request_id=request_id,
                imgsz=imgsz,
                model_names=tuple(model_names),
                frame_w=int(frame_w),
                frame_h=int(frame_h),
            )
            bounded_drops = 0
            with self._aggregate_lock:
                source_ids = self._aggregate_ids_by_source.setdefault(
                    req.source_id, deque()
                )
                while len(source_ids) >= self._MAX_INFLIGHT_PER_SOURCE:
                    old_id = source_ids.popleft()
                    if self._aggregates.pop(old_id, None) is not None:
                        bounded_drops += 1
                source_ids.append(request_id)
                self._aggregates[request_id] = _PendingAggregate(
                    request=aggregate_meta,
                    expected_models=set(model_names),
                    created_at=time.monotonic(),
                )

            displaced_ids: set[int] = set()
            for model_name in model_names:
                lane = self._ensure_lane_locked(model_name)
                displaced = lane.enqueue(
                    replace(aggregate_request, model_names=[model_name])
                )
                if displaced:
                    displaced_ids.add(displaced)

        dropped = sum(self._cancel_aggregate(old_id) for old_id in displaced_ids)
        with self._stats_lock:
            self._submit_count += 1
            self._drop_count += dropped + bounded_drops
        return True

    def flush_pending(self) -> int:
        with self._pool_lock:
            # pending 자신 외에 같은 소스의 미완료 요청이 있으면 최신 한 장만 대기한다.
            with self._aggregate_lock:
                blocked = {
                    sid for sid, ids in self._aggregate_ids_by_source.items()
                    if len(ids) > 1
                }
            return sum(lane.flush(blocked) for lane in self._lanes.values())

    def _collect_lane_results(self) -> list[InferenceResult]:
        with self._pool_lock:
            lanes = list(self._lanes.values())
        return [result for lane in lanes for result in lane.drain()]

    def _observe_lane_duty(self, result: InferenceResult) -> bool:
        """유효한 model partial의 service/idle duty를 lane별 bounded EWMA로 기록."""
        model_name = str(getattr(result, "model", ""))
        infer_ms = float(getattr(result, "infer_ms", 0.0))
        idle_ms = float(getattr(result, "idle_ms", 0.0))
        cycle_ms = infer_ms + idle_ms
        if not model_name or infer_ms <= 0.0 or cycle_ms <= 0.0:
            return False
        duty = max(0.0, min(1.0, infer_ms / cycle_ms))
        with self._duty_lock:
            previous = self._lane_duty_ewma.get(model_name)
            if previous is None:
                self._lane_duty_ewma[model_name] = duty
            else:
                alpha = config.AUTOTUNE_EWMA_ALPHA
                self._lane_duty_ewma[model_name] = previous + alpha * (
                    duty - previous
                )
        return True

    def get_pool_duty(self) -> float:
        """활성 모델 lane들의 busy union 근사값(0..1)."""
        duty_lock = getattr(self, "_duty_lock", None)
        if duty_lock is None:
            return 0.0
        with duty_lock:
            duties = tuple(self._lane_duty_ewma.values())
        idle_union = 1.0
        for duty in duties:
            idle_union *= 1.0 - max(0.0, min(1.0, duty))
        return max(0.0, min(1.0, 1.0 - idle_union))

    def drain_results(self) -> list[InferenceResult]:
        partials = self._collect_lane_results()
        for partial in partials:
            self._observe_lane_duty(partial)
        now = time.monotonic()
        completed: list[InferenceResult] = []
        with self._aggregate_lock:
            for partial in partials:
                aggregate = self._aggregates.get(partial.request_id)
                if aggregate is None or partial.model not in aggregate.expected_models:
                    continue
                aggregate.partials[partial.model] = partial
                if aggregate.expected_models.issubset(aggregate.partials):
                    ordered = [
                        aggregate.partials[name]
                        for name in aggregate.request.model_names or []
                        if name in aggregate.partials
                    ]
                    completed.append(_merge_partial_results(aggregate.request, ordered))
                    self._remove_aggregate_locked(partial.request_id)

            for request_id, aggregate in list(self._aggregates.items()):
                if now - aggregate.created_at < self._AGGREGATE_TIMEOUT_SEC:
                    continue
                if aggregate.partials:
                    ordered = [
                        aggregate.partials[name]
                        for name in aggregate.request.model_names or []
                        if name in aggregate.partials
                    ]
                    completed.append(_merge_partial_results(aggregate.request, ordered))
                self._remove_aggregate_locked(request_id)

            completed.sort(key=lambda result: result.request_id)
            self._ready_results.extend(completed)
            ready = list(self._ready_results)
            self._ready_results.clear()
        self.flush_pending()
        return ready

    def get_result(self, timeout: float = 0.0) -> Optional[InferenceResult]:
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            results = self.drain_results()
            if results:
                if len(results) > 1:
                    with self._aggregate_lock:
                        self._ready_results.extend(results[1:])
                return results[0]
            if timeout <= 0.0 or time.monotonic() >= deadline:
                return None
            time.sleep(min(0.005, max(0.0, deadline - time.monotonic())))

    def get_queue_stats(self) -> dict[str, int]:
        with self._stats_lock:
            return {"submitted": self._submit_count, "dropped": self._drop_count}

    def get_pool_status(self) -> dict:
        with self._pool_lock:
            return {
                "models": sorted(self._desired_models),
                "workers": {
                    name: {"alive": lane.is_alive()}
                    for name, lane in self._lanes.items()
                },
                "batch_max": self._BATCH_MAX,
                "batch_timeout_ms": self._BATCH_TIMEOUT_SEC * 1000.0,
            }

    # ── 런타임 제어 ──────────────────────────────────────────────

    def set_model(self, model_name: str) -> None:
        if not is_preset(model_name) or engine_of(model_name) != self._engine:
            raise ValueError(
                f"엔진 {self._engine!r}이 소유하지 않는 preset 모델: {model_name!r}"
            )
        with self._pool_lock:
            old_model = self.model_name
            self.model_name = model_name
            desired = set(self._desired_models)
        if old_model in desired:
            desired.discard(old_model)
            desired.add(model_name)
            self.configure_models(desired)
        logger.info("Global model switch: %s → %s", old_model, model_name)

    def set_engine(self, engine: str) -> None:
        """모든 lane subprocess를 종료해 VRAM을 반납한 뒤 엔진을 전환한다."""
        if engine not in ENGINES:
            raise ValueError(f"알 수 없는 추론 엔진: {engine!r}")
        from app.inference import adapters

        if not adapters.is_implemented(engine):
            raise ValueError(f"아직 구현되지 않은 추론 엔진: {engine!r}")
        with self._pool_lock:
            if self._engine == engine:
                return
            old_engine = self._engine
        self.configure_models(set())
        with self._aggregate_lock:
            self._aggregates.clear()
            self._aggregate_ids_by_source.clear()
            self._ready_results.clear()
        with self._pool_lock:
            self._engine = engine
            self.model_name = ENGINES[engine].default
        logger.info("Inference engine switch: %s → %s", old_engine, engine)

    def send_control(self, message: ControlMessage) -> int:
        """현재 생성된 lane에 제어 메시지를 fan-out하고 성공 개수를 반환한다."""
        with self._pool_lock:
            lanes = list(self._lanes.values())
        return sum(lane.send_control(message) for lane in lanes)

    def set_prompt(self, names: list[str] | tuple[str, ...]) -> int:
        """현재와 미래 lane이 공유할 prompt를 저장하고 live lane에 반영한다."""
        prompt_classes = tuple(dict.fromkeys(str(name) for name in names if name))
        initial = (
            ControlMessage("set_classes", prompt_classes)
            if prompt_classes
            else None
        )
        live_message = initial or ControlMessage("reset_classes", ())
        with self._pool_lock:
            self._prompt_classes = prompt_classes
            lanes = list(self._lanes.values())
            for lane in lanes:
                lane.set_initial_control(initial)
        return sum(lane.send_control(live_message) for lane in lanes)

    def set_enabled(self, enabled: bool) -> None:
        enabled = bool(enabled)
        with self._pool_lock:
            if self._enabled == enabled:
                return
            self._enabled = enabled
            lanes = list(self._lanes.values())
            desired = set(self._desired_models)
        if not enabled:
            for lane in lanes:
                lane.stop()
            with self._aggregate_lock:
                self._aggregates.clear()
                self._aggregate_ids_by_source.clear()
                self._ready_results.clear()
            duty_lock = getattr(self, "_duty_lock", None)
            if duty_lock is not None:
                with duty_lock:
                    self._lane_duty_ewma.clear()
        elif self._running:
            self.configure_models(desired)
        logger.info("Inference enabled=%s", enabled)

    def set_conf_threshold(self, threshold: float) -> None:
        self.conf_threshold = float(threshold)

    def get_status(self) -> dict:
        return {
            "enabled": self._enabled,
            "model": self.model_name,
            "conf_threshold": self.conf_threshold,
            "device": (self._gpu.status if self._gpu else "") or self.device or "auto",
            "engine": self._engine,
        }


def _next_lower_imgsz(imgsz: int, minimum: int) -> int:
    stages = [stage for stage in config.INFERENCE_IMGSZ_STAGES if stage >= minimum]
    lower = [stage for stage in stages if stage < imgsz]
    return max(lower, default=minimum)


def _resize_long_side(frame: np.ndarray, imgsz: int) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = imgsz / max(h, w)
    if scale >= 1.0:
        return frame
    import cv2

    return cv2.resize(
        frame,
        (max(1, round(w * scale)), max(1, round(h * scale))),
        interpolation=cv2.INTER_AREA,
    )


def _rescale_result(
    result: InferenceResult,
    *,
    frame_w: int,
    frame_h: int,
) -> InferenceResult:
    if result.frame_w <= 0 or result.frame_h <= 0:
        return replace(result, frame_w=frame_w, frame_h=frame_h)
    sx = frame_w / result.frame_w
    sy = frame_h / result.frame_h
    detections = [
        replace(
            detection,
            xyxy=(
                round(detection.xyxy[0] * sx),
                round(detection.xyxy[1] * sy),
                round(detection.xyxy[2] * sx),
                round(detection.xyxy[3] * sy),
            ),
        )
        for detection in result.detections
    ]
    return replace(result, detections=detections, frame_w=frame_w, frame_h=frame_h)


def _is_cuda_oom(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "out of memory" in text and ("cuda" in text or "gpu" in text)


def _model_worker_main(
    engine: str,
    model_name: str,
    in_q,
    out_q,
    stop_event,
    device_override: Optional[str],
    batch_max: int,
    batch_timeout_sec: float,
    min_imgsz: int,
    ready=None,
    gpu_uuid=None,
) -> None:
    """모델 하나를 로드해 source frame을 micro-batch하는 subprocess entry."""
    config.setup_logging()
    if gpu_uuid is not None:
        import runpy

        if not runpy.run_path("/home/kim/harness/engine/host.py")["bind_gpu"](gpu_uuid, stop_event):
            return
        device_override = "cuda:0"
    import torch
    from app.inference import adapters

    worker_logger = logging.getLogger(f"rtsp-streaming.inference.worker.{model_name}")
    if device_override:
        device = device_override
    elif torch.cuda.is_available():
        device = "cuda:0"
    else:
        device = "cpu"

    try:
        session = adapters.create(engine, model_name, device)
    except Exception as exc:
        if gpu_uuid is None and device.startswith("cuda") and _is_cuda_oom(exc):
            worker_logger.warning("Model load CUDA OOM, CPU fallback: %s", model_name)
            torch.cuda.empty_cache()
            device = "cpu"
            try:
                session = adapters.create(engine, model_name, device)
            except Exception:
                worker_logger.exception("Model load CPU fallback failed: %s", model_name)
                return
        else:
            worker_logger.exception("Model load failed: %s", model_name)
            return
    honors_imgsz = adapters.honors_imgsz(engine)
    if ready is not None:
        ready.set()

    measured = False
    idle_started = time.perf_counter()

    def infer_group(
        requests: list[FrameRequest],
        *,
        recovered: bool = False,
    ) -> list[InferenceResult]:
        nonlocal device, measured
        if not requests:
            return []
        conf = min(
            request.conf_threshold
            if request.conf_threshold is not None
            else config.YOLO_CONF_THRESHOLD
            for request in requests
        )
        started = time.perf_counter()
        try:
            per_frame = session.infer(
                [request.frame for request in requests],
                conf=conf,
                imgsz=int(requests[0].imgsz),
            )
        except Exception as exc:
            if not _is_cuda_oom(exc):
                worker_logger.exception("Inference failed: model=%s", model_name)
                return [
                    InferenceResult(
                        request.source_id,
                        request.timestamp,
                        frame_w=int(request.frame.shape[1]),
                        frame_h=int(request.frame.shape[0]),
                        request_id=request.request_id,
                        model=model_name,
                        effective_imgsz=int(request.imgsz),
                        oom_recovered=recovered,
                        device=device,
                    )
                    for request in requests
                ]

            worker_logger.warning(
                "CUDA OOM recovery: model=%s batch=%d imgsz=%d",
                model_name,
                len(requests),
                requests[0].imgsz,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if len(requests) > 1:
                middle = len(requests) // 2
                return infer_group(requests[:middle], recovered=True) + infer_group(
                    requests[middle:], recovered=True
                )

            request = requests[0]
            if honors_imgsz:
                lower = _next_lower_imgsz(int(request.imgsz), min_imgsz)
                if lower < request.imgsz:
                    original_h, original_w = request.frame.shape[:2]
                    smaller = replace(
                        request,
                        frame=_resize_long_side(request.frame, lower),
                        imgsz=lower,
                    )
                    retried = infer_group([smaller], recovered=True)
                    return [
                        _rescale_result(item, frame_w=original_w, frame_h=original_h)
                        for item in retried
                    ]

            if gpu_uuid is not None:
                worker_logger.exception("CUDA OOM at minimum imgsz: %s", model_name)
                return []
            if device.startswith("cuda"):
                worker_logger.error(
                    "CUDA OOM at minimum imgsz=%d; model lane CPU fallback: %s",
                    min_imgsz,
                    model_name,
                )
                session.to("cpu")
                device = "cpu"
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return infer_group(requests, recovered=True)
            worker_logger.exception("CPU inference OOM: model=%s", model_name)
            return []

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        telemetry_valid = measured
        measured = True
        per_item_ms = elapsed_ms / len(requests) if telemetry_valid else 0.0
        batch_size = len(requests)
        results: list[InferenceResult] = []
        for request, detections in zip(requests, per_frame):
            threshold = (
                request.conf_threshold
                if request.conf_threshold is not None
                else config.YOLO_CONF_THRESHOLD
            )
            detections = [
                detection
                for detection in detections
                if detection.confidence >= threshold
            ]
            results.append(
                InferenceResult(
                    source_id=request.source_id,
                    timestamp=request.timestamp,
                    detections=detections,
                    frame_w=int(request.frame.shape[1]),
                    frame_h=int(request.frame.shape[0]),
                    infer_ms=per_item_ms,
                    request_id=request.request_id,
                    model=model_name,
                    batch_size=batch_size,
                    effective_imgsz=int(request.imgsz),
                    oom_recovered=recovered,
                    device=device,
                )
            )
        return results

    def apply_control(message: ControlMessage) -> None:
        if message.kind not in {"set_classes", "reset_classes"}:
            worker_logger.warning("Unknown control message: %s", message.kind)
            return
        try:
            if message.kind == "set_classes":
                session.set_classes(list(message.payload))
            else:
                session.reset_classes()
        except Exception:
            worker_logger.exception("Control message failed: kind=%s", message.kind)

    try:
        while not stop_event.is_set():
            try:
                first = in_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if first is None:
                break
            if isinstance(first, ControlMessage):
                apply_control(first)
                idle_started = time.perf_counter()
                continue

            idle_ms = (time.perf_counter() - idle_started) * 1000.0
            latest: OrderedDict[str, FrameRequest] = OrderedDict(
                [(first.source_id, first)]
            )
            deadline = time.perf_counter() + batch_timeout_sec
            while len(latest) < batch_max:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                try:
                    request = in_q.get(timeout=remaining)
                except queue.Empty:
                    break
                if request is None:
                    stop_event.set()
                    break
                if isinstance(request, ControlMessage):
                    apply_control(request)
                    continue
                latest[request.source_id] = request

            requests = list(latest.values())
            results: list[InferenceResult] = []
            for group in _group_requests_by_imgsz(requests):
                results.extend(infer_group(group))
            idle_per_item = idle_ms / max(1, len(requests))
            for result in results:
                if result.infer_ms > 0.0:
                    result.idle_ms = idle_per_item
                try:
                    out_q.put_nowait(result)
                except queue.Full:
                    try:
                        out_q.get_nowait()
                        out_q.put_nowait(result)
                    except (queue.Empty, queue.Full):
                        pass
            idle_started = time.perf_counter()
    finally:
        session.close()
        worker_logger.info("Model worker exiting: %s", model_name)
