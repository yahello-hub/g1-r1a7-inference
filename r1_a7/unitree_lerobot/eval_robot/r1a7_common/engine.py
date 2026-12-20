"""The asynchronous chunk-inference engine shared by every backend.

The control loop publishes at a fixed rate while a worker thread re-plans as
fast as ``inference_rate`` allows. Chunks are anchored on one absolute
control-step timeline and blended by ``ActionChunkBuffer``, so latency is
compensated exactly and there is no step change at a chunk boundary.

A backend supplies a ``ChunkPredictor``: given the canonical observation dict
and the task string, return a ``(T, D)`` action chunk. Everything else --
timing, ensembling, hardware, visualization, shutdown -- lives here.
"""

import logging
import queue
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Protocol

import numpy as np

from unitree_lerobot.eval_robot.r1a7_common.buffer import ActionChunkBuffer
from unitree_lerobot.eval_robot.r1a7_common.smoothing import ActionSmoother, SmootherConfig
from unitree_lerobot.eval_robot.r1a7_common.sources import (
    DatasetObservationSource,
    ObservationSource,
)

logger = logging.getLogger(__name__)


def confirm_policy_start() -> bool:
    """Read a complete line without input()'s optional readline integration."""
    print(
        "\nThe robot is now at the first recorded pose.\n"
        "Clear the workspace and keep the E-stop within reach.\n"
        "Type s and press ENTER in this terminal to run the policy; any other line cancels:",
        flush=True,
    )
    try:
        answer = sys.stdin.readline()
    except KeyboardInterrupt:
        logger.info("Start confirmation interrupted; policy not started.")
        return False
    if not answer:
        logger.info("Standard input closed; policy not started.")
        return False
    if answer.strip().lower() != "s":
        logger.info("Start confirmation declined; policy not started.")
        return False
    logger.info("Start confirmation received; starting policy inference.")
    return True


class ChunkPredictor(Protocol):
    """Maps one observation to a whole action chunk."""

    def __call__(self, observation: dict[str, Any], task: str) -> np.ndarray:
        ...


@dataclass
class EngineConfig:
    """Timing and safety knobs. Backends embed these in their own CLI config."""

    mode: str = "rerun"

    action_publish_rate: float = 30.0
    inference_rate: float = 30.0
    # 0 => use the policy's own chunk length, via `policy_horizon`.
    chunk_size: int = 0
    timing_log_interval_s: float = 1.0

    # Every chunk lives on one absolute timeline and overlapping chunks are
    # blended with weight exp(-coeff * age_in_chunk). That is ACT temporal
    # ensembling, and it is what removes the step change at a chunk boundary.
    # Small coeff -> near-uniform average (smoothest). Negative disables
    # blending and falls back to "newest chunk wins".
    action_ensemble_coeff: float = 0.01
    max_live_chunks: int = 16
    # Extra first-order low-pass on the published action. The ensemble above
    # already smooths across chunks, so this stays off by default; 1.0 = no
    # smoothing. It applies to the arm joints; see `gripper_smoothing_alpha`.
    action_smoothing_alpha: float = 1.0
    # Separate coefficient for the 4 Dex1 finger values. None => follow
    # action_smoothing_alpha (the historical single-alpha behaviour). Set to 1.0
    # to leave the grippers unfiltered, which is what a grasping task wants: the
    # fingers are an effectively binary open/close command, and filtering turns
    # "close now" into "half-closed for a few frames". See r1a7_common.smoothing.
    gripper_smoothing_alpha: float | None = None

    max_steps: int = 0
    replay_realtime: bool = True
    init_duration_s: float = 3.0
    show_live_images: bool = False


def _inference_worker_loop(
    request_queue: "queue.Queue",
    result_queue: "queue.Queue",
    stop_event: threading.Event,
    busy_event: threading.Event,
    source: ObservationSource,
    predict_fn: Callable[[dict[str, Any]], np.ndarray],
    failure: dict[str, Any] | None = None,
    max_consecutive_failures: int = 10,
) -> None:
    consecutive = 0
    while not stop_event.is_set():
        try:
            try:
                request = request_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            busy_event.set()
            try:
                snapshot = source.snapshot()
                if snapshot is None:
                    continue
                observation, state = snapshot
                started_at = time.monotonic()
                chunk = predict_fn(observation)
                result = {
                    "action_chunk": chunk,
                    "state": state,
                    "observation": observation,
                    "inference_start_time": started_at,
                    # Control step the observation belongs to. The chunk's step
                    # k is the prediction for control step origin_step + k, so
                    # this is what anchors the chunk on the shared timeline.
                    "origin_step": request,
                }
                # Never drop a finished chunk: a stale queue entry would throw
                # away GPU work the ensemble still wants.
                result_queue.put(result)
                consecutive = 0
            finally:
                busy_event.clear()
        except Exception as exc:
            consecutive += 1
            logger.error(
                f"Inference worker failed ({consecutive}/{max_consecutive_failures}): {exc}",
                exc_info=True,
            )
            # A predictor that always raises would otherwise leave the control
            # loop publishing nothing for the whole run -- on hardware that is
            # a silent freeze holding the last target. Stop instead, and let the
            # caller re-raise so the operator sees the real error.
            if consecutive >= max_consecutive_failures:
                logger.error(
                    f"Inference failed {consecutive} times in a row; aborting the run."
                )
                if failure is not None:
                    failure["error"] = exc
                stop_event.set()
                return


def resolve_horizon(cfg: EngineConfig, policy_horizon: int, chunk_capacity: int) -> int:
    """Pick the executable horizon, clamped to what the policy can produce."""
    horizon = int(cfg.chunk_size) if cfg.chunk_size > 0 else max(1, int(policy_horizon))
    if chunk_capacity and horizon > chunk_capacity:
        logger.warning(
            f"Requested horizon {horizon} exceeds the policy's chunk_size "
            f"{chunk_capacity}; clamping."
        )
        horizon = chunk_capacity
    return horizon


def run_evaluation(
    cfg: EngineConfig,
    source: ObservationSource,
    predictor: ChunkPredictor,
    layout: Any,
    horizon: int,
    robot: Any | None = None,
    visualizer: Any | None = None,
    dataset_source: DatasetObservationSource | None = None,
    stop_event: threading.Event | None = None,
    initial_action: np.ndarray | None = None,
) -> None:
    """Run the control loop until the episode ends, max_steps, or Ctrl-C.

    The caller owns construction and teardown of ``source``/``robot``/
    ``visualizer``; this function only drives them.
    """
    stop_event = stop_event or threading.Event()
    task = getattr(source, "task", "") or ""
    worker_thread: threading.Thread | None = None
    camera_viewer_thread: threading.Thread | None = None
    camera_viewer_stop = threading.Event()
    # Lets the worker hand a fatal error back to this thread; read in `finally`,
    # so it has to exist before the try block.
    failure: dict[str, Any] = {}

    # --- Bring the robot to the episode's first pose ----------------------
    if robot is not None and initial_action is not None:
        logger.info(
            f"Moving the robot to the first recorded pose over "
            f"{cfg.init_duration_s:.1f}s before asking to start..."
        )
        robot.move_to(initial_action, cfg.init_duration_s)
        time.sleep(0.5)
        if not confirm_policy_start():
            return

    if cfg.show_live_images and robot is not None:
        subscriber = getattr(source, "subscriber", None)
        if subscriber is None:
            logger.warning("Live camera preview requested, but the source has no camera subscriber.")
        else:
            def show_live_cameras() -> None:
                import cv2

                names = ("Head left", "Head right", "Wrist left", "Wrist right")
                try:
                    while not camera_viewer_stop.is_set():
                        frames, _ = subscriber.get()
                        if frames is not None:
                            tiles = []
                            for name, frame in zip(names, frames):
                                tile = cv2.resize(frame, (480, 360), interpolation=cv2.INTER_AREA)
                                cv2.putText(tile, name, (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                                            0.8, (0, 255, 0), 2, cv2.LINE_AA)
                                tiles.append(tile)
                            preview = np.vstack((np.hstack(tiles[:2]), np.hstack(tiles[2:])))
                            cv2.imshow("R1-A7 live cameras", preview)
                            if cv2.waitKey(1) & 0xFF == ord("q"):
                                camera_viewer_stop.set()
                                break
                        camera_viewer_stop.wait(0.03)
                except Exception as exc:
                    logger.warning(f"Live camera preview stopped: {exc}")
                finally:
                    cv2.destroyWindow("R1-A7 live cameras")

            camera_viewer_thread = threading.Thread(
                target=show_live_cameras, name="r1a7-camera-preview", daemon=True
            )
            camera_viewer_thread.start()

    try:
        # --- Start the inference worker ------------------------------------
        request_queue: queue.Queue = queue.Queue(maxsize=1)
        # Unbounded: the control loop drains every finished chunk each tick, and
        # a bounded queue would make the worker block or drop completed work.
        result_queue: queue.Queue = queue.Queue()
        busy_event = threading.Event()
        worker_thread = threading.Thread(
            target=_inference_worker_loop,
            args=(
                request_queue,
                result_queue,
                stop_event,
                busy_event,
                source,
                lambda observation: predictor(observation, task),
                failure,
            ),
            daemon=True,
        )
        worker_thread.start()

        publish_period = 1.0 / max(1e-6, cfg.action_publish_rate)
        inference_interval = 1.0 / max(1e-6, cfg.inference_rate)

        buffer = ActionChunkBuffer(
            horizon=horizon,
            coeff=cfg.action_ensemble_coeff,
            max_live=cfg.max_live_chunks,
        )
        # A per-group smoother supersedes the single-alpha path below, so it is
        # only built when the gripper needs a different coefficient from the
        # arms. Otherwise the original uniform blend is kept verbatim.
        smoother = None
        if cfg.gripper_smoothing_alpha is not None:
            smoother = ActionSmoother(
                SmootherConfig(
                    arm_alpha=cfg.action_smoothing_alpha,
                    gripper_alpha=cfg.gripper_smoothing_alpha,
                ),
                layout,
            )
        last_delay = 0.0
        last_request_time = -1e9
        last_timing_log = 0.0
        last_action: np.ndarray | None = None
        index = 0
        n_voters = 0
        newest_age = -1
        started_at = time.perf_counter()

        logger.info(
            f"Starting {cfg.mode} evaluation: publish={cfg.action_publish_rate:.1f}Hz "
            f"inference={cfg.inference_rate:.1f}Hz horizon={horizon} "
            f"ensemble_coeff={cfg.action_ensemble_coeff}"
        )

        while not stop_event.is_set():
            loop_start = time.perf_counter()

            # 1. Collect every finished chunk and anchor it on the timeline.
            while True:
                try:
                    result = result_queue.get_nowait()
                except queue.Empty:
                    break
                delay = time.monotonic() - result["inference_start_time"]
                last_delay = delay
                origin_step = int(result["origin_step"])
                # The chunk's step 0 predicts the control step the observation
                # was taken at. By the time it lands, that step is in the past,
                # so the buffer simply reads further into the chunk -- latency
                # is compensated exactly, with no index rounding or resets.
                buffer.add(
                    origin_step=origin_step,
                    chunk=np.asarray(result["action_chunk"], dtype=np.float32),
                    state=np.asarray(result["state"], dtype=np.float32),
                    observation=result["observation"],
                )
                if buffer.n_added == 1:
                    logger.info(
                        f"First action chunk ready: latency={delay * 1000:.0f}ms "
                        f"shape={np.shape(result['action_chunk'])}"
                    )
                else:
                    logger.debug(
                        f"Chunk from step {origin_step}: latency={delay * 1000:.0f}ms"
                    )

            # 2. Keep the worker saturated: re-plan as fast as inference_rate
            #    allows so the ensemble always has fresh votes.
            if not busy_event.is_set() and (
                buffer.n_added == 0
                or time.monotonic() - last_request_time >= inference_interval
            ):
                try:
                    request_queue.put_nowait(index)
                    last_request_time = time.monotonic()
                except queue.Full:
                    pass

            # 3. Ensemble the live chunks into this step's action.
            action, n_voters, newest_age = buffer.action_for(index)
            if action is None:
                # No chunk covers this step yet (startup, or inference fell so
                # far behind that every chunk expired). Hold the last target
                # rather than snapping anywhere.
                if last_action is None:
                    time.sleep(max(0.0, publish_period - (time.perf_counter() - loop_start)))
                    if dataset_source is not None and not dataset_source.advance():
                        break
                    index += 1
                    continue
                action = last_action

            if action.shape[0] != layout.dim:
                # Every consumer below slices by layout, so a surprise width
                # here would silently drive the wrong joints. Stop instead.
                raise RuntimeError(
                    f"Policy produced a {action.shape[0]}D action but the dataset "
                    f"layout is {layout.dim}D."
                )

            alpha = float(np.clip(cfg.action_smoothing_alpha, 0.0, 1.0))
            if smoother is not None:
                action = smoother(action)
            elif last_action is not None and alpha < 1.0:
                action = last_action + alpha * (action - last_action)
            last_action = action.copy()

            # 4. Execute.
            if robot is not None:
                robot.send_action(action)

            # 5. Visualize.
            ground_truth = None
            if dataset_source is not None:
                ground_truth = dataset_source.recorded_action(dataset_source.cursor)
            if visualizer is not None:
                visualizer.log_step(
                    index=index,
                    observation=buffer.latest_observation,
                    state=buffer.latest_state,
                    action=action,
                    ground_truth_action=ground_truth,
                    scalars={
                        "inference_delay_ms": last_delay * 1000.0,
                        "n_voters": float(n_voters),
                        "newest_chunk_age": float(newest_age),
                    },
                )

            now = time.monotonic()
            if now - last_timing_log >= cfg.timing_log_interval_s:
                last_timing_log = now
                elapsed = max(1e-6, time.perf_counter() - started_at)
                message = (
                    f"step={index} voters={n_voters} newest_age={newest_age} "
                    f"infer_delay={last_delay * 1000:.0f}ms "
                    f"chunks={buffer.n_added} ({buffer.n_added / elapsed:.1f}Hz) "
                    f"worker_busy={busy_event.is_set()} "
                    f"action_absmax={float(np.max(np.abs(action))):.4f}"
                )
                if ground_truth is not None:
                    message += (
                        f" l1_vs_recorded={float(np.mean(np.abs(action - ground_truth))):.4f}"
                    )
                logger.info(message)

            index += 1

            # 6. Advance the replay cursor and stop at the end of the episode.
            if dataset_source is not None and not dataset_source.advance():
                logger.info(f"Episode replay finished after {index} steps.")
                break

            if cfg.max_steps > 0 and index >= cfg.max_steps:
                logger.info(f"Reached max_steps={cfg.max_steps}.")
                break

            if cfg.mode == "real" or cfg.replay_realtime:
                time.sleep(max(0.0, publish_period - (time.perf_counter() - loop_start)))

    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    finally:
        camera_viewer_stop.set()
        if camera_viewer_thread is not None:
            camera_viewer_thread.join(timeout=1.0)
        stop_event.set()
        if worker_thread is not None:
            worker_thread.join(timeout=2.0)
        # Surface a persistent inference failure rather than reporting a clean
        # run that never published a single policy action.
        if failure.get("error") is not None:
            raise RuntimeError(
                "Inference failed repeatedly; no policy action was ever published."
            ) from failure["error"]
