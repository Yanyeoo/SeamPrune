# FPS benchmark: scope, runtime stack, and open fields

## Scope

This repository releases the inference-side plumbing for the first-person-game
path, not the training stack and not the final three-game firing driver.

* Released: `eval/fps/game_rollout.py` — one unpruned, single-step rollout:
  frame capture, chat template, `transformers.generate`, action parsing,
  environment stepping, per-step latency logging.
* Released: the four inference-only selectors in `inference/selectors/` and the
  hook contract in `inference/SEAM_HOOK.md`.
* Not released: training code, distillation targets, scoring-head fitting, any
  checkpoint, game frames, metric caches, the three-game firing-benchmark
  driver, and the real-time closed-loop driver.

The reference script is intentionally **unpruned**. The selectors must run
inside the backbone forward between the vision projector and decoder layer 1;
they cannot be bolted onto a stock `generate` call from the outside. Wiring
them into an agent is described in `inference/SEAM_HOOK.md`.

## Single-step inference stack (as released)

| Stage | Reference setting |
|---|---|
| Backbone loading | `AutoProcessor` + `AutoModelForImageTextToText`, bf16, `device_map`, `.eval()` |
| Prompt | system prompt file (`GAME_PROMPT`), one user text per frame, assistant action turns, `continue_final_message=True` |
| History | last `--history` frames (default 5), each paired with its previous action text |
| Generation | `max_new_tokens=256`, `do_sample=True`, `temperature=1.0`, `top_p=1.0`, `stop_strings=[ACTION_END]` |
| Action parsing | external `parse_action` from `GAMESCALING_CODE`; a parse failure falls back to the NOOP action text |
| Environment | ViZDoom RGB24 320x240; `make_action(..., 8)` is about 200 ms at 40 Hz; mouse X permille is approximated by discrete turn ticks |
| Logging | per-step generated text, parsed action, mouse, key segments, generation latency; frames optional (`--no-save-frames`) |
| Latency | wall time around `generate` only, per step, `time.perf_counter` |

## Training stack: metadata only

No training code or checkpoint is shipped. To describe the training stack
accurately in the paper or on the project page, the following metadata fields
are needed (names and settings, not artefacts):

1. Backbone family, parameter count, and its open first-person data source.
2. Whether the reported firing row uses the driving checkpoint with zero game
   data, or a game-domain head; the two must never be conflated.
3. Which checkpoint/layer supplies the reference attention signal used for the
   reported comparison arms, and the held-out agreement criterion for them.
4. Split/seed identifiers, optimiser settings and epoch count **only if** they
   are claimed in the text; otherwise they should be omitted rather than
   paraphrased.

## Serving / evaluation stack: fields to confirm

The reported firing table uses single-GPU p50 latency with warm-up excluded and
a keep budget of 50%. Before reproducing it, confirm:

1. Which runtime produced those timings: eager `transformers.generate` (as in
   the released reference) or a serving engine. They must not be mixed.
2. Whether time-to-first-action / streaming is included in the latency
   definition, and whether the measurement covers generation only or the whole
   parse-and-step cycle.
3. GPU model, precision, batch size, warm-up policy, and whether the scorer runs
   once over the stacked history with a single global top-k.
4. The shot list: how the 135 should-fire onsets and 170 hold-fire conditions
   are annotated, and how a "fire" is detected from the parsed action.
5. Whether frame extraction, prompt and diffusion noise are identical across
   arms (see `protocol/PAIRED_EVAL.md`).
6. How the real-time closed-loop sessions are timed and what their driver is;
   that driver is not part of this repository.

## Relation to the paper's benchmark

`eval/fps/game_rollout.py` is a minimal single-step example of the inference
path (one scenario, five history frames by default). The paper's firing
benchmark uses a larger, fixed evaluation stack; its stated settings and
results are authoritative and are not re-derived here. The reference script
exists for integration testing, and no latency or firing number produced by
it should be compared with the paper's table.

Implementation note: on a 3-D mRoPE backbone, keeping each surviving token's
original `(t,h,w)` coordinates is load-bearing; rebuilding contiguous
positions after deletion is an integration artifact.

## Information needed: real-time FPS inference stack

The experimental protocol and the firing-benchmark results are **fixed**. What
is still missing is a description of the real-time inference / serving stack
that produced the FPS demo and its timings. The questions below can be
forwarded verbatim to whoever owns that service. Answers can be settings and
redacted config snippets; no internal paths, credentials or artefacts are
needed.

### A. Model and weights

1. Exact backbone name and parameter count used by the real-time demo, the
   checkpoint identifier, and whether it is quantized; inference precision.
2. Is it the same checkpoint as the one used for the paper's firing table? If
   not, name the difference.
3. Context length, number of history frames, per-frame resolution, visual
   tokens per frame, and total visual tokens per decision.
4. Which component builds the prompt and the 3-D mRoPE position ids, and on
   which side of the service boundary image preprocessing happens.

### B. Inference engine and serving topology

5. Engine and version (vLLM in engine or OpenAI-server mode, transformers,
   or a custom server), plus the key launch flags: tensor-parallel size,
   `max_model_len`, gpu-memory fraction, CUDA graph / compile switches.
6. Process topology: agent server, engine and game client; how many processes,
   which transport and which port.
7. Decision cadence: milliseconds per decision, frames consumed per decision,
   streaming or single response, synchronous or asynchronous.
8. Is KV / prefix caching reused across frames? Are history frames re-sent
   each decision or incrementally appended?
9. Batch size and whether any other workload shares the GPU during the demo.

### C. Where pruning is applied

10. Exact hook position (after the vision projector, before which decoder
    layer), and whether the selector is recomputed every decision or cached.
11. Keep ratio used in the demo, and whether it matches the paper's 50%.
12. How strip compaction is implemented: are embeddings, position ids and the
    attention mask dropped together, and are original `(t,h,w)` coordinates
    preserved?
13. Is the pruning path enabled in the demo only, or shared with the benchmark
    driver? If shared, which config file selects the arm?

### D. Timing and reproducibility

14. Definition of TTFA / p50 / p95: the start event (frame arrival, request
    dispatch) and the end event (first token, parsed action, action sent),
    and the unit.
15. Warm-up policy, number of repetitions, whether all arms are measured in one
    serial round, and whether raw per-step timings are persisted.
16. GPU model and count, driver / CUDA version, and the key container image
    versions (engine, transformers, torch).
17. A redacted startup command or config yaml, and one representative log
    snippet showing a single decision's latency.

### E. Replacement demo clip

18. Which game and scenario, duration, resolution, frame rate and codec; is
    the clip paired (pruned vs. unpruned under identical in-game conditions)?
19. Is the clip cleared for public release, are frames free of watermarks or
    internal identifiers, and may stills be extracted for the paper?
20. Which config produced it, so the caption can name the runtime without
    guessing.

### F. Alignment with the fixed paper results

21. The paper states a 4B Qwen3-VL game VLA, three first-person games,
    twenty-frame history / about 7,800 tokens, 135 should-fire onsets, 170
    hold-fire conditions, and single-GPU p50 with warm-up excluded. Which of
    these apply to the real-time demo, and which differ?
22. Which of the paper's stated settings should the real-time demo caption
    mention explicitly (runtime, history length, keep budget, timing metric)?
