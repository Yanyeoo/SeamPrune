"""Reference single-step rollout for the first-person-game inference path.

This is an UNPRUNED reference implementation. It documents how frames, a chat
template, a transformers ``generate`` call, action parsing and environment
stepping are wired together. It deliberately does not apply the seam selectors:
those must run inside the backbone forward, between the vision projector and
decoder layer 1. See ``inference/SEAM_HOOK.md`` for the integration contract and
``protocol/FPS_BENCHMARK.md`` for the fields that still need confirmation.

External prerequisites (none of them are shipped in this repository):

* ``--model``            a game VLA checkpoint in HF format
* ``--prompt``           system prompt text file
* ``--gamescaling-code`` package providing ``parse_action`` and the action tags
* ``vizdoom``            optional, needed only for closed-loop environment stepping
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Order equals the state vector passed to make_action.
BUTTONS = ["ATTACK", "MOVE_FORWARD", "MOVE_BACKWARD", "MOVE_LEFT", "MOVE_RIGHT", "USE"]
KEY2IDX = {"LB": 0, "W": 1, "S": 2, "A": 3, "D": 4, "Space": 5, "Ctrl": 0, "Shift": None}
USER_TEXT = "current game screen"


def load_external(code_root: str):
    root = Path(code_root).expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"[FATAL] gamescaling package root does not exist: {root}")
    sys.path.insert(0, str(root))
    try:
        from gamescaling import parse_action
        from gamescaling.action import THINK_OPEN, THINK_CLOSE, ACTION_END
    except ImportError as exc:
        raise SystemExit(f"[FATAL] cannot import gamescaling from {root}: {exc}")
    return parse_action, THINK_OPEN, THINK_CLOSE, ACTION_END


def _jsonable(v):
    if hasattr(v, "tolist"):
        return v.tolist()
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    return v


class GameVLA:
    """Single-step transformers inference wrapper. No pruning is applied here."""

    def __init__(self, model_path, system_text, no_think_prefill, action_end,
                 max_new_tokens, temperature, top_p, device="cuda"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self._torch = torch
        self.proc = AutoProcessor.from_pretrained(model_path)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map=device).eval()
        self.system_text = system_text
        self.no_think_prefill = no_think_prefill
        self.action_end = action_end
        self.gen = dict(max_new_tokens=max_new_tokens, do_sample=True,
                        temperature=temperature, top_p=top_p,
                        stop_strings=[action_end])
        self.device = device

    def act(self, history, frame):
        torch = self._torch
        msgs = [{"role": "system", "content": [{"type": "text", "text": self.system_text}]}]
        for img, atext in history:
            msgs.append({"role": "user", "content": [
                {"type": "text", "text": USER_TEXT}, {"type": "image", "image": img}]})
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": atext}]})
        msgs.append({"role": "user", "content": [
            {"type": "text", "text": USER_TEXT}, {"type": "image", "image": frame}]})
        msgs.append({"role": "assistant", "content": [
            {"type": "text", "text": self.no_think_prefill}]})
        text = self.proc.apply_chat_template(msgs, tokenize=False,
                                             continue_final_message=True)
        images = [h[0] for h in history] + [frame]
        inputs = self.proc(text=[text], images=images, return_tensors="pt",
                           padding=True).to(self.device)
        with torch.no_grad():
            t0 = time.perf_counter()
            out = self.model.generate(**inputs, tokenizer=self.proc.tokenizer, **self.gen)
            latency = time.perf_counter() - t0
        new = out[0][inputs["input_ids"].shape[1]:]
        gen = self.proc.tokenizer.decode(new, skip_special_tokens=False)
        if self.action_end not in gen:
            gen += self.action_end
        return gen, latency


def make_env(scenario):
    try:
        import vizdoom as vzd
    except ImportError as exc:
        raise SystemExit(f"[FATAL] vizdoom is required for closed-loop stepping: {exc}")
    game = vzd.DoomGame()
    game.load_config(os.path.join(vzd.__path__[0], "scenarios", scenario))
    game.set_screen_format(vzd.ScreenFormat.RGB24)
    game.set_screen_resolution(vzd.ScreenResolution.RES_320X240)
    game.set_window_visible(False)
    game.set_mode(vzd.Mode.PLAYER)
    game.clear_available_buttons()
    for b in (vzd.Button.ATTACK, vzd.Button.MOVE_FORWARD, vzd.Button.MOVE_BACKWARD,
              vzd.Button.MOVE_LEFT, vzd.Button.MOVE_RIGHT, vzd.Button.USE,
              vzd.Button.TURN_LEFT, vzd.Button.TURN_RIGHT):
        game.add_available_button(b)
    game.init()
    return game


def act_to_vizdoom(action):
    """First key segment approximates the whole decision; mouse X permille -> +/-3 turn ticks."""
    st = [0] * len(BUTTONS)
    for k in (action.steps[0] if action.steps else []):
        i = KEY2IDX.get(k)
        if i is not None:
            st[i] = 1
    turn = max(-3, min(3, int(action.mouse[0] / 100.0)))
    return st, turn


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.environ.get("GAME_MODEL"))
    ap.add_argument("--prompt", default=os.environ.get("GAME_PROMPT"))
    ap.add_argument("--gamescaling-code", default=os.environ.get("GAMESCALING_CODE"))
    ap.add_argument("--scenario", default=os.environ.get("GAME_SCENARIO", "defend_the_center.cfg"))
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--history", type=int, default=int(os.environ.get("GAME_HISTORY", "5")))
    ap.add_argument("--ticks", type=int, default=8,
                    help="environment ticks per decision (8 at 40 Hz is about 200 ms)")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-save-frames", action="store_true")
    ap.add_argument("--out", default="fps_out")
    a = ap.parse_args()

    for flag, val in (("--model", a.model), ("--prompt", a.prompt),
                      ("--gamescaling-code", a.gamescaling_code)):
        if not val:
            raise SystemExit(f"[FATAL] {flag} is unset; pass it or set the matching "
                             "environment variable from configs/env.example")

    parse_action, THINK_OPEN, THINK_CLOSE, ACTION_END = load_external(a.gamescaling_code)
    system_text = Path(a.prompt).expanduser().read_text(encoding="utf-8").rstrip("\n")
    no_think_prefill = THINK_OPEN + "\n\n" + THINK_CLOSE

    from PIL import Image

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    game = make_env(a.scenario)
    model = GameVLA(a.model, system_text, no_think_prefill, ACTION_END,
                    a.max_new_tokens, a.temperature, a.top_p, a.device)
    print("[rollout] model loaded", flush=True)

    try:
        for ep in range(a.episodes):
            game.new_episode()
            history = []
            frames_dir = out / f"ep{ep}"
            if not a.no_save_frames:
                frames_dir.mkdir(exist_ok=True)
            log = []
            total_r = 0.0
            for step in range(a.max_steps):
                if game.is_episode_finished():
                    break
                s = game.get_state()
                frame = Image.fromarray(s.screen_buffer).convert("RGB")
                gen, lat = model.act(history, frame)
                action = parse_action(gen)
                if not a.no_save_frames:
                    frame.save(frames_dir / f"{step:04d}.jpg", quality=90)
                log.append({"step": step, "gen": gen,
                            "parsed": _jsonable(action.parsed),
                            "mouse": _jsonable(action.mouse),
                            "steps": _jsonable(action.steps),
                            "latency": lat})
                history = (history + [(frame, action.history_text)])[-a.history:]
                st, turn = act_to_vizdoom(action)
                for _ in range(abs(turn)):
                    game.make_action([0] * len(BUTTONS)
                                     + [1 if turn > 0 else 0, 0 if turn > 0 else 1], 2)
                total_r += game.make_action(st + [0, 0], a.ticks)
                if step % 10 == 0:
                    print(f"[ep{ep} s{step}] r={total_r:.0f} lat={lat:.2f}s "
                          f"parsed={action.parsed}", flush=True)
            with open(out / f"ep{ep}.json", "w", encoding="utf-8") as f:
                json.dump({"episode": ep, "total_reward": total_r, "steps": log},
                          f, indent=1)
            print(f"[rollout] ep{ep} done: reward={total_r:.0f} steps={len(log)}",
                  flush=True)
    finally:
        game.close()


if __name__ == "__main__":
    main()
