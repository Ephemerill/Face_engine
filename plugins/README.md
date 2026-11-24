# Behaviour plugins

Drop a Python file in this folder to add a behaviour. Face Engine imports every `plugins/*.py` file whose name
does not start with `_` when it starts (the folder is `plugin_dir` in the config). Because `behaviours` defaults to
`all`, a new plugin is active straight away. A file that fails to import is skipped and logged as
`plugin_disabled`. The other plugins still load.

## A minimal plugin

```python
from faceengine.behaviours import EpisodeBehaviour, behaviour

@behaviour("fridge_raid")                   # the name used in events, behaviours=... and plugin_opts
class FridgeRaid(EpisodeBehaviour):
    defaults = dict(min_s=20.0, gap_s=5.0, after_hour=23)

    def score(self, p, ctx):
        return 1.0 if "fridge" in p.zone_kinds and ctx.hour >= self.p.after_hour else 0.0
```

See `example_fridge_raid.py` for the full example.

## Kinds of behaviour

| base class | you write | Face Engine emits |
|---|---|---|
| `EpisodeBehaviour` | `score(p, ctx)`, which returns 0..1, or `None` when it cannot tell | `behaviour_started` / `behaviour_ended` (`what` = name, `duration`, `data.peak`, `data.reason`) |
| `StateBehaviour` | `classify(p, ctx)`, which returns a state name or `None` | `state_changed` (`data.from`, `data.to`) |
| `Behaviour` | `step(ctx, people)`, which emits through `ctx.emit(...)` itself | whatever you emit |

### Episodes

An episode works like this:

- **Start.** It starts once the score has stayed at or above `on_thr` (0.6) for `min_s` seconds.
- **End.** It ends when no sample has reached `off_thr` (0.35) for more than `gap_s` seconds.
- **Gaps.** A short dropout (`None`, or the person not seen) of up to `gap_s` does not reset it.
- **Forced end.** Leaving the view (`reason: left`), a source change or seek (`cut`), two people found to be
  the same person (`merged`, for the one that is folded in), a needed class leaving the vocabulary (`inactive`)
  and shutdown force an end.
- **Clock.** All times are source time, so a paused video never ends an episode.

Your plugin must define `min_s` and `gap_s`, in `defaults` for a drop-in.

Two optional methods add detail:

- `details(p, ctx) -> dict` adds fields to the event `data`.
- `ended(pkey)` is called when an episode, or a start that never happened, is over.

### States

A state works like this:

- **Change.** A new state must hold for `hold_s` seconds before `state_changed` is emitted.
- **First state.** The first state seen only seeds the state; no event is emitted.

Your plugin must define `hold_s`.

## What a plugin sees

`p` is a `PersonCtx` (see `faceengine/events/context.py`):

- `pkey`: `"id:3"` or `"anon:7"`, stable across relinks.
- `name`, `identity`, `unnamed`.
- `box_n`: the box in normalised display coordinates (0..1).
- `pose`: 17x3 COCO keypoints in pixels, or `None` for a face-only view.
- `face`: has `pitch` and `yaw` when a face was seen.
- `feet`, `hips`, `center`, `shoulder_w`.
- `zones` and `zone_kinds`: the current places, for example `{"fridge"}`.
- `tags`: a per-frame dict shared between plugins.

`ctx` is a `FrameCtx`:

- `ts`: the source clock.
- `wall` and `hour`.
- `W` and `H`.
- `people` and `present`.
- `objects`: the scene detections, with normalised boxes and `.cls`.
- `objects_age`: `None` when the scene detector is off or its detections are stale.
- `placement`.
- `active`: pkey to the names of episodes active at the previous step. `ctx.is_active(pkey, "phone_use")` checks it.

`faceengine.behaviours.kp` has helpers:

- Keypoints: `wrists`, `torso_angle`, `knee_angle`, `head_down_kp`.
- Boxes and objects: `box_px`, `fresh_objects`, `point_box_dist`.
- Places: `first_zone`.

Keep per-person state in `self.per[p.pkey]`. Face Engine moves it when a person is renamed (for example when
anon:7 is recognised as id:12), exchanges it when two people swap names, keeps the remaining person's entry when
two pkeys merge, and drops it when they leave. If you keep state elsewhere, override `forget`, `rename`, `merge`
and `reset`.

### Scene objects

Set `needs = ("cell phone",)` to require detector classes. The plugin is inactive while a needed class is not in
the object vocabulary. You can add custom words and drag-a-box objects on the Objects page.

## Options

A drop-in's `defaults` can be overridden without editing the file. Each value is converted to the type of its
default:

```
--set "plugin_opts=fridge_raid.min_s=30;fridge_raid.after_hour=22"
```

Built-in behaviours read their tunables from the config instead, for example `phone_min_s` or `posture_hold_s`.

## Selecting plugins

```
--set "behaviours=all"                    # default: every built-in and drop-in
--set "behaviours=all,-fridge_raid"       # all but one
--set "behaviours=phone_use,posture"      # only these
```

The built-in behaviours are `phone_use`, `posture`, `lying_down`, `asleep` and `holding_object`.

## Safety and cost

- **Errors.** Each person is scored separately. If your plugin raises for one person, that person counts as
  "cannot tell" for that frame and everyone else is still scored. A frame counts as an error only when the
  plugin failed for every person it tried. After `plugin_max_errors` (20) such frames in a row the plugin is
  disabled and emits `plugin_disabled`. The others keep running. Remember that `p.pose` is `None` for a
  face-only view. Error text is masked: URL credentials and tokens are replaced with `***`.
- **Cost.** A plugin whose average cost per frame is above `plugin_budget_ms` (3 ms) runs less often: every
  2nd, then 4th, then 8th frame. It returns to every frame once it is cheap again. `/api/health` shows each
  plugin as `ok`, `decimated`, `disabled` or `inactive`.
- **Trust.** Plugins run inside the Face Engine process with full access. Only drop in files you trust.
