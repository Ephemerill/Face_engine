"""Example drop-in behaviour: a late-night fridge raid (docs/EXTENSIONS_SPEC.md §9.6).

Every `plugins/*.py` file (not starting with "_") is imported at startup, and because `behaviours="all"` by
default, this one is active with no configuration edit. It needs a place of kind "fridge" (Places page).

    tune:     --set "plugin_opts=fridge_raid.min_s=30;fridge_raid.after_hour=22"
    disable:  --set "behaviours=all,-fridge_raid"

It emits behaviour_started / behaviour_ended with what="fridge_raid", so a rule in data/rules.yaml can match it:

  - name: fridge_raid_alert
    when: {type: behaviour_started, what: fridge_raid}
    actions: [{notify: [log], message: "{name} is raiding the fridge at {time}"}]
"""
from __future__ import annotations

from faceengine.behaviours import EpisodeBehaviour, behaviour


@behaviour("fridge_raid")
class FridgeRaid(EpisodeBehaviour):
    # every option here can be overridden with plugin_opts; values are coerced to the default's type
    defaults = dict(min_s=20.0, gap_s=5.0, after_hour=23, before_hour=5)

    def score(self, p, ctx):
        late = ctx.hour >= self.p.after_hour or ctx.hour < self.p.before_hour
        return 1.0 if "fridge" in p.zone_kinds and late else 0.0
