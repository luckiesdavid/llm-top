"""Interactive planning for the next local vLLM load."""
import llm_top_common as ui
import llm_top_kv as kv


def row(selected, label):
    return f"{ui.CYN}> {label}{ui.RST}" if selected else f"  {label}"


class CacheMenu:
    def __init__(self, models, active):
        self.models = list(models)
        self.active = active
        self.index = self.models.index(active) if active in models else 0
        self.values = None
        self.message = ""
        self.refresh()

    def refresh(self):
        self.rows = []
        for model in self.models:
            info = kv.memory_columns(model)
            marker = "*" if model == self.active else " "
            self.rows.append(f"{marker} {model[:29]:<29} {info}")

    def preview(self):
        return kv.plan(self.models[self.index], *(int(v or 0) for v in self.values),
                       defaults=self.reset)

    def lines(self):
        lines = [f"{ui.BOLD}vLLM KV cache · Next load{ui.RST}", ""]
        if self.values is None:
            lines.append(f"    {'Model':<29} {kv.MEMORY_HEADER}")
            start = max(0, self.index - 11)
            for i, label in enumerate(self.rows[start:start + 12], start):
                lines.append(row(i == self.index, label))
            lines += ["", self.message or "* Active model · RAM~ = weight files + KV, excluding runtime overhead",
                      f"{ui.HINT}Up/Down select · Enter edit · Left/Esc back{ui.RST}"]
            return lines

        lines += [self.models[self.index], ""]
        for i, label in enumerate(("Context tokens", "Parallel requests", "Save", "Cancel")):
            if i < 2:
                label = f"{label:<22}  {self.values[i] or '_'}"
            lines.append(row(i == self.field, label))
        try:
            size = self.preview()[2]
            hint = f"Estimated KV cache   {size / kv.GIB:g} GiB"
        except kv.PLAN_ERRORS as exc:
            hint = str(exc).splitlines()[0][:76]
        lines += ["", hint, self.message or "Changes apply on next load. No restart.",
                  "", "Up/Down select · Left/Right adjust · Type a number",
                  "R preview defaults · Enter select · Esc cancel"]
        return lines

    def handle(self, action, key):
        """Return True only when leaving the cache menu."""
        if key is None:
            return False
        self.message = ""
        model = self.models[self.index]
        delta = -1 if action in ("up", "left") else 1
        try:
            if self.values is None:
                if action in ("escape", "left"):
                    return True
                if action in ("up", "down"):
                    self.index = (self.index + delta) % len(self.models)
                elif action == "enter":
                    try:
                        plan = kv.plan(model)
                    except kv.PLAN_ERRORS:
                        plan = kv.plan(model, defaults=True)
                    self.values = list(map(str, plan[:2]))
                    self.field = 0
                    self.typing = self.reset = False
                return False
            if action == "escape" or (action == "enter" and self.field == 3):
                self.values = None
            elif key in ("r", "R"):
                self.values = list(map(str, kv.plan(model, defaults=True)[:2]))
                self.reset = True
                self.typing = False
                self.field = 2
                self.message = "Save to restore profile defaults."
            elif action == "enter" and self.field == 2:
                length, slots, _ = self.preview()
                if self.reset:
                    kv.save_profile(model)
                else:
                    kv.save_profile(model, length, slots)
                self.message = f"Saved {model} for next load."
                self.values = None
                self.refresh()
            elif action in ("up", "down", "enter"):
                self.field = (self.field + delta) % 4
                self.typing = False
            elif self.field < 2:
                value = self.values[self.field]
                if action in ("left", "right"):
                    number = int(value or 0)
                    if self.field == 0:
                        number = number * 2 if delta > 0 else number // 2
                    else:
                        number += delta
                    self.values[self.field] = str(max(1, number))
                    self.typing = False
                elif key in ("\x7f", "\b"):
                    self.values[self.field] = value[:-1]
                    self.typing = True
                elif key.isdigit():
                    self.values[self.field] = ((value if self.typing else "") + key)[:9]
                    self.typing = True
                else:
                    return False
                self.reset = False
        except kv.PLAN_ERRORS as exc:
            self.message = str(exc).splitlines()[0][:76]
        return False
