"""Native Tkinter interface for Windows and macOS."""
import json
import sys

if "--self-test" in sys.argv and sys.stderr is not None:
    import faulthandler

    faulthandler.enable()
    faulthandler.dump_traceback_later(35, exit=True)
    print("Starting packaged prediction validation.", file=sys.stderr, flush=True)

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from incident_core import (
    DEMO_CASES, FIELDS, MISSING, PRIORITIES, formatted_factor, load_bundle, load_metrics, predict,
)

BACKGROUND = "#edf3f2"
INK = "#173139"
SECONDARY = "#476367"
ACCENT = "#167b65"
HERO = "#132d35"


class IncidentDesk(ttk.Frame):
    def __init__(self, root):
        super().__init__(root, padding=20)
        self.root = root
        self.bundle = load_bundle()
        self.result = None
        self.fields = {}
        self.root.title("Incident Triage Lab")
        self.root.geometry("1080x720")
        self.root.minsize(930, 660)
        self.root.configure(background=BACKGROUND)
        self.configure_styles()
        self.pack(fill="both", expand=True)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self.make_header()
        tabs = ttk.Notebook(self)
        tabs.grid(row=1, column=0, sticky="nsew", pady=(16, 0))
        assessment = ttk.Frame(tabs, padding=(16, 14))
        evidence = ttk.Frame(tabs, padding=18)
        tabs.add(assessment, text="Incident assessment")
        tabs.add(evidence, text="Model evaluation")
        self.make_assessment(assessment)
        self.make_evidence(evidence)
        self.apply_case()
        self.root.bind("<Control-Return>", lambda _event: self.run_prediction())
        if sys.platform == "darwin":
            self.root.bind("<Command-Return>", lambda _event: self.run_prediction())

    def configure_styles(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", background=BACKGROUND, foreground=INK, font=("TkDefaultFont", 10))
        style.configure("Heading.TLabel", font=("TkDefaultFont", 15, "bold"))
        style.configure("Value.TLabel", font=("TkDefaultFont", 20, "bold"), foreground=ACCENT)
        style.configure("Muted.TLabel", foreground=SECONDARY)
        style.configure("TButton", padding=(10, 7))
        style.configure("Primary.TButton", background=ACCENT, foreground="#ffffff", padding=(10, 9))
        style.map("Primary.TButton", background=[("active", "#126450"), ("disabled", "#668a83")])
        style.configure("TNotebook", borderwidth=0)
        style.configure("TNotebook.Tab", padding=(13, 8))
        style.configure("Treeview", rowheight=27, fieldbackground="#ffffff")

    def make_header(self):
        hero = tk.Frame(self, bg=HERO, padx=22, pady=13)
        hero.grid(row=0, column=0, sticky="ew")
        tk.Label(hero, text="IT SERVICE DESK", bg=HERO, fg="#9ee1cb",
                 font=("TkDefaultFont", 9, "bold")).pack(anchor="w")
        tk.Label(hero, text="Incident Triage Lab", bg=HERO, fg="white",
                 font=("TkDefaultFont", 27, "bold")).pack(anchor="w")
        tk.Label(hero, text="Opening-time priority and SLA breach assessment", bg=HERO, fg="#d0e6e0",
                 font=("TkDefaultFont", 11)).pack(anchor="w")

    def make_assessment(self, parent):
        parent.columnconfigure(0, weight=1, minsize=415)
        parent.columnconfigure(1, weight=1, minsize=380)
        parent.rowconfigure(0, weight=1)
        form = ttk.Frame(parent, padding=(0, 0, 20, 0))
        form.grid(row=0, column=0, sticky="nsew")
        form.columnconfigure((0, 1, 2), weight=1, uniform="fields")
        ttk.Label(form, text="Opening details", style="Heading.TLabel").grid(
            row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(form, text="Sample incident").grid(row=1, column=0, columnspan=3, sticky="w", pady=(7, 2))
        self.selected = tk.StringVar(value=next(iter(DEMO_CASES)))
        case = ttk.Combobox(form, textvariable=self.selected, values=tuple(DEMO_CASES), state="readonly")
        case.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(0, 9))
        case.bind("<<ComboboxSelected>>", self.apply_case)
        for i, (key, label) in enumerate(FIELDS.items()):
            row, col = divmod(i, 3)
            ttk.Label(form, text=label).grid(row=3 + 2 * row, column=col, sticky="w", padx=(0, 10))
            self.fields[key] = tk.StringVar()
            values = self.bundle["options"][key]
            if key not in ("contact_type", "opened_weekday", "opened_hour"):
                values = [MISSING, *values]
            widget = ttk.Combobox(form, values=values, textvariable=self.fields[key], state="readonly", width=14)
            widget.grid(row=4 + 2 * row, column=col, sticky="ew", padx=(0, 10), pady=(1, 7))
        ttk.Label(form, text="Impact and urgency are used only in the SLA assessment.",
                  style="Muted.TLabel", wraplength=365).grid(row=11, column=0, columnspan=3, sticky="w")
        ttk.Button(form, text="Assess incident", command=self.run_prediction,
                   style="Primary.TButton").grid(row=12, column=0, sticky="ew", padx=(0, 8), pady=(10, 4))
        ttk.Button(form, text="Clear", command=self.clear).grid(
            row=12, column=1, sticky="ew", padx=(0, 8), pady=(10, 4))
        ttk.Button(form, text="Import JSON", command=self.import_json).grid(
            row=12, column=2, sticky="ew", pady=(10, 4))

        results = ttk.Frame(parent, padding=(8, 0, 0, 0))
        results.grid(row=0, column=1, sticky="nsew")
        results.columnconfigure((0, 1), weight=1)
        results.rowconfigure(5, weight=1)
        ttk.Label(results, text="Prediction", style="Heading.TLabel").grid(row=0, column=0, sticky="w")
        self.priority_value = tk.StringVar()
        self.sla_value = tk.StringVar()
        for col, title, value in [(0, "Suggested priority", self.priority_value),
                                  (1, "SLA breach probability", self.sla_value)]:
            ttk.Label(results, text=title).grid(row=1, column=col, sticky="w", pady=(10, 0))
            ttk.Label(results, textvariable=value, style="Value.TLabel").grid(row=2, column=col, sticky="w")
        self.status = ttk.Label(results, style="Muted.TLabel", wraplength=380)
        self.status.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(3, 6))
        self.scores = ttk.Label(results, style="Muted.TLabel", wraplength=390)
        self.scores.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        explanations = ttk.Notebook(results)
        explanations.grid(row=5, column=0, columnspan=2, sticky="nsew")
        self.explanations = {}
        for key, title in [("priority", "Priority factors"), ("sla", "SLA factors")]:
            panel = ttk.Frame(explanations, padding=8)
            explanations.add(panel, text=title)
            output = ttk.Label(panel, justify="left", anchor="nw", wraplength=385)
            output.pack(fill="both", expand=True)
            self.explanations[key] = output
        self.export = ttk.Button(results, text="Save prediction JSON", command=self.save)
        self.export.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(8, 0))

    def make_evidence(self, parent):
        metrics = load_metrics()
        ttk.Label(parent, text="Chronological holdout", style="Heading.TLabel").pack(anchor="w")
        ttk.Label(parent, text=f"{metrics['holdout']:,} incidents · "
                  f"{metrics['test_breach_prevalence']:.1%} breached · "
                  f"from {metrics['test_start'][:10]}", style="Muted.TLabel").pack(anchor="w", pady=(4, 12))
        table = ttk.Treeview(parent, columns=("task", "model", "input", "validation", "holdout"),
                             show="headings", height=10)
        for col, title, width in [("task", "Task", 95), ("model", "Model", 175),
                                  ("input", "Inputs", 200), ("validation", "Validation", 95),
                                  ("holdout", "Holdout", 95)]:
            table.heading(col, text=title)
            table.column(col, width=width)
        table.tag_configure("selected_model", background="#d7ede6")
        table.pack(fill="both", expand=True)
        for key, name, score in [("priority", "Priority", "macro_f1"), ("sla", "SLA risk", "average_precision")]:
            data = metrics[key]
            for record in data["candidates"]:
                chosen = all(record[k] == v for k, v in data["selected"].items())
                values = (name, record["family"], record["variant"], f"{record['cv']:.3f}",
                          f"{record['holdout'][score]:.3f}")
                table.insert("", "end", values=values, tags=("selected_model",) if chosen else ())
        ttk.Label(parent, text="Priority uses macro-F1. SLA risk uses average precision. "
                  "Highlighted rows are the deployed models.", wraplength=850,
                  style="Muted.TLabel").pack(anchor="w", pady=(10, 3))
        ttk.Label(parent, text="Source: UCI Incident Management Process Enriched Event Log · CC BY 4.0.",
                  style="Muted.TLabel").pack(anchor="w")

    def apply_case(self, _event=None):
        case = DEMO_CASES[self.selected.get()]
        for key, variable in self.fields.items():
            variable.set(case.get(key, MISSING))
        self.reset_results()

    def clear(self):
        self.selected.set("")
        for key, variable in self.fields.items():
            defaults = {"contact_type": "Phone", "opened_hour": "9", "opened_weekday": "Monday"}
            variable.set(defaults.get(key, MISSING))
        self.reset_results()

    def reset_results(self):
        self.result = None
        self.priority_value.set("—")
        self.sla_value.set("—")
        self.status.configure(text="Assess the current opening details to see a prediction.")
        self.scores.configure(text="")
        for label in self.explanations.values():
            label.configure(text="Contributing factors will appear here.")
        self.export.state(["disabled"])

    def run_prediction(self):
        self.show_request({key: value.get() for key, value in self.fields.items()})

    def show_request(self, request, update_form=False):
        try:
            result = predict(request, self.bundle)
        except ValueError as err:
            self.reset_results()
            messagebox.showerror("Check incident inputs", str(err), parent=self.root)
            return
        if update_form:
            self.selected.set("")
            for key, value in result["input"].items():
                self.fields[key].set(value)
        self.result = result
        self.priority_value.set(result["predicted_priority"])
        self.sla_value.set(f"{result['sla_breach_probability']:.1%}")
        status = "Review SLA risk" if result["sla_alert"] else "Below SLA alert threshold"
        self.status.configure(text=f"{status} · threshold {result['sla_alert_threshold']:.1%}")
        self.scores.configure(text="   ".join(f"{name} {result['priority_scores'][name]:.0%}"
                                             for name in PRIORITIES))
        for key, label in self.explanations.items():
            explanation = result[f"{key}_explanation"]
            lines = [f"SHAP reference score {explanation['baseline_probability']:.1%}", ""]
            lines.extend(formatted_factor(item) for item in explanation["factors"][:5])
            label.configure(text="\n".join(lines))
        self.export.state(["!disabled"])

    def import_json(self):
        path = filedialog.askopenfilename(parent=self.root, filetypes=[("JSON files", "*.json")])
        if path:
            try:
                file = Path(path)
                if file.stat().st_size > 64 * 1024:
                    raise ValueError("Select an incident JSON file under 64 KB.")
                data = json.loads(file.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError) as err:
                messagebox.showerror("Could not open incident JSON", str(err), parent=self.root)
                return
            if isinstance(data, dict) and "input" in data and "model_version" in data:
                data = data["input"]
            self.show_request(data, update_form=True)

    def save(self):
        if self.result:
            path = filedialog.asksaveasfilename(parent=self.root, initialfile="incident_prediction.json",
                                               defaultextension=".json",
                                               filetypes=[("JSON files", "*.json")])
            if path:
                try:
                    Path(path).write_text(json.dumps(self.result, indent=2) + "\n", encoding="utf-8")
                except OSError as err:
                    messagebox.showerror("Could not save prediction", str(err), parent=self.root)


def main():
    if "--self-test" in sys.argv:
        bundle = load_bundle()
        if sys.stderr is not None:
            print("Loaded the trained model bundle.", file=sys.stderr, flush=True)
        result = predict(next(iter(DEMO_CASES.values())), bundle)
        if result["predicted_priority"] not in PRIORITIES or not 0 <= result["sla_breach_probability"] <= 1:
            raise RuntimeError("Packaged engine smoke test failed.")
        load_metrics()
        if sys.stderr is not None:
            faulthandler.cancel_dump_traceback_later()
        return
    root = tk.Tk()
    try:
        IncidentDesk(root)
    except (OSError, RuntimeError) as err:
        messagebox.showerror("Incident Triage Lab", str(err), parent=root)
        root.destroy()
        return
    if "--ui-smoke" in sys.argv:
        app = root.winfo_children()[0]
        root.geometry("930x660")
        root.update_idletasks()
        app.run_prediction()
        if app.result is None or "disabled" in app.export.state():
            raise RuntimeError("Desktop prediction smoke test failed.")
        root.after(50, root.destroy)
    root.mainloop()


if __name__ == "__main__":
    main()
