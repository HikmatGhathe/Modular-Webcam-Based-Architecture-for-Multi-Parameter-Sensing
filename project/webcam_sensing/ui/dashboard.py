from __future__ import annotations

import time
from collections import deque
from typing import Any

import cv2
import numpy as np

from webcam_sensing.messages import (
    BehaviorEstimateMessage,
    CaptureQualityMessage,
    FeedbackMessage,
    FrameMessage,
    ModuleControlMessage,
    MonitorMessage,
    PrivacyPolicyMessage,
    RPPGEstimateMessage,
    RuntimeState,
    RuntimeStateMessage,
    UserStateMessage,
    WorkerHealthMessage,
)

class DashboardUI:
    def __init__(
        self,
        initial_plugins: dict[str, str],
    ):
        import tkinter as tk
        from tkinter import font as tkfont
        from PIL import Image, ImageTk

        self.tk = tk
        self.Image = Image
        self.ImageTk = ImageTk
        self.active_plugins = dict(initial_plugins)
        self.closed = False
        self.root = tk.Tk()
        self.root.title("Workstation Sensing Dashboard [READY NO-SCROLL]")
        # Normalize Tk scaling on high-DPI setups so all panels can fit without scrolling.
        try:
            current_scaling = float(self.root.tk.call("tk", "scaling"))
            if current_scaling > 1.15:
                self.root.tk.call("tk", "scaling", 1.0)
        except Exception:
            pass
        screen_w = int(self.root.winfo_screenwidth())
        screen_h = int(self.root.winfo_screenheight())
        # Keep the dashboard compact by default instead of opening nearly full screen.
        self.compact_ui = True
        target_w = int(
            min(
                1080 if self.compact_ui else 1320,
                max(780, round(screen_w * (0.78 if self.compact_ui else 0.96))),
            )
        )
        target_h = int(
            min(
                760 if self.compact_ui else 900,
                max(520, round(screen_h * (0.74 if self.compact_ui else 0.90))),
            )
        )
        pos_x = max(0, (screen_w - target_w) // 2)
        pos_y = max(0, (screen_h - target_h) // 2)
        self.root.geometry(f"{target_w}x{target_h}+{pos_x}+{pos_y}")
        self.root.minsize(min(720, target_w), min(480, target_h))
        self.root.resizable(True, True)
        families = set(tkfont.families(self.root))
        self.display_family = self._pick_font(
            families,
            "Bahnschrift SemiCondensed",
            "Bahnschrift",
            "Aptos Display",
            "Trebuchet MS",
            "Segoe UI",
        )
        self.body_family = self._pick_font(
            families,
            "Aptos",
            "Segoe UI",
            "Calibri",
            "Arial",
        )
        self.mono_family = self._pick_font(
            families,
            "Cascadia Code",
            "Consolas",
            "Courier New",
        )
        self.fonts = {
            "eyebrow": (self.body_family, 10, "bold"),
            "hero": (self.display_family, 24, "bold"),
            "subtitle": (self.body_family, 11),
            "badge": (self.body_family, 10, "bold"),
            "section": (self.display_family, 13, "bold"),
            "card_title": (self.body_family, 10, "bold"),
            "metric": (self.display_family, 24, "bold"),
            "body": (self.body_family, 11),
            "body_small": (self.body_family, 10),
            "status_title": (self.body_family, 9, "bold"),
            "status_value": (self.body_family, 10),
            "button": (self.body_family, 10, "bold"),
            "mono": (self.mono_family, 10),
        }
        if self.compact_ui:
            self.fonts["hero"] = (self.display_family, 17, "bold")
            self.fonts["metric"] = (self.display_family, 16, "bold")
            self.fonts["section"] = (self.display_family, 11, "bold")
            self.fonts["card_title"] = (self.body_family, 9, "bold")
            self.fonts["body"] = (self.body_family, 10)
            self.fonts["body_small"] = (self.body_family, 9)
            self.fonts["status_title"] = (self.body_family, 9, "bold")
            self.fonts["status_value"] = (self.body_family, 9)
            self.fonts["button"] = (self.body_family, 10, "bold")
            self.fonts["mono"] = (self.mono_family, 10)
        self.colors = {
            "bg": "#f3f5f7",
            "bg_alt": "#e8edf2",
            "card": "#ffffff",
            "card_alt": "#f8fafc",
            "text": "#111827",
            "muted": "#6b7280",
            "accent": "#0f766e",
            "accent_soft": "#dff4ef",
            "accent_alt": "#334155",
            "accent_alt_soft": "#e2e8f0",
            "warn": "#b36a1f",
            "danger": "#b53a32",
            "good": "#1b7c65",
            "line": "#dce3ea",
            "banner": "#f8fafc",
            "hero_bg": "#ffffff",
            "hero_text": "#111827",
            "hero_muted": "#6b7280",
            "hero_art_a": "#1f7a68",
            "hero_art_b": "#cbd5e1",
            "preview_bg": "#0f172a",
            "log_bg": "#0f172a",
            "log_text": "#eef2f6",
            "chart_bg": "#ffffff",
            "chart_grid": "#e5e7eb",
        }
        self.root.configure(bg=self.colors["bg"])
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.cards: dict[str, dict[str, Any]] = {}
        self.prompt_var = tk.StringVar(
            value="System ready. Start the session to begin live sensing and review reliability in context."
        )
        self.capture_var = tk.StringVar(value="Capture: waiting")
        self.policy_var = tk.StringVar(value="Policy: waiting")
        self.monitor_var = tk.StringVar(value="Monitor: waiting")
        self.privacy_var = tk.StringVar(value="Privacy: default policy active")
        self.user_var = tk.StringVar(value="User loop: waiting")
        self.runtime_var = tk.StringVar(value="Sensing: STOPPED (click Start)")
        self.plugin_var = tk.StringVar(value="Plugins: not initialized")
        self._runtime_cmds: deque[str] = deque()
        self.hr_history: deque[float] = deque(maxlen=120)
        self.blink_history: deque[float] = deque(maxlen=120)
        self.gaze_history: deque[float] = deque(maxlen=120)
        self.preview_image: Any = None
        self._last_preview_frame: np.ndarray | None = None
        self._last_preview_update_ts = 0.0
        self._preview_canvas: np.ndarray | None = None
        self._preview_geom: tuple[int, int, int, int] | None = None
        self.hero_art: Any = None
        self._build_layout()
        self.plugin_var.set(self._plugin_status_text())
        self._sync_runtime_badge()
        self.root.after(120, self._paint_header_art)

    def _on_close(self) -> None:
        self.closed = True
        self.root.destroy()

    @staticmethod
    def _pick_font(available: set[str], *preferred: str) -> str:
        for family in preferred:
            if family in available:
                return family
        return "TkDefaultFont"

    def _paint_header_art(self) -> None:
        if self.hero_art is None:
            return
        c = self.hero_art
        c.delete("all")
        w = max(160, int(c.winfo_width()))
        h = max(96, int(c.winfo_height()))
        c.configure(bg=self.colors["card_alt"])
        c.create_oval(w - 110, -18, w + 20, 112, fill=self.colors["hero_art_a"], outline="")
        c.create_oval(w - 170, 26, w - 42, 154, fill=self.colors["hero_art_b"], outline="")
        c.create_oval(18, h - 52, 86, h + 16, fill=self.colors["accent_soft"], outline="")
        c.create_line(24, h - 26, w - 32, 22, fill=self.colors["line"], width=2, smooth=True)
        c.create_line(30, h - 10, w - 18, 38, fill=self.colors["accent_alt"], width=3, smooth=True)
        c.create_text(
            24,
            16,
            text="live session",
            anchor="nw",
            fill=self.colors["muted"],
            font=self.fonts["badge"],
        )
        c.create_text(
            24,
            40,
            text="reliability visible",
            anchor="nw",
            fill=self.colors["text"],
            font=self.fonts["section"],
        )

    def _sync_runtime_badge(self) -> None:
        state_text = self.runtime_var.get().upper()
        badge_text = "READY"
        bg = self.colors["accent_soft"]
        fg = self.colors["accent"]
        if "RUNNING" in state_text:
            badge_text = "LIVE"
            bg = self.colors["accent_soft"]
            fg = self.colors["good"]
        elif "DEGRADED" in state_text:
            badge_text = "DEGRADED"
            bg = self.colors["accent_alt_soft"]
            fg = self.colors["warn"]
        elif "FAILED" in state_text:
            badge_text = "FAILED"
            bg = "#f7d8d4"
            fg = self.colors["danger"]
        elif "STOPPED" in state_text:
            badge_text = "STOPPED"
            bg = self.colors["accent_alt_soft"]
            fg = self.colors["accent_alt"]
        elif "STARTING" in state_text:
            badge_text = "STARTING"
            bg = self.colors["banner"]
            fg = self.colors["accent"]
        elif "SHUTTING" in state_text:
            badge_text = "SHUTTING DOWN"
            bg = self.colors["accent_alt_soft"]
            fg = self.colors["accent_alt"]
        elif "WAITING" in state_text:
            badge_text = "WAITING"
            bg = self.colors["banner"]
            fg = self.colors["text"]
        if hasattr(self, "runtime_badge"):
            self.runtime_badge.configure(text=badge_text, bg=bg, fg=fg)
        if hasattr(self, "runtime_summary"):
            self.runtime_summary.configure(text=self.runtime_var.get())

    def _make_button(self, parent: Any, text: str, command: Any, kind: str = "primary") -> Any:
        tk = self.tk
        palette = {
            "primary": {
                "bg": self.colors["accent"],
                "fg": "#ffffff",
                "active": "#0d5f59",
            },
            "secondary": {
                "bg": self.colors["accent_alt_soft"],
                "fg": self.colors["accent_alt"],
                "active": "#edd0c1",
            },
        }.get(
            kind,
            {
                "bg": self.colors["accent"],
                "fg": "#ffffff",
                "active": "#0d5f59",
            },
        )
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=palette["bg"],
            fg=palette["fg"],
            activebackground=palette["active"],
            activeforeground=palette["fg"],
            relief="flat",
            bd=0,
            cursor="hand2",
            font=self.fonts["button"],
            padx=16,
            pady=10,
        )

    def _make_status_tile(
        self,
        parent: Any,
        title: str,
        variable: Any,
        row: int,
        col: int,
        *,
        columnspan: int = 1,
    ) -> None:
        tk = self.tk
        tile = tk.Frame(
            parent,
            bg=self.colors["card_alt"],
            highlightthickness=1,
            highlightbackground=self.colors["line"],
            padx=8 if self.compact_ui else 12,
            pady=6 if self.compact_ui else 10,
        )
        tile.grid(row=row, column=col, columnspan=columnspan, sticky="nsew", padx=3 if self.compact_ui else 4, pady=3 if self.compact_ui else 4)
        tk.Label(
            tile,
            text=title,
            bg=self.colors["card_alt"],
            fg=self.colors["muted"],
            font=self.fonts["status_title"],
            anchor="w",
        ).pack(fill="x")
        tk.Label(
            tile,
            textvariable=variable,
            bg=self.colors["card_alt"],
            fg=self.colors["text"],
            font=self.fonts["status_value"],
            anchor="w",
            justify="left",
            wraplength=220 if self.compact_ui else 300,
        ).pack(fill="x", pady=(4 if self.compact_ui else 6, 0))

    def _build_layout(self) -> None:
        tk = self.tk
        outer_pad = 6
        shell = tk.Frame(self.root, bg="#e7eaef")
        shell.pack(fill="both", expand=True)

        header = tk.Frame(shell, bg="#0b43c9", padx=10, pady=8)
        header.pack(fill="x", padx=outer_pad, pady=(outer_pad, 6))
        header.grid_columnconfigure(0, weight=1)
        header.grid_columnconfigure(1, weight=0)

        left = tk.Frame(header, bg="#0b43c9")
        left.grid(row=0, column=0, sticky="w")
        tk.Label(
            left,
            text="Modular Webcam Health Sensing",
            bg="#0b43c9",
            fg="#ecf2ff",
            font=(self.display_family, 14, "bold"),
            anchor="w",
        ).pack(fill="x")
        tk.Label(
            left,
            text="POS rPPG + Posture + Gaze + Blink + Viewing Distance | Ergonomic cues are approximate",
            bg="#0b43c9",
            fg="#d9e4ff",
            font=(self.body_family, 9),
            anchor="w",
        ).pack(fill="x", pady=(4, 0))

        status_row = tk.Frame(left, bg="#0b43c9")
        status_row.pack(fill="x", pady=(6, 0))
        tk.Label(
            status_row,
            textvariable=self.runtime_var,
            bg="#0b43c9",
            fg="#ffffff",
            font=(self.body_family, 9, "bold"),
            anchor="w",
        ).pack(side="left")

        right = tk.Frame(header, bg="#0b43c9")
        right.grid(row=0, column=1, sticky="e")
        actions = tk.Frame(right, bg="#0b43c9")
        actions.pack(anchor="e", pady=(12, 0))
        tk.Button(
            actions,
            text="Stop",
            command=self._request_stop,
            bg="#f3d7d9",
            fg="#7d1f26",
            activebackground="#edc5c8",
            activeforeground="#7d1f26",
            relief="flat",
            bd=0,
            cursor="hand2",
            font=(self.body_family, 9, "bold"),
            padx=12,
            pady=4,
        ).pack(side="left")
        tk.Button(
            actions,
            text="Start",
            command=self._request_start,
            bg="#e0e9ff",
            fg="#1542a8",
            activebackground="#d1ddff",
            activeforeground="#1542a8",
            relief="flat",
            bd=0,
            cursor="hand2",
            font=(self.body_family, 9, "bold"),
            padx=12,
            pady=4,
        ).pack(side="left", padx=(8, 0))
        self.runtime_badge = tk.Label(
            header,
            text="RUNNING",
            bg="#0b43c9",
            fg="#ffffff",
            font=(self.body_family, 9, "bold"),
        )
        self.runtime_summary = self.runtime_badge
        self.hero_art = None

        body = tk.Frame(shell, bg="#e7eaef")
        body.pack(fill="both", expand=True, padx=outer_pad, pady=(0, 6))
        self._build_dashboard_tab(body)

        footer = tk.Frame(shell, bg="#d8dde6", padx=8, pady=3)
        footer.pack(fill="x", padx=outer_pad, pady=(0, outer_pad))
        footer.grid_columnconfigure(0, weight=1)
        footer.grid_columnconfigure(1, weight=1)
        footer.grid_columnconfigure(2, weight=1)
        footer.grid_columnconfigure(3, weight=1)
        tk.Label(footer, textvariable=self.capture_var, bg="#d8dde6", fg="#2a364d", font=(self.body_family, 8), anchor="w").grid(row=0, column=0, sticky="w")
        tk.Label(footer, textvariable=self.policy_var, bg="#d8dde6", fg="#2a364d", font=(self.body_family, 8), anchor="w").grid(row=0, column=1, sticky="w")
        tk.Label(footer, textvariable=self.monitor_var, bg="#d8dde6", fg="#2a364d", font=(self.body_family, 8), anchor="w").grid(row=0, column=2, sticky="w")
        tk.Label(footer, textvariable=self.plugin_var, bg="#d8dde6", fg="#2a364d", font=(self.body_family, 8), anchor="w").grid(row=0, column=3, sticky="w")
        tk.Label(footer, textvariable=self.user_var, bg="#d8dde6", fg="#2a364d", font=(self.body_family, 8), anchor="w").grid(row=1, column=0, columnspan=2, sticky="w", pady=(1, 0))
        tk.Label(footer, textvariable=self.privacy_var, bg="#d8dde6", fg="#2a364d", font=(self.body_family, 8), anchor="w").grid(row=1, column=2, columnspan=2, sticky="w", pady=(1, 0))

    def _plugin_status_text(self) -> str:
        return "Plugins: " + ", ".join(f"{k}={v}" for k, v in sorted(self.active_plugins.items()))

    def _request_start(self) -> None:
        self._runtime_cmds.append("start")
        self.runtime_var.set("Sensing: RUNNING")
        self._sync_runtime_badge()
        self._append_log("UI [runtime]: start")

    def _request_stop(self) -> None:
        self._runtime_cmds.append("stop")
        self.runtime_var.set("Sensing: STOPPED (manual)")
        self._sync_runtime_badge()
        self._append_log("UI [runtime]: stop")

    def consume_runtime_commands(self) -> list[str]:
        out: list[str] = []
        while self._runtime_cmds:
            out.append(self._runtime_cmds.popleft())
        return out

    def _build_dashboard_tab(self, parent: Any) -> None:
        tk = self.tk
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_columnconfigure(1, weight=1)
        parent.grid_rowconfigure(0, weight=0)

        left = tk.Frame(parent, bg="#e7eaef")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(2, weight=1)

        cards = tk.Frame(left, bg="#e7eaef")
        cards.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        for c in range(3):
            cards.grid_columnconfigure(c, weight=1, uniform="cards")
        self._make_card(cards, "hr", "Heart Rate", "No estimate", 0, 0)
        self._make_card(cards, "quality", "rPPG Quality", "-", 0, 1)
        self._make_card(cards, "posture", "Posture (Approx.)", "-", 0, 2)
        self._make_card(cards, "distance", "Viewing Distance (Approx.)", "-", 1, 0)
        self._make_card(cards, "blink", "Blink Rate (Approx.)", "-", 1, 1)
        self._make_card(cards, "gaze", "Gaze On-Screen (Approx.)", "-", 1, 2)

        prompt = tk.Frame(
            left,
            bg="#d6e6ff",
            highlightthickness=1,
            highlightbackground="#b9cbe9",
        )
        prompt.grid(row=1, column=0, sticky="ew", pady=(0, 4))
        prompt_body = tk.Frame(
            prompt,
            bg="#d6e6ff",
            padx=10,
            pady=8,
        )
        prompt_body.pack(fill="both", expand=True)
        tk.Label(
            prompt_body,
            text="Feedback",
            bg="#d6e6ff",
            fg="#204b8f",
            font=self.fonts["section"],
            anchor="w",
        ).pack(fill="x")
        tk.Label(
            prompt_body,
            textvariable=self.prompt_var,
            bg="#d6e6ff",
            fg="#1d2f4f",
            font=self.fonts["body"],
            anchor="w",
            justify="left",
            wraplength=500,
        ).pack(fill="x", pady=(4, 0))

        charts = tk.Frame(
            left,
            bg="#f4f6f9",
            highlightthickness=1,
            highlightbackground="#cdd4de",
        )
        charts.grid(row=2, column=0, sticky="nsew")
        charts.grid_columnconfigure(0, weight=1)
        charts.grid_rowconfigure(1, weight=1)
        chart_head = tk.Frame(
            charts,
            bg="#f4f6f9",
            padx=10,
            pady=8,
        )
        chart_head.grid(row=0, column=0, sticky="ew")
        tk.Label(
            chart_head,
            text="Trends (last ~2 min)",
            bg="#f4f6f9",
            fg=self.colors["text"],
            font=self.fonts["section"],
            anchor="w",
        ).pack(fill="x")
        self.chart_canvas = tk.Canvas(
            charts,
            bg=self.colors["chart_bg"],
            highlightthickness=0,
            height=150,
        )
        self.chart_canvas.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 8))

        right = tk.Frame(parent, bg="#e7eaef")
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=1)

        preview_card = tk.Frame(
            right,
            bg="#f4f6f9",
            highlightthickness=1,
            highlightbackground="#cdd4de",
        )
        preview_card.grid(row=0, column=0, sticky="nsew", pady=(0, 4))
        preview_head = tk.Frame(
            preview_card,
            bg="#f4f6f9",
            padx=10,
            pady=8,
        )
        preview_head.pack(fill="x")
        tk.Label(
            preview_head,
            text="Live Preview",
            bg="#f4f6f9",
            fg=self.colors["text"],
            font=self.fonts["section"],
            anchor="w",
        ).pack(fill="x")
        self.preview_box = tk.Frame(
            preview_card,
            bg=self.colors["preview_bg"],
            width=450,
            height=250,
        )
        self.preview_box.pack(fill="both", padx=8, pady=(0, 8), expand=True)
        self.preview_box.pack_propagate(False)
        self.preview_label = tk.Label(
            self.preview_box,
            bg=self.colors["preview_bg"],
            text="Waiting for video...",
            fg="#f5f7fa",
            font=self.fonts["body_small"],
        )
        self.preview_label.pack(fill="both", expand=True)
        self.preview_box.bind("<Configure>", self._on_preview_resize)

        log_card = tk.Frame(
            right,
            bg="#f4f6f9",
            highlightthickness=1,
            highlightbackground="#cdd4de",
        )
        log_card.grid(row=1, column=0, sticky="nsew")
        log_head = tk.Frame(
            log_card,
            bg="#f4f6f9",
            padx=10,
            pady=8,
        )
        log_head.pack(fill="x")
        tk.Label(
            log_head,
            text="Event Log",
            bg="#f4f6f9",
            fg=self.colors["text"],
            font=self.fonts["section"],
            anchor="w",
        ).pack(fill="x")
        self.log = tk.Text(
            log_card,
            height=6,
            bg=self.colors["log_bg"],
            fg=self.colors["log_text"],
            font=self.fonts["mono"],
            relief="flat",
            insertbackground=self.colors["log_text"],
            padx=8,
            pady=6,
            wrap="word",
        )
        self.log.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.log.configure(state="disabled")

    def _make_card(self, parent: Any, key: str, title: str, initial: str, row: int, col: int) -> None:
        tk = self.tk
        frame = tk.Frame(
            parent,
            bg=self.colors["card"],
            highlightthickness=1,
            highlightbackground=self.colors["line"],
        )
        frame.grid(row=row, column=col, sticky="nsew", padx=3, pady=3)
        body = tk.Frame(
            frame,
            bg=self.colors["card"],
            padx=10 if self.compact_ui else 14,
            pady=8 if self.compact_ui else 12,
        )
        body.pack(fill="both", expand=True)
        tk.Label(
            body,
            text=title,
            bg=self.colors["card"],
            fg=self.colors["muted"],
            font=self.fonts["card_title"],
            anchor="w",
        ).pack(fill="x")
        value = tk.Label(
            body,
            text=initial,
            bg=self.colors["card"],
            fg=self.colors["text"],
            font=self.fonts["metric"],
            anchor="w",
        )
        sub = tk.Label(
            body,
            text="",
            bg=self.colors["card"],
            fg=self.colors["muted"],
            font=self.fonts["body_small"],
            anchor="w",
            justify="left",
            wraplength=190 if self.compact_ui else 260,
        )
        value.pack(fill="x", pady=(5 if self.compact_ui else 8, 2 if self.compact_ui else 4))
        sub.pack(fill="x")
        self.cards[key] = {"value": value, "sub": sub}

    def _set_card(self, key: str, value: str, sub: str = "", color: str | None = None) -> None:
        c = self.cards[key]
        c["value"].configure(text=value, fg=color or self.colors["text"])
        c["sub"].configure(text=sub)

    def _append_log(self, line: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self.log.configure(state="normal")
        self.log.insert("end", f"[{ts}] {line}\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _redraw_chart(self) -> None:
        c = self.chart_canvas
        c.delete("all")
        w = max(200, c.winfo_width())
        h = max(140, c.winfo_height())
        c.create_rectangle(0, 0, w, h, fill=self.colors["chart_bg"], outline="")
        for frac in (0.2, 0.4, 0.6, 0.8):
            y = 18 + ((h - 52) * frac)
            c.create_line(44, y, w - 18, y, fill=self.colors["chart_grid"], dash=(4, 6))
        c.create_line(44, 18, 44, h - 30, fill=self.colors["muted"])
        c.create_line(44, h - 30, w - 18, h - 30, fill=self.colors["muted"])
        c.create_text(
            46,
            8,
            text="recent session",
            anchor="nw",
            fill=self.colors["muted"],
            font=self.fonts["body_small"],
        )

        def draw_series(values: deque[float], vmin: float, vmax: float, color: str, label: str, y_off: int = 0) -> None:
            if len(values) < 2:
                return
            arr = np.array(values, dtype=np.float64)
            xs = np.linspace(44, w - 18, len(arr))
            denom = max(1e-6, vmax - vmin)
            ys = (h - 30) - ((arr - vmin) / denom) * (h - 56 - y_off)
            points: list[float] = []
            for x, y in zip(xs, ys):
                points.extend([float(x), float(y)])
            c.create_line(*points, fill=color, width=3, smooth=True)
            c.create_text(w - 18, 24 + y_off, text=label, fill=color, anchor="ne", font=self.fonts["badge"])

        draw_series(self.hr_history, 40, 150, self.colors["accent"], "HR")
        draw_series(self.blink_history, 0, 30, self.colors["accent_alt"], "Blink/min", 16)
        draw_series(self.gaze_history, 0, 100, "#335c8c", "Gaze %", 32)

    def on_frame(self, msg: FrameMessage) -> None:
        now = time.monotonic()
        frame = msg.frame
        if frame is None:
            return
        self._last_preview_frame = frame

        # Keep preview responsive while capping update rate for UI smoothness.
        if (now - self._last_preview_update_ts) < (1.0 / 20.0):
            return
        self._last_preview_update_ts = now
        self._render_preview(frame)

    def _on_preview_resize(self, _event: Any) -> None:
        if self._last_preview_frame is not None:
            self._render_preview(self._last_preview_frame)

    def _render_preview(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        if h < 2 or w < 2:
            return
        target_w = max(300, int(self.preview_box.winfo_width()))
        target_h = max(180, int(self.preview_box.winfo_height()))

        # Fit entire frame into preview (no center-crop) so motion stays natural.
        scale = min(target_w / float(w), target_h / float(h))
        draw_w = max(2, int(w * scale))
        draw_h = max(2, int(h * scale))

        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(img, (draw_w, draw_h), interpolation=cv2.INTER_LINEAR)

        # Reuse the letterbox canvas and the Tk PhotoImage between updates;
        # both only need rebuilding when the preview geometry changes. This
        # runs up to 20 Hz on the Tk main thread, so avoiding the two
        # allocations and PhotoImage construction per update keeps the main
        # loop light.
        geom = (target_w, target_h, draw_w, draw_h)
        canvas = self._preview_canvas
        if canvas is None or self._preview_geom != geom:
            bg_rgb = tuple(int(self.colors["preview_bg"][i : i + 2], 16) for i in (1, 3, 5))
            canvas = np.empty((target_h, target_w, 3), dtype=np.uint8)
            canvas[:, :] = np.array(bg_rgb, dtype=np.uint8)
            if self._preview_canvas is None or self._preview_canvas.shape[:2] != (target_h, target_w):
                self.preview_image = None  # size changed: PhotoImage must be rebuilt
            self._preview_canvas = canvas
            self._preview_geom = geom
        x0 = max(0, (target_w - draw_w) // 2)
        y0 = max(0, (target_h - draw_h) // 2)
        canvas[y0 : y0 + draw_h, x0 : x0 + draw_w] = resized

        pil = self.Image.fromarray(canvas)
        if self.preview_image is None:
            self.preview_image = self.ImageTk.PhotoImage(image=pil)
            self.preview_label.configure(image=self.preview_image, text="")
        else:
            self.preview_image.paste(pil)

    def on_capture_quality(self, msg: CaptureQualityMessage) -> None:
        self.capture_var.set(f"Capture: {msg.effective_fps:.1f} FPS | jitter {msg.jitter_ms:.1f} ms | frame {msg.frame_index}")

    def on_control(self, msg: ModuleControlMessage) -> None:
        self.policy_var.set(
            f"Policy: rPPG={'ON' if msg.rppg_enabled else 'OFF'} | Behavior={'ON' if msg.behavior_enabled else 'OFF'} | reason={msg.reason}"
        )
        if msg.reason == "manual_stop":
            self.runtime_var.set("Sensing: STOPPED (manual)")
        elif msg.rppg_enabled or msg.behavior_enabled:
            self.runtime_var.set("Sensing: RUNNING")
        else:
            self.runtime_var.set(f"Sensing: WAITING ({msg.reason})")
        self._sync_runtime_badge()

    def on_runtime_state(self, msg: RuntimeStateMessage) -> None:
        if msg.state == RuntimeState.STOPPED:
            self.runtime_var.set("Sensing: STOPPED (manual)")
        elif msg.state == RuntimeState.RUNNING:
            self.runtime_var.set("Sensing: RUNNING")
        elif msg.state == RuntimeState.DEGRADED:
            self.runtime_var.set(f"Sensing: DEGRADED ({msg.reason})")
        elif msg.state == RuntimeState.FAILED:
            self.runtime_var.set(f"Sensing: FAILED ({msg.reason})")
        elif msg.state == RuntimeState.SHUTTING_DOWN:
            self.runtime_var.set("Sensing: SHUTTING DOWN")
        elif msg.state == RuntimeState.STARTING:
            self.runtime_var.set("Sensing: STARTING")
        else:
            self.runtime_var.set(f"Sensing: {msg.state.value.upper()} ({msg.reason})")
        self._sync_runtime_badge()

    def on_worker_health(self, msg: WorkerHealthMessage) -> None:
        if msg.status == "failed":
            self._append_log(f"WORKER FAILED [{msg.worker_name}]: {msg.detail}")

    def on_rppg(self, msg: RPPGEstimateMessage) -> None:
        if msg.state == "ok" and msg.heart_rate_bpm is not None:
            low_q = bool(msg.reason == "low_quality")
            is_stale = bool(msg.reason.startswith("stale:"))
            color = self.colors["accent"] if (50 <= msg.heart_rate_bpm <= 110 and not low_q and not is_stale) else self.colors["warn"]
            details = f"quality {msg.quality_db:.1f} dB"
            if low_q:
                details += " | low_quality"
            if is_stale:
                stale_age = None
                if isinstance(msg.debug, dict):
                    stale_age = msg.debug.get("stale_age_sec")
                if stale_age is not None:
                    details += f" | stale {stale_age}s"
                else:
                    details += " | stale"
            self._set_card("hr", f"{msg.heart_rate_bpm:.1f} bpm", details, color)
            self._set_card(
                "quality",
                f"{msg.quality_db:.1f} dB",
                color=(self.colors["warn"] if (low_q or is_stale) else self.colors["accent"]),
            )
            self.hr_history.append(float(msg.heart_rate_bpm))
            self._redraw_chart()
        else:
            self._set_card("hr", "No estimate", msg.reason, self.colors["muted"])
            self._set_card("quality", "-", color=self.colors["muted"])

    def on_behavior(self, msg: BehaviorEstimateMessage) -> None:
        if msg.state != "ok":
            self._set_card("posture", "No estimate", msg.reason, self.colors["muted"])
            self._set_card("distance", "-", color=self.colors["muted"])
            self._set_card("blink", "-", color=self.colors["muted"])
            self._set_card("gaze", "-", color=self.colors["muted"])
            return
        pcolor = self.colors["warn"] if msg.posture_state in {"forward_head", "looking_down"} else self.colors["accent"]
        self._set_card("posture", msg.posture_state or "-", f"score {msg.posture_score:.2f}" if msg.posture_score is not None else "", pcolor)
        if msg.viewing_distance_cm is not None:
            dcolor = self.colors["accent"] if msg.viewing_distance_cm >= 45 else self.colors["warn"]
            self._set_card("distance", f"{msg.viewing_distance_cm:.0f} cm", "approximate", dcolor)
        else:
            self._set_card("distance", "-", color=self.colors["muted"])
        if msg.blink_rate_per_min is not None:
            bcolor = self.colors["accent"] if msg.blink_rate_per_min >= 10 else self.colors["warn"]
            self._set_card("blink", f"{msg.blink_rate_per_min:.0f} /min", "approximate", bcolor)
            self.blink_history.append(float(msg.blink_rate_per_min))
        else:
            self._set_card("blink", "-", color=self.colors["muted"])
        if msg.gaze_on_screen_ratio is not None:
            gaze_pct = msg.gaze_on_screen_ratio * 100.0
            self._set_card("gaze", f"{gaze_pct:.0f}%", f"quality {msg.quality:.2f} | approximate", self.colors["text"])
            self.gaze_history.append(float(gaze_pct))
        else:
            self._set_card("gaze", "-", color=self.colors["muted"])
        self._redraw_chart()

    def on_feedback(self, msg: FeedbackMessage) -> None:
        self.prompt_var.set(f"{msg.text}\n{msg.details}")
        self._append_log(f"{msg.level.upper()} [{msg.category}]: {msg.text} | {msg.details}")

    def on_monitor(self, msg: MonitorMessage) -> None:
        bus_stats = msg.stats.get("bus", {})
        drops = sum(v.get("dropped", 0) for v in bus_stats.values())
        self.monitor_var.set(f"Monitor: topics={len(bus_stats)} | dropped_messages={drops}")

    def on_privacy_policy(self, msg: PrivacyPolicyMessage) -> None:
        mode = "ON" if msg.diagnostics_enabled else "OFF"
        self.privacy_var.set(
            f"Privacy: diagnostics={mode} | default_raw_video_storage=OFF | max_duration={msg.diagnostics_duration_sec:.0f}s"
        )

    def on_user_state(self, msg: UserStateMessage) -> None:
        cat = msg.recent_prompt_category or "-"
        self.user_var.set(f"User loop: state={msg.state} | category={cat}")

    def tick(self) -> None:
        self.root.update_idletasks()
        self.root.update()



__all__ = ["DashboardUI"]

