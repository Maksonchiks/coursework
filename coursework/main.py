from __future__ import annotations

import json
import secrets
from collections import Counter
import threading
import time
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox

import pandas as pd

from data_utils import load_json_splits
from recommenders import MODEL_META, MODEL_ORDER, build_all_models
from evaluation import evaluate_models, save_metrics

APP = Path(__file__).resolve().parent
DATA_DIR = APP / "data"
RESULTS_DIR = APP / "results"

BG = "#2C4A52"
SIDEBAR = "#2C4A52"
SIDEBAR_ACTIVE = "#3C5960"
CARD = "#537072"
CARD_ALT = "#405F65"
TEXT = "#F4EBDB"
MUTED = "#E7E5DE"
ACCENT = "#F4EBDB"
ACCENT_SOFT = "#35565D"
ACCENT_DEEP = "#8E9B97"
SUCCESS = "#E4EEDC"
WARNING = "#F4D6AF"
BORDER = "#8E9B97"
POSTER_COLORS = ["#2C4A52", "#537072", "#8E9B97", "#F4EBDB", "#42646D", "#B4C3B9", "#3F6169"]


def poster_text_color(color: str) -> str:
    """Тёмный шрифт на светлом постере, светлый — на тёмном."""
    rgb = [int(color[i:i + 2], 16) / 255.0 for i in (1, 3, 5)]
    rgb = [c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4 for c in rgb]
    luminance = .2126 * rgb[0] + .7152 * rgb[1] + .0722 * rgb[2]
    return "#102A31" if luminance > .25 else "#F4EBDB"



def fmt_int(value: int) -> str:
    return f"{int(value):,}".replace(",", " ")


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("MovieMatch — рекомендательная система")
        self.geometry("1280x810")
        self.minsize(1200, 680)
        self.configure(bg=BG)

        self.ds = None
        self.models = {}
        self.metrics = None
        self.training_started_at = None
        self.training_finished_at = None
        self.training_error = None
        self.current_page = None
        self.pages = {}
        self.scroll_canvases = {}
        self.recommendation_widgets = []
        self.nav_buttons = {}
        self.training_rows = {}
        self.training_times = {}
        self.metric_rows = {}
        self.item_pop_counts = Counter()
        self.sort_column = "ndcg"
        self.sort_reverse = True
        self.experiment_history = []
        self.evaluation_in_progress = False

        self._configure_style()
        self._build_shell()
        self._build_recommendations_page()
        self._build_models_page()
        self._build_experiment_page()
        self._show_page("recommendations")
        self._load_data()
        self._load_saved_metrics()
        self._load_experiment_history()
        self._bind_mouse_wheel()
        self.after(250, self.train_async)

    def _configure_style(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TCombobox", padding=7, font=("Segoe UI", 10), fieldbackground=CARD_ALT, background=CARD_ALT, foreground=TEXT, arrowcolor=ACCENT)
        style.map("TCombobox", fieldbackground=[("readonly", CARD_ALT)], background=[("readonly", CARD_ALT)], foreground=[("readonly", TEXT)])
        style.configure("TSpinbox", padding=7, font=("Segoe UI", 10), fieldbackground=CARD_ALT, background=CARD_ALT, foreground=TEXT, arrowcolor=ACCENT)
        style.configure("Dark.TEntry", padding=7, font=("Segoe UI", 10),
                        fieldbackground=CARD_ALT, foreground=TEXT, background=CARD_ALT,
                        bordercolor=BORDER, insertcolor=TEXT)
        style.map("Dark.TEntry", fieldbackground=[("!disabled", CARD_ALT)],
                  foreground=[("!disabled", TEXT)])
        style.configure("App.Treeview", rowheight=32, font=("Segoe UI", 9), background=CARD,
                        fieldbackground=CARD, foreground=TEXT, borderwidth=0,
                        relief="flat", bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER)
        style.configure("App.Treeview.Heading", font=("Segoe UI", 9, "bold"), background=CARD_ALT,
                        foreground=TEXT, borderwidth=0, relief="flat",
                        bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER)
        # В теме clam active/pressed иначе наследуют светлый цвет стандартного заголовка.
        style.map("App.Treeview.Heading",
                  background=[("pressed", ACCENT_SOFT), ("active", SIDEBAR_ACTIVE), ("!disabled", CARD_ALT)],
                  foreground=[("pressed", TEXT), ("active", ACCENT), ("!disabled", TEXT)],
                  relief=[("pressed", "flat"), ("active", "flat")])
        style.map("App.Treeview", background=[("selected", ACCENT_SOFT)], foreground=[("selected", TEXT)])
        style.configure("Dark.Vertical.TScrollbar", background=CARD_ALT, troughcolor=BG,
                        arrowcolor=ACCENT, bordercolor=BG, lightcolor=CARD_ALT, darkcolor=CARD_ALT)
        style.map("Dark.Vertical.TScrollbar", background=[("active", ACCENT_DEEP), ("pressed", ACCENT_DEEP)])
        style.configure("Primary.TButton", font=("Segoe UI", 10, "bold"), padding=(14, 8), background=ACCENT, foreground=BG)
        style.map("Primary.TButton", background=[("active", "#E6DDCD"), ("disabled", ACCENT_DEEP)], foreground=[("active", BG), ("disabled", BG)])
        style.configure("Secondary.TButton", font=("Segoe UI", 10), padding=(12, 8), background=CARD_ALT, foreground=TEXT)
        style.map("Secondary.TButton", background=[("active", SIDEBAR_ACTIVE)], foreground=[("active", TEXT)])

    def _build_shell(self):
        self.sidebar = tk.Frame(self, bg=SIDEBAR, width=220)
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)

        brand = tk.Frame(self.sidebar, bg=SIDEBAR)
        brand.pack(fill="x", padx=20, pady=(23, 28))
        logo = tk.Label(brand, text="MM", bg=ACCENT, fg=BG, font=("Segoe UI", 12, "bold"), width=3, height=2)
        logo.pack(side="left")
        brand_text = tk.Frame(brand, bg=SIDEBAR)
        brand_text.pack(side="left", padx=(10, 0))
        tk.Label(brand_text, text="MovieMatch", bg=SIDEBAR, fg=TEXT, font=("Segoe UI", 15, "bold")).pack(anchor="w")
        tk.Label(brand_text, text="MovieLens 1M", bg=SIDEBAR, fg=MUTED, font=("Segoe UI", 9)).pack(anchor="w")

        nav = [
            ("recommendations", "Для вас"),
            ("models", "Сравнение моделей"),
            ("experiment", "Эксперимент"),
        ]
        for key, text in nav:
            btn = tk.Button(
                self.sidebar,
                text=text,
                anchor="w",
                relief="flat",
                bd=0,
                highlightthickness=0,
                bg=SIDEBAR,
                fg=MUTED,
                activebackground=SIDEBAR_ACTIVE,
                activeforeground=TEXT,
                font=("Segoe UI", 10, "bold"),
                padx=20,
                pady=12,
                cursor="hand2",
                command=lambda k=key: self._show_page(k),
            )
            btn.pack(fill="x", padx=10, pady=2)
            self.nav_buttons[key] = btn

        footer = tk.Frame(self.sidebar, bg=SIDEBAR)
        footer.pack(side="bottom", fill="x", padx=20, pady=20)
        self.sidebar_status = tk.StringVar(value="Подготовка данных...")
        tk.Label(footer, textvariable=self.sidebar_status, bg=SIDEBAR, fg=TEXT, font=("Segoe UI", 9, "bold"), wraplength=175, justify="left").pack(anchor="w")
        tk.Label(footer, text="11 моделей", bg=SIDEBAR, fg=MUTED, font=("Segoe UI", 8)).pack(anchor="w", pady=(6, 0))

        self.content = tk.Frame(self, bg=BG)
        self.content.pack(side="left", fill="both", expand=True)

    def _new_page(self, key: str):
        page = tk.Frame(self.content, bg=BG)
        self.pages[key] = page
        if key == "models":
            # Весь раздел сравнения прокручивается, включая его нижние карточки.
            canvas = tk.Canvas(page, bg=BG, highlightthickness=0, borderwidth=0)
            vertical = ttk.Scrollbar(page, orient="vertical", command=canvas.yview,
                                     style="Dark.Vertical.TScrollbar")
            inner = tk.Frame(canvas, bg=BG)
            window = canvas.create_window((0, 0), window=inner, anchor="nw")
            inner.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
            canvas.bind("<Configure>", lambda e: canvas.itemconfigure(window, width=e.width))
            canvas.configure(yscrollcommand=vertical.set)
            canvas.pack(side="left", fill="both", expand=True)
            vertical.pack(side="right", fill="y")
            inner._page_key = key
            self.scroll_canvases[key] = canvas
            return inner
        page._page_key = key
        return page

    def _bind_mouse_wheel(self):
        # bind_all обрабатывает колесо над любым дочерним Label/Frame/Button,
        # а не только непосредственно над полосой прокрутки.
        self.bind_all("<MouseWheel>", self._on_mouse_wheel, add="+")
        self.bind_all("<Button-4>", self._on_mouse_wheel, add="+")
        self.bind_all("<Button-5>", self._on_mouse_wheel, add="+")

    @staticmethod
    def _wheel_steps(event):
        if getattr(event, "num", None) == 4:
            return -1
        if getattr(event, "num", None) == 5:
            return 1
        delta = getattr(event, "delta", 0)
        if not delta:
            return 0
        return (-1 if delta > 0 else 1) * max(1, abs(delta) // 120)

    def _wheel_target(self):
        if self.current_page == "recommendations":
            return getattr(self, "rec_canvas", None)
        return self.scroll_canvases.get(self.current_page)

    def _on_mouse_wheel(self, event):
        steps = self._wheel_steps(event)
        target = self._wheel_target()
        if not steps or target is None:
            return

        widget = getattr(event, "widget", None)
        if isinstance(widget, ttk.Treeview) and widget in (
            getattr(self, "training_tree", None),
            getattr(self, "history_tree", None),
            getattr(self, "metrics_tree", None),
        ):
            first, last = widget.yview()
            if (steps > 0 and last < 0.999) or (steps < 0 and first > 0.001):
                widget.yview_scroll(steps, "units")
                return "break"
        target.yview_scroll(steps, "units")
        return "break"

    def _register_wheel_tree(self, widget):
        widget.bind("<MouseWheel>", self._on_mouse_wheel)
        widget.bind("<Button-4>", self._on_mouse_wheel)
        widget.bind("<Button-5>", self._on_mouse_wheel)

    def _show_page(self, key: str):
        if self.current_page:
            self.pages[self.current_page].pack_forget()
        self.current_page = key
        self.pages[key].pack(fill="both", expand=True)
        for nav_key, btn in self.nav_buttons.items():
            if nav_key == key:
                btn.configure(bg=SIDEBAR_ACTIVE, fg=TEXT)
            else:
                btn.configure(bg=SIDEBAR, fg=MUTED)

    def _page_header(self, parent, title, subtitle):
        self._header_key = getattr(parent, "_page_key", "")
        row = tk.Frame(parent, bg=BG)
        row.pack(fill="x", padx=28, pady=(24, 16))
        left = tk.Frame(row, bg=BG)
        left.pack(side="left", fill="x", expand=True)
        tk.Label(left, text=title, bg=BG, fg=TEXT, font=("Segoe UI", 21, "bold")).pack(anchor="w")
        tk.Label(left, text=subtitle, bg=BG, fg=MUTED, font=("Segoe UI", 10)).pack(anchor="w", pady=(3, 0))
        self.global_status = getattr(self, "global_status", tk.StringVar(value="Инициализация"))
        if self._header_key != "recommendations":
            status = tk.Label(row, textvariable=self.global_status, bg=ACCENT_SOFT, fg=ACCENT, font=("Segoe UI", 9, "bold"), padx=12, pady=7)
            status.pack(side="right")

    def _card(self, parent, **pack_kwargs):
        frame = tk.Frame(parent, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        frame.pack(**pack_kwargs)
        return frame

    def _build_recommendations_page(self):
        page = self._new_page("recommendations")
        self._page_header(page, "Фильмы для вас", "Рекомендации на основе поведения других пользователей и вашей истории")

        controls = self._card(page, fill="x", padx=28, pady=(0, 14))
        inner = tk.Frame(controls, bg=CARD)
        inner.pack(fill="x", padx=18, pady=15)

        self.user_id = tk.StringVar()
        self.model_name = tk.StringVar(value="Gradient Boosting")
        self.top_n = tk.IntVar(value=10)

        self._control_group(inner, "Пользователь", 0)
        self.user_combo = ttk.Combobox(inner, textvariable=self.user_id, state="readonly", width=12)
        self.user_combo.grid(row=1, column=0, sticky="w", padx=(0, 18))
        self.user_combo.bind("<<ComboboxSelected>>", lambda _: self._update_user_summary())

        self._control_group(inner, "Модель", 1)
        self.model_combo = ttk.Combobox(inner, textvariable=self.model_name, state="readonly", width=23, values=MODEL_ORDER)
        self.model_combo.grid(row=1, column=1, sticky="w", padx=(0, 18))
        self.model_combo.bind("<<ComboboxSelected>>", lambda _: self._update_model_summary())

        self._control_group(inner, "Количество", 2)
        self.top_spin = ttk.Spinbox(inner, from_=4, to=20, textvariable=self.top_n, width=8)
        self.top_spin.grid(row=1, column=2, sticky="w", padx=(0, 18))

        self.rec_button = ttk.Button(inner, text="Обновить подборку", style="Primary.TButton", command=self.show_recommendations, state="disabled")
        self.rec_button.grid(row=1, column=3, sticky="w")
        inner.columnconfigure(4, weight=1)

        overview = tk.Frame(page, bg=BG)
        overview.pack(fill="x", padx=28, pady=(0, 14))
        self.user_card = self._small_info_card(overview, "Профиль пользователя", "—", "История пока не загружена")
        self.user_card.pack(side="left", fill="both", expand=True, padx=(0, 8))
        self.model_card = self._small_info_card(overview, "Выбранная модель", "Gradient Boosting", "Ансамбль • высокая пригодность")
        self.model_card.pack(side="left", fill="both", expand=True, padx=(8, 0))

        recommendation_card = self._card(page, fill="both", expand=True, padx=28, pady=(0, 24))
        top = tk.Frame(recommendation_card, bg=CARD)
        top.pack(fill="x", padx=18, pady=(16, 8))
        tk.Label(top, text="Персональная подборка", bg=CARD, fg=TEXT, font=("Segoe UI", 13, "bold")).pack(side="left")
        self.rec_info = tk.StringVar(value="Подборка появится после автоматического обучения")
        tk.Label(top, textvariable=self.rec_info, bg=CARD, fg=MUTED, font=("Segoe UI", 9)).pack(side="right")

        canvas_wrap = tk.Frame(recommendation_card, bg=CARD)
        canvas_wrap.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self.rec_canvas = tk.Canvas(canvas_wrap, bg=CARD, highlightthickness=0)
        scrollbar = ttk.Scrollbar(canvas_wrap, orient="vertical", command=self.rec_canvas.yview,
                                  style="Dark.Vertical.TScrollbar")
        self.rec_list = tk.Frame(self.rec_canvas, bg=CARD)
        self.rec_canvas_window = self.rec_canvas.create_window((0, 0), window=self.rec_list, anchor="nw")
        self.rec_canvas.configure(yscrollcommand=scrollbar.set)
        self.rec_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.rec_list.bind("<Configure>", lambda _: self.rec_canvas.configure(scrollregion=self.rec_canvas.bbox("all")))
        self.rec_canvas.bind("<Configure>", self._on_recommendation_canvas_resize)

    def _control_group(self, parent, text, col):
        tk.Label(parent, text=text, bg=CARD, fg=MUTED, font=("Segoe UI", 9, "bold")).grid(row=0, column=col, sticky="w", pady=(0, 5))

    def _small_info_card(self, parent, heading, value, note):
        frame = tk.Frame(parent, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        frame.heading_label = tk.Label(frame, text=heading, bg=CARD, fg=MUTED, font=("Segoe UI", 9, "bold"))
        frame.heading_label.pack(anchor="w", padx=16, pady=(14, 2))
        frame.value_label = tk.Label(frame, text=value, bg=CARD, fg=TEXT, font=("Segoe UI", 15, "bold"))
        frame.value_label.pack(anchor="w", padx=16)
        frame.note_label = tk.Label(frame, text=note, bg=CARD, fg=MUTED, font=("Segoe UI", 9), wraplength=350, justify="left")
        frame.note_label.pack(anchor="w", padx=16, pady=(3, 14))
        return frame

    def _update_user_summary(self):
        if self.ds is None or not self.user_id.get():
            return
        user = int(self.user_id.get())
        history = len(self.ds.train[user])
        validation = len(self.ds.validation[user])
        self.user_card.value_label.configure(text=f"Пользователь #{user}")
        self.user_card.note_label.configure(text=f"{history} взаимодействий в истории • {validation} в validation")

    def _update_model_summary(self):
        name = self.model_name.get()
        meta = MODEL_META.get(name, {})
        self.model_card.value_label.configure(text=name)
        self.model_card.note_label.configure(text=f"{meta.get('family', 'Модель')} • пригодность: {meta.get('suitability', '—').lower()}\n{meta.get('reason', '')}")

    def _recommendation_explanation(self, model_name, user_id, item_id, score):
        count = self.item_pop_counts[item_id]
        model = self.models[model_name]
        if model_name == "Random":
            return f"Контрольный случайный балл {score:.3f}. История пользователя здесь не учитывается."
        if model_name == "Popularity":
            return f"В обучающей истории этот фильм встречается у {fmt_int(count)} пользователей. Персонализация не применяется."
        if model_name == "User-Based CF":
            neighbors = [(other, sim) for other, sim in model.neighbors[user_id]
                         if item_id in self.user_train_sets[other]]
            if neighbors:
                strongest = max(sim for _, sim in neighbors)
                return (f"Фильм встречается у {len(neighbors)} из {len(model.neighbors[user_id])} ближайших "
                        f"пользователей. Наибольшее сходство: {strongest:.2f}.")
            return f"У ближайших пользователей совпадений нет; дополнительный сигнал — популярность ({fmt_int(count)} взаимодействий)."
        if model_name == "Item-Based CF":
            links = [(watched, sim) for watched in self.ds.train[user_id]
                     for other, sim in model.neighbors[watched] if other == item_id]
            if links:
                best_item, best_sim = max(links, key=lambda x: x[1])
                return (f"Связан с {len(links)} фильмами из вашей истории; сильнейшая связь — "
                        f"с фильмом #{best_item} (сходство {best_sim:.2f}).")
            return f"Прямых связей с просмотренными фильмами не найдено; учтена популярность ({fmt_int(count)} взаимодействий)."
        if model_name == "SVD":
            latent = float(model.item_emb[item_id] @ model.user_emb[user_id])
            return (f"Сходство скрытых факторов пользователя и фильма: {latent:+.3f}. "
                    f"Фильм встречался {fmt_int(count)} раз в обучении.")
        if model_name == "K-Means":
            cluster = int(model.labels[user_id])
            group_score = float(model.cluster_scores[cluster, item_id])
            members = int((model.labels == cluster).sum())
            return (f"Группа интересов №{cluster + 1} ({members} пользователей): "
                    f"относительная популярность фильма внутри группы {group_score:.2f}.")
        if hasattr(model, "_features"):
            # У всех классификаторов одинаковые 5 входных признаков.
            features = model._features([user_id], [item_id])[0]
            similarity = float(features[0])
            popularity = float(features[2])
            typical_popularity = float(features[3])
            if popularity > typical_popularity + 0.10:
                context = "Популярнее типичных фильмов в вашей истории"
            elif popularity < typical_popularity - 0.10:
                context = "Менее популярен, чем фильмы из вашей истории"
            else:
                context = "Близок по популярности к вашей истории"
            if similarity >= 0.35:
                match = "высокое"
            elif similarity >= 0.10:
                match = "умеренное"
            else:
                match = "низкое"
            return (f"Сходство скрытых факторов — {match} ({similarity:+.2f}). "
                    f"{context.lower()} ({fmt_int(count)} взаимодействий).")
        return f"Оценка модели: {score:.4f}; взаимодействий с фильмом: {fmt_int(count)}."

    def _poster_color(self, item_id):
        return POSTER_COLORS[int(item_id) % len(POSTER_COLORS)]

    def _on_recommendation_canvas_resize(self, event):
        self.rec_canvas.itemconfigure(self.rec_canvas_window, width=event.width)
        self._layout_recommendation_cards()

    def _layout_recommendation_cards(self):
        if not self.recommendation_widgets:
            return
        width = max(400, self.rec_canvas.winfo_width())
        columns = 2 if width >= 850 else 1
        for column in range(2):
            self.rec_list.columnconfigure(column, weight=1 if column < columns else 0,
                                          uniform="rec" if columns == 2 else "")
        for index, (card, explanation_label) in enumerate(self.recommendation_widgets):
            card.grid_configure(row=index // columns, column=index % columns)
            explanation_label.configure(wraplength=max(180, width // columns - 160))

    def _render_recommendation_cards(self, recs):
        for widget in self.rec_list.winfo_children():
            widget.destroy()
        self.recommendation_widgets = []
        if not recs:
            tk.Label(self.rec_list, text="Нет рекомендаций для отображения", bg=CARD, fg=MUTED, font=("Segoe UI", 11)).pack(pady=30)
            return

        model_name = self.model_name.get()
        user_id = int(self.user_id.get())

        for index, (item, score) in enumerate(recs, start=1):
            card = tk.Frame(self.rec_list, bg=CARD_ALT, highlightbackground=BORDER, highlightthickness=1)
            card.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)

            poster_color = self._poster_color(item)
            poster_foreground = poster_text_color(poster_color)
            poster = tk.Frame(card, bg=poster_color, width=70, height=88)
            poster.pack(side="left", padx=12, pady=12)
            poster.pack_propagate(False)
            tk.Label(poster, text="FILM", bg=poster_color, fg=poster_foreground, font=("Segoe UI", 8, "bold")).pack(pady=(15, 2))
            tk.Label(poster, text=f"#{item}", bg=poster_color, fg=poster_foreground, font=("Segoe UI", 12, "bold")).pack()

            body = tk.Frame(card, bg=CARD_ALT)
            body.pack(side="left", fill="both", expand=True, pady=12, padx=(0, 12))
            head = tk.Frame(body, bg=CARD_ALT)
            head.pack(fill="x")
            tk.Label(head, text=f"{index}. Фильм #{item}", bg=CARD_ALT, fg=TEXT, font=("Segoe UI", 11, "bold")).pack(side="left")
            tk.Label(head, text=f"балл {float(score):.4f}", bg=ACCENT_SOFT, fg=ACCENT, font=("Segoe UI", 8, "bold"), padx=7, pady=3).pack(side="right")
            explanation = self._recommendation_explanation(model_name, user_id, item, float(score))
            explanation_label = tk.Label(body, text=explanation, bg=CARD_ALT, fg=MUTED, font=("Segoe UI", 9),
                                         wraplength=280, justify="left")
            explanation_label.pack(anchor="w", pady=(8, 4))
            self.recommendation_widgets.append((card, explanation_label))
        self._layout_recommendation_cards()

    def _build_models_page(self):
        page = self._new_page("models")
        self._page_header(page, "Сравнение моделей", "От простых baseline до коллаборативных и ансамблевых методов")

        summary = tk.Frame(page, bg=BG)
        summary.pack(fill="x", padx=28, pady=(0, 14))
        self.model_stat_labels = {}
        for idx, (key, title, value) in enumerate([
            ("count", "Моделей", "11"),
            ("families", "Подходов", "6"),
            ("best", "Лучшая по NDCG@10", "—"),
            ("users", "Пользователей в оценке", "—"),
        ]):
            card = tk.Frame(summary, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
            card.pack(side="left", fill="both", expand=True, padx=(0 if idx == 0 else 6, 0 if idx == 3 else 6))
            tk.Label(card, text=title, bg=CARD, fg=MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=14, pady=(11, 2))
            label = tk.Label(card, text=value, bg=CARD, fg=TEXT, font=("Segoe UI", 14, "bold"), wraplength=210, justify="left")
            label.pack(anchor="w", padx=14, pady=(0, 11))
            self.model_stat_labels[key] = label

        table_card = self._card(page, fill="both", expand=True, padx=28, pady=(0, 12))
        head = tk.Frame(table_card, bg=CARD)
        head.pack(fill="x", padx=16, pady=(14, 8))
        tk.Label(head, text="Результаты", bg=CARD, fg=TEXT, font=("Segoe UI", 13, "bold")).pack(side="left")
        self.metric_note = tk.StringVar(value="Метрики загружаются из последнего эксперимента")
        tk.Label(head, textvariable=self.metric_note, bg=CARD, fg=MUTED, font=("Segoe UI", 8)).pack(side="right")

        columns = ("model", "family", "suitable", "precision", "recall", "f1", "ndcg", "fit")
        self.metrics_tree = ttk.Treeview(table_card, columns=columns, show="headings", style="App.Treeview", height=11)
        headings = {
            "model": ("Модель", 160),
            "family": ("Подход", 120),
            "suitable": ("Пригодность", 85),
            "precision": ("Precision", 78),
            "recall": ("Recall", 78),
            "f1": ("F1", 72),
            "ndcg": ("NDCG", 78),
            "fit": ("Обучение, с", 88),
        }
        self.metric_heading_labels = {col: text for col, (text, _) in headings.items()}
        for col, (text, width) in headings.items():
            self.metrics_tree.heading(col, text=text, command=lambda c=col: self._sort_metrics_by(c))
            self.metrics_tree.column(col, width=width, anchor="w" if col in ("model", "family") else "center", stretch=col in ("model", "family"))
        self.metrics_tree.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.metrics_tree.bind("<<TreeviewSelect>>", self._on_metric_select)
        self._register_wheel_tree(self.metrics_tree)

        detail = self._card(page, fill="x", padx=28, pady=(0, 24))
        detail_inner = tk.Frame(detail, bg=CARD)
        detail_inner.pack(fill="x", padx=16, pady=12)
        self.model_detail_title = tk.StringVar(value="Выберите модель в таблице")
        self.model_detail_text = tk.StringVar(value="Здесь появится объяснение принципа работы и того, насколько подход подходит для рекомендаций.")
        tk.Label(detail_inner, textvariable=self.model_detail_title, bg=CARD, fg=TEXT, font=("Segoe UI", 11, "bold")).pack(anchor="w")
        tk.Label(detail_inner, textvariable=self.model_detail_text, bg=CARD, fg=MUTED, font=("Segoe UI", 9), wraplength=760, justify="left").pack(anchor="w", pady=(4, 0))

    def _sort_metrics_by(self, column):
        if column == self.sort_column:
            self.sort_reverse = not self.sort_reverse
        else:
            self.sort_column = column
            self.sort_reverse = column in ("precision", "recall", "f1", "ndcg", "fit")
        self._refresh_metrics_table()

    def _on_metric_select(self, _event=None):
        selection = self.metrics_tree.selection()
        if not selection:
            return
        values = self.metrics_tree.item(selection[0], "values")
        if not values:
            return
        name = str(values[0])
        meta = MODEL_META.get(name, {})
        self.model_detail_title.set(f"{name} — {meta.get('short', '')}")
        self.model_detail_text.set(
            f"Подход: {meta.get('family', '—')}. Пригодность для рекомендательной задачи: {meta.get('suitability', '—')}. "
            f"{meta.get('reason', '')}"
        )

    def _build_experiment_page(self):
        page = self._new_page("experiment")
        self._page_header(page, "Эксперимент", "Настройте проверку: результаты изменятся при других условиях оценки")

        scroll_area = tk.Frame(page, bg=BG)
        scroll_area.pack(fill="both", expand=True)
        canvas = tk.Canvas(scroll_area, bg=BG, highlightthickness=0)
        vertical = ttk.Scrollbar(scroll_area, orient="vertical", command=canvas.yview,
                                 style="Dark.Vertical.TScrollbar")
        self.scroll_canvases["experiment"] = canvas
        content = tk.Frame(canvas, bg=BG)
        canvas_window = canvas.create_window((0, 0), window=content, anchor="nw")
        canvas.configure(yscrollcommand=vertical.set)
        canvas.pack(side="left", fill="both", expand=True)
        vertical.pack(side="right", fill="y")
        content.bind("<Configure>", lambda _: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(canvas_window, width=event.width))

        stats = tk.Frame(content, bg=BG)
        stats.pack(fill="x", padx=28, pady=(0, 14))
        self.dataset_labels = {}
        for idx, (key, title) in enumerate([
            ("users", "Пользователи"),
            ("items", "Фильмы"),
            ("interactions", "Взаимодействия"),
            ("split", "Разбиение"),
        ]):
            card = tk.Frame(stats, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
            card.pack(side="left", fill="both", expand=True, padx=(0 if idx == 0 else 6, 0 if idx == 3 else 6))
            value = tk.Label(card, text="—", bg=CARD, fg=TEXT, font=("Segoe UI", 16, "bold"))
            value.pack(anchor="w", padx=14, pady=(10, 0))
            tk.Label(card, text=title, bg=CARD, fg=MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=14, pady=(1, 10))
            self.dataset_labels[key] = value

        train_card = self._card(content, fill="x", padx=28, pady=(0, 12))
        train_head = tk.Frame(train_card, bg=CARD)
        train_head.pack(fill="x", padx=16, pady=(14, 8))
        tk.Label(train_head, text="Автоматическое обучение", bg=CARD, fg=TEXT, font=("Segoe UI", 13, "bold")).pack(side="left")
        self.training_note = tk.StringVar(value="Запускается автоматически при открытии")
        tk.Label(train_head, textvariable=self.training_note, bg=CARD, fg=MUTED, font=("Segoe UI", 8)).pack(side="right")

        columns = ("model", "family", "status", "time")
        train_table = tk.Frame(train_card, bg=CARD)
        train_table.pack(fill="x", padx=10, pady=(0, 10))
        self.training_tree = ttk.Treeview(train_table, columns=columns, show="headings", style="App.Treeview", height=6)
        for col, text, width in [
            ("model", "Модель", 190),
            ("family", "Подход", 180),
            ("status", "Состояние", 130),
            ("time", "Время", 100),
        ]:
            self.training_tree.heading(col, text=text)
            self.training_tree.column(col, width=width, anchor="w" if col in ("model", "family") else "center", stretch=col in ("model", "family"))
        self.training_tree.pack(side="left", fill="x", expand=True)
        train_scroll = ttk.Scrollbar(train_table, orient="vertical", command=self.training_tree.yview,
                                     style="Dark.Vertical.TScrollbar")
        train_scroll.pack(side="right", fill="y")
        self.training_tree.configure(yscrollcommand=train_scroll.set)
        self._register_wheel_tree(self.training_tree)
        for name in MODEL_ORDER:
            iid = self.training_tree.insert("", "end", values=(name, MODEL_META[name]["family"], "Ожидание", "—"))
            self.training_rows[name] = iid

        bottom = self._card(content, fill="x", padx=28, pady=(0, 12))
        inner = tk.Frame(bottom, bg=CARD)
        inner.pack(fill="x", padx=16, pady=13)
        tk.Label(inner, text="Настроить контрольный эксперимент", bg=CARD, fg=TEXT,
                 font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=(0, 8))
        controls = tk.Frame(inner, bg=CARD)
        controls.pack(fill="x")
        self.eval_users = tk.StringVar(value="300")
        self.eval_negatives = tk.StringVar(value="100")
        self.eval_seed = tk.StringVar(value="")
        self.eval_controls = []
        for column, (label, var, options, width) in enumerate([
            ("Пользователей", self.eval_users, ("100", "300", "1000", "Все"), 13),
            ("Отрицательных кандидатов", self.eval_negatives, ("50", "100", "200"), 13),
        ]):
            group = tk.Frame(controls, bg=CARD)
            group.grid(row=0, column=column, sticky="w", padx=(0, 12))
            tk.Label(group, text=label, bg=CARD, fg=MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w", pady=(0, 3))
            combo = ttk.Combobox(group, state="readonly", textvariable=var, values=options, width=width)
            combo.pack(anchor="w")
            self.eval_controls.append(combo)

        seed_group = tk.Frame(controls, bg=CARD)
        seed_group.grid(row=0, column=2, sticky="w", padx=(0, 12))
        tk.Label(seed_group, text="Seed (необязательно)", bg=CARD, fg=MUTED,
                 font=("Segoe UI", 8, "bold")).pack(anchor="w", pady=(0, 3))
        seed_row = tk.Frame(seed_group, bg=CARD)
        seed_row.pack(anchor="w")
        self.eval_seed_entry = ttk.Entry(seed_row, textvariable=self.eval_seed, width=12,
                                         style="Dark.TEntry")
        self.eval_seed_entry.pack(side="left")
        self.eval_seed_button = ttk.Button(seed_row, text="Случайный", style="Secondary.TButton",
                                           command=self._generate_seed)
        self.eval_seed_button.pack(side="left", padx=(5, 0))
        self.eval_button = ttk.Button(controls, text="Запустить эксперимент", style="Primary.TButton",
                                      command=self.evaluate_async, state="disabled")
        self.eval_button.grid(row=0, column=3, sticky="s", padx=(0, 0), pady=(0, 1))
        tk.Label(inner, text="Пустой seed = новое случайное число при каждом запуске. Введённый seed повторяет случайную выборку. "
                 "Все модели в одном запуске сравниваются на одинаковых кандидатах.", bg=CARD, fg=MUTED,
                 font=("Segoe UI", 8), wraplength=760, justify="left").pack(anchor="w", pady=(9, 0))
        self.experiment_status = tk.StringVar(value="После обучения выберите параметры и запустите оценку.")
        tk.Label(inner, textvariable=self.experiment_status, bg=CARD, fg=TEXT,
                 font=("Segoe UI", 9, "bold"), wraplength=760, justify="left").pack(anchor="w", pady=(9, 0))
        self.report_status = tk.StringVar(value="Отчёты: results/metrics.csv и results/experiment_history.json")
        tk.Label(inner, textvariable=self.report_status, bg=CARD, fg=MUTED,
                 font=("Segoe UI", 8)).pack(anchor="w", pady=(3, 0))

        history_card = self._card(content, fill="x", padx=28, pady=(0, 24))
        tk.Label(history_card, text="История запусков", bg=CARD, fg=TEXT, font=("Segoe UI", 12, "bold")).pack(anchor="w", padx=16, pady=(12, 4))
        tk.Label(history_card, text="Каждый запуск сохраняется отдельно. Метрики и лучший подход доступны для сравнения.",
                 bg=CARD, fg=MUTED, font=("Segoe UI", 8)).pack(anchor="w", padx=16)
        hist_columns = ("date", "users", "negatives", "seed", "best", "ndcg", "delta")
        self.history_tree = ttk.Treeview(history_card, columns=hist_columns, show="headings", style="App.Treeview", height=4)
        for key, label, width in [
            ("date", "Дата", 170), ("users", "Пользователи", 105),
            ("negatives", "Кандидаты", 95), ("seed", "Seed", 60),
            ("best", "Лучшая модель", 155), ("ndcg", "NDCG@10", 96),
            ("delta", "Δ NDCG*", 110),
        ]:
            self.history_tree.heading(key, text=label)
            self.history_tree.column(key, width=width, anchor="w" if key in ("date", "best") else "center")
        self.history_tree.pack(fill="x", padx=10, pady=(8, 6))
        self._register_wheel_tree(self.history_tree)
        tk.Label(history_card, text="*Δ NDCG — изменение лучшего NDCG@10 относительно предыдущего запуска с тем же числом "
                 "пользователей и отрицательных кандидатов. Seed может отличаться. "
                 "Изменение отражает вариацию проверки, а не переобучение или улучшение модели.",
                 bg=CARD, fg=MUTED, font=("Segoe UI", 8),
                 wraplength=900, justify="left").pack(anchor="w", padx=16, pady=(0, 12))

    def _load_data(self):
        try:
            self.ds = load_json_splits(DATA_DIR)
            self.user_train_sets = [set(items) for items in self.ds.train]
            self.item_pop_counts = Counter(item for items in self.ds.train for item in items)
            users = [str(i) for i in range(self.ds.n_users)]
            self.user_combo["values"] = users
            self.user_id.set(users[0] if users else "")
            n_train = sum(map(len, self.ds.train))
            n_val = sum(map(len, self.ds.validation))
            n_test = sum(map(len, self.ds.test))
            total = n_train + n_val + n_test

            self.dataset_labels["users"].configure(text=fmt_int(self.ds.n_users))
            self.dataset_labels["items"].configure(text=fmt_int(self.ds.n_items))
            self.dataset_labels["interactions"].configure(text=fmt_int(total))
            self.dataset_labels["split"].configure(text="80 / 10 / 10")
            self.sidebar_status.set(f"MovieLens готов: {fmt_int(self.ds.n_users)} пользователей")
            self.global_status.set("Данные загружены")
            self._update_user_summary()
            self._update_model_summary()
        except Exception as exc:
            self.training_error = str(exc)
            self.global_status.set("Ошибка данных")
            self.sidebar_status.set("Не удалось загрузить MovieLens")
            messagebox.showerror("Ошибка загрузки данных", str(exc))

    def train_async(self):
        if self.ds is None or self.training_error or self.models:
            return
        self.training_started_at = datetime.now()
        self.global_status.set("Обучение 0 / 11")
        self.sidebar_status.set("Модели обучаются автоматически")
        self.rec_button.configure(state="disabled")
        self.eval_button.configure(state="disabled")
        self.training_note.set("Обучение выполняется в фоновом потоке")
        self.experiment_status.set("Идёт обучение 11 моделей. Интерфейс остаётся доступным.")

        completed = {"count": 0}

        def progress_callback(name, state, seconds=None):
            def update():
                if state == "training":
                    self._update_training_row(name, "Обучение...", "—")
                elif state == "done":
                    completed["count"] += 1
                    self.training_times[name] = float(seconds or 0.0)
                    self._update_training_row(name, "Готова", f"{float(seconds or 0):.2f} с")
                    self.global_status.set(f"Обучение {completed['count']} / {len(MODEL_ORDER)}")
            self.after(0, update)

        def worker():
            try:
                models = build_all_models(self.ds, progress_callback=progress_callback)
                self.after(0, lambda: self._training_finished(models))
            except Exception as exc:
                self.after(0, lambda e=exc: self._training_failed(e))

        threading.Thread(target=worker, daemon=True).start()

    def _update_training_row(self, name, status, seconds_text):
        iid = self.training_rows.get(name)
        if iid:
            self.training_tree.item(iid, values=(name, MODEL_META[name]["family"], status, seconds_text))

    def _training_finished(self, models):
        self.models = models
        self.training_finished_at = datetime.now()
        elapsed = (self.training_finished_at - self.training_started_at).total_seconds()
        self.global_status.set("11 моделей готовы")
        self.sidebar_status.set(f"11 моделей готовы • {elapsed:.1f} с")
        self.training_note.set(f"Все модели обучены за {elapsed:.1f} с")
        self.experiment_status.set(f"Обучение завершено за {elapsed:.1f} с. Можно пересчитать контрольные метрики на 300 пользователях.")
        self.rec_button.configure(state="normal")
        self.eval_button.configure(state="normal")
        self._merge_current_fit_times_into_metrics()
        self._refresh_metrics_table()
        self._save_training_report()
        self.show_recommendations()

    def _training_failed(self, exc):
        self.training_error = str(exc)
        self.global_status.set("Ошибка обучения")
        self.sidebar_status.set("Ошибка при обучении моделей")
        self.experiment_status.set(str(exc))
        messagebox.showerror("Ошибка обучения", str(exc))

    def show_recommendations(self):
        if not self.models:
            return
        try:
            user = int(self.user_id.get())
            n = int(self.top_n.get())
            name = self.model_name.get()
            model = self.models[name]
            started = time.perf_counter()
            recs = model.recommend(user, n)
            ms = (time.perf_counter() - started) * 1000
            self._render_recommendation_cards(recs)
            self.rec_info.set(f"{name} • {len(recs)} фильмов • {ms:.1f} мс • баллы не являются универсальными процентами")
            self._update_user_summary()
            self._update_model_summary()
        except Exception as exc:
            messagebox.showerror("Ошибка рекомендации", str(exc))

    def _load_saved_metrics(self):
        path = RESULTS_DIR / "metrics.csv"
        if not path.exists():
            self.metric_note.set("Метрики ещё не рассчитаны для расширенного набора моделей")
            self._refresh_metrics_table()
            return
        try:
            self.metrics = pd.read_csv(path)
            self._refresh_metrics_table()
        except Exception:
            self.metrics = None
            self.metric_note.set("Не удалось прочитать results/metrics.csv")

    def _merge_current_fit_times_into_metrics(self):
        if self.metrics is None:
            return
        if "Время обучения, с" not in self.metrics.columns:
            self.metrics["Время обучения, с"] = 0.0
        for name, seconds in self.training_times.items():
            mask = self.metrics["Модель"].astype(str) == name
            if mask.any():
                self.metrics.loc[mask, "Время обучения, с"] = seconds

    def _refresh_metrics_table(self):
        if not hasattr(self, "metrics_tree"):
            return
        previous = self.metrics_tree.selection()
        selected_name = str(self.metrics_tree.item(previous[0], "values")[0]) if previous else None
        for item in self.metrics_tree.get_children():
            self.metrics_tree.delete(item)

        lookup = {}
        if self.metrics is not None and not self.metrics.empty:
            lookup = {str(row["Модель"]): row for _, row in self.metrics.iterrows()}
        numeric_columns = {
            "precision": "Precision@10", "recall": "Recall@10",
            "f1": "F1@10", "ndcg": "NDCG@10", "fit": "Время обучения, с"
        }
        ordered = list(MODEL_ORDER)
        if self.sort_column in numeric_columns:
            metric = numeric_columns[self.sort_column]
            def numeric_value(name):
                if self.sort_column == "fit" and name in self.training_times:
                    return float(self.training_times[name])
                row = lookup.get(name)
                if row is not None and metric in row and pd.notna(row[metric]):
                    return float(row[metric])
                return float("-inf") if self.sort_reverse else float("inf")
            ordered.sort(key=numeric_value, reverse=self.sort_reverse)
        elif self.sort_column == "model":
            ordered.sort(key=str.casefold, reverse=self.sort_reverse)
        else:
            key = "family" if self.sort_column == "family" else "suitability"
            ordered.sort(key=lambda name: str(MODEL_META[name][key]).casefold(), reverse=self.sort_reverse)

        for col, label in self.metric_heading_labels.items():
            arrow = (" ▼" if self.sort_reverse else " ▲") if col == self.sort_column else ""
            self.metrics_tree.heading(col, text=label + arrow)

        for name in ordered:
            meta = MODEL_META[name]
            row = lookup.get(name)
            def val(column):
                if row is None or column not in row or pd.isna(row[column]):
                    return "—"
                return f"{float(row[column]):.4f}"
            fit_value = self.training_times.get(name)
            if fit_value is None and row is not None and "Время обучения, с" in row and pd.notna(row["Время обучения, с"]):
                fit_value = float(row["Время обучения, с"])
            fit_text = f"{fit_value:.2f}" if fit_value is not None else "—"
            iid = self.metrics_tree.insert("", "end", values=(
                name, meta["family"], meta["suitability"],
                val("Precision@10"), val("Recall@10"), val("F1@10"),
                val("NDCG@10"), fit_text,
            ))
            if name == selected_name:
                self.metrics_tree.selection_set(iid)

        self.model_stat_labels["count"].configure(text=str(len(MODEL_ORDER)))
        self.model_stat_labels["families"].configure(text=str(len({MODEL_META[n]["family"] for n in MODEL_ORDER})))
        ndcg_col = "NDCG@10"
        if lookup and ndcg_col in self.metrics.columns:
            existing = self.metrics[self.metrics["Модель"].astype(str).isin(MODEL_ORDER)].copy()
            if not existing.empty:
                best = existing.sort_values(ndcg_col, ascending=False).iloc[0]
                self.model_stat_labels["best"].configure(text=str(best["Модель"]))
                users = best.get("Пользователей в оценке", "—")
                try:
                    users = fmt_int(int(users))
                except (TypeError, ValueError):
                    pass
                self.model_stat_labels["users"].configure(text=str(users))
                self.metric_note.set("Результаты последнего рассчитанного эксперимента")
                return
        self.model_stat_labels["best"].configure(text="—")
        self.model_stat_labels["users"].configure(text="—")

    def _load_experiment_history(self):
        path = RESULTS_DIR / "experiment_history.json"
        if path.exists():
            try:
                content = json.loads(path.read_text(encoding="utf-8"))
                self.experiment_history = content if isinstance(content, list) else []
            except (OSError, ValueError):
                self.experiment_history = []
        self._refresh_experiment_history()

    def _refresh_experiment_history(self):
        if not hasattr(self, "history_tree"):
            return
        for item in self.history_tree.get_children():
            self.history_tree.delete(item)
        runs = self.experiment_history
        for index in range(len(runs) - 1, max(-1, len(runs) - 11), -1):
            run = runs[index]

            prev = next(
                (old for old in reversed(runs[:index])
                 if (old.get("users"), old.get("negatives")) ==
                 (run.get("users"), run.get("negatives"))),
                None,
            )
            value = float(run.get("best_ndcg", 0.0))
            delta = f"{value - float(prev['best_ndcg']):+.6f}" if prev else "—"
            self.history_tree.insert("", "end", values=(
                run.get("time", "—"), fmt_int(run.get("users", 0)),
                run.get("negatives", "—"), run.get("seed", "—"),
                run.get("best_model", "—"), f"{value:.6f}", delta,
            ))

    def _generate_seed(self):
        self.eval_seed.set(str(secrets.randbits(32)))

    def _set_evaluation_controls(self, enabled: bool):
        for widget in self.eval_controls:
            widget.configure(state="readonly" if enabled else "disabled")
        self.eval_seed_entry.configure(state="normal" if enabled else "disabled")
        self.eval_seed_button.configure(state="normal" if enabled else "disabled")

    def evaluate_async(self):
        if not self.models or self.ds is None or self.evaluation_in_progress:
            return
        max_users = self.ds.n_users if self.eval_users.get() == "Все" else int(self.eval_users.get())
        negatives = int(self.eval_negatives.get())
        seed_text = self.eval_seed.get().strip()
        if seed_text:
            try:
                seed = int(seed_text)
                if not 0 <= seed <= 2**32 - 1:
                    raise ValueError()
            except ValueError:
                messagebox.showerror("Неверный seed", "Введите целое число от 0 до 4294967295 или оставьте поле пустым для случайного seed.")
                self.eval_seed_entry.focus_set()
                return
        else:
            seed = secrets.randbits(32)
        self.evaluation_in_progress = True
        self.eval_button.configure(state="disabled")
        self._set_evaluation_controls(False)
        self.global_status.set("Оценка 0 / 11")
        self.experiment_status.set(
            f"Оцениваются {fmt_int(min(max_users, self.ds.n_users))} пользователей, "
            f"{negatives} отрицательных кандидатов, seed={seed}."
        )
        self.metric_note.set("Идёт расчёт нового эксперимента...")

        def progress(name, index, total):
            self.after(0, lambda: (
                self.global_status.set(f"Оценка {index} / {total}"),
                self.experiment_status.set(f"Проверена модель {name} ({index}/{total}). Результаты будут доступны после завершения."),
            ))

        def worker():
            try:
                metrics = evaluate_models(
                    self.models, self.ds, k=10, max_users=max_users,
                    negatives_per_user=negatives, random_state=seed,
                    progress_callback=progress,
                )
                self.after(0, lambda: self._evaluation_finished(metrics, negatives, seed))
            except Exception as exc:
                self.after(0, lambda e=exc: self._evaluation_failed(e))

        threading.Thread(target=worker, daemon=True).start()

    def _evaluation_finished(self, metrics, negatives, seed):
        self.metrics = metrics
        self._merge_current_fit_times_into_metrics()
        save_metrics(self.metrics, RESULTS_DIR)
        self._refresh_metrics_table()
        self._save_training_report()
        now = datetime.now()
        time_key = now.strftime("%Y%m%d_%H%M%S_%f")
        run_dir = RESULTS_DIR / "runs"
        run_dir.mkdir(parents=True, exist_ok=True)
        snapshot_file = run_dir / f"metrics_{time_key}.csv"
        self.metrics.to_csv(snapshot_file, index=False, encoding="utf-8-sig")
        best = self.metrics.sort_values("NDCG@10", ascending=False).iloc[0]
        record = {
            "time": now.strftime("%d.%m.%Y %H:%M:%S"),
            "users": int(best["Пользователей в оценке"]),
            "negatives": int(negatives), "seed": int(seed),
            "best_model": str(best["Модель"]), "best_ndcg": float(best["NDCG@10"]),
            "snapshot": str(snapshot_file.relative_to(APP)).replace("\\", "/"),
        }
        self.experiment_history.append(record)
        (RESULTS_DIR / "experiment_history.json").write_text(
            json.dumps(self.experiment_history, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self._refresh_experiment_history()
        self.global_status.set("Эксперимент завершён")
        self.experiment_status.set(
            f"Готово: {fmt_int(record['users'])} пользователей, {negatives} кандидатов, seed={seed}. "
            f"Лучшая — {record['best_model']} (NDCG@10 = {record['best_ndcg']:.4f}). "
            "Результаты обновлены в разделе «Сравнение моделей»."
        )
        self.metric_note.set(f"Оценка: {fmt_int(record['users'])} пользователей • {negatives} отрицательных кандидатов • seed {seed}")
        self.report_status.set(f"Последний запуск: {record['snapshot']} • история: results/experiment_history.json")
        self.evaluation_in_progress = False
        self.eval_button.configure(state="normal")
        self._set_evaluation_controls(True)

    def _evaluation_failed(self, exc):
        self.global_status.set("Ошибка расчёта")
        self.experiment_status.set(str(exc))
        self.evaluation_in_progress = False
        self.eval_button.configure(state="normal")
        self._set_evaluation_controls(True)
        messagebox.showerror("Ошибка расчёта метрик", str(exc))

    def _save_training_report(self):
        if self.ds is None:
            return
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        report = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "dataset": {
                "name": self.ds.source_name,
                "users": self.ds.n_users,
                "items": self.ds.n_items,
                "interactions": self.ds.total_interactions,
                "train": sum(map(len, self.ds.train)),
                "validation": sum(map(len, self.ds.validation)),
                "test": sum(map(len, self.ds.test)),
            },
            "training": {},
            "metrics": [],
            "best_model": None,
        }
        for name in MODEL_ORDER:
            report["training"][name] = {
                "family": MODEL_META[name]["family"],
                "suitability": MODEL_META[name]["suitability"],
                "fit_seconds": self.training_times.get(name),
                "status": "ready" if name in self.models else "waiting",
            }
        if self.metrics is not None and not self.metrics.empty:
            report["metrics"] = self.metrics.to_dict(orient="records")
            if "NDCG@10" in self.metrics.columns:
                best = self.metrics.sort_values("NDCG@10", ascending=False).iloc[0]
                report["best_model"] = str(best["Модель"])
        path = RESULTS_DIR / "training_report.json"
        with open(path, "w", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2)
        self.report_status.set("Отчёт: results/training_report.json")


if __name__ == "__main__":
    App().mainloop()
