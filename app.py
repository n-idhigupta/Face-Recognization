"""
app.py — Main Tkinter GUI for Face Recognition Attendance System
Run: python app.py
"""

import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
import threading
import cv2
from PIL import Image, ImageTk
import os
from datetime import datetime

import database as db
import trainer


# ── Colour palette ─────────────────────────────────────────────────────────────
BG        = "#1e1e2e"
CARD      = "#2a2a3e"
ACCENT    = "#7c3aed"
ACCENT2   = "#06b6d4"
SUCCESS   = "#10b981"
WARNING   = "#f59e0b"
DANGER    = "#ef4444"
TEXT      = "#e2e8f0"
SUBTEXT   = "#94a3b8"
FONT      = ("Segoe UI", 10)
FONT_BOLD = ("Segoe UI", 10, "bold")
FONT_LG   = ("Segoe UI", 13, "bold")
FONT_XL   = ("Segoe UI", 18, "bold")


class FaceRecognitionApp(tk.Tk):
    def __init__(self):
        super().__init__()
        db.init_db()

        self.title("Face Recognition Attendance System")
        self.geometry("1100x700")
        self.configure(bg=BG)
        self.resizable(True, True)

        self._camera_running = False
        self._cap = None
        self._recognizer = None
        self._label_map = None
        self._face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

        self._build_ui()
        self._load_model_silent()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ── UI construction ────────────────────────────────────────────────────────

    def _build_ui(self):
        # ── Sidebar ──
        sidebar = tk.Frame(self, bg=CARD, width=200)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        tk.Label(sidebar, text="🎭", font=("Segoe UI", 32), bg=CARD, fg=ACCENT).pack(pady=(30, 4))
        tk.Label(sidebar, text="FaceAttend", font=FONT_XL, bg=CARD, fg=TEXT).pack()
        tk.Label(sidebar, text="Attendance System", font=FONT, bg=CARD, fg=SUBTEXT).pack(pady=(0, 30))

        self._nav_buttons = {}
        nav_items = [
            ("📷  Live Recognition", "recognize"),
            ("➕  Register Person",  "register"),
            ("📋  Attendance Log",   "attendance"),
            ("👥  Manage People",    "people"),
        ]
        for label, key in nav_items:
            btn = tk.Button(
                sidebar, text=label, font=FONT_BOLD,
                bg=CARD, fg=TEXT, bd=0, padx=16, pady=12,
                activebackground=ACCENT, activeforeground="white",
                cursor="hand2", anchor="w",
                command=lambda k=key: self._switch_tab(k),
            )
            btn.pack(fill="x", padx=8, pady=2)
            self._nav_buttons[key] = btn

        # Status at bottom of sidebar
        self._status_var = tk.StringVar(value="Model: Not loaded")
        tk.Label(sidebar, textvariable=self._status_var, font=("Segoe UI", 8),
                 bg=CARD, fg=SUBTEXT, wraplength=180).pack(side="bottom", pady=16, padx=8)

        # ── Main content ──
        self._main = tk.Frame(self, bg=BG)
        self._main.pack(side="right", fill="both", expand=True)

        self._frames: dict[str, tk.Frame] = {}
        self._frames["recognize"]  = self._build_recognize_tab()
        self._frames["register"]   = self._build_register_tab()
        self._frames["attendance"] = self._build_attendance_tab()
        self._frames["people"]     = self._build_people_tab()

        self._switch_tab("recognize")

    def _switch_tab(self, key: str):
        # Stop camera if leaving recognize tab
        if key != "recognize" and self._camera_running:
            self._stop_camera()

        for k, f in self._frames.items():
            f.pack_forget()
        self._frames[key].pack(fill="both", expand=True)

        for k, btn in self._nav_buttons.items():
            btn.configure(bg=ACCENT if k == key else CARD)

        if key == "attendance":
            self._refresh_attendance()
        if key == "people":
            self._refresh_people()

    # ── Tab: Live Recognition ──────────────────────────────────────────────────

    def _build_recognize_tab(self) -> tk.Frame:
        frame = tk.Frame(self._main, bg=BG)

        tk.Label(frame, text="📷  Live Face Recognition",
                 font=FONT_XL, bg=BG, fg=TEXT).pack(pady=(24, 4), padx=24, anchor="w")
        tk.Label(frame, text="Start the camera to detect and mark attendance automatically.",
                 font=FONT, bg=BG, fg=SUBTEXT).pack(padx=24, anchor="w")

        content = tk.Frame(frame, bg=BG)
        content.pack(fill="both", expand=True, padx=24, pady=12)

        # Camera feed
        cam_card = tk.Frame(content, bg=CARD, bd=0)
        cam_card.pack(side="left", fill="both", expand=True, padx=(0, 12))

        self._cam_label = tk.Label(cam_card, bg="#000", text="Camera Off",
                                   fg=SUBTEXT, font=FONT_LG)
        self._cam_label.pack(fill="both", expand=True, padx=2, pady=2)

        btn_row = tk.Frame(cam_card, bg=CARD)
        btn_row.pack(fill="x", padx=8, pady=8)

        self._cam_btn = tk.Button(
            btn_row, text="▶  Start Camera", font=FONT_BOLD,
            bg=SUCCESS, fg="white", bd=0, padx=20, pady=8,
            cursor="hand2", command=self._toggle_camera,
        )
        self._cam_btn.pack(side="left", padx=4)

        # Right panel — recent detections
        right = tk.Frame(content, bg=BG, width=280)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        tk.Label(right, text="Recent Detections", font=FONT_BOLD, bg=BG, fg=TEXT).pack(anchor="w")

        log_frame = tk.Frame(right, bg=CARD)
        log_frame.pack(fill="both", expand=True, pady=8)

        self._detect_log = tk.Text(
            log_frame, bg=CARD, fg=TEXT, font=("Consolas", 9),
            bd=0, state="disabled", wrap="word",
        )
        self._detect_log.pack(fill="both", expand=True, padx=8, pady=8)

        # Confidence threshold
        thresh_row = tk.Frame(right, bg=BG)
        thresh_row.pack(fill="x")
        tk.Label(thresh_row, text="Confidence threshold:", font=FONT, bg=BG, fg=SUBTEXT).pack(anchor="w")
        self._threshold = tk.IntVar(value=70)
        tk.Scale(thresh_row, from_=30, to=120, orient="horizontal",
                 variable=self._threshold, bg=BG, fg=TEXT,
                 troughcolor=CARD, highlightthickness=0).pack(fill="x")
        tk.Label(thresh_row, text="Lower = stricter matching", font=("Segoe UI", 8),
                 bg=BG, fg=SUBTEXT).pack(anchor="w")

        return frame

    def _toggle_camera(self):
        if self._camera_running:
            self._stop_camera()
        else:
            self._start_camera()

    def _start_camera(self):
        if self._recognizer is None:
            messagebox.showwarning("No Model", "No trained model found.\nPlease register people first.")
            return

        self._cap = cv2.VideoCapture(0)
        if not self._cap.isOpened():
            messagebox.showerror("Error", "Cannot open webcam.")
            return

        self._camera_running = True
        self._cam_btn.configure(text="⏹  Stop Camera", bg=DANGER)
        self._update_camera_frame()

    def _stop_camera(self):
        self._camera_running = False
        if self._cap:
            self._cap.release()
            self._cap = None
        self._cam_btn.configure(text="▶  Start Camera", bg=SUCCESS)
        self._cam_label.configure(image="", text="Camera Off")

    def _update_camera_frame(self):
        if not self._camera_running:
            return

        ret, frame = self._cap.read()
        if not ret:
            self._stop_camera()
            return

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self._face_cascade.detectMultiScale(
            gray, scaleFactor=1.3, minNeighbors=5, minSize=(80, 80)
        )

        threshold = self._threshold.get()

        for (x, y, w, h) in faces:
            face_roi = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
            label_int, confidence = self._recognizer.predict(face_roi)

            if confidence < threshold:
                person_id = self._label_map.get(label_int)
                person = db.get_person_by_id(person_id) if person_id else None
                if person:
                    name = person["name"]
                    roll = person["roll_number"]
                    marked = db.mark_attendance(person_id, name, roll)
                    color = (34, 197, 94)       # green
                    status_label = "MARKED" if marked else "PRESENT"
                    status_color = (34, 197, 94) if marked else (59, 130, 246)
                    if marked:
                        self._log_detection(f"✅ {name}  |  UID: {roll} — attendance marked")
                    else:
                        self._log_detection(f"🔁 {name}  |  UID: {roll} — already marked today")
                else:
                    name, roll, color = "Unknown", "", (0, 165, 255)
                    status_label, status_color = "UNKNOWN", (0, 165, 255)
            else:
                name, roll, color = "Unknown", "", (0, 0, 220)
                status_label, status_color = "UNRECOGNIZED", (0, 0, 220)

            # ── Draw face rectangle ──
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            font      = cv2.FONT_HERSHEY_SIMPLEX
            label_name = name
            label_uid  = f"UID: {roll}" if roll else "UID: N/A"

            (name_w, name_h), _ = cv2.getTextSize(label_name, font, 0.6, 2)
            (uid_w,  uid_h),  _ = cv2.getTextSize(label_uid,  font, 0.5, 1)

            # Background box below face
            box_w  = max(name_w, uid_w) + 16
            box_x1, box_y1 = x, y + h
            box_x2, box_y2 = x + box_w, y + h + name_h + uid_h + 18

            cv2.rectangle(frame, (box_x1, box_y1), (box_x2, box_y2), color, -1)

            # Name (bold, white)
            cv2.putText(frame, label_name,
                        (x + 6, y + h + name_h + 4),
                        font, 0.6, (255, 255, 255), 2)

            # UID (smaller, below name)
            cv2.putText(frame, label_uid,
                        (x + 6, y + h + name_h + uid_h + 12),
                        font, 0.5, (220, 220, 220), 1)

        # Convert to tkinter image
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        img.thumbnail((640, 480))
        photo = ImageTk.PhotoImage(img)
        self._cam_label.configure(image=photo, text="")
        self._cam_label.image = photo

        self.after(30, self._update_camera_frame)

    def _log_detection(self, msg: str):
        ts = datetime.now().strftime("%H:%M:%S")
        self._detect_log.configure(state="normal")
        self._detect_log.insert("1.0", f"[{ts}] {msg}\n")
        self._detect_log.configure(state="disabled")

    # ── Tab: Register Person ───────────────────────────────────────────────────

    def _build_register_tab(self) -> tk.Frame:
        frame = tk.Frame(self._main, bg=BG)

        tk.Label(frame, text="➕  Register New Person",
                 font=FONT_XL, bg=BG, fg=TEXT).pack(pady=(24, 4), padx=24, anchor="w")
        tk.Label(frame, text="Fill in details, then capture face samples to train the model.",
                 font=FONT, bg=BG, fg=SUBTEXT).pack(padx=24, anchor="w")

        card = tk.Frame(frame, bg=CARD)
        card.pack(padx=24, pady=20, fill="x")

        def lbl(text): return tk.Label(card, text=text, font=FONT_BOLD, bg=CARD, fg=TEXT)
        def ent(): e = tk.Entry(card, font=FONT, bg=BG, fg=TEXT, insertbackground=TEXT,
                                relief="flat", bd=6); return e

        lbl("Full Name").grid(row=0, column=0, sticky="w", padx=16, pady=(16, 4))
        self._reg_name = ent()
        self._reg_name.grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 12))

        lbl("Roll Number").grid(row=0, column=1, sticky="w", padx=16, pady=(16, 4))
        self._reg_roll = ent()
        self._reg_roll.grid(row=1, column=1, sticky="ew", padx=16, pady=(0, 12))

        card.columnconfigure(0, weight=1)
        card.columnconfigure(1, weight=1)

        # Progress area
        prog_frame = tk.Frame(frame, bg=BG)
        prog_frame.pack(padx=24, fill="x")

        self._reg_progress = ttk.Progressbar(prog_frame, maximum=50, mode="determinate")
        self._reg_progress.pack(fill="x", pady=(0, 6))

        self._reg_status = tk.StringVar(value="")
        tk.Label(prog_frame, textvariable=self._reg_status, font=FONT,
                 bg=BG, fg=SUBTEXT).pack(anchor="w")

        # Camera preview during capture
        self._reg_cam_label = tk.Label(frame, bg="#000", width=60, height=15)
        self._reg_cam_label.pack(padx=24, pady=12, fill="x")

        btn_row = tk.Frame(frame, bg=BG)
        btn_row.pack(padx=24, anchor="w")

        self._reg_btn = tk.Button(
            btn_row, text="📸  Capture Face Samples", font=FONT_BOLD,
            bg=ACCENT, fg="white", bd=0, padx=20, pady=10,
            cursor="hand2", command=self._start_registration,
        )
        self._reg_btn.pack(side="left", padx=(0, 12))

        return frame

    def _start_registration(self):
        name = self._reg_name.get().strip()
        roll = self._reg_roll.get().strip()

        if not name or not roll:
            messagebox.showwarning("Missing Info", "Please enter both name and roll number.")
            return

        self._reg_btn.configure(state="disabled")
        self._reg_progress["value"] = 0
        self._reg_status.set("Opening camera…")

        def run():
            try:
                person_id = db.add_person(name, roll)
            except Exception as e:
                self.after(0, lambda: messagebox.showerror("DB Error", str(e)))
                self.after(0, lambda: self._reg_btn.configure(state="normal"))
                return

            def on_progress(count, frame):
                # Update progress bar and preview
                self.after(0, lambda c=count: self._reg_progress.configure(value=c))
                self.after(0, lambda c=count: self._reg_status.set(f"Captured {c}/50 samples…"))
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb)
                img.thumbnail((620, 200))
                photo = ImageTk.PhotoImage(img)
                self.after(0, lambda p=photo: self._update_reg_preview(p))

            try:
                captured = trainer.capture_samples(person_id, on_progress)
            except RuntimeError as e:
                self.after(0, lambda: messagebox.showerror("Camera Error", str(e)))
                db.delete_person(person_id)
                self.after(0, lambda: self._reg_btn.configure(state="normal"))
                return

            # Train
            self.after(0, lambda: self._reg_status.set("Training model…"))
            count = trainer.train_model()
            self._load_model_silent()
            self.after(0, lambda: self._reg_status.set(
                f"✅ Done! {captured} samples captured. Model trained on {count} person(s)."))
            self.after(0, lambda: self._reg_btn.configure(state="normal"))
            self.after(0, lambda: self._reg_name.delete(0, "end"))
            self.after(0, lambda: self._reg_roll.delete(0, "end"))
            self.after(0, lambda: messagebox.showinfo("Success",
                f"{name} registered successfully!\nModel retrained."))

        threading.Thread(target=run, daemon=True).start()

    def _update_reg_preview(self, photo):
        self._reg_cam_label.configure(image=photo)
        self._reg_cam_label.image = photo

    # ── Tab: Attendance Log ────────────────────────────────────────────────────

    def _build_attendance_tab(self) -> tk.Frame:
        frame = tk.Frame(self._main, bg=BG)

        header = tk.Frame(frame, bg=BG)
        header.pack(fill="x", padx=24, pady=(24, 4))

        tk.Label(header, text="📋  Attendance Log", font=FONT_XL, bg=BG, fg=TEXT).pack(side="left")

        right_hdr = tk.Frame(header, bg=BG)
        right_hdr.pack(side="right")

        self._att_date_var = tk.StringVar(value=datetime.now().strftime("%Y-%m-%d"))
        tk.Entry(right_hdr, textvariable=self._att_date_var, font=FONT,
                 bg=CARD, fg=TEXT, bd=0, width=12).pack(side="left", padx=4)
        tk.Button(right_hdr, text="Filter", font=FONT, bg=ACCENT, fg="white", bd=0,
                  padx=8, pady=4, cursor="hand2",
                  command=self._refresh_attendance).pack(side="left", padx=4)
        tk.Button(right_hdr, text="All Records", font=FONT, bg=CARD, fg=TEXT, bd=0,
                  padx=8, pady=4, cursor="hand2",
                  command=self._show_all_attendance).pack(side="left", padx=4)

        cols = ("Name", "UID (Roll No.)", "Status", "Date", "Time")
        self._att_tree = ttk.Treeview(frame, columns=cols, show="headings", height=20)
        col_widths = {"Name": 200, "UID (Roll No.)": 150, "Status": 100, "Date": 120, "Time": 100}
        for col in cols:
            self._att_tree.heading(col, text=col)
            self._att_tree.column(col, width=col_widths[col], anchor="center")

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Treeview", background=CARD, foreground=TEXT,
                        fieldbackground=CARD, rowheight=28)
        style.configure("Treeview.Heading", background=ACCENT, foreground="white",
                        font=FONT_BOLD)

        sb = ttk.Scrollbar(frame, orient="vertical", command=self._att_tree.yview)
        self._att_tree.configure(yscroll=sb.set)
        self._att_tree.pack(side="left", fill="both", expand=True, padx=(24, 0), pady=12)
        sb.pack(side="right", fill="y", pady=12, padx=(0, 24))

        self._att_count_var = tk.StringVar(value="")
        tk.Label(frame, textvariable=self._att_count_var, font=FONT,
                 bg=BG, fg=SUBTEXT).pack(anchor="w", padx=24, pady=(0, 8))

        return frame

    def _refresh_attendance(self):
        date = self._att_date_var.get().strip()
        records = db.get_attendance(date if date else None)
        self._populate_att_tree(records)

    def _show_all_attendance(self):
        records = db.get_all_attendance()
        self._populate_att_tree(records)

    def _populate_att_tree(self, records):
        self._att_tree.delete(*self._att_tree.get_children())
        for r in records:
            ts = r["timestamp"]
            time_str = ts[11:19] if len(ts) >= 19 else ts
            status = r.get("status", "Present")
            row_id = self._att_tree.insert("", "end", values=(
                r["name"], r["roll_number"], status, r["date"], time_str
            ))
            # Color-code status
            if status == "Present":
                self._att_tree.tag_configure("present", foreground="#10b981")
                self._att_tree.item(row_id, tags=("present",))
        self._att_count_var.set(f"Total records: {len(records)}")

    # ── Tab: Manage People ─────────────────────────────────────────────────────

    def _build_people_tab(self) -> tk.Frame:
        frame = tk.Frame(self._main, bg=BG)

        header = tk.Frame(frame, bg=BG)
        header.pack(fill="x", padx=24, pady=(24, 4))
        tk.Label(header, text="👥  Registered People", font=FONT_XL, bg=BG, fg=TEXT).pack(side="left")
        tk.Button(header, text="🔄 Refresh", font=FONT, bg=CARD, fg=TEXT, bd=0,
                  padx=8, pady=4, cursor="hand2",
                  command=self._refresh_people).pack(side="right")
        tk.Button(header, text="🗑  Delete Selected", font=FONT, bg=DANGER, fg="white", bd=0,
                  padx=8, pady=4, cursor="hand2",
                  command=self._delete_person).pack(side="right", padx=8)

        cols = ("ID", "Name", "Roll Number", "Registered On")
        self._ppl_tree = ttk.Treeview(frame, columns=cols, show="headings", height=22)
        self._ppl_tree.column("ID", width=50)
        self._ppl_tree.column("Name", width=220)
        self._ppl_tree.column("Roll Number", width=160)
        self._ppl_tree.column("Registered On", width=200)
        for col in cols:
            self._ppl_tree.heading(col, text=col)

        sb = ttk.Scrollbar(frame, orient="vertical", command=self._ppl_tree.yview)
        self._ppl_tree.configure(yscroll=sb.set)
        self._ppl_tree.pack(side="left", fill="both", expand=True, padx=(24, 0), pady=12)
        sb.pack(side="right", fill="y", pady=12, padx=(0, 24))

        return frame

    def _refresh_people(self):
        self._ppl_tree.delete(*self._ppl_tree.get_children())
        for p in db.get_all_persons():
            created = p["created_at"][:19].replace("T", " ")
            self._ppl_tree.insert("", "end",
                values=(p["id"], p["name"], p["roll_number"], created))

    def _delete_person(self):
        sel = self._ppl_tree.selection()
        if not sel:
            messagebox.showinfo("Select", "Please select a person to delete.")
            return
        item = self._ppl_tree.item(sel[0])["values"]
        person_id, name = item[0], item[1]
        if messagebox.askyesno("Confirm", f"Delete {name} and all their attendance records?"):
            db.delete_person(person_id)
            # Remove face samples
            import shutil
            sample_dir = os.path.join(os.path.dirname(__file__), "face_samples", str(person_id))
            if os.path.exists(sample_dir):
                shutil.rmtree(sample_dir)
            # Retrain
            trainer.train_model()
            self._load_model_silent()
            self._refresh_people()
            messagebox.showinfo("Deleted", f"{name} has been removed.")

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _load_model_silent(self):
        self._recognizer, self._label_map = trainer.load_model()
        if self._recognizer:
            n = len(self._label_map)
            self._status_var.set(f"✅ Model loaded\n{n} person(s) trained")
        else:
            self._status_var.set("⚠ No model found\nRegister people first")

    def _on_close(self):
        self._stop_camera()
        self.destroy()


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = FaceRecognitionApp()
    app.mainloop()