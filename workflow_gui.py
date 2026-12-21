"""Desktop workflow for outdoor pavement crack inspection."""
from datetime import datetime
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Event, Thread
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

from distress_analysis.review_editor import ReviewEditor
from panorama_crop.crop_editor import CropEditor
from panorama_crop.road_crop import PANORAMAS, PANORAMA_PROJECT, read_cropped_panorama

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "workflow_results"


def stamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


class Workflow:
    def __init__(self, root):
        self.root = root
        root.title("校园路面病害检测")
        root.geometry("960x645")
        root.minsize(840, 600)
        root.option_add("*Font", ("Microsoft YaHei UI", 10))
        self.crop = self.prediction = self.review = self.report = None
        self.session = tk.StringVar()
        self.status = tk.StringVar(value="选择室外全景开始，也可以打开之前导出的裁剪目录。")
        self.crop_text, self.pred_text, self.review_text = (tk.StringVar() for _ in range(3))
        self.busy, self.events = False, Queue()
        self.cancel_event = None
        self.buttons = []
        self.tools_menu = tk.Menu(root, tearoff=False)
        self.tools_menu.add_command(label="训练室外分割模型（GPU）…", command=self.train)
        menu = tk.Menu(root)
        menu.add_cascade(label="训练", menu=self.tools_menu)
        operations = tk.Menu(menu, tearoff=False)
        operations.add_command(label="批量检测裁剪目录（V4 GPU）…", command=self.batch)
        operations.add_command(label="批量检测裁剪目录（V4 精细筛选）…", command=lambda: self.batch(precise=True))
        menu.add_cascade(label="批量处理", menu=operations)
        self.operations = operations
        root.config(menu=menu)
        outer = ttk.Frame(root, padding=(20,14))
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="室外路面病害检测", font=("Microsoft YaHei UI", 18, "bold")).pack(anchor="w")
        source = ttk.LabelFrame(outer, text="全景来源", padding=8)
        source.pack(fill="x", pady=(10,5))
        self.selector = ttk.Combobox(source, state="readonly", width=26, textvariable=self.session)
        self.selector.pack(side="left", padx=4)
        self.selector.bind("<<ComboboxSelected>>", lambda e: self.reset())
        self.button(source, "转换室外录制…", self.convert,
                    lambda: PANORAMA_PROJECT and (PANORAMA_PROJECT/"panorama.py").is_file())
        self.button(source, "打开已有裁剪…", self.open_crop)
        crop = self.section(outer, "裁剪可用路面", self.crop_text)
        self.button(crop, "手工裁剪…", self.manual, lambda: bool(self.session.get()))
        self.button(crop, "自动裁剪", self.auto, lambda: bool(self.session.get()))
        pred = self.section(outer, "分块推理与回拼", self.pred_text)
        self.button(pred, "兼顾版（GPU）", self.infer, lambda: self.crop)
        self.button(pred, "V4 工程候选（GPU）", lambda: self.infer("v4"), lambda: self.crop)
        self.button(pred, "V4 精细筛选（GPU）", lambda: self.infer("v4_precise"), lambda: self.crop)
        self.button(pred, "分支补检 V3（GPU）", lambda: self.infer("v3"), lambda: self.crop)
        self.button(pred, "查看回拼图", lambda: os.startfile(self.prediction/"review.png"), lambda: self.prediction)
        review = self.section(outer, "复核、像素量测与裂缝分型", self.review_text)
        self.button(review, "复核候选…", self.edit_candidate, lambda: self.prediction)
        self.button(review, "载入已审掩膜…", self.import_review, lambda: self.crop)
        self.button(review, "继续编辑已审掩膜", self.edit_review, lambda: self.review)
        self.button(review, "量测与分型", self.measure, lambda: self.review)
        self.button(review, "查看逐条结果", self.show_report, lambda: self.report)
        self.export_text = tk.StringVar(value="HTML、Excel、CSV、JSON 与原尺度掩膜")
        export = self.section(outer, "报告与尺度换算", self.export_text)
        self.button(export, "打开已有报告", self.open_export, self.latest_export)
        self.button(export, "导出像素报告", self.export_report, lambda: self.report)
        self.button(export, "两点标定并导出", self.calibrate, lambda: self.report)
        ttk.Label(outer, text="分型初稿按已审掩膜判断形态。复核时画出道路中心线，可同时判断裂缝方向。").pack(anchor="w", pady=(8,2))
        process = ttk.Frame(outer)
        process.pack(fill="x", pady=(7,3))
        self.progress = ttk.Progressbar(process, mode="indeterminate")
        self.progress.pack(side="left", fill="x", expand=True)
        self.stop = ttk.Button(process, text="取消", command=self.cancel)
        self.stop.pack(side="right", padx=(7,0))
        ttk.Label(outer, textvariable=self.status, wraplength=800).pack(anchor="w")
        self.refresh_sessions()
        self.update()
        root.protocol("WM_DELETE_WINDOW", self.close)

    def section(self, outer, title, variable):
        box = ttk.LabelFrame(outer, text=title, padding=6)
        box.pack(fill="x", pady=4)
        ttk.Label(box, textvariable=variable, wraplength=780).pack(anchor="w", padx=4)
        row = ttk.Frame(box)
        row.pack(fill="x", pady=3)
        return row

    def button(self, parent, label, action, enabled=lambda: True):
        b = ttk.Button(parent, text=label, command=action)
        b.pack(side="left", padx=4)
        self.buttons.append((b, enabled))

    def refresh_sessions(self, chosen=None):
        sessions = sorted(p.name for p in PANORAMAS.glob("*") if (p/"metadata.json").is_file()
                          and (p/"panorama.png").is_file())
        self.selector["values"] = sessions
        self.session.set(chosen or (sessions[0] if sessions else ""))

    def reset(self):
        self.crop = self.prediction = self.review = self.report = None
        self.status.set("请选择手工或自动裁剪。")
        self.update()

    def update(self):
        self.selector.configure(state="disabled" if self.busy else "readonly")
        for button, enabled in self.buttons:
            button.configure(state="normal" if not self.busy and enabled() else "disabled")
        self.tools_menu.entryconfigure(0, state="disabled" if self.busy else "normal")
        for i in (0,1):
            self.operations.entryconfigure(i, state="disabled" if self.busy else "normal")
        self.stop.configure(state="normal" if self.cancel_event and not self.cancel_event.is_set() else "disabled")
        self.crop_text.set(self.crop.name if self.crop else "保留原尺度，可沿弯道路缘画多边形。")
        if self.prediction:
            info = json.loads((self.prediction/"run.json").read_text(encoding="utf8"))
            label = info.get("profile",{}).get("name","已载入")
            if info.get("trial"):
                version = "V2" if info["trial"]["name"]=="cover_filament_v2" else "V1"
                label = f"试验版 {version} · 黄色为细缝补入，蓝色为井盖旁补入"
                if info["trial"]["name"]=="branch_v3":
                    label = "试验版 V3 · 橙色为分支补检，蓝色为井盖旁补入"
                elif info["trial"]["name"]=="engineering_v4":
                    label = "V4 工程候选 · 绿色为候选，橙色为分支或细化新增"
                elif info["trial"]["name"]=="engineering_v4_precise":
                    label = "V4 精细筛选 · 绿色为候选，橙色为保留的补检"
            self.pred_text.set(f"{label} · {self.prediction.name}")
        else:
            self.pred_text.set("兼顾版 · CUDA:0 · 在裁剪图上推理")
        self.review_text.set(self.report.name if self.report else
                             (self.review.name if self.review else "在原图上复核候选，或载入同一裁剪坐标的二值掩膜。"))

    def close(self):
        if self.busy:
            messagebox.showinfo("任务运行中", "本次任务完成后可关闭工作台。", parent=self.root)
        else:
            self.root.destroy()

    def cancel(self):
        if self.cancel_event:
            self.cancel_event.set()
            self.stop.configure(state="disabled")
            self.status.set("正在取消任务…")

    def run(self, title, args, done, cwd=ROOT, cancellable=False):
        if self.busy:
            return
        logs = RESULTS/"logs"
        logs.mkdir(parents=True, exist_ok=True)
        log = logs/(stamp()+".log")
        self.busy = True
        cancellation = Event() if cancellable else None
        self.cancel_event = cancellation
        self.status.set(title+"…")
        self.update()
        self.progress.start(15)
        def worker():
            try:
                with log.open("wb") as out:
                    command = [sys.executable, *map(str,args)]
                    with subprocess.Popen(command, cwd=cwd, stdout=out, stderr=subprocess.STDOUT,
                                          env={**os.environ, "PYTHONIOENCODING":"utf-8"},
                                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as process:
                        if cancellation is not None:
                            while process.poll() is None:
                                if cancellation.wait(.2) and process.poll() is None:
                                    process.terminate()
                                    process.wait()
                                    self.events.put((True, None))
                                    return
                        code = process.wait()
                        if code:
                            raise subprocess.CalledProcessError(code, command)
                self.events.put((False, None))
            except (OSError, subprocess.SubprocessError) as error:
                self.events.put((False, str(error)))
        def poll():
            try:
                cancelled, problem = self.events.get_nowait()
            except Empty:
                self.root.after(150, poll)
                return
            self.busy = False
            self.cancel_event = None
            self.progress.stop()
            try:
                if cancelled:
                    self.status.set(f"{title}已取消。已完成的结果可继续打开。")
                elif problem:
                    tail = log.read_text(encoding="utf8", errors="replace")[-1200:]
                    raise RuntimeError(f"{tail}\n日志 {log}")
                else:
                    self.status.set(title+"完成")
                    done()
            except (ValueError, OSError, RuntimeError, KeyError) as error:
                self.status.set(title+"失败")
                messagebox.showerror("任务失败", str(error), parent=self.root)
            self.update()
        Thread(target=worker, daemon=True).start()
        self.root.after(150, poll)

    def convert(self):
        path = filedialog.askdirectory(title="选择一段室外道路录制", initialdir=PANORAMAS.parent/"toBeConverted")
        if not path:
            return
        folder = Path(path)
        if folder.name=="checkerboard" or not (folder/"movie.mp4").is_file():
            messagebox.showerror("无法转换", "请选择含 movie.mp4 的室外道路录制。")
            return
        if (PANORAMAS/folder.name).exists():
            messagebox.showinfo("已有会话", "该录制已有输出，请从全景列表选取。")
            return
        def finished():
            if not (PANORAMAS/folder.name/"panorama.png").is_file():
                raise RuntimeError("未生成全景图，请检查录制和转换日志。")
            self.refresh_sessions(folder.name)
            self.reset()
        self.run("转换全景", ["panorama.py", "--input", folder.parent, "--session", folder.name],
                 finished, PANORAMA_PROJECT)

    def manual(self):
        RESULTS.mkdir(exist_ok=True)
        win = tk.Toplevel(self.root)
        def finished(folder):
            self.adopt(folder)
            win.destroy()
        editor = CropEditor(win, self.session.get(), finished, RESULTS)
        win.grab_set()
        win.protocol("WM_DELETE_WINDOW", lambda: None if editor.busy else win.destroy())

    def auto(self):
        folder = RESULTS/(self.session.get()+"_auto_"+stamp())
        self.run("自动裁剪", ["-m", "panorama_crop.road_crop", "--session", self.session.get(),
                            "--output", folder], lambda: self.adopt(folder))

    def open_crop(self):
        selected = filedialog.askdirectory(title="选择含 crop.json 和 cropped_panorama.png 的目录",
                                           initialdir=RESULTS if RESULTS.exists() else ROOT)
        if selected:
            try:
                self.adopt(Path(selected))
            except (ValueError, OSError, KeyError) as error:
                messagebox.showerror("无法载入裁剪", str(error))

    def adopt(self, folder):
        _, crop = read_cropped_panorama(folder)
        self.crop, self.prediction, self.review, self.report = folder, None, None, None
        self.session.set(crop["session"])
        for run in sorted(folder.glob("prediction*/run.json"), key=lambda p:p.stat().st_mtime_ns, reverse=True):
            meta = json.loads(run.read_text(encoding="utf8"))
            if (meta.get("session")==crop["session"] and meta.get("crop_origin_xy_px")==crop["crop_origin_xy_px"]
                    and meta.get("crop_size_px")==crop["crop_size_px"]
                    and all((run.parent/f).is_file() for f in ("candidate_mask.png","review.png"))):
                self.prediction = run.parent
                break
        for record in sorted(folder.glob("review_*/review.json"), reverse=True):
            if all((record.parent/f).is_file() for f in ("reviewed_crack_mask.png","measurement_domain.png")):
                self.review = record.parent
                self.report = next((p.parent for p in sorted(self.review.glob("measurement*/measurements.json"),
                                  reverse=True) if (p.parent/"cracks.csv").is_file()), None)
                break
        self.status.set(str(folder))
        self.update()

    def infer(self, experimental=False):
        out = self.crop/"prediction"
        if out.exists():
            out = self.crop/("prediction_"+stamp())
        def finished():
            self.prediction = out
            self.review = self.report = None
            self.status.set("回拼完成，可复核候选或载入已审掩膜。")
        command = ["-m", "tile_inference.detector", "--crop-dir", self.crop, "--output", out]
        if experimental:
            command.append({"v2":"--experimental-v2","v3":"--experimental-v3","v4":"--engineering-v4",
                            "v4_precise":"--engineering-v4-precise"}
                           .get(experimental,"--experimental"))
        self.run("GPU 分块推理与回拼",command,finished,cancellable=True)

    def batch(self, precise=False):
        folder = filedialog.askdirectory(title="选择包含多个裁剪子目录的文件夹", initialdir=RESULTS)
        if folder:
            output = RESULTS / ("batch_"+stamp())
            self.run(f"批量 GPU 检测 · {output.name}",
                     ["-m", "tile_inference.batch", "--crop-root", folder, "--output", output,
                      "--engineering-v4-precise" if precise else "--engineering-v4"],
                     lambda: os.startfile(output), cancellable=True)

    def edit_candidate(self):
        self.editor(self.prediction/"candidate_mask.png")

    def edit_review(self):
        self.editor(self.review/"reviewed_crack_mask.png", self.review/"measurement_domain.png")

    def import_review(self):
        path = filedialog.askopenfilename(title="同一裁剪坐标的单通道 0/255 已审掩膜",
                                          initialdir=self.crop, filetypes=[("PNG","*.png")])
        if not path:
            return
        scope = None
        choice = messagebox.askyesnocancel("复核范围", "是否只复核了部分路面？\n是：载入复核范围掩膜。\n否：使用整个裁剪范围。")
        if choice is None:
            return
        if choice:
            scope = filedialog.askopenfilename(title="选择同尺寸复核范围掩膜", initialdir=Path(path).parent,
                                                filetypes=[("PNG","*.png")])
            if not scope:
                return
        self.editor(Path(path), Path(scope) if scope else None)

    def editor(self, source, domain=None):
        win = tk.Toplevel(self.root)
        try:
            ReviewEditor(win, self.crop, source, self.accept_review, domain)
            win.grab_set()
        except (ValueError, OSError, KeyError) as error:
            win.destroy()
            messagebox.showerror("无法打开掩膜", str(error), parent=self.root)

    def accept_review(self, folder):
        self.review, self.report = folder, None
        self.measure()

    def measure(self):
        out = self.review/("measurement_"+stamp())
        def finished():
            self.report = out
            self.export_report()
        command = ["-m", "distress_analysis.measure", "--crop-dir", self.crop,
                   "--mask", self.review/"reviewed_crack_mask.png", "--reviewed-area",
                   self.review/"measurement_domain.png", "--output", out]
        line = self.review/"centerline.json"
        if line.is_file():
            command.extend(["--centerline",line])
        self.run("骨架量测与分型",command,finished)

    def latest_export(self):
        if self.report:
            return next(iter(sorted(self.report.glob("report_*/index.html"), reverse=True)), None)
        return None

    def open_export(self):
        path = self.latest_export()
        if path:
            os.startfile(path)

    def export_report(self, calibration=None):
        out = self.report/("report_"+stamp())
        args = ["-m", "distress_analysis.reporting", "--crop-dir", self.crop,
                "--measurement", self.report, "--output", out]
        if calibration is not None:
            path = self.report/("calibration_"+stamp()+".json")
            path.write_text(json.dumps(calibration, indent=2), encoding="utf-8")
            args.extend(["--calibration", path])
        self.run("导出报告", args,
                 lambda: self.status.set(f"报告已生成，可打开 HTML 或 Excel。{out}"))

    def calibrate(self):
        window = tk.Toplevel(self.root)
        try:
            ReviewEditor(window, self.crop, self.report/"reviewed_crack_mask.png", self.export_report,
                         self.report/"measurement_domain.png", calibration_only=True)
            window.grab_set()
        except (ValueError, OSError, KeyError) as error:
            window.destroy()
            messagebox.showerror("无法打开标定", str(error), parent=self.root)

    def train(self):
        data = filedialog.askopenfilename(title="选择自己的室外裂缝分割数据配置", filetypes=[("YAML","*.yaml *.yml")])
        if not data:
            return
        n = simpledialog.askinteger("GPU 训练", "训练轮数", initialvalue=128, minvalue=1, parent=self.root)
        if n:
            self.run("室外分割微调", ["train_segmentation.py", "--data", data, "--epochs", n], lambda: None)

    def show_report(self):
        folder = self.report
        typed = (folder/"crack_types.json").is_file()
        report_file = folder/("crack_types.json" if typed else "measurements.json")
        table = folder/("crack_types.csv" if typed else "cracks.csv")
        data = json.loads(report_file.read_text(encoding="utf8"))
        win = tk.Toplevel(self.root)
        win.title(f"量测与分型初稿 · {data['session']}")
        win.geometry("1210x460")
        bar = ttk.Frame(win, padding=8)
        bar.pack(fill="x")
        note = "分型待复核" if typed else "历史量测可用「量测与分型」生成初稿"
        ttk.Label(bar, text=f"{len(data['cracks'])} 个可见连通段 · {note}").pack(side="left")
        ttk.Button(bar, text="打开结果目录", command=lambda: os.startfile(folder)).pack(side="right")
        ttk.Button(bar, text="打开 CSV", command=lambda: os.startfile(table)).pack(side="right")
        columns = ("crack_id","length_px","median_width_px","p90_width_px","area_px2",
                   "touches_measurement_boundary","morphology","direction","angle_deg","review_note")
        tree = ttk.Treeview(win, columns=columns, show="headings")
        horizontal = ttk.Scrollbar(win,orient="horizontal",command=tree.xview)
        horizontal.pack(side="bottom",fill="x")
        tree.configure(xscrollcommand=horizontal.set)
        scroll = ttk.Scrollbar(win, orient="vertical", command=tree.yview)
        scroll.pack(side="right", fill="y")
        tree.configure(yscrollcommand=scroll.set)
        tree.pack(fill="both", expand=True)
        for key,label,width in zip(columns, ("裂缝段","长度 px","中位宽 px","P90 宽 px","面积 px²","触及边界",
                                            "形态","方向","夹角 °","复核提示"),
                                  (192,83,84,84,78,78,83,80,70,286)):
            tree.heading(key, text=label)
            tree.column(key, width=width, anchor="center")
        for row in data["cracks"]:
            values = [row.get(k) if row.get(k) is not None else "—" for k in columns]
            values[5] = "是" if row["touches_measurement_boundary"] else "否"
            tree.insert("", "end", values=values)

if __name__ == "__main__":
    root = tk.Tk()
    Workflow(root)
    root.mainloop()
