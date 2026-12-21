"""Inspect and correct a crop-local mask before measuring its components."""
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

import cv2 as cv
import numpy as np
from PIL import Image, ImageTk

from panorama_crop.road_crop import read_binary, read_cropped_panorama, write_binary
from .calibration import scale_from_points
from .typing.classify import validate_centerline


class ReviewEditor:
    def __init__(self, window, folder, source, on_accept, domain_file=None, calibration_only=False):
        self.window, self.folder, self.source, self.on_accept = window, folder, source, on_accept
        self.image, self.crop = read_cropped_panorama(folder)
        self.valid = self.image[:, :, 3] > 0
        self.domain = self.valid.copy()
        if domain_file:
            self.domain &= read_binary(domain_file, self.domain.shape)
        self.mask = read_binary(source, self.domain.shape).astype("uint8")
        saved = source.parent/"centerline.json"
        self.line = []
        if saved.is_file() and source.parent.parent.resolve()==folder.resolve():
            self.line = validate_centerline(json.loads(saved.read_text(encoding="utf8")),self.domain.shape).tolist()
        if np.any((self.mask != 0) & ~self.domain):
            raise ValueError("掩膜与当前裁剪图或复核范围不匹配。")
        self.previous = None
        self.pan_anchor = None
        self.history, self.redo_history = [], []
        self.calibration_only = calibration_only
        self.cal_points = []
        self.mode = tk.StringVar(window, "calibrate" if calibration_only else "inspect")
        self.radius = tk.IntVar(window, 3)
        self.overlay = tk.BooleanVar(window, True)
        self.scale, self.offset = 1.0, (0, 0)
        window.title("两点尺度标定" if calibration_only else "复核裂缝掩膜")
        window.geometry("1150x730")
        bar = ttk.Frame(window, padding=8)
        bar.pack(fill="x")
        modes = [("查看", "inspect"), ("补画裂缝", "add"), ("擦除误报", "erase"),
                 ("删除整段", "remove"), ("道路中心线", "road")]
        for label, value in ([] if calibration_only else modes):
            ttk.Radiobutton(bar, text=label, value=value, variable=self.mode).pack(side="left", padx=3)
        if not calibration_only:
            ttk.Label(bar, text="笔刷半径 px").pack(side="left", padx=(12, 3))
            ttk.Spinbox(bar, from_=1, to=100, textvariable=self.radius, width=4).pack(side="left")
        ttk.Checkbutton(bar, text="显示掩膜", variable=self.overlay, command=self.draw).pack(side="left", padx=8)
        ttk.Button(bar, text="适合窗口", command=self.fit).pack(side="right")
        self.canvas = tk.Canvas(window, background="#19232d", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda e: self.draw())
        self.canvas.bind("<MouseWheel>", self.zoom)
        self.canvas.bind("<Button-3>", lambda e: setattr(self, "pan_anchor", (e.x, e.y, *self.offset)))
        self.canvas.bind("<B3-Motion>", self.pan)
        self.canvas.bind("<Button-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.stroke)
        self.canvas.bind("<ButtonRelease-1>", lambda e: setattr(self, "previous", None))
        bottom = ttk.Frame(window, padding=8)
        bottom.pack(fill="x")
        if calibration_only:
            ttk.Label(bottom, text="在有效路面选取两个实测点，滚轮缩放，右键平移。").pack(side="left")
            ttk.Button(bottom, text="重新选点", command=self.clear_calibration).pack(side="left", padx=8)
            ttk.Button(bottom, text="输入实测距离并导出", command=self.accept_calibration).pack(side="right")
        else:
            ttk.Button(bottom, text="撤销笔画", command=self.undo).pack(side="left")
            ttk.Button(bottom, text="重做笔画", command=self.redo).pack(side="left", padx=4)
            ttk.Button(bottom, text="撤销中心线点", command=self.undo_line).pack(side="left")
            ttk.Label(bottom, text="滚轮缩放，右键平移。").pack(side="left", padx=8)
            ttk.Button(bottom, text="确认复核并量测、分型", command=self.accept).pack(side="right")
            window.bind("<Control-z>", lambda event: self.undo())
            window.bind("<Control-y>", lambda event: self.redo())
        window.after_idle(self.fit)

    def fit(self):
        h, w = self.domain.shape
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        if min(cw,ch) < 3:
            self.window.after(50, self.fit)
            return
        self.scale = min(cw/w, ch/h)
        self.offset = ((cw-w*self.scale)/2, (ch-h*self.scale)/2)
        self.draw()

    def draw(self):
        self.canvas.delete("all")
        ox, oy = self.offset
        s = self.scale
        h, w = self.domain.shape
        left, top = max(0, int(-ox/s)), max(0, int(-oy/s))
        right = min(w, int(np.ceil((self.canvas.winfo_width()-ox)/s)))
        bottom = min(h, int(np.ceil((self.canvas.winfo_height()-oy)/s)))
        if right <= left or bottom <= top:
            return
        region = np.s_[top:bottom,left:right]
        size = (max(1, round((right-left)*s)), max(1, round((bottom-top)*s)))
        tile = cv.resize(self.image[region][:,:,:3], size, interpolation=cv.INTER_AREA if s < 1 else cv.INTER_NEAREST)
        valid = cv.resize(self.domain[region].astype("uint8"), size, interpolation=cv.INTER_NEAREST)
        tile[valid == 0] //= 4
        if self.overlay.get():
            selected = cv.resize(self.mask[region], size, interpolation=cv.INTER_NEAREST) != 0
            tile[selected] = .35*tile[selected] + .65*np.array([65, 230, 70])
        self.photo = ImageTk.PhotoImage(Image.fromarray(cv.cvtColor(tile, cv.COLOR_BGR2RGB)), master=self.window)
        self.canvas.create_image(ox+left*s, oy+top*s, image=self.photo, anchor="nw")
        points = [(ox+(x+.5)*s,oy+(y+.5)*s) for x,y in self.line]
        if len(points)>1:
            self.canvas.create_line(*[v for point in points for v in point],fill="#38c9ff",width=2)
        for x,y in points:
            self.canvas.create_oval(x-3,y-3,x+3,y+3,fill="#38c9ff",outline="white")
        calibrated = [(ox+(x+.5)*s, oy+(y+.5)*s) for x,y in self.cal_points]
        if len(calibrated) == 2:
            self.canvas.create_line(*calibrated[0], *calibrated[1], fill="#ffcc58", width=2)
        for index, (x,y) in enumerate(calibrated, 1):
            self.canvas.create_oval(x-4,y-4,x+4,y+4,fill="#ffcc58",outline="white")
            self.canvas.create_text(x+10,y-10,text=str(index),fill="#ffcc58")

    def remember(self):
        self.history.append(np.packbits(self.mask))
        if len(self.history) > 10:
            self.history.pop(0)
        self.redo_history.clear()

    def restore(self, source, destination):
        if source:
            destination.append(np.packbits(self.mask))
            self.mask = np.unpackbits(source.pop(), count=self.mask.size).reshape(self.mask.shape)
            self.draw()

    def undo(self):
        self.restore(self.history, self.redo_history)

    def redo(self):
        self.restore(self.redo_history, self.history)

    def clear_calibration(self):
        self.cal_points.clear()
        self.draw()

    def accept_calibration(self):
        if len(self.cal_points) != 2:
            messagebox.showinfo("标定点不足", "请先选两个实测点。", parent=self.window)
            return
        mm = simpledialog.askfloat("实测距离", "输入两点间的实测距离 mm", minvalue=.001,
                                   parent=self.window)
        if mm is not None:
            try:
                calibration = scale_from_points(self.cal_points, mm, self.valid)
            except ValueError as error:
                messagebox.showerror("无法标定", str(error), parent=self.window)
                return
            self.window.destroy()
            self.on_accept(calibration)

    def undo_line(self):
        if self.line:
            self.line.pop()
            self.draw()

    def zoom(self, event):
        scale = np.clip(self.scale*(1.3 if event.delta > 0 else 1/1.3), .01, 20.)
        self.offset = tuple(p + (o-p)*scale/self.scale for p,o in zip((event.x,event.y), self.offset))
        self.scale = scale
        self.draw()

    def pan(self, event):
        if self.pan_anchor:
            x,y,ox,oy = self.pan_anchor
            self.offset = (ox+event.x-x, oy+event.y-y)
            self.draw()

    def point(self, event):
        x,y = (int(np.floor((p-o)/self.scale)) for p,o in zip((event.x,event.y), self.offset))
        return (x,y) if 0 <= x < self.domain.shape[1] and 0 <= y < self.domain.shape[0] else None

    def press(self, event):
        point = self.point(event)
        if point is None:
            return
        if self.calibration_only:
            x,y = point
            if self.valid[y,x]:
                if len(self.cal_points) == 2:
                    self.cal_points.clear()
                self.cal_points.append(point)
                self.draw()
        elif self.mode.get()=="road":
            if not self.line or tuple(self.line[-1])!=point:
                self.line.append(point)
                self.draw()
        elif self.mode.get() in ("add","erase"):
            self.remember()
            self.previous = point
            self.stroke(event)
        elif self.mode.get()=="remove" and self.mask[point[1],point[0]]:
            self.remember()
            cv.floodFill(self.mask, None, point, 0, flags=8)
            self.draw()

    def stroke(self, event):
        point = self.point(event)
        if self.previous is None or point is None:
            return
        try:
            radius = min(100, max(1, self.radius.get()))
        except tk.TclError:
            return
        x,y = point
        px,py = self.previous
        l,t = max(0,min(x,px)-radius-2), max(0,min(y,py)-radius-2)
        r,b = max(x,px)+radius+3, max(y,py)+radius+3
        roi = self.mask[t:b,l:r]
        cv.line(roi, (px-l,py-t), (x-l,y-t), int(self.mode.get()=="add"), 2*radius)
        roi[~self.domain[t:b,l:r]] = 0
        self.previous = point
        self.draw()

    def accept(self):
        name = "review_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output = self.folder/name
        try:
            validate_centerline(self.line,self.domain.shape)
            with TemporaryDirectory(dir=self.folder) as temporary:
                stage = Path(temporary)/"review"
                stage.mkdir()
                write_binary(stage/"reviewed_crack_mask.png", self.mask > 0)
                write_binary(stage/"measurement_domain.png", self.domain)
                (stage/"centerline.json").write_text(json.dumps(self.line),encoding="utf8")
                record = dict(source_mask=str(self.source.resolve()),
                    session=self.crop["session"], crop_origin_xy_px=self.crop["crop_origin_xy_px"],
                    status="operator_confirmed")
                if (self.source.parent/"run.json").is_file():
                    detection = json.loads((self.source.parent/"run.json").read_text(encoding="utf-8"))
                    record["detection_profile"] = detection.get("trial", {}).get("name") or detection["profile"]["name"]
                    record["detection_run"] = str((self.source.parent/"run.json").resolve())
                elif (self.source.parent/"review.json").is_file():
                    previous = json.loads((self.source.parent/"review.json").read_text(encoding="utf-8"))
                    record.update({key: previous[key] for key in ("detection_profile", "detection_run") if key in previous})
                (stage/"review.json").write_text(json.dumps(record, indent=2), encoding="utf8")
                stage.rename(output)
        except (OSError,ValueError) as error:
            messagebox.showerror("保存失败", str(error), parent=self.window)
            return
        self.window.destroy()
        self.on_accept(output)
