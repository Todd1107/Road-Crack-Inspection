"""Interactive rectangle and polygon editor for outdoor road panoramas."""
import argparse
from datetime import datetime
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2 as cv
import numpy as np
from PIL import Image, ImageTk

from .road_crop import PANORAMAS, PROJECT, crop_selection, read_panorama

BACKGROUND = "#151d25"
PANEL = "#f3f6f8"
TEXT = "#1a2832"
ACCENT = "#53e3bb"


class CropEditor:
    def __init__(self, root, session=None, on_export=None, output_parent=None):
        self.on_export = on_export
        self.output_parent = output_parent
        self.root = root
        self.image = None
        self.meta = None
        self.loaded_session = None
        self.points = []
        self.closed = False
        self.drag_anchor = None
        self.grip_index = None
        self.scale = 1
        self.offset = (0,0)
        self.pan_origin = None
        self.photo = None
        self.last_output = None
        self.results = Queue()
        self.busy = False

        self.mode = tk.StringVar(value="rectangle")
        self.session = tk.StringVar(value="")
        self.hint = tk.StringVar()
        self.status = tk.StringVar()
        sessions = sorted(path.name for path in PANORAMAS.glob("*")
                          if path.is_dir() and (path/"metadata.json").is_file())
        root.title("室外路面裁剪")
        root.geometry("1160x790")
        root.minsize(750,520)
        root.configure(background=PANEL)
        root.option_add("*Font", ("Microsoft YaHei UI",10))
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TFrame",background=PANEL)
        style.configure("TLabel",background=PANEL,foreground=TEXT)
        style.configure("TRadiobutton",background=PANEL,foreground=TEXT)
        style.configure("TButton",padding=(10,5))
        style.configure("Primary.TButton",background="#006652",foreground="white",padding=(14,6))
        style.map("Primary.TButton",background=[("disabled","#81938f"),("active","#087762")])

        header = ttk.Frame(root,padding=(16,12,16,5))
        header.pack(fill="x")
        ttk.Label(header,text="室外路面裁剪",font=("Microsoft YaHei UI",17,"bold")).pack(side="left")
        self.selector = ttk.Combobox(header,textvariable=self.session,values=sessions,state="readonly",width=25)
        self.selector.pack(side="right")
        ttk.Label(header,text="全景会话",padding=(10,0)).pack(side="right")
        self.selector.bind("<<ComboboxSelected>>", lambda event: self.load(self.session.get()))

        toolbar = ttk.Frame(root,padding=(16,4,16,8))
        toolbar.pack(fill="x")
        ttk.Radiobutton(toolbar,text="矩形",value="rectangle",variable=self.mode,
                        command=self.clear).pack(side="left")
        ttk.Radiobutton(toolbar,text="多边形",value="polygon",variable=self.mode,
                        command=self.clear).pack(side="left",padx=(5,14))
        ttk.Button(toolbar,text="撤销顶点",command=self.undo).pack(side="left",padx=3)
        ttk.Button(toolbar,text="清空选区",command=self.clear).pack(side="left",padx=3)
        ttk.Button(toolbar,text="适合窗口",command=self.fit).pack(side="left",padx=3)

        self.canvas = tk.Canvas(root,background=BACKGROUND,highlightthickness=0,cursor="crosshair")
        self.canvas.pack(fill="both",expand=True,padx=16)
        self.canvas.bind("<Configure>",lambda event: self.render())
        self.canvas.bind("<ButtonPress-1>",self.start_selection)
        self.canvas.bind("<B1-Motion>",self.drag_selection)
        self.canvas.bind("<ButtonRelease-1>",self.end_selection)
        self.canvas.bind("<ButtonPress-3>",self.start_pan)
        self.canvas.bind("<B3-Motion>",self.pan)
        self.canvas.bind("<MouseWheel>",self.zoom)
        root.bind("<Return>",lambda event: self.close_polygon())
        root.bind("<Escape>",lambda event: self.clear())
        root.bind("<Control-z>",lambda event: self.undo())

        footer = ttk.Frame(root,padding=(16,8,16,10))
        footer.pack(fill="x")
        labels = ttk.Frame(footer)
        labels.pack(side="left",fill="x",expand=True)
        ttk.Label(labels,textvariable=self.hint,font=("Microsoft YaHei UI",9)).pack(anchor="w")
        ttk.Label(labels,textvariable=self.status).pack(anchor="w",pady=(3,0))
        self.open_button = ttk.Button(footer,text="打开输出",command=self.open_output,state="disabled")
        self.open_button.pack(side="right",padx=(7,0))
        self.infer_button = ttk.Button(footer,text="裁剪并 GPU 推理",style="Primary.TButton",
                                       command=lambda: self.save(True),state="disabled")
        self.infer_button.pack(side="right",padx=(7,0))
        self.save_button = ttk.Button(footer,text="导出裁剪图",command=lambda: self.save(False),state="disabled")
        self.save_button.pack(side="right",padx=(7,0))

        if session or sessions:
            root.after_idle(lambda: self.load(session or sessions[0]))
        else:
            self.status.set("未找到室外全景。")

    def load(self, session):
        if self.busy:
            return
        try:
            image,meta = read_panorama(session)
        except (OSError,ValueError) as error:
            messagebox.showerror("无法打开全景",str(error),parent=self.root)
            self.session.set(self.loaded_session or "")
            return
        self.image,self.meta = image,meta
        self.session.set(session)
        self.loaded_session = session
        self.clear()
        self.fit()
        self.status.set(f"{image.shape[1]} × {image.shape[0]} px 原图")

    def clear(self):
        self.points = []
        self.closed = False
        self.drag_anchor = None
        self.grip_index = None
        if self.mode.get() == "rectangle":
            self.hint.set("拖出矩形，可拖动四角。滚轮缩放，右键拖动平移。")
        else:
            self.hint.set("沿路缘逐点点击，按 Enter 或点击首点闭合。滚轮缩放，右键拖动平移。")
        self.render()

    def fit(self):
        if self.image is None:
            return
        h,w = self.image.shape[:2]
        cw,ch = self.canvas.winfo_width(),self.canvas.winfo_height()
        if min(cw,ch)<=1:
            self.root.after(80,self.fit)
            return
        self.scale = min((cw-24)/w,(ch-24)/h,1.)
        self.offset = ((cw-w*self.scale)/2,(ch-h*self.scale)/2)
        self.render()

    def image_point(self,event):
        x,y = self.offset
        h,w = self.image.shape[:2]
        px,py = (event.x-x)/self.scale,(event.y-y)/self.scale
        return (min(max(px,0),w),min(max(py,0),h))

    def canvas_point(self,point):
        return tuple(k*self.scale+d for k,d in zip(point,self.offset))

    def render(self):
        if self.image is None:
            self.draw_selection()
            return
        cw,ch = self.canvas.winfo_width(),self.canvas.winfo_height()
        h,w = self.image.shape[:2]
        x,y = self.offset
        left,top = max(0,int(-x/self.scale)),max(0,int(-y/self.scale))
        right = min(w,int(np.ceil((cw-x)/self.scale)))
        bottom = min(h,int(np.ceil((ch-y)/self.scale)))
        self.canvas.delete("image")
        if right>left and bottom>top:
            tile = self.image[top:bottom,left:right]
            dims = (max(1,round(tile.shape[1]*self.scale)),max(1,round(tile.shape[0]*self.scale)))
            interpolation = cv.INTER_AREA if self.scale<1 else cv.INTER_LINEAR
            tile = cv.resize(tile,dims,interpolation=interpolation)
            still = self.drag_anchor is None and self.grip_index is None
            selection = self.points if self.closed else (
                self.rectangle_corners() if self.mode.get()=="rectangle" and len(self.points)==2 else [])
            if still and selection:
                x_ratio,y_ratio = dims[0]/(right-left),dims[1]/(bottom-top)
                vertices = np.rint([(x_ratio*(a-left),y_ratio*(b-top)) for a,b in selection]).astype(np.int32)
                inside = np.zeros(tile.shape[:2],np.uint8)
                cv.fillPoly(inside,[vertices],1)
                outside = (inside == 0) & (tile[:,:,3]>0)
                tile[outside,:3] = (tile[outside,:3].astype(np.uint16)*42//100).astype(np.uint8)
            self.photo = ImageTk.PhotoImage(Image.fromarray(cv.cvtColor(tile,cv.COLOR_BGRA2RGBA)))
            self.canvas.create_image(*self.canvas_point((left,top)),image=self.photo,anchor="nw",tags="image")
        self.draw_selection()

    def rectangle_corners(self):
        a,b = self.points
        l,r = sorted((a[0],b[0]))
        t,d = sorted((a[1],b[1]))
        return [(l,t),(r,t),(r,d),(l,d)]

    def draw_selection(self):
        self.canvas.delete("selection")
        rectangle = self.mode.get()=="rectangle"
        points = self.rectangle_corners() if rectangle and len(self.points)==2 else self.points
        canvas_points = [self.canvas_point(point) for point in points]
        if len(points)>=2:
            path = canvas_points+[canvas_points[0]] if rectangle or self.closed else canvas_points
            positions = [value for point in path for value in point]
            self.canvas.create_line(*positions,fill="#172a25",width=5,tags="selection")
            self.canvas.create_line(*positions,fill=ACCENT,width=2,tags="selection")
        for i,(x,y) in enumerate(canvas_points):
            fill = "white" if self.closed or rectangle or i==0 else ACCENT
            if rectangle:
                self.canvas.create_rectangle(x-4,y-4,x+4,y+4,fill=fill,outline=ACCENT,tags="selection")
            else:
                self.canvas.create_oval(x-4,y-4,x+4,y+4,fill=fill,outline=ACCENT,tags="selection")
        ready = len(points)==4 if rectangle else self.closed
        state = "normal" if ready and not self.busy else "disabled"
        self.save_button.configure(state=state)
        self.infer_button.configure(state=state)

    def nearest_grip(self,event,points):
        for i,point in enumerate(points):
            x,y = self.canvas_point(point)
            if abs(x-event.x)<=9 and abs(y-event.y)<=9:
                return i
        return None

    def start_selection(self,event):
        if self.image is None or self.busy:
            return
        point = self.image_point(event)
        if self.mode.get()=="rectangle":
            corners = self.rectangle_corners() if len(self.points)==2 else []
            grip = self.nearest_grip(event,corners)
            self.drag_anchor = corners[(grip+2)%4] if grip is not None else point
            self.points = [self.drag_anchor,point]
            self.render()
        elif self.closed:
            self.grip_index = self.nearest_grip(event,self.points)
            if self.grip_index is not None:
                self.render()
        elif len(self.points)>=3 and self.nearest_grip(event,self.points[:1]) is not None:
            self.close_polygon()
        else:
            self.points.append(point)
        self.draw_selection()

    def drag_selection(self,event):
        if self.image is None or self.busy:
            return
        if self.drag_anchor is not None:
            self.points = [self.drag_anchor,self.image_point(event)]
        elif self.grip_index is not None:
            self.points[self.grip_index] = self.image_point(event)
        else:
            return
        self.draw_selection()

    def end_selection(self,event):
        changed = self.drag_anchor is not None or self.grip_index is not None
        if self.drag_anchor is not None:
            self.drag_selection(event)
            a,b = self.points
            if min(abs(a[0]-b[0]),abs(a[1]-b[1])) < 2:
                self.clear()
        self.drag_anchor = None
        self.grip_index = None
        if changed:
            self.render()

    def close_polygon(self):
        if self.mode.get()=="polygon" and len(self.points)>=3 and not self.busy:
            self.closed = True
            self.render()

    def undo(self):
        if self.mode.get()=="polygon" and self.points and not self.busy:
            self.points.pop()
            self.closed = False
            self.render()

    def start_pan(self,event):
        self.pan_origin = (event.x,event.y,*self.offset)

    def pan(self,event):
        if self.pan_origin is not None:
            x,y,ox,oy = self.pan_origin
            self.offset = (ox+event.x-x,oy+event.y-y)
            self.render()

    def zoom(self,event):
        if self.image is None or not event.delta:
            return
        ox,oy = self.offset
        factor = 1.23 if event.delta>0 else 1/1.23
        new = max(.025,min(10,self.scale*factor))
        ratio = new/self.scale
        self.offset = (event.x+(ox-event.x)*ratio,event.y+(oy-event.y)*ratio)
        self.scale = new
        self.render()

    def save(self,infer):
        if self.busy or self.image is None:
            return
        root = self.output_parent or PROJECT/"workflow_results"
        root.mkdir(parents=True, exist_ok=True)
        parent = self.output_parent or filedialog.askdirectory(parent=self.root,title="选择裁剪结果的保存位置",initialdir=root,mustexist=True)
        if not parent:
            return
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output = Path(parent)/f"{self.loaded_session}_crop_{timestamp}"
        self.start_export(output,infer)

    def start_export(self,output,infer):
        self.busy = True
        self.selector.configure(state="disabled")
        self.draw_selection()
        image,meta,session,mode,points = self.image,self.meta,self.loaded_session,self.mode.get(),self.points.copy()
        self.status.set("正在导出原尺度裁剪图…")
        self.root.after(150,self.check_result)

        def worker():
            try:
                info = crop_selection(image,meta,session,output,mode,points)
                self.results.put(("exported",info))
                if infer:
                    command = [sys.executable,"-m","tile_inference.detector",
                               "--crop-dir",str(output),"--output",str(output/"prediction")]
                    with (output/"inference.log").open("wb") as log:
                        run = subprocess.run(command,cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT,
                                             creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                    if run.returncode:
                        raise RuntimeError(f"GPU 推理失败，详情见 {output/'inference.log'}")
                self.results.put(("done",output))
            except (OSError,ValueError,RuntimeError,cv.error) as error:
                self.results.put(("error",str(error)))

        Thread(target=worker,daemon=True).start()

    def check_result(self):
        while True:
            try:
                state,value = self.results.get_nowait()
            except Empty:
                break
            if state=="exported":
                w,h = value["crop_size_px"]
                self.status.set(f"已导出 {w} × {h} px，正在处理…")
                continue
            self.busy = False
            self.selector.configure(state="readonly")
            self.draw_selection()
            if state=="error":
                self.status.set("处理失败")
                messagebox.showerror("裁剪或推理失败",value,parent=self.root)
            else:
                self.last_output = value
                self.open_button.configure(state="normal")
                self.status.set(f"已保存 {value.name}")
                if self.on_export is not None:
                    self.on_export(value)
                    return
        if self.busy:
            self.root.after(150,self.check_result)

    def open_output(self):
        if self.last_output:
            os.startfile(str(self.last_output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session",help="Outdoor panorama to open initially")
    args = parser.parse_args()
    cv.setNumThreads(2)
    root = tk.Tk()
    CropEditor(root,args.session)
    root.mainloop()


if __name__=="__main__":
    main()
