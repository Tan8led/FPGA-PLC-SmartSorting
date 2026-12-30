"""Read-only operator console. SQLite records commanded strokes, not mechanical feedback."""
import sqlite3
from datetime import datetime
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel,
    QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView, QProgressBar, QWidget, QTabWidget)

NAMES = ("Nailong", "Naiwa", "Naidan", "Naishu", "Reject / Inspection")
COLORS = ("#feb453", "#4ad4bc", "#ffe581", "#a1caff", "#fb8197")


def cause(p):
    if p.link_lost:
        return "E01", "Link down", "Restore link and wait for three heartbeats"
    if p.I["I0.2"]:
        return "E02", "E-Stop", "Release E-stop and check parts in transit"
    if p.M["M0.3"] or p.trip_network == 33:
        return "E03", "Heartbeat fault", "Restore stable heartbeat"
    if p.M["M0.4"]:
        return "E04", "Bin full", "Replace full bins, then reset"
    n = p.trip_network
    if n == 11:
        return "E05", "Input stuck high", "Check photoeye and VALID"
    if n == 37:
        return "E06", "Vision timeout", "Check result and dual pulses"
    if n in (31, 32):
        return "E07", "Stop or overlapping feed", "Clear conveyor and check spacing"
    return "E08", "Frame error", "Check first code, Complement, Pulse width and sequence"


class Journal:
    def __init__(self, path):
        self.db = sqlite3.connect(path, timeout=0.3)
        self.db.executescript("""
          CREATE TABLE IF NOT EXISTS items(
            id INTEGER PRIMARY KEY, session TEXT, t REAL, sample TEXT, origin TEXT,
            top1 INTEGER, margin INTEGER, target INTEGER, actual INTEGER, state TEXT, duration REAL);
          CREATE TABLE IF NOT EXISTS faults(
            id INTEGER PRIMARY KEY, session TEXT, t REAL, code TEXT, reason TEXT, advice TEXT, reset REAL);
        """)
        self.session = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")
        self.item = self.fault = self.stroke = None
        self.latest = None
        self.totals = [0]*5
        self.errors = 0
        self.counts = [0]*5
        self.error = ""

    def execute(self, sql, args):
        if self.error:
            return None
        try:
            with self.db:
                return self.db.execute(sql, args).lastrowid
        except sqlite3.Error as exc:
            self.error = str(exc)
            return None

    def enter(self, p, sample, res):
        self.latest = res
        self.counts = [c.cv for c in p.C]
        self.stroke = None
        self.item = self.execute("INSERT INTO items(session,t,sample,origin,top1,margin,target,state) VALUES(?,?,?,?,?,?,?,?)",
            (self.session,p.elapsed_ms,sample,res["origin"],res["raw_top1"],res["margin"],res["plc_code"],"In transit"))

    def alarm(self,p,details):
        self.errors += 1
        self.fault = self.execute("INSERT INTO faults(session,t,code,reason,advice) VALUES(?,?,?,?,?)",
                                  (self.session,p.elapsed_ms,*details))

    def observe(self,p):
        if self.item:
            if self.stroke is None and any(p.M[f"M1.{i}"] for i in range(5)):
                self.stroke = p.elapsed_ms
            done = next((i for i,c in enumerate(p.C) if c.cv>self.counts[i]), None)
            if done is not None or p.M["M0.2"]:
                if done is not None:
                    self.totals[done] += 1
                width = None if self.stroke is None else p.elapsed_ms-self.stroke
                self.execute("UPDATE items SET actual=?,state=?,duration=? WHERE id=?",
                             (done,"Done" if done is not None else "Interrupted",width,self.item))
                self.item = None
        if self.fault is None and p.M["M0.2"] and not self.error:
            self.alarm(p,cause(p))
        elif self.fault and not p.M["M0.2"]:
            self.execute("UPDATE faults SET reset=? WHERE id=?",(p.elapsed_ms,self.fault))
            self.fault = None

    def close(self):
        if self.item:
            self.execute("UPDATE items SET state='Session ended' WHERE id=?",(self.item,))
        self.item = None
        self.db.close()


class BusPlot(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(126)
        self.trace = []

    def paintEvent(self, event):
        light = self.property("studioLight")
        def tone(c):
            colors={"#101f33":"#ffffff","#94a3b8":"#486178","#30435c":"#d9e4ed","#b5c7df":"#465f76","#e1eeff":"#172f45","#4ad4bc":"#117769","#71beff":"#0b62b7"}
            return QColor(colors.get(c,c) if light else c)
        p = QPainter(self)
        p.fillRect(self.rect(), tone("#101f33"))
        if not self.trace:
            p.setPen(tone("#94a3b8"))
            p.drawText(self.rect(),Qt.AlignmentFlag.AlignCenter,"Awaiting first frame")
            return
        dx = (self.width()-105)/56
        for i in (0,4,20,30,46,56):
            x = int(66+i*dx)
            p.setPen(tone("#30435c"))
            p.drawLine(x,3,x,101)
            p.setPen(tone("#b5c7df"))
            p.drawText(x-12,120,str(i*10))
        for row, key in enumerate(("VALID","B2","B1","B0")):
            p.setPen(tone("#e1eeff"))
            y = 22+row*25
            p.drawText(8,y-3,key)
            p.setPen(QPen(tone("#4ad4bc" if not row else "#71beff"),2))
            prev = None
            for j,(strobe,code) in enumerate(self.trace):
                level = strobe if not row else code & (1 << (3-row))
                v = y-(13 if level else 0)
                x = int(66+j*dx)
                if prev is not None:
                    p.drawLine(int(66+(j-1)*dx),prev,x,prev)
                    p.drawLine(x,prev,x,v)
                prev = v


class Console(QDialog):
    def __init__(self, owner):
        super().__init__(owner)
        self.h = owner
        self.setWindowTitle("Retired · Single-part · Console · Five-Station Sorting")
        self.resize(1120,790)
        self.setStyleSheet(owner.styleSheet()+"""
          QDialog {background:#0b1120} QTableWidget {background:#101b2e; color:#e6efff; gridline-color:#26364b; border:0}
          QHeaderView::section {background:#1e334b;color:#94d8ff;padding:6px;border:none}
          QTabBar::tab {background:#192841;color:#afc7dd;padding:8px 20px}
          QTabBar::tab:selected {background:#046598;color:white} QTabWidget::pane {border:0}
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20,16,20,14)
        self.header = QLabel()
        self.header.setStyleSheet("font-size:18px;font-weight:bold;color:#ecf5ff")
        layout.addWidget(self.header)
        metrics = QHBoxLayout()
        self.cards = []
        for _ in range(5):
            box = QLabel()
            box.setStyleSheet("background:#14243a;color:#a8cbe7;padding:11px;border-radius:7px")
            metrics.addWidget(box,1)
            self.cards.append(box)
        layout.addLayout(metrics)
        grid = QGridLayout()
        self.bars = []
        for i, name in enumerate(NAMES):
            grid.addWidget(QLabel(f"Q0.{i+1}   {name}"),i,0)
            bar = QProgressBar()
            bar.setStyleSheet("QProgressBar::chunk {background:"+COLORS[i]+"}")
            grid.addWidget(bar,i,1)
            stat = QLabel()
            grid.addWidget(stat,i,2)
            self.bars.append((bar,stat))
        grid.setColumnStretch(1,1)
        layout.addLayout(grid)
        self.last = QLabel()
        layout.addWidget(self.last)
        self.plot = BusPlot()
        layout.addWidget(self.plot)
        self.tabs = QTabWidget()
        self.tables = []
        for title, columns in [
            ("Parts", ["ID","Start","Released s","Infeed","Source","Top1","Margin","Target","Station","Pulse ms","Status"]),
            ("Diagnostics", ["Start","Raised s","Code","Cause","Action","Reset s"])]:
            t = QTableWidget(0,len(columns))
            t.setHorizontalHeaderLabels(columns)
            t.verticalHeader().hide()
            t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
            t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
            t.horizontalHeader().setStretchLastSection(True)
            self.tabs.addTab(t,title)
            self.tables.append(t)
        layout.addWidget(self.tabs,1)
        self.note = QLabel()
        layout.addWidget(self.note)
        self.timer = QTimer(self)
        self.timer.setInterval(350)
        self.timer.timeout.connect(self.refresh)
        self.version = None

    def showEvent(self,event):
        self.refresh()
        self.timer.start()

    def hideEvent(self,event):
        self.timer.stop()

    def refresh(self):
        h,p,j = self.h,self.h.plc,self.h.journal
        n = sum(j.totals)
        self.header.setText(f"Production and diagnostics   /   {h.status_pill.text()}      ·      Current run {p.elapsed_ms/1000:.1f} s")
        values = [("Ejected",str(n)),("Product",str(n-j.totals[4])),("Inspection rate",f"{j.totals[4]/n:.1%}" if n else "—"),
                  ("parts / Sim minutes",f"{60000*n/max(1,p.elapsed_ms):.1f}"),("Alarms",str(j.errors))]
        for box,(title,value) in zip(self.cards,values):
            box.setText(f"{title}<br><span style='color:#eaf5ff;font-size:21px;font-weight:bold'>{value}</span>")
        for i,(bar,stat) in enumerate(self.bars):
            c = p.C[i]
            bar.setRange(0,c.pv)
            bar.setValue(c.cv)
            bar.setTextVisible(False)
            stat.setText(f"Bin {c.cv:2}/{c.pv}    Total {j.totals[i]:3}     "+("Extend" if p.Q[f"Q0.{i+1}"] else "Close"))
        if j.latest:
            r = j.latest
            label = "TX waveform (Drop packet)" if r.get("dropped") else "Last frame"
            self.last.setText(f"{label}    ·    {r['origin']}    ·    Top1 {NAMES[r['raw_top1']]}    ·    Margin {r['margin']}    ·    Target Q0.{r['plc_code']+1}    ·    Bridge waveform (Equivalent ms)")
            self.plot.trace = r["trace"]
            self.plot.update()
        else:
            self.last.setText("Running full upstream RTL" if h.waiting else "Bridge waveform (Equivalent ms)")
        self.note.setText(j.error or "Counts use completed ejection commands this shift, No physical limit switches connected. Latest records per table 100 records, Times are relative to shift start. ")
        if self.version == j.db.total_changes:
            return
        self.version = j.db.total_changes
        for table,sql in zip(self.tables,[
            """SELECT id,substr(session,1,19),round(t/1000,2),sample,origin,top1,margin,
            'Q0.'||(target+1),'Q0.'||(actual+1),cast(duration as integer),state FROM items ORDER BY id DESC LIMIT 100""",
            """SELECT substr(session,1,19),round(t/1000,2),code,reason,advice,
            round(reset/1000,2) FROM faults ORDER BY id DESC LIMIT 100"""]):
            rows = j.db.execute(sql).fetchall()
            table.setRowCount(len(rows))
            for i,row in enumerate(rows):
                for k,v in enumerate(row):
                    table.setItem(i,k,QTableWidgetItem(str(v) if v is not None else "—"))
