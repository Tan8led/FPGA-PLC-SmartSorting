"""Drive one uncached random image through the live QProcess and PLC using the GUI controller."""
import os,sys,random,time,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'hmi'))
from smart_sorting_hmi import SmartSortingMainWindow,QApplication,Qt
app=QApplication([])
w=SmartSortingMainWindow(automatic=True)
w.sim_timer.stop()
w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
w.show()
app.processEvents()
w.fast_forward_ms(2000)
random.seed(402)
w.rtl.warm_paths.clear()
w.rtl.cache.clear()
w.press_start()
w._on_tick()
assert w.waiting and w.rtl.process and not w.plc.M["M0.1"]
sample=w.waiting[1]
start=time.monotonic()
print("Live RTL",sample,flush=True)
while w.waiting and time.monotonic()-start < 2200:
    app.processEvents()
    if w.waiting:
        w._on_tick()
        time.sleep(.02)
assert not w.waiting and w.source.pending and w.source.trace, w.txt_log.toPlainText()
print(w.lbl_fpga_decision.text(),flush=True)
w.chk_autofeed.setChecked(False)
ref=next(row for row in csv.DictReader((ROOT/'docs/validation/routing_937.csv').open(encoding='utf-8-sig')) if row["sample_id"]==sample)
lane=int(ref['rtl_code'])
w.fast_forward_ms(500)
assert w.plc.VB10==lane
w.fast_forward_ms(1000*(lane+1)-300)
assert w.plc.Q[f'Q0.{lane+1}']
w.save_screenshot("stage12_live_rtl")
w.fast_forward_ms(420)
assert w.plc.C[lane].cv==1 and sum(c.cv for c in w.plc.C)==1
print("PASS live RGB565 -> 57 bridge samples -> AWL ->",ref['observed_coil'],"count 1",flush=True)
w.close()
