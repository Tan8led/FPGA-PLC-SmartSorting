"""Repeat the 300 interruption cases at 20 ms intervals using the live UI handlers."""
import sys,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'docs/validation'
sys.path.insert(0,str(ROOT/'hmi'))
from smart_sorting_hmi import SmartSortingMainWindow as Ui
from fpga_inputs import SimulatedSource
from plc_st20_engine import SiemensST20Engine
class Harness:
    def log(self,x):pass
    def _scan_event(self):self.source.tick(0)
    def __init__(self):
        self.plc=p=SiemensST20Engine()
        self.source=s=SimulatedSource(p)
        for i in range(100):s.tick()
        self.pulse("I0.0")
    def pulse(self,a):
        for x in (True,False):
            self.plc.I[a]=x
            self._scan_event()
def test(c,at,mode):
    h=Harness()
    p,s=h.plc,h.source
    assert s.feed(c)
    lock=alarm=None
    coils=[]
    for t in range(20,6101,20):
        s.tick()
        if p.M["M0.7"] and lock is None:lock=t
        if t==at:
            if mode=='drop':Ui._drop_changed(h,True)
            else:Ui._link_changed(h,True)
        if t==at+100 and mode=='drop':Ui._drop_changed(h,False)
        if lock is None and p.M["M0.7"]:lock=t
        if p.Q["Q0.7"] and alarm is None:alarm=t
        coils.extend((k,t) for k in range(5) if p.Q[f'Q0.{k+1}'])
    assert all(k==c for k,t in coils)
    if mode=='drop':
        h.pulse("I0.1")
        for i in range(5):s.tick()
        h.pulse("I0.0")
        assert lock==480 and alarm is None and len(coils)==25 and p.C[c].cv==1
        assert p.Q["Q0.0"] and not p.M["M4.5"]
    else:
        assert alarm == at and (lock is None or lock==480) and not coils
        assert not p.M["M0.7"] and not any(k.cv for k in p.C)
    return [mode,c,at,lock,alarm,len(coils)*20,p.C[c].cv,int(p.M["M4.5"]),int(p.Q["Q0.0"])]
rows=[test(c,t,m) for m in ['drop','link'] for c in range(5) for t in range(20,601,20)]
with (D/'interrupt.csv').open('w',newline='') as out:
    w=csv.writer(out)
    w.writerow(['mode','class','at_ms','lock_ms','alarm_ms','stroke_ms','count','reserved','run'])
    w.writerows(rows)
print("PASS 150 drop changes: complete current item and restart; 150 disconnects: trip on same scan, no stroke/count")
