set here [file normalize [file dirname [info script]]]
set src [file dirname $here]/rtl
set tag [lindex $argv 0]
if {$tag ni {tiny fast}} {error "select tiny or fast"}
set out [file dirname [file dirname $here]]/docs/multi/validation/parallel/$tag
file mkdir $out
set_param general.maxThreads 3
set_part xc7z010clg400-1
read_verilog -sv [list $src/fpga_plc_bridge.v $here/$tag/cnn_stage.sv $here/$tag/stream_sort.sv $src/stream/sorting_pl.sv]
read_xdc [file dirname $here]/accelerated/stream.xdc
synth_design -top sorting_pl -part xc7z010clg400-1
report_utilization -file $out/synth.rpt
opt_design
place_design
route_design
report_utilization -file $out/usage.rpt
report_timing_summary -delay_type min_max -file $out/timing.rpt
report_route_status -file $out/route.rpt
report_drc -file $out/drc.rpt
exit
