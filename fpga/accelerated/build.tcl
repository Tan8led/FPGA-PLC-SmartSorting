# Vivado 2018.3. No bitstream or hardware programming.
set here [file normalize [file dirname [info script]]]
set fpga [file dirname $here]
set root [file dirname $fpga]
set dev xc7z010clg400-1
if {[llength $argv]} {set dev [lindex $argv 0]}
set dest $fpga/vivado/$dev
set reports $root/docs/multi/validation/accel/$dev
file mkdir $reports
create_project -force sorter $dest -part $dev
add_files [list $fpga/rtl/fpga_plc_bridge.v $fpga/rtl/stream/cnn_stage.sv $fpga/rtl/stream/stream_sort.sv $fpga/rtl/stream/sorting_pl.sv]
add_files [glob $fpga/rtl/stream/mem/*.mem]
add_files -fileset constrs_1 $here/stream.xdc
add_files -fileset sim_1 $fpga/tb/tb_stream.sv
add_files -fileset sim_1 $here/frame.mem
set_property top sorting_pl [get_filesets sources_1]
set_property top tb_stream [get_filesets sim_1]
set_property xsim.simulate.runtime all [get_filesets sim_1]
update_compile_order -fileset sources_1
update_compile_order -fileset sim_1
launch_runs synth_1 -jobs 4
wait_on_run synth_1
open_run synth_1
report_utilization -file $reports/synthesis.rpt
close_design
launch_runs impl_1 -to_step route_design -jobs 4
wait_on_run impl_1
open_run impl_1
report_utilization -file $reports/utilization.rpt
report_timing_summary -delay_type min_max -report_unconstrained -file $reports/timing.rpt
report_route_status -file $reports/routing.rpt
report_drc -file $reports/drc.rpt
exit
