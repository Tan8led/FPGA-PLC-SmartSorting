# Standalone demonstration with a single RGB565 input. The GUI uses tb_server instead.
set here [file normalize [file dirname [info script]]]
set fpga [file dirname $here]
set root [file dirname $fpga]
set dev xc7z010clg400-1
foreach tag {fast tiny} {
    create_project -force line_$tag $fpga/vivado/parallel_$tag -part $dev
    add_files [list $fpga/rtl/fpga_plc_bridge.v $here/$tag/cnn_stage.sv $here/$tag/stream_sort.sv $fpga/rtl/stream/sorting_pl.sv]
    add_files [glob $here/$tag/mem/*.mem]
    add_files -fileset constrs_1 $fpga/accelerated/stream.xdc
    add_files -fileset sim_1 [list $fpga/tb/tb_stream.sv $fpga/accelerated/frame.mem]
    set_property top sorting_pl [get_filesets sources_1]
    set_property top tb_stream [get_filesets sim_1]
    set_property xsim.simulate.runtime all [get_filesets sim_1]
    update_compile_order -fileset sources_1
    update_compile_order -fileset sim_1
    launch_simulation -mode behavioral
    close_sim
    file copy -force $fpga/vivado/parallel_$tag/line_$tag.sim/sim_1/behav/xsim/simulate.log $root/docs/multi/validation/parallel/${tag}_project.log
    close_project
}
exit
