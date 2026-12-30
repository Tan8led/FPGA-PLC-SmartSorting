set here [file normalize [file dirname [info script]]]
open_project $here/../vivado/xc7z010clg400-1/sorter.xpr
puts "Device [get_property PART [current_project]] top [get_property top [get_filesets sources_1]] simulation [get_property top [get_filesets sim_1]]"
launch_simulation -mode behavioral
close_sim
close_project
exit
