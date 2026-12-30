# 50 MHz PL clock. Generic synchronous port budgets, not board pin assignments.
create_clock -name pl50 -period 20.000 [get_ports clk]
set_input_delay -clock pl50 -max 2.000 [get_ports {rst_n flush_req pixel[*] pixel_valid}]
set_input_delay -clock pl50 -min 0.500 [get_ports {rst_n flush_req pixel[*] pixel_valid}]
set_output_delay -clock pl50 -max 2.000 [all_outputs]
set_output_delay -clock pl50 -min -0.500 [all_outputs]
