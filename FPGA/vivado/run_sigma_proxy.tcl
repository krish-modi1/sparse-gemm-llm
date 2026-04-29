# Usage examples:
# vivado -mode batch -source vivado/run_sigma_proxy.tcl -tclargs xc7a200tfbg484-1
# vivado -mode batch -source vivado/run_sigma_proxy.tcl -tclargs xczu7ev-ffvc1156-2-e

set part_name "xc7a200tfbg484-1"
if {$argc >= 1} {
    set part_name [lindex $argv 0]
}

set proj_name "sigma_proxy_vivado"
set proj_dir  "vivado_out/$proj_name"
set rpt_dir   "$proj_dir/reports"
file mkdir $proj_dir
file mkdir $rpt_dir

create_project $proj_name $proj_dir -part $part_name -force

add_files [glob -nocomplain rtl_proxy/*.v]
add_files -fileset constrs_1 vivado/sigma_proxy.xdc
set_property top sigma_proxy_top [current_fileset]
update_compile_order -fileset sources_1

launch_runs synth_1 -jobs 8
wait_on_run synth_1
open_run synth_1
report_utilization -file "$rpt_dir/utilization_post_synth.rpt"
report_timing_summary -file "$rpt_dir/timing_post_synth.rpt"

launch_runs impl_1 -to_step route_design -jobs 8
wait_on_run impl_1
open_run impl_1
report_utilization -file "$rpt_dir/utilization_post_impl.rpt"
report_timing_summary -file "$rpt_dir/timing_post_impl.rpt"
report_power -file "$rpt_dir/power_post_impl.rpt"

puts "Done. Reports in $rpt_dir"
puts "Open GUI for screenshot: vivado $proj_dir/$proj_name.xpr"
