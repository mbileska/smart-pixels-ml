# Usage: vivado -mode batch -source weighted_vivado.tcl -tclargs rtl_dir part period threads
if {$argc != 4} {
    error "Expected RTL directory, FPGA part, clock period in ns and thread count"
}
lassign $argv rtl_dir part period threads
set_param general.maxThreads $threads

read_verilog [file join $rtl_dir conv_features.v]
read_verilog -sv [file join $rtl_dir weighted_top.sv]
read_verilog -sv [file join $rtl_dir weighted_benchmark.sv]
set xdc [open benchmark.xdc w]
puts $xdc [format {create_clock -name clk -period %s [get_ports clk]} $period]
close $xdc
read_xdc benchmark.xdc
synth_design -top weighted_benchmark -part $part -mode out_of_context -flatten_hierarchy rebuilt -max_dsp 0
report_utilization -file utilization_synth.rpt
report_timing_summary -file timing_synth.rpt

opt_design
place_design
route_design
report_route_status -file route_status.rpt
if {![report_route_status -boolean_check ROUTED_FULLY]} {
    error "Benchmark did not route fully; see route_status.rpt"
}
report_utilization -file utilization_route.rpt
report_timing_summary -file timing_route.rpt

set paths [get_timing_paths -from [all_registers -clock clk] -to [all_registers -clock clk] -delay_type max -max_paths 1]
if {[llength $paths] != 1} {
    error "Expected a constrained register-to-register path in the routed benchmark"
}
set path [lindex $paths 0]
set utilization_file [open utilization_route.rpt r]
set utilization [read $utilization_file]
close $utilization_file
foreach {resource variable} {LUTs lut Registers ff} {
    set pattern [format {\|[ \t]+CLB %s\*?[ \t]*\|[ \t]*([0-9,]+)[ \t]*\|} $resource]
    if {![regexp $pattern $utilization ignored used]} {
        error "Missing CLB $resource in utilization_route.rpt"
    }
    set $variable [string map {, {}} $used]
}
set dsp [llength [get_cells -quiet -hierarchical -filter {IS_PRIMITIVE == 1 && REF_NAME =~ DSP*}]]
set carry [llength [get_cells -quiet -hierarchical -filter {IS_PRIMITIVE == 1 && REF_NAME =~ CARRY*}]]
if {$dsp != 0} {
    error "The signed constant-adder design mapped to DSP cells"
}
set summary [open route_metrics.tsv w]
puts $summary [join [list $part $period $lut $ff $carry $dsp [get_property SLACK $path] \
                         [get_property DATAPATH_DELAY $path]] "\t"]
close $summary
