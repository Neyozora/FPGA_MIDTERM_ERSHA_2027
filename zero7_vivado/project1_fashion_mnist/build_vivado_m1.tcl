# ==============================================================================
# Vivado Batch Build Script — Project 1 (Fashion-MNIST 2-Layer CNN)
# Target Board: Spartan-7 ZERO7 (xc7s25csga225-1)
# Usage on Ubuntu:
#   vivado -mode batch -source build_vivado_m1.tcl
# ==============================================================================

set script_dir [file dirname [file normalize [info script]]]
set proj_name  "zero7_cnn_m1"
set proj_dir   "${script_dir}/vivado_proj"
set part_name  "xc7s25csga225-1"
set top_module "zero7_top_m1"

file mkdir "${script_dir}/output_bitstream"

# Create project
create_project -force $proj_name $proj_dir -part $part_name

# Add Verilog RTL sources
set rtl_files [glob -nocomplain "${script_dir}/rtl/*.v"]
add_files -norecurse $rtl_files

# Add Memory Initialization (.mem) files (version-independent Vivado handling)
set mem_files [glob -nocomplain "${script_dir}/mem/*.mem"]
add_files -fileset sources_1 -norecurse $mem_files
foreach mf $mem_files {
    if {[catch {set_property file_type {Memory Initialization Files} [get_files $mf]}]} {
        catch {set_property file_type {Memory File} [get_files $mf]}
    }
}
set_property include_dirs [list "${script_dir}/mem"] [current_fileset]

# Add XDC constraints
add_files -fileset constrs_1 -norecurse "${script_dir}/constraints/Zero7_m1.xdc"

# Set top module
set_property top $top_module [current_fileset]
update_compile_order -fileset sources_1

# Run Synthesis
launch_runs synth_1 -jobs 4
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] != "100%"} {
    error "Synthesis failed for ${proj_name}!"
}

# Export post-synthesis utilization
open_run synth_1
report_utilization -file "${script_dir}/output_bitstream/utilization_post_synth.rpt"

# Run Implementation & Bitstream
launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] != "100%"} {
    error "Implementation or Bitstream generation failed for ${proj_name}!"
}

# Export post-implementation reports & copy .bit
open_run impl_1
report_utilization    -file "${script_dir}/output_bitstream/utilization_post_impl.rpt"
report_timing_summary -file "${script_dir}/output_bitstream/timing_summary_post_impl.rpt"
report_power          -file "${script_dir}/output_bitstream/power_post_impl.rpt"

set bit_file "${proj_dir}/${proj_name}.runs/impl_1/${top_module}.bit"
if {[file exists $bit_file]} {
    file copy -force $bit_file "${script_dir}/output_bitstream/${top_module}.bit"
    puts "SUCCESS: Bitstream generated at ${script_dir}/output_bitstream/${top_module}.bit"
} else {
    error "Expected bitstream not found at ${bit_file}"
}

close_project
