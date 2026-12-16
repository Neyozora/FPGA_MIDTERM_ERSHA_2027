# ==============================================================================
# Vivado GUI Project Creator — Project 1 (Fashion-MNIST 2-Layer CNN)
# Target Board: Spartan-7 ZERO7 (xc7s25csga225-1)
# Usage on Ubuntu:
#   vivado -source create_proj_gui_m1.tcl
# ==============================================================================

set script_dir [file dirname [file normalize [info script]]]
set proj_name  "zero7_cnn_m1"
set proj_dir   "${script_dir}/vivado_proj"
set part_name  "xc7s25csga225-1"
set top_module "zero7_top_m1"

create_project -force $proj_name $proj_dir -part $part_name

set rtl_files [glob -nocomplain "${script_dir}/rtl/*.v"]
add_files -norecurse $rtl_files

set mem_files [glob -nocomplain "${script_dir}/mem/*.mem"]
add_files -fileset sources_1 -norecurse $mem_files
foreach mf $mem_files {
    if {[catch {set_property file_type {Memory Initialization Files} [get_files $mf]}]} {
        catch {set_property file_type {Memory File} [get_files $mf]}
    }
}
set_property include_dirs [list "${script_dir}/mem"] [current_fileset]

add_files -fileset constrs_1 -norecurse "${script_dir}/constraints/Zero7_m1.xdc"

set_property top $top_module [current_fileset]
update_compile_order -fileset sources_1

puts "Project ${proj_name} created at ${proj_dir}. You can now run Synthesis / Implementation / Generate Bitstream from the Vivado GUI."
