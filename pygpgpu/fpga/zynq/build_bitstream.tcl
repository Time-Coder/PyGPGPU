# build_bitstream.tcl -- package an HLS .xo into a Zynq-7020 bitstream and write the
# address map the board agent needs.
#
# Run in Vivado (batch):
#   vivado -mode batch -source build_bitstream.tcl -tclargs <part> <xo> <outdir> <board_part>
#
#   part        the FPGA part, e.g. xc7z020clg400-1
#   xo          the .xo PyGPGPU's fpga backend compiled for that part
#   outdir      where the .bit and the register-map JSON files land
#   board_part  a Vivado board part (e.g. digilentinc.com:zybo-z7-20:part0:1.1), empty
#               for none; when given, the Zynq PS preset (DDR, MIO, clocks) comes from
#               the board files (installable with "Add Design Tools" / the boards store)
#
# What it builds:
#   processing_system7 (PS)        --  ARM + DDR controller + the AXI ports
#       M_AXI_GP0  (master)  -->  axi_ctrl (axi_interconnect)  -->  s_axi_control
#                                                             -->  s_axi_control_r
#   the HLS kernel (m_axi_gmem*) -->  axi_mem (axi_interconnect) -->  S_AXI_HP0 of the PS
#   a processor_reset
#
# A block design cannot connect one master to two slaves, or several masters to one
# slave, without an interconnect: validate_bd_design rejects both. So the PS's
# M_AXI_GP0 drives the two AXI-Lite control slaves through one `axi_interconnect`, and
# every `m_axi_*` master of the kernel reaches S_AXI_HP0 through a second
# `axi_interconnect` (the PS's HP0 is a single slave port).
#
# The kernel's `m_axi` master ports read and write PS DDR directly through HP0, so the
# agent on the ARM needs no AXI DMA: it copies buffers into the DDR scratch region at a
# physical address (--ddr on the agent) and writes that address into the control_r
# registers. The build prints the three addresses the agent takes:
#   control_base, control_r_base, the HP0-accessible DDR scratch base.
#
# This script is a template: adjust the clock/reset and the AXI address ranges to the
# board (and mind the PS's DDR is in use by Linux -- pick a reserved scratch region
# through the device tree, e.g. a `memory` node carve-out or `reserved-memory`).

if {[llength $argv] < 3} {
    puts "usage: build_bitstream.tcl <part> <xo> <outdir> \[board_part\]"
    exit 1
}
set part [lindex $argv 0]
set xo [lindex $argv 1]
set outdir [lindex $argv 2]
set board_part [lindex $argv 3]
set top [file rootname [file tail $xo]]
file mkdir $outdir

create_project -force pygpgpu_zynq $outdir/build -part $part
if {$board_part ne ""} {
    set_property board_part $board_part [current_project]
}

# The HLS IP: the .xo is a packaged IP that Vivado can read as a file.
add_files $xo
set xo_obj [get_files [file tail $xo]]
if {[llength $xo_obj] == 0} {
    puts "ERROR: cannot read $xo as an IP file"
    exit 1
}

# The kernel's IP name and the names of its AXI-Lite and m_axi bundles come from the
# .xo's component.xml (port names `s_axi_control`, `s_axi_control_r`, `m_axi_gmem0..`).
set ip_vlnv [get_property IP_NAME $xo_obj]
set kernel_ip "xilinx.com:hls:${top}:1.0"

# --- block design ---------------------------------------------------------
create_bd_design "zynq_hls"
set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 ps]
if {$board_part ne ""} {
    apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \
        -config {make_external "FIXED_IO, DDR" apply_board_preset "1"} $ps
} else {
    # No board files: turn on the ports the design needs; the PS preset/DDR config
    # must be set by hand for the board (or pass a board_part).
    set_property -dict [list \
        CONFIG.PCW_USE_M_AXI_GP0 {1} \
        CONFIG.PCW_USE_S_AXI_HP0 {1} \
    ] $ps
}
set_property -dict [list CONFIG.PCW_USE_M_AXI_GP0 {1} CONFIG.PCW_USE_S_AXI_HP0 {1}] $ps

set hls [create_bd_cell -type ip -vlnv $kernel_ip hls_0]

# --- control path: PS M_AXI_GP0 -> axi_interconnect -> s_axi_control + s_axi_control_r
set ctrl_ic [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 axi_ctrl]
set_property -dict [list CONFIG.NUM_MI {2} CONFIG.NUM_SI {1}] $ctrl_ic
connect_bd_intf_net -intf_net ps_gp0 [get_bd_intf_pins ps/M_AXI_GP0] \
    [get_bd_intf_pins axi_ctrl/S00_AXI]
connect_bd_intf_net -intf_net ctrl_s0 [get_bd_intf_pins axi_ctrl/M00_AXI] \
    [get_bd_intf_pins hls_0/s_axi_control]
connect_bd_intf_net -intf_net ctrl_s1 [get_bd_intf_pins axi_ctrl/M01_AXI] \
    [get_bd_intf_pins hls_0/s_axi_control_r]

# --- data path: every m_axi_gmem* master -> axi_interconnect -> PS S_AXI_HP0
set m_axi_ports {}
foreach intf [get_bd_intf_pins -of_objects $hls -filter {MODE == Master && VLNV =~ *axi*}] {
    set name [get_property NAME $intf]
    if {[string match "m_axi_*" $name]} {
        lappend m_axi_ports $name
    }
}
set m_axi_count [llength $m_axi_ports]
if {$m_axi_count > 0} {
    set mem_ic [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 axi_mem]
    set_property -dict [list CONFIG.NUM_MI {1} CONFIG.NUM_SI $m_axi_count] $mem_ic
    set index 0
    foreach name $m_axi_ports {
        set si [format "S%02d_AXI" $index]
        connect_bd_intf_net -intf_net "m_axi_${index}" \
            [get_bd_intf_pins hls_0/$name] [get_bd_intf_pins axi_mem/$si]
        incr index
    }
    connect_bd_intf_net -intf_net mem_hp0 [get_bd_intf_pins axi_mem/M00_AXI] \
        [get_bd_intf_pins ps/S_AXI_HP0]
}

# Clocks and resets: one fabric clock from the PS drives the kernel and the interconnects.
set clk [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 rst]
connect_bd_net [get_bd_pins ps/FCLK_CLK0] [get_bd_pins hls_0/ap_clk] \
    [get_bd_pins rst/slowest_sync_clk] [get_bd_pins axi_ctrl/ACLK] \
    [get_bd_pins axi_ctrl/S00_ACLK] [get_bd_pins axi_ctrl/M00_ACLK] \
    [get_bd_pins axi_ctrl/M01_ACLK]
connect_bd_net [get_bd_pins ps/FCLK_RESET0_N] [get_bd_pins rst/ext_reset_in]
connect_bd_net [get_bd_pins rst/peripheral_aresetn] [get_bd_pins hls_0/ap_rst_n] \
    [get_bd_pins axi_ctrl/ARESETN] [get_bd_pins axi_ctrl/S00_ARESETN] \
    [get_bd_pins axi_ctrl/M00_ARESETN] [get_bd_pins axi_ctrl/M01_ARESETN]
if {$m_axi_count > 0} {
    connect_bd_net [get_bd_pins ps/FCLK_CLK0] [get_bd_pins axi_mem/ACLK] \
        [get_bd_pins axi_mem/M00_ACLK]
    connect_bd_net [get_bd_pins rst/peripheral_aresetn] [get_bd_pins axi_mem/ARESETN] \
        [get_bd_pins axi_mem/M00_ARESETN]
    set index 0
    foreach name $m_axi_ports {
        set si [format "S%02d_AXI" $index]
        connect_bd_net [get_bd_pins ps/FCLK_CLK0] [get_bd_pins axi_mem/${si}_ACLK]
        connect_bd_net [get_bd_pins rst/peripheral_aresetn] \
            [get_bd_pins axi_mem/${si}_ARESETN]
        incr index
    }
}

# Address assignment: let Vivado place each AXI-Lite slave and every m_axi port, then
# read the bases back. Each m_axi port's address segment (into the PS DDR) is printed
# so the address map is visible and validated.
assign_bd_address
set control_base [get_property OFFSET [get_bd_addr_segs ps/Data/SEG_hls_0_Reg]]
set control_r_base [get_property OFFSET [get_bd_addr_segs ps/Data/SEG_hls_0_Reg_r]]
puts "M_AXI_PORTS=$m_axi_ports"
foreach name $m_axi_ports {
    set segs [get_bd_addr_segs -of_objects [get_bd_intf_pins hls_0/$name]]
    foreach seg $segs {
        set range [get_property RANGE $seg]
        set base [get_property OFFSET $seg]
        puts "ADDR_MAP=$name:$base:$range"
    }
}

validate_bd_design
save_bd_design
make_wrapper -files [get_files zynq_hls.bd] -top
add_files -norecurse [glob $outdir/build/pygpgpu_zynq.srcs/sources_1/bd/zynq_hls/hdl/zynq_hls_wrapper.v]
set_property top zynq_hls_wrapper [current_fileset]
# The kernel's address map the agent reads: one JSON per kernel name.
set map_json [file join $outdir "${top}.json"]
set fh [open $map_json w]
puts $fh "{\"control_base\": \"$control_base\", \"control_r_base\": \"$control_r_base\"}"
close $fh
puts "CONTROL_BASE=$control_base"
puts "CONTROL_R_BASE=$control_r_base"
puts "MAP_JSON=$map_json"

launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
set bit [glob $outdir/build/pygpgpu_zynq.runs/impl_1/*.bit]
file copy -force [lindex $bit 0] [file join $outdir "${top}.bit"]
puts "BITSTREAM=[file join $outdir "${top}.bit"]"
