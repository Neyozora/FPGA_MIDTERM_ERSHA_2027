## Spartan-7 ZERO7 Constraints for Project 1 (zero7_top_m1)
## Target device: xc7s25csga225-1

## Configuration Bank Voltage (Spartan-7 3.3V)
set_property CFGBVS VCCO [current_design]
set_property CONFIG_VOLTAGE 3.3 [current_design]

## Clock (20 MHz, 3.3V)
set_property -dict { PACKAGE_PIN B13    IOSTANDARD LVCMOS33 } [get_ports { clk }];
create_clock -add -name sys_clk_pin -period 50.00 -waveform {0 25} [get_ports { clk }];

## On-board Button
set_property -dict { PACKAGE_PIN R4     IOSTANDARD LVCMOS33 } [get_ports { btn }];

## On-board LEDs
set_property -dict { PACKAGE_PIN N1     IOSTANDARD LVCMOS33 } [get_ports { led_rgb }];
set_property -dict { PACKAGE_PIN R3     IOSTANDARD LVCMOS33 } [get_ports { led_left }];
set_property -dict { PACKAGE_PIN R2     IOSTANDARD LVCMOS33 } [get_ports { led_right }];

## ZERO7 <-> Raspberry Pi GPIO
set_property -dict { PACKAGE_PIN A4     IOSTANDARD LVCMOS33 } [get_ports { rp_gpio27 }];
set_property -dict { PACKAGE_PIN A3     IOSTANDARD LVCMOS33 } [get_ports { rp_gpio17 }];

## ZERO7 Left PMOD J1 (predicted_class[3:0], done, img_idx[2:0])
set_property -dict { PACKAGE_PIN D15    IOSTANDARD LVCMOS33 } [get_ports { pmod1_1 }];
set_property -dict { PACKAGE_PIN E15    IOSTANDARD LVCMOS33 } [get_ports { pmod1_2 }];
set_property -dict { PACKAGE_PIN F15    IOSTANDARD LVCMOS33 } [get_ports { pmod1_3 }];
set_property -dict { PACKAGE_PIN G15    IOSTANDARD LVCMOS33 } [get_ports { pmod1_4 }];
set_property -dict { PACKAGE_PIN E13    IOSTANDARD LVCMOS33 } [get_ports { pmod1_5 }];
set_property -dict { PACKAGE_PIN E14    IOSTANDARD LVCMOS33 } [get_ports { pmod1_6 }];
set_property -dict { PACKAGE_PIN F14    IOSTANDARD LVCMOS33 } [get_ports { pmod1_7 }];
set_property -dict { PACKAGE_PIN G14    IOSTANDARD LVCMOS33 } [get_ports { pmod1_8 }];
