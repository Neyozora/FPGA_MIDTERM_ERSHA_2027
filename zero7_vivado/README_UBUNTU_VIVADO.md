# Spartan-7 ZERO7 Vivado Package (Ubuntu Dual-Boot Ready)

**Author:** Ersha Anandita Larasati / 101022300072  
**Target FPGA:** AMD/Xilinx Spartan-7 **ZERO7** (`xc7s25csga225-1`, 20 MHz on-board clock)

This archive contains ready-to-synthesize Vivado projects for **both** CNN accelerators ported from Intel Cyclone V (DE10-Standard) to **Spartan-7 ZERO7**:

| Folder | Model | Top Module | Constraints | Estimated BRAM (of 45) |
|---|---|---|---|---|
| `project1_fashion_mnist/` | Project 1: Fashion-MNIST 2-Layer INT8 CNN (`32×32×1`) | `zero7_top_m1` | `constraints/Zero7_m1.xdc` | ~7.5 BRAM36 (~17%) |
| `project2_cifar10/` | Project 2: CIFAR-10 4-Layer Parallel INT8 CNN (`32×32×3` RGB) | `zero7_top_m2` | `constraints/Zero7_m2.xdc` | ~35.5 BRAM36 (~79%) |

> All Intel `(* ramstyle = "M10K" *)` / `(* ramstyle = "MLAB" *)` attributes have been converted to Xilinx `(* ram_style = "block" *)` / `(* ram_style = "distributed" *)`, and all `.mem` files are registered as Vivado `Memory File` sources so `$readmemh(...)` resolves automatically during synthesis.

---

## 1. Quick Start on Ubuntu (Batch Build -> `.bit`)

Copy `zero7_vivado_bundle.zip` from your flash disk to your Ubuntu home directory, then run:

```bash
unzip zero7_vivado_bundle.zip -d ~/zero7_vivado
cd ~/zero7_vivado

# Fix line endings & make scripts executable
chmod +x project1_fashion_mnist/run_vivado_m1.sh project2_cifar10/run_vivado_m2.sh

# Build Project 1 (Fashion-MNIST) -> output_bitstream/zero7_top_m1.bit
./project1_fashion_mnist/run_vivado_m1.sh

# OR Build Project 2 (CIFAR-10) -> output_bitstream/zero7_top_m2.bit
./project2_cifar10/run_vivado_m2.sh
```

After completion, each project outputs:
- `output_bitstream/zero7_top_m1.bit` (or `zero7_top_m2.bit`)
- `output_bitstream/utilization_post_synth.rpt`
- `output_bitstream/utilization_post_impl.rpt`
- `output_bitstream/timing_summary_post_impl.rpt`
- `output_bitstream/power_post_impl.rpt`

---

## 2. Open in Vivado GUI (Optional)

If you prefer clicking **Run Synthesis -> Run Implementation -> Generate Bitstream** inside the Vivado GUI:

```bash
source /tools/Xilinx/Vivado/*/settings64.sh   # adjust path if needed

# Project 1 GUI:
vivado -source ~/zero7_vivado/project1_fashion_mnist/create_proj_gui_m1.tcl

# Project 2 GUI:
vivado -source ~/zero7_vivado/project2_cifar10/create_proj_gui_m2.tcl
```

---

## 3. Pin Mapping (`Zero7.xdc` & `raspi-zer07_button.py`)

Both wrappers (`zero7_top_m1` and `zero7_top_m2`) use the exact pins from the official ZERO7 XDC:

| Signal | ZERO7 Pin | Function |
|---|---|---|
| `clk` | `B13` | 20 MHz on-board oscillator (`period 50.00 ns`) |
| `btn` | `R4` | On-board button: press to cycle to next pre-loaded test image (0..9) and run inference |
| `rp_gpio27` | `A4` | Raspberry Pi GPIO 27 input (driven by `raspi/raspi-zer07_button.py`): rising edge triggers next image inference |
| `rp_gpio17` | `A3` | Inference `done` status output back to Raspberry Pi GPIO 17 |
| `led_left` | `R3` | ON when inference is complete (`done_latched`) |
| `led_right` | `R2` | 1 Hz heartbeat LED (confirms 20 MHz clock & bitstream active) |
| `led_rgb` | `N1` | Blinks during inference, then reflects `predicted_class[0]` |
| `pmod1_1..4` | `D15, E15, F15, G15` | 4-bit binary `predicted_class[3:0]` (`0..9`) |
| `pmod1_5` | `E13` | `done_latched` flag |
| `pmod1_6..8` | `E14, F14, G14` | Current test image index `img_idx[2:0]` |

> **Note:** On power-up, the FPGA automatically loads image `0` and runs the first inference immediately so LEDs and PMOD show a valid result without needing a button press. Pressing `btn` or running `python3 raspi/raspi-zer07_button.py` on the Raspberry Pi cycles through images `0..9`.
