#set page(
  paper: "a4",
  margin: (top: 20mm, bottom: 20mm, left: 18mm, right: 18mm),
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 8.5pt, fill: luma(100))
      #grid(
        columns: (1fr, 1fr),
        align(left)[30th LSI Design Contest — CNN FPGA Implementation Report],
        align(right)[XC7S25 ZERO7 & DE10-Standard],
      )
      #line(length: 100%, stroke: 0.4pt + luma(180))
    ]
  },
  footer: context {
    set text(size: 8.5pt, fill: luma(100))
    align(center)[Page #counter(page).display("1 of 1", both: true)]
  },
)

#set text(font: ("Liberation Sans", "DejaVu Sans"), size: 10pt, lang: "en")
#set par(justify: true, leading: 0.62em)
#set heading(numbering: "1.1")

#show heading.where(level: 1): it => {
  v(0.5em)
  set text(size: 13pt, weight: "bold", fill: rgb("#1e3a8a"))
  block(below: 0.5em)[#it #v(0.15em) #line(length: 100%, stroke: 0.8pt + rgb("#1e3a8a"))]
}

#show heading.where(level: 2): it => {
  v(0.35em)
  set text(size: 11pt, weight: "bold", fill: rgb("#1e293b"))
  block(below: 0.35em)[#it]
}

// =============================================================================
// INFO PAGE (Cover / Team Registration Sheet)
// =============================================================================
#align(center)[
  #v(1.2em)
  #text(size: 11pt, weight: "bold", fill: rgb("#475569"))[30TH LSI DESIGN CONTEST IN OKINAWA / HOKKAIDO (2027)]
  #v(0.4em)
  #text(size: 20pt, weight: "bold", fill: rgb("#0f172a"))[
    Real-Time INT8 Parallel CNN Image Classification Accelerator on Spartan-7 ZERO7 & Cyclone V SoC FPGA
  ]
  #v(0.5em)
  #text(size: 10.5pt, fill: rgb("#334155"))[
    Technical Implementation Report (ECE5760-Style Engineering Format)
  ]
  #v(1.2em)
]

#rect(fill: rgb("#f8fafc"), stroke: 0.8pt + rgb("#cbd5e1"), radius: 4pt, inset: 12pt)[
  #text(size: 11pt, weight: "bold", fill: rgb("#1e3a8a"))[Team & Contest Registration Information]
  #v(0.5em)
  #table(
    columns: (32%, 68%),
    stroke: 0.5pt + rgb("#cbd5e1"),
    inset: 6pt,
    [*Team Name*], [-],
    [*Contest Class & Level*], [Class 1: Image Classification Class / Level 2 (Hardware Parallel CNN)],
    [*Target Contest Board*], [ZERO7 (AMD/Xilinx Spartan-7 `xc7s25csga225-1`, 20 MHz) + Raspberry Pi],
    [*Reference Prototyping Board*], [Terasic DE10-Standard (Intel Cyclone V SX SoC `5CSXFC6D6F31C6`, 50 MHz)],
    [*Primary Contact / Email*], [-],
    [*GitHub Repository*], [https://github.com/Neyozora/FPGA_MIDTERM_ERSHA_2027],
    [*Live Hardware Demo Video*], [https://youtu.be/YS-j4T1NPcs?si=2JQ-X-RQuT5jg2mV],
  )
  #v(0.6em)
  #text(size: 10pt, weight: "bold", fill: rgb("#1e3a8a"))[Team Member]
  #v(0.3em)
  #table(
    columns: (8%, 34%, 22%, 22%, 14%),
    stroke: 0.5pt + rgb("#cbd5e1"),
    inset: 5pt,
    [*No*], [*Full Name*], [*Student ID (NIM)*], [*School / Grade*], [*T-Shirt*],
    [1], [*Ersha Anandita Larasati*], [`101022300072`], [Undergraduate / Yr 4], [-],
  )
]

#v(0.8em)
#rect(fill: rgb("#eff6ff"), stroke: 0.6pt + rgb("#93c5fd"), radius: 4pt, inset: 10pt)[
  *Executive Summary:* We present an end-to-end, zero-DDR, bit-exact INT8 Convolutional Neural Network (CNN) accelerator designed for `32×32` RGB image classification (`CIFAR-10`, covering the 4 contest animal classes _cat, dog, deer, horse_ as well as all 10 CIFAR-10 categories). Using BatchNorm-folded Per-Channel Quantization-Aware Training (QAT) and a 2-line shift-register line buffer feeding a `4×9 = 36` parallel INT8 MAC array (`Po = 4`), our 4-layer CNN (`61,162` parameters) achieves *83.54% pure INT8 test accuracy* (`84.00%` on 100 hardware test vectors, `100/100` bit-exact parity in both ModelSim 10.5b and Vivado 2025.2 XSim) with *< 0.1%* quantization drop, completing one image in *202,538 cycles* (*10.13 ms / 98.7 FPS* at ZERO7's 20 MHz clock; *4.05 ms / 246.9 FPS* at 50 MHz). Post-implementation synthesis in *AMD Vivado 2025.2* targeting *Spartan-7 ZERO7 (`xc7s25csga225-1`)* closes timing with *0 errors*, *0 `[Synth 8-4445]` warnings*, *5,637 LUTs (38.61%)*, *1,791 FFs (6.13%)*, *35.0 BRAM36 (77.78%)*, *10 DSP48E1 (12.50%)*, *WNS = +27.536 ns* (*Fmax = 44.52 MHz*), and *0.081 W* total on-chip power (*0.82 mJ/inference*), verified live on physical ZERO7 + Raspberry Pi 5 hardware.
]

#pagebreak()

// =============================================================================
// SECTION 1: TASK & DESIGN GOALS (5%)
// =============================================================================
= Task & Design Goals

== Problem Statement & Contest Specification
The LSI Design Contest (Class 1: Image Classification) requires real-time embedded classification of `32×32` color images (`cat`, `dog`, `deer`, `horse` — a 4-class animal subset of CIFAR-10) on the *Spartan-7 ZERO7* board (`xc7s25csga225-1`) paired with a Raspberry Pi host via the 40-pin GPIO header.

To ensure generality and maximum accuracy without sacrificing hardware simplicity, our accelerator processes full `32×32×3` native RGB frames in signed INT8 format (`[-128, 127]`) and evaluates all 10 CIFAR-10 logits (`cat = class 3`, `deer = class 4`, `dog = class 5`, `horse = class 7`). Restricting inference to the 4 contest animal classes requires only masking the final 4-entry `argmax` comparison without retraining or altering the convolutional datapath.

== Quantitative Design Targets & Project 1 vs. Project 2 Specifications
#table(
  columns: (22%, 22%, 28%, 28%),
  stroke: 0.5pt + rgb("#cbd5e1"),
  inset: 4.5pt,
  [*Specification*], [*Target Goal*], [*Project 1 (Method 1 Baseline)*], [*Project 2 (Method 2 Parallel)*],
  [Dataset & Input], [`32×32` image (`≤ 3` ch)], [Fashion-MNIST `32×32×1` Grayscale (`1,024` B)], [CIFAR-10 `32×32×3` Native RGB (`3,072` B)],
  [Input Quantization], [0-gate INT8 conversion], [`pixel >> 1` (`[0, 127]`, 0 gates)], [`pixel - 128` (`[-128, 127]`, MSB flip)],
  [CNN Topology], [Compact on-chip CNN], [2-Layer (`Conv1 → Pool → Conv2 → GAP → FC`), `1,418` params], [4-Layer (`Conv1 → Pool → Conv2 → Pool → Conv3 → Conv4 → GAP → FC`), `61,162` params],
  [Quantization], [Pure integer dyadic], [Per-Layer Symmetric INT8 QAT], [BN-Folded Per-Channel INT8 QAT],
  [INT8 Accuracy], [`> 80%` INT8 accuracy], [*85.87%* (FP32: `86.56%`)], [*83.54%* (`84.00%` on 100 HW vectors)],
  [Compute Engine], [Pipelined INT8 MACs], [Sequential `1` MAC/cycle (`259,648` MACs)], [2-Line Buffer + `4×9 = 36` MACs (`5,161,600` MACs)],
  [Cycles & Speed], [`< 15 ms` @ `20 MHz`], [`302,978` cyc (`15.15 ms` @ 20 MHz; `6.06 ms` / `165 FPS` @ 50 MHz)], [*202,538 cyc* (*10.13 ms / 98.7 FPS* @ 20 MHz; *4.05 ms / 246.9 FPS* @ 50 MHz)],
  [On-Chip Memory], [Zero DDR; `≤ 45` BRAM36], [`31` M10K (`6%`); *9.5 / 45* XC7S25 BRAM36 (`21.11%`)], [`102` M10K (`18%`); *35.0 / 45* XC7S25 BRAM36 (`77.78%`)],
  [Logic & DSPs], [Fit `XC7S25` & Cyclone V], [*762* LUT (`5.22%`), *591* FF, *8* DSP (`10.0%`) on XC7S25], [*5,637* LUT (`38.61%`), *1,791* FF, *10* DSP (`12.5%`) on XC7S25],
  [Timing & Power], [`≥ 20 MHz`, low power], [WNS *+34.269 ns* (`63.57 MHz`), *0.068 W* (`1.03 mJ`)], [WNS *+27.536 ns* (`44.52 MHz`), *0.081 W* (`0.82 mJ`)],
  [Host & Displays], [Live demo telemetry], [DE10 VGA + ZERO7 USB-JTAG VIO + Pi 5 GPIO (`15.20 ms`)], [DE10 ARM HPS + VGA/LCD + ZERO7 RGB VIO + Pi 5 HAT],
)

// =============================================================================
// SECTION 2: ARCHITECTURE & ORIGINALITY (25%)
// =============================================================================
= Architecture & Originality

== CNN Model Topology (Method 2 vs. Method 1 Baseline)
We evolved our design across two verified architectures:
- *Method 1 (Baseline):* A 2-layer sequential Fashion-MNIST classifier (`1,418` parameters, 1 MAC/cycle, `302,978` cycles/image, `85.87%` INT8 accuracy).
- *Method 2 (Final Contest Architecture):* A 4-layer VGG-style compact RGB CNN (`61,162` parameters) with `3×3` `PAD=1` convolutions, BatchNorm folding, ReLU, `2×2` MaxPooling, 0-DSP `8×8` Global Average Pooling (GAP), and a `64→10` Fully Connected (FC) layer.

#figure(
  image("../reports/report_figures/cnn_layers_m1_m2.png", width: 99%),
  caption: [CNN layer-by-layer topology comparison for Project 1 (2-layer Fashion-MNIST, `1,418` params) and Project 2 (4-layer CIFAR-10 RGB, `61,162` params) showing exact tensor dimensions, kernel sizes, and parameter budgets.]
)

== Training, BatchNorm Folding & Per-Channel Dyadic INT8 Quantization
To guarantee *0-mismatch bit-exact parity* between PyTorch and Verilog RTL:
1. *Zero-Gate Input Quantization:* Unsigned 8-bit RGB pixels `[0, 255]` are converted to signed INT8 `[-128, 127]` via MSB inversion (`pixel ^ 8'h80`, i.e., `pixel - 128`) using zero arithmetic logic.
2. *BatchNorm Folding:* During Quantization-Aware Training (QAT), BatchNorm parameters `(gamma, beta, mu, sigma)` are folded algebraically into the convolution weights `W_fold` and biases `B_fold` prior to INT8 export, eliminating normalization hardware at inference time.
3. *Per-Channel Dyadic Requantization:* Each output filter `c` uses its own 16-bit unsigned multiplier `M_c` and 5-bit right-shift `shift_c` packed with the INT32 bias into a single 53-bit word (`q_bank`):
   $ y_q = "clamp"((("acc" + b_c) dot M_c) >> "shift"_c, 0, 127) $
   This keeps quantization degradation below *0.07%* (`83.61%` QAT FakeQuant vs. `83.54%` pure integer).

== Datapath, Parallelism & Memory Strategy
- *2-Line Shift-Register Line Buffer (`lb0`, `lb1`):* Streams one pixel per cycle from feature-map BRAMs and forms a `3×3` sliding window with automatic `PAD=1` zero boundary injection — eliminating redundant 9× BRAM reads.
- *`4×9 = 36` Parallel MAC Array (`Po = 4`):* Computes 4 output channels simultaneously per clock cycle (`w_bank0..3`, 72-bit wide = nine 8-bit weights per word), reducing cycle count by *36×* over sequential Method 1.
- *Ping-Pong 4-Bank Feature Map BRAMs:* `fmap_a0..3` (`4×4096×8b`) and `fmap_b0..3` (`4×2048×8b`) alternate read/write roles across layers, keeping 100% of activations and weights on-chip with zero external DRAM.

== Appeal Point (Novelty vs. Prior Contest Designs)
1. *1.50× Faster Yet 43.1× Larger:* Despite scaling from `1,418` to `61,162` parameters (`43.1×` capacity), our `4×9` MAC array + 2-line buffer finishes inference in `202,538` cycles vs. `302,978` cycles in the sequential baseline.
2. *0-DSP Global Average Pooling:* Keeping `8×8` spatial dimensions (`64` elements) before GAP replaces division with an exact `>> 6` arithmetic shift (`0` DSPs, `0` dividers).
3. *Bit-Exact Reproducibility:* Every layer's intermediate tensor and final INT8 logits match our NumPy integer reference model across `100/100` test images (`1,000/1,000` scores, `0` mismatches).

// =============================================================================
// SECTION 3: HARDWARE IMPLEMENTATION (25%)
// =============================================================================
= Hardware Implementation

== Block Diagram & Module Hierarchy
Both architectures follow a clean hierarchical RTL structure with dedicated ZERO7 top-level wrappers (`zero7_top_m1.v` and `zero7_top_m2.v`) instantiating the respective CNN accelerator core (`cnn_top` / `cnn_top_m2`), 10-image test ROM (`de10_images_10.mem` / `de10_images_10_m2.mem`), 20 MHz power-on reset & 1 Hz heartbeat generator, debounced button/GPIO trigger synchronizers, and LED/PMOD telemetry drivers.

#figure(
  image("../reports/report_figures/arch_block_diagram_m1.png", width: 96%),
  caption: [Method 1 (Project 1) top-level hardware architecture (`zero7_top_m1` / `cnn_top`) for Fashion-MNIST (`32×32×1`, sequential 1-MAC/cycle, `302,978` cycles).]
)

#figure(
  image("../reports/report_figures/arch_block_diagram.png", width: 96%),
  caption: [Method 2 (Project 2) top-level hardware architecture (`zero7_top_m2` / `cnn_top_m2`) for CIFAR-10 RGB (`32×32×3`, 2-line buffer + `4×9` MACs, `202,538` cycles).]
)

== Finite State Machine (FSM) & Pipeline Schedule
`cnn_top_m2` orchestrates all 7 network stages via a deterministic 16-state FSM (`S_IDLE → S_CONV1 → S_POOL1 → S_CONV2 → S_POOL2 → S_CONV3 → S_CONV4 → S_GFA → S_DONE`). Inside `conv_engine_m2`, each `(output_group, input_channel)` pass executes a 4-stage pipeline:
- *Stage 0–1 (Line Buffer & Window):* Fetches 1 pixel/cycle (`1-cycle` BRAM read latency), shifts `lb0`/`lb1`, and assembles the 9-pixel `3×3` window (`col0..2`) with boundary zero-padding.
- *Stage 2 (4×9 MAC + Partial-Sum Accumulation):* Multiplies the 9 INT8 activations by four 72-bit weight vectors (`w_bank0..3`) in parallel and accumulates into `psum_ram0..3` (`1024×32b` per bank).
- *Stage 3 (Final `ic` Requantization):* On the last input channel of a group, adds `bias0..3`, multiplies by `mult0..3`, arithmetic right-shifts by `shft0..3`, clamps to ReLU `[0, 127]`, and writes 4 channels simultaneously to `fmap_a0..3` or `fmap_b0..3`.

== Memory Organization & Precision Summary
#table(
  columns: (24%, 24%, 24%, 28%),
  stroke: 0.5pt + rgb("#cbd5e1"),
  inset: 5pt,
  [*Memory Array*], [*Dimensions*], [*Xilinx Attribute*], [*Purpose*],
  [`img_ram`], [`3072 × 8b` (3 KB)], [`ram_style = "block"`], [Active `32×32×3` RGB input],
  [`fmap_a0..3`], [`4 × 4096 × 8b` (16 KB)], [`ram_style = "block"`], [Conv1/Conv2/Conv3 outputs],
  [`fmap_b0..3`], [`4 × 2048 × 8b` (8 KB)], [`ram_style = "block"`], [Pool1/Pool2/Conv4 outputs],
  [`w_bank0..3`], [`4 × 1676 × 72b` (60 KB)], [`ram_style = "block"`], [Packed `3×3` INT8 kernel ROMs],
  [`q_bank0..3`], [`4 × 44 × 53b` (1.2 KB)], [`ram_style = "distributed"`], [Bias + `(M_c, shift_c)` LUTRAM],
  [`psum_ram0..3`], [`4 × 1024 × 32b` (16 KB)], [`ram_style = "block"`], [INT32 partial-sum scratchpad],
  [`board_img_rom`], [`30720 × 8b` (30 KB)], [`rom_style = "block"`], [10 pre-loaded CIFAR-10 images],
)

== Control Architecture (Plain FSM Sequencer + Optional Host)
The ZERO7 deployment runs *100% standalone via a plain Verilog FSM sequencer* (`zero7_top_m2`) with zero soft-CPU overhead (`0` MicroBlaze/Nios V LUTs). On power-up, the FSM automatically loads image `0` into `img_ram` and triggers `cnn_start`. Subsequent triggers from either the on-board button `btn` or Raspberry Pi `rp_gpio27` advance `img_idx` (`0..9`) and re-run inference. On our DE10-Standard prototype, an optional Dual-Core ARM Cortex-A9 HPS bridge (`0xFF200000`) was also verified to stream live images to a 24-bit RGB VGA HUD and `128×64` LCD.

// =============================================================================
// SECTION 4: VERIFICATION & IMPLEMENTATION RESULTS (30%)
// =============================================================================
= Verification & Implementation Results

== Simulation Waveforms, ModelSim & Vivado 2025.2 XSim Benchmarks (Mandatory)
Both *Project 1* (`cnn_top` / `zero7_top_m1`) and *Project 2* (`cnn_top_m2` / `zero7_top_m2`) were independently verified end-to-end across *two* RTL simulators — *ModelSim - Intel FPGA Starter Edition 10.5b* and *AMD Vivado 2025.2 XSim (`xvlog`/`xelab`/`xsim`)* — confirming 100% tool-independent portability and bit-exact integer parity:
- *Project 1 (`tb_cnn_top` / `zero7_top_m1`):* Completes Fashion-MNIST inference in *302,978 cycles* (`Conv1+ReLU1 = 86,404`, `MaxPool1 = 10,803`, `Conv2+ReLU2 = 202,804`, `GAP = 2,755`, `FC = 193`, `Argmax = 14`; `15.15 ms` @ `20 MHz`, `6.06 ms` @ `50 MHz`), achieving *11,731 / 11,731* intermediate tensor matches, *10 / 10* class sweep parity (`100 / 100` FC scores, `0` mismatches, max abs error `0`), and `zero7_top_m1` 20 MHz boot verification (`306,050` cycles = `15.303 ms` incl. 1,024-byte ROM load, `rp_gpio17 = 1`, `led_left = 1`, `pmod_done = 1`, `pred = 0`).
- *Project 2 (`tb_cnn_top_m2` / `zero7_top_m2`):* Completes 4-layer CIFAR-10 RGB inference in *202,538 cycles* (`10.13 ms` @ `20 MHz`, `4.05 ms` @ `50 MHz`), achieving *100 / 100* prediction parity and *1,000 / 1,000* INT8 score parity (`0` mismatches, `84 / 100` held-out CIFAR-10 accuracy) in Vivado 2025.2 XSim, plus `zero7_top_m2` 20 MHz boot verification (`211,754` cycles = `10.588 ms` incl. 3,072-byte ROM load, `rp_gpio17 = 1`, `led_left = 1`, `pred = 0`).

#table(
  columns: (24%, 15%, 16%, 17%, 14%, 14%),
  stroke: 0.5pt + rgb("#cbd5e1"),
  inset: 4.5pt,
  [*Vivado 2025.2 XSim Suite*], [*Clock*], [*Measured Cycles*], [*Bit-Exact Parity*], [*Sim Time / RAM*], [*Status*],
  [`tb_cnn_top` (M1 Core)], [`50 MHz`], [`302,978` / img], [`11,731/11,731` + `10/10`], [`39 s` / `337.7 MB`], [*PASS (0 err)*],
  [`tb_cnn_top_m2` (M2 Core)], [`50 MHz`], [`202,538` / img], [`100/100` (`1000/1000` sc)], [`5m57s` / `338.1 MB`], [*PASS (0 err)*],
  [`tb_zero7_top_m1` (Board)], [`20 MHz`], [`306,050` (`15.30 ms`)], [`pred=0`, `gpio17=1`], [`11.2 s` / `336.5 MB`], [*PASS (0 err)*],
  [`tb_zero7_top_m2` (Board)], [`20 MHz`], [`211,754` (`10.59 ms`)], [`pred=0`, `gpio17=1`], [`2.9 s` / `336.8 MB`], [*PASS (0 err)*],
)

#figure(
  grid(
    columns: (48%, 48%),
    gutter: 8pt,
    image("../reports/report_figures/zero7_xsim_m1_waveform.png", width: 100%),
    image("../reports/report_figures/zero7_xsim_m2_waveform.png", width: 100%),
  ),
  caption: [Real AMD Vivado 2025.2 XSim Waveform Viewer captures @ 20 MHz. Left: Project 1 (`tb_wave_m1`, `15.150625 ms` = `302,978` cyc, `pred = 0`, `score_0 = +7`). Right: Project 2 (`tb_wave_m2`, `10.128625 ms` = `202,538` cyc, 4-layer state `2 → 6 → 10 → 12 → 0`, `pred = 8`, `score_0 = +45`).]
)

#figure(
  image("../reports/report_figures/zero7_xsim_raspi_benchmark.png", width: 99%),
  caption: [Vivado 2025.2 XSim cycle/latency breakdown (left, proving Project 2 cuts cycles by `33.2%` despite `43.1×` more parameters) and live 10-run Raspberry Pi 5 ↔ Spartan-7 ZERO7 hardware handshake benchmark (`avg = 15.20 ms`, `min = 15.17 ms`, `max = 15.25 ms`, `10/10 OK`, right).]
)

#figure(
  image("../reports/simulation/modelsim_waveform.jpg", width: 98%),
  caption: [Real ModelSim 10.5b waveform capture of Project 1 (`tb_cnn_top` @ 50 MHz, `Now: 6060 us`), proving `done = 1`, `predicted_class = 0` (`T-shirt/top`, winner score `+7`), and all 10 INT8 class scores in FPGA memory.]
)

#figure(
  image("../reports/simulation/modelsim_waveform_m2.png", width: 98%),
  caption: [Real ModelSim 10.5b waveform capture of Project 2 (`tb_gui_single_m2` @ 50 MHz, `Now: 4112390 ns`), proving `GUI_RTL_CYCLES = 202538`, `done = 1`, `predicted_class = 3` (`cat`), and 4-layer progression `conv_layer_id = 0 -> 1 -> 2 -> 3` with `0` errors.]
)

#figure(
  image("../reports/simulation/fpga_10class_detections.png", width: 95%),
  caption: [Verified ModelSim RTL 10-class hardware detection outputs across all Fashion-MNIST categories (`100%` bit-exact parity with NumPy integer reference).]
)

== Validation & Held-Out Hardware Accuracy
- *Project 2 (CIFAR-10 RGB):* `83.49%` Float + Folded BN, `83.61%` QAT FakeQuant, *83.54%* Pure Integer INT8 (`-0.07%` vs. QAT), *84.00%* on 100 held-out hardware vectors (`100 / 100` prediction parity, `1,000 / 1,000` INT8 scores in ModelSim).
- *Project 1 (Fashion-MNIST Baseline):* `86.56%` FP32 test accuracy, *85.87%* Pure Integer INT8 test accuracy (`100 / 100` ModelSim prediction parity, `0` mismatches across `11,731` internal tensor elements).

#figure(
  grid(
    columns: (48%, 48%),
    gutter: 10pt,
    image("../PROJECT JUDUL  2/method2/reports_m2/int8_confusion_matrix_m2.png", width: 100%),
    image("../PROJECT JUDUL  2/method2/reports_m2/hw_vectors_100_grid_m2.png", width: 100%),
  ),
  caption: [Project 2 (CIFAR-10 RGB): INT8 confusion matrix (`83.54%`, left) and 100 hardware test vectors (`84.00%`, 100% ModelSim parity, right).]
)

#figure(
  grid(
    columns: (48%, 48%),
    gutter: 10pt,
    image("../reports/quantization/int8_confusion_matrix.png", width: 100%),
    image("../reports/dataset/samples_int8_grid.png", width: 100%),
  ),
  caption: [Project 1 (Fashion-MNIST): INT8 confusion matrix (`85.87%`, left) and `32×32` INT8 Fashion-MNIST test samples grid (`100%` ModelSim parity, right).]
)

== Measured Speed, Utilization, Timing & Power (Cyclone V vs. Spartan-7 ZERO7)
The table below compares our *measured Quartus 18.1 Cyclone V post-fit results* (`5CSXFC6D6F31C6`) side-by-side with our *measured AMD Vivado 2025.2 Spartan-7 ZERO7 (`xc7s25csga225-1`) post-implementation results* (`0` errors, `0` `[Synth 8-4445]` missing `.mem` warnings on both bitstreams):

#table(
  columns: (22%, 19%, 19%, 20%, 20%),
  stroke: 0.5pt + rgb("#cbd5e1"),
  inset: 4.5pt,
  [*Metric*], [*M1 Cyclone V (50 MHz)*], [*M2 Cyclone V (50 MHz)*], [*M1 XC7S25 ZERO7 (Measured)*], [*M2 XC7S25 ZERO7 (Measured)*],
  [Dataset / Params], [Fashion-MNIST (`1,418`)], [CIFAR-10 RGB (`61,162`)], [Fashion-MNIST (`1,418`)], [CIFAR-10 RGB (`61,162`)],
  [Cycles / Image], [`302,978`], [`202,538`], [`302,978`], [`202,538`],
  [Latency & FPS], [`6.06 ms` / `165 FPS`], [`4.05 ms` / `246.9 FPS`], [*15.15 ms / 66.0 FPS* (@ 20 MHz)], [*10.13 ms / 98.7 FPS* (@ 20 MHz)],
  [Logic (ALM / LUT)], [`804` ALMs (`2%`)], [`3,815` ALMs (`9%`)], [*762* LUTs (`5.22%` / `14,600`)], [*5,637* LUTs (`38.61%` / `14,600`)],
  [Registers (FF)], [`646`], [`3,921` (`2.3%`)], [*591* FFs (`2.02%` / `29,200`)], [*1,791* FFs (`6.13%` / `29,200`)],
  [On-Chip BRAM], [`31` M10K (`6%`)], [`102` M10K (`18%`)], [*9.5* BRAM36 (`21.11%` / `45`)], [*35.0* BRAM36 (`77.78%` / `45`)],
  [DSP Slices], [`22 / 112` (`20%`)], [`52 / 112` (`46%`)], [*8* DSP48E1 (`10.00%` / `80`)], [*10* DSP48E1 (`12.50%` / `80`)],
  [Setup Slack (WNS)], [`+5.057 ns`], [`+3.634 ns`], [*+34.269 ns* (`0` failing)], [*+27.536 ns* (`0` failing)],
  [Hold Slack (WHS)], [`+0.305 ns`], [`+0.228 ns`], [*+0.024 ns* (`0` failing)], [*+0.045 ns* (`0` failing)],
  [Achieved Fmax], [`66.92 MHz`], [`61.10 MHz`], [*63.57 MHz* (`3.18×` target)], [*44.52 MHz* (`2.23×` target)],
  [Total Power / Energy], [—], [—], [*0.068 W* (`1.03 mJ / img`)], [*0.081 W* (`0.82 mJ / img`)],
)

*Key XC7S25 Finding:* Because Vivado 2025.2 maps the small `8×8`-bit INT8 convolution products efficiently into LUT fabric while reserving DSP48E1 slices for the 32-bit dyadic requantizers (`M_c` scaling and FC MACs), Project 2 fits comfortably inside the compact Spartan-7 `xc7s25csga225-1` at *38.61% LUTs*, *77.78% BRAM36* (`33 RAMB36E1 + 4 RAMB18E1`), and only *12.50% DSP48E1* — consuming just *81 mW* total on-chip power (*17 mW* dynamic + *63 mW* static) with *+27.536 ns* positive timing margin!

#figure(
  image("../reports/report_figures/zero7_vivado_utilization_timing.png", width: 99%),
  caption: [Measured AMD Vivado 2025.2 post-implementation XC7S25 resource utilization (left) and achieved post-route `Fmax` vs. board clock targets across Spartan-7 ZERO7 (`20 MHz`) and Cyclone V DE10-Standard (`50 MHz`) (right).]
)

== Benchmark Results: Accuracy Splits, Compute Throughput & Speedup
To quantify architectural scaling rigorously, we benchmarked our 4-layer parallel engine (Method 2) against our sequential baseline (Method 1) across accuracy splits, total MAC workload, effective MACs/cycle, sustained GOP/s, and frame rate at both ZERO7 (`20 MHz`) and Cyclone V (`50 MHz` / `61.1 MHz` Fmax):

#table(
  columns: (28%, 18%, 18%, 18%, 18%),
  stroke: 0.5pt + rgb("#cbd5e1"),
  inset: 5pt,
  [*Benchmark Metric*], [*Method 1 (1-MAC, 50 MHz)*], [*Method 2 (ZERO7, 20 MHz)*], [*Method 2 (DE10, 50 MHz)*], [*Method 2 (Fmax 61.1 MHz)*],
  [Workload (MACs / img)], [`259,648` (`0.52 MOP`)], [`5,161,600` (`10.32 MOP`)], [`5,161,600` (`10.32 MOP`)], [`5,161,600` (`10.32 MOP`)],
  [Exact Hardware Cycles], [`302,978`], [`202,538`], [`202,538`], [`202,538`],
  [Effective MACs / Cycle], [`0.86`], [*25.48* (`29.7×`)], [*25.48* (`29.7×`)], [*25.48* (`29.7×`)],
  [Inference Latency], [`6.060 ms`], [`10.127 ms`], [`4.051 ms`], [`3.315 ms`],
  [Frame Rate (FPS)], [`165.0 FPS`], [*98.7 FPS*], [*246.9 FPS*], [*301.7 FPS*],
  [Sustained Throughput], [`0.086 GOP/s`], [*1.02 GOP/s*], [*2.55 GOP/s*], [*3.11 GOP/s*],
  [ModelSim Parity], [`100 / 100` (`0` err)], [`100 / 100` (`0` err)], [`100 / 100` (`0` err)], [`100 / 100` (`0` err)],
)

#table(
  columns: (28%, 18%, 18%, 18%, 18%),
  stroke: 0.5pt + rgb("#cbd5e1"),
  inset: 5pt,
  [*Method 2 INT8 Split*], [*Train (45k)*], [*Validation (5k)*], [*Test (10k)*], [*HW Vectors (100)*],
  [Pure Integer INT8 Acc.], [`87.93%`], [`84.02%`], [*83.54%*], [*84.00%* (`100/100` RTL)],
)

#figure(
  grid(
    columns: (48%, 48%),
    gutter: 8pt,
    image("../PROJECT JUDUL  2/method2/reports_m2/method1_vs_method2_chart.png", width: 100%),
    image("../PROJECT JUDUL  2/method2/reports_m2/weight_distributions_m2.png", width: 100%),
  ),
  caption: [Benchmark comparison charts. Left: Method 1 vs. Method 2 accuracy, cycle count, latency, and throughput scaling. Right: Per-channel FP32 vs. INT8 weight distributions confirming minimal quantization distortion (`< 0.1%` drop).]
)

== Hardware Synthesis, Vivado 2025.2 & Pin Planner Evidence (Project 1 & Project 2)
#figure(
  grid(
    columns: (48%, 48%),
    gutter: 8pt,
    image("../reports/report_figures/zero7_vivado_m2_summary.png", width: 100%),
    image("../reports/report_figures/zero7_vivado_m2_impl.png", width: 100%),
    image("../reports/report_figures/zero7_vivado_m1_impl.png", width: 100%),
    image("../reports/report_figures/zero7_vivado_hw_prog.png", width: 100%),
  ),
  caption: [AMD Vivado 2025.2 Ubuntu synthesis, XC7S25 silicon die floorplan, timing closure, and hardware programming proof (`xc7s25csga225-1`, `0` errors / `0` DRC / `0` missing `.mem`). Top-left: Project 2 Summary (`5,637 LUT`, `35 BRAM`, `10 DSP`, `0.081 W`, `WNS +27.536 ns`). Top-right: Project 2 XC7S25 die floorplan & Timing (`0/5,275` fail). Bottom-left: Project 1 XC7S25 die floorplan & Timing (`WNS +34.269 ns`, `0/2,090` fail). Bottom-right: Hardware Manager connected to physical `xc7s25_0` (`037C4093`).]
)

#figure(
  grid(
    columns: (48%, 48%),
    gutter: 8pt,
    image("../reports/report_figures/out_m2_synth.jpg", width: 100%),
    image("../reports/report_figures/out_m2_pins.jpg", width: 100%),
    image("../reports/report_figures/out_m1_synth.jpg", width: 100%),
    image("../reports/report_figures/out_m1_pins.jpg", width: 100%),
  ),
  caption: [Quartus Prime 18.1 synthesis compilation and Pin Planner evidence. Top: Project 2 (CIFAR-10 4-layer parallel CNN + HPS Qsys). Bottom: Project 1 (Fashion-MNIST baseline, 804 ALMs = 2%).]
)

// =============================================================================
// SECTION 5: SYSTEM INTEGRATION & DEMO (10%)
// =============================================================================
= System Integration & Demo

== Raspberry Pi 5 ↔ ZERO7 HAT Hardware Protocol & Live Benchmark
Integration with our physical *Raspberry Pi 5* (`Ubuntu 24.04.3 LTS`, `lgpio` on `/dev/gpiochip4`) was verified directly over the ZERO7 40-pin HAT header using the official `ZERO7FPGA_Connection-table_261109_001.pdf` pinout:
- *Verified Trigger / Done Handshake (`rp_gpio27` → `A4`, `rp_gpio17` ← `A3`):* Running `raspi_zero7_trigger.py --bench 10` on the physical Raspberry Pi 5 achieved *10 / 10 PASSED* hardware inferences with *min = 15.17 ms*, *avg = 15.20 ms*, *max = 15.25 ms* (within *0.05 ms* of the exact `15.15 ms` FPGA compute latency @ 20 MHz!).
- *Q-SPARC ZERO7 Hardware Verification:* Verified boot-time auto-polarity detection across all 4 board buttons (`SW1` `R4`, `SW4 STOP` `B15`, `SW5 START` `C14`, `SW6 RUN` `C13`), Q-SPARC DIP LEDs (`D8 RED` `B11`, `D9 GREEN` `B10`, `D3 BLUE` `A10`), `LED1 WS2812B` (`N1`), small LEDs (`R3`/`R2`), and PMOD J1 (`D15..G14`).
- *High-Speed 8-Bit Synchronous Pi 5 HAT Streaming Bus:* Electrical continuity probing revealed hardware jumpers `JP9(CUT)` / `JP11(CUT)` on SPI0 pins `A6`/`A8`, so we designed a custom 11-pin synchronous 8-bit parallel `lgpio` HAT bus over verified uncut pins (`GPIO4/22/5/25/12/26/9/27` → `A2/A5/A9/C9/D10/B12/A7/A4`, `CLK=GPIO14/B6`, `CS_N=GPIO17/A3`, `MISO=GPIO15/C7`), benchmarked at *5.35 ms* per 1,024-byte Fashion-MNIST frame in pure Python!

== End-to-End Live Hardware Demonstrations (Spartan-7 ZERO7 & DE10-Standard)
We verified end-to-end live classification across both architectures on *physical Spartan-7 ZERO7 (`xc7s25_0`)* and *DE10-Standard* hardware:
1. *Spartan-7 ZERO7 Live USB-JTAG VIO Streaming (Project 1 & Project 2):* Dedicated Vivado VIO bitstreams (`zero7_top_m1_vio.bit`: `2,066` LUTs, `WNS = +26.379 ns`; `zero7_top_m2_vio.bit`: `6,972` LUTs, `35` BRAM, `10` DSP, `WNS = +26.127 ns`) stream arbitrary `32×32` grayscale or `32×32×3` RGB photos from Python GUIs straight into `xc7s25` `img_ram` and read back all 10 hardware INT8 logits + cycle counters live (`302,978` cycles = `15.15 ms` / `66.0 FPS` for Project 1; `202,538` cycles = `10.13 ms` / `98.7 FPS` for Project 2).
2. *Project 2 (CIFAR-10 RGB + ARM HPS + 24-bit VGA + `128×64` LCD on DE10-Standard):* The Cyclone V ARM HPS (`main_cifar10_vga_bridge.c`) streams RGB frames over `0xFF200000` to `cnn_top_m2` (`4.05 ms` / `246.9 FPS`), synchronizing the `128×64` HPS Graphic LCD, `HEX5..0` seven-segment display, `LEDR[9:0]`, and `640×480` 24-bit RGB VGA HUD (`6 FROG`).
3. *Project 1 (Fashion-MNIST + Real Photo Upload + Board Switch Selection):* Live upload of a real handbag photo predicts `Class 8 — Bag (99.9%, INT8=+15)` on *both* the physical Spartan-7 ZERO7 (`xc7s25_0`) and the DE10-Standard VGA HUD (`WINNER: 8 BAG`).

#figure(
  grid(
    columns: (48%, 48%),
    gutter: 8pt,
    image("../reports/report_figures/zero7_live_board_closeup.jpg", width: 100%, height: 60mm, fit: "cover"),
    image("../reports/report_figures/zero7_live_jtag_hs3.jpg", width: 100%, height: 60mm, fit: "cover"),
    image("../reports/report_figures/zero7_live_m1_trouser_leds.jpg", width: 100%, height: 60mm, fit: "cover"),
    image("../reports/report_figures/zero7_live_m1_bag_blue_led.jpg", width: 100%, height: 60mm, fit: "cover"),
  ),
  caption: [Physical AMD Spartan-7 ZERO7 (`xc7s25csga225-1`) + Raspberry Pi 5 live hardware photographs. Top-left: Top-down hardware view of ZERO7 FPGA + Q-SPARC expansion board stacked onto Raspberry Pi 5. Top-right: Digilent `JTAG-HS3 Rev. A` programmer wired to ZERO7 JTAG header. Bottom-left: Live Project 1 ROM inference (`18:01`, `Class 1 — Trouser`) with GREEN `done_latched` (`D9`), RED `1 Hz` heartbeat (`D8`), and `WS2812B` LED glowing. Bottom-right: Live real handbag photo streaming (`18:15`, `Class 8 — Bag`) with BLUE `pc_mode_active` (`D3`) and GREEN `done_latched` (`D9`) active.]
)

#figure(
  grid(
    columns: (48%, 48%),
    gutter: 8pt,
    image("../reports/report_figures/zero7_live_full_demo_desk.jpg", width: 100%),
    image("../reports/report_figures/zero7_m2_gui_rgb.png", width: 100%),
    image("../reports/report_figures/zero7_m1_gui_trouser.png", width: 100%),
    image("../reports/report_figures/zero7_m1_gui_bag.png", width: 100%),
  ),
  caption: [End-to-end live Spartan-7 ZERO7 (`xc7s25_0`) host-to-FPGA demonstrations. Top-left: Complete workbench shot showing the Ubuntu laptop live CNN GUI synchronized with the glowing Spartan-7 ZERO7 + Raspberry Pi 5 + `JTAG-HS3` stack. Top-right: Project 2 live 4-layer CIFAR-10 RGB VIO inference (`202,538` cyc = `10.13 ms` @ 20 MHz, `98.7 FPS`). Bottom-left: Project 1 live ROM classification (`Class 1 — Trouser, 100.0% ✓ MATCH`, `302,978` cyc = `15.15 ms`, `66.0 FPS`). Bottom-right: Project 1 live real handbag photo upload (`Class 8 — Bag, 99.9%, INT8=+15`).]
)

#figure(
  grid(
    columns: (48%, 48%),
    gutter: 8pt,
    image("../reports/report_figures/out_m2_vga.jpg", width: 100%),
    image("../reports/report_figures/out_m2_lcd.jpg", width: 100%),
  ),
  caption: [Project 2 live hardware demo: 24-bit RGB VGA HUD classifying CIFAR-10 `6 FROG` (left) synchronized with the DE10-Standard `128×64` HPS Graphic LCD and 7-segment display (right).]
)

#figure(
  grid(
    columns: (48%, 48%),
    gutter: 8pt,
    image("../reports/report_figures/out_m2_gui.jpg", width: 100%),
    image("../reports/report_figures/out_m1_gui.jpg", width: 100%),
  ),
  caption: [Interactive Python host GUIs connected via USB-JTAG (`quartus_stp` 272-bit bridge) for Method 2 CIFAR-10 (left) and Method 1 Fashion-MNIST (right).]
)

#figure(
  grid(
    columns: (48%, 48%),
    gutter: 8pt,
    image("../reports/report_figures/out_m1_upload.jpg", width: 100%),
    image("../reports/report_figures/out_m1_bagvga.jpg", width: 100%),
  ),
  caption: [End-to-end real photo classification: uploading a handbag image in the Python GUI (left) and live FPGA VGA output predicting `WINNER: 8 BAG` with 10-class score bars (right).]
)

#figure(
  grid(
    columns: (48%, 48%),
    gutter: 8pt,
    image("../reports/report_figures/out_m1_sw.jpg", width: 100%),
    image("../reports/report_figures/out_m1_trvga.jpg", width: 100%),
  ),
  caption: [Standalone FPGA board interaction: setting `SW[3:0] = 0001` on DE10-Standard (`HEX5..0` showing `1-PAS1`, `LEDR1` ON, left) and corresponding live VGA output `WINNER: 1 TROUSER` (right).]
)

// =============================================================================
// SECTION 6: CONCLUSIONS & REFERENCES (5%)
// =============================================================================
= Conclusions & References

== Conclusions
We designed, quantized, synthesized, and hardware-verified a `61,162`-parameter 4-layer INT8 RGB CNN accelerator (`83.54%` CIFAR-10 INT8 accuracy) featuring a 2-line buffer and `4×9` parallel MAC array (`202,538` cycles/image) alongside our `1,418`-parameter Fashion-MNIST baseline (`302,978` cycles/image). Both architectures pass bit-exact verification (`100/100` predictions, `1,000/1,000` INT8 scores, `0` errors) in both ModelSim 10.5b and AMD Vivado 2025.2 XSim, synthesize cleanly for *Spartan-7 ZERO7 (`xc7s25csga225-1`)* with *0 errors* and *0 `[Synth 8-4445]` warnings* (*5,637 LUTs / 38.61%*, *35.0 BRAM36 / 77.78%*, *10 DSP48E1 / 12.50%*, *WNS = +27.536 ns*, *Fmax = 44.52 MHz*, *0.081 W* / *0.82 mJ* per inference), and were demonstrated live on physical Spartan-7 ZERO7 (`xc7s25_0`) + Raspberry Pi 5 (`15.20 ms` measured HAT handshake) and DE10-Standard hardware.

== References
1. Terasic / Intel DE10-Standard & Cyclone V SoC Technical Reference Manual.
2. LSI Design Contest in Hokkaido — ZERO7 (`xc7s25csga225-1`) Specification, `Zero7.xdc`, and Connection Table (`lsi-contest.com`).
3. Jacob et al., _Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference_, CVPR 2018.
4. Cornell ECE 5760 Final Project Report Guidelines (Technical Structure & Verification Standards).

#pagebreak()

// =============================================================================
// ATTACHMENTS: SYNTHESIS & TIMING REPORTS (READABLE FORMAT)
// =============================================================================
= Synthesis & Timing Reports (Attachment)

Full Verilog HDL listings (`zero7_top_m2.v`, `cnn_top_m2.v`, `conv_engine_m2.v`, `maxpool_m2.v`, `gap_fc_argmax_m2.v`), XDC constraints (`Zero7_m2.xdc`), and Vivado Tcl build scripts (`build_vivado_m2.tcl`) are hosted in the project GitHub repository (`https://github.com/Neyozora/FPGA_MIDTERM_ERSHA_2027`). Below are the formatted synthesis, memory inference, and static timing analysis reports.

== Project 2 (Method 2 — CIFAR-10 RGB 4-Layer Parallel CNN + Cyclone V HPS)
- *Toolchain:* Intel Quartus Prime Lite Edition `18.1.0 Build 625 SJ` (`quartus_map`, `quartus_fit`, `quartus_asm`, `quartus_sta`)
- *Target Board / Device:* Terasic DE10-Standard (`DE-SoC [USB-1]`, JTAG ID `0x02D020DD`) — Cyclone V SX SoC `5CSXFC6D6F31C6`
- *Qsys HPS Bridge:* `hps_cnn_qsys.qsys` (`hps_0.h2f_lw_axi_master` @ `0xFF200000`)

#table(
  columns: (30%, 22%, 26%, 22%),
  stroke: 0.5pt + rgb("#cbd5e1"),
  inset: 5pt,
  [*Resource Metric*], [*FPGA Core Only*], [*Full FPGA + HPS + VGA*], [*Available (`5CSXFC6`)*],
  [Logic Utilization (ALMs)], [`3,815` (`9%`)], [*8,149 (`19%`)*], [`41,910`],
  [Dedicated Registers (FF)], [`3,921` (`2.3%`)], [*4,527 (`2.7%`)*], [`167,640`],
  [Block Memory Bits (M10K)], [`860,032` bits (`15%`)], [*860,288 bits (`15%`)*], [`5,662,720` bits],
  [M10K RAM Blocks], [`102` (`18%`)], [*103 (`19%`)*], [`553`],
  [DSP Blocks], [`52` (`46%`)], [*52 (`46%`)*], [`112`],
  [I/O Pins], [`96` (`19%`)], [*168 (`34%`, incl. DDR3)*], [`499`],
  [DLLs], [`0`], [*1 (`25%`, HPS DDR3)*], [`4`],
)

*TimeQuest Static Timing Analysis (`de10_standard_m2.sta.summary`):*
#table(
  columns: (28%, 26%, 15%, 15%, 16%),
  stroke: 0.5pt + rgb("#cbd5e1"),
  inset: 5pt,
  [*Timing Corner*], [*Clock Domain*], [*Setup Slack*], [*Hold Slack*], [*Status*],
  [Slow 1100mV 85°C], [`CLOCK_50` (`50.00 MHz`)], [*+3.634 ns*], [*+0.228 ns*], [*PASS*],
  [Slow 1100mV 85°C], [`hps_sdram` (`afi_clk`)], [*+1.730 ns*], [*+0.143 ns*], [*PASS*],
  [Slow 1100mV 85°C], [`altera_reserved_tck` (`30 MHz`)], [*+11.202 ns*], [*+0.358 ns*], [*PASS*],
)

== Project 1 (Method 1 — Fashion-MNIST Baseline) Per-Module Synthesis & Timing
- *Generated Bitstream:* `quartus/output_files/de10_standard.sof` (Checksum `0x015EDB97`, programmed via `quartus_pgm`, `0` errors / `0` warnings)

#table(
  columns: (30%, 12%, 12%, 15%, 10%, 10%, 11%),
  stroke: 0.5pt + rgb("#cbd5e1"),
  inset: 4.5pt,
  [*Hierarchy Module*], [*ALUTs*], [*Regs*], [*BRAM Bits*], [*M10K*], [*DSPs*], [*Role*],
  [*`de10_standard_top` (Total)*], [*1,323*], [*646*], [*186,192*], [*31*], [*22*], [Full board],
  [`board_img_rom` (10×1024×8b)], [`8`], [`1`], [`81,920`], [`10`], [`0`], [10-img ROM],
  [Board FSM, BCD & 7-Seg], [`168`], [`88`], [`0`], [`0`], [`0`], [Board I/O],
  [*`cnn_top` (CNN Core)*], [*1,147*], [*502*], [*104,272*], [*21*], [*22*], [CNN core],
  [`conv_engine` (Conv1 & Conv2)], [`468`], [`164`], [`0`], [`0`], [`9`], [Shared Conv],
  [`gap` (13×13 → 16)], [`246`], [`88`], [`0`], [`0`], [`6`], [GAP layer],
  [`fully_connected` (16 → 10)], [`206`], [`78`], [`0`], [`0`], [`7`], [Dense layer],
  [`maxpool` (2×2 stride-2)], [`139`], [`74`], [`0`], [`0`], [`0`], [Pooling],
  [`argmax`, `relu`, Master FSM], [`88`], [`74`], [`0`], [`0`], [`0`], [Control],
)

*TimeQuest Static Timing Analysis (`de10_standard.sta.rpt`):*
#table(
  columns: (28%, 18%, 18%, 13%, 13%, 10%),
  stroke: 0.5pt + rgb("#cbd5e1"),
  inset: 5pt,
  [*Timing Corner*], [*Target Clock*], [*Restricted Fmax*], [*Setup Slack*], [*Hold Slack*], [*Status*],
  [Slow 1100mV 85°C], [`50.00 MHz`], [*67.82 MHz*], [*+5.254 ns*], [`+0.326 ns`], [*PASS*],
  [Slow 1100mV 0°C], [`50.00 MHz`], [*66.92 MHz*], [*+5.057 ns*], [`+0.305 ns`], [*PASS*],
  [Fast 1100mV 85°C], [`50.00 MHz`], [*`> 125 MHz`*], [*+12.232 ns*], [`+0.155 ns`], [*PASS*],
)

== Spartan-7 ZERO7 (`xc7s25csga225-1`) Measured Vivado 2025.2 Post-Implementation Report
Both standalone bitstreams (`zero7_top_m1.bit` and `zero7_top_m2.bit`) were synthesized, placed, routed, and verified in *AMD Vivado v2025.2 (64-bit, Linux)* targeting *`xc7s25csga225-1`* (`20.00 MHz` / `50.000 ns` clock constrained on pin `B13`, `LVCMOS33`), achieving *0 synthesis/implementation errors*, *0 DRC errors*, and *0 `[Synth 8-4445]` missing `.mem` warnings*. Full post-implementation report files (`utilization_post_impl.rpt`, `timing_summary_post_impl.rpt`, `power_post_impl.rpt`) and XSim benchmark logs (`reports/simulation/xsim_*.log`) are committed in the repository.

#table(
  columns: (28%, 24%, 24%, 24%),
  stroke: 0.5pt + rgb("#cbd5e1"),
  inset: 4.5pt,
  [*XC7S25 Post-Impl Metric*], [*Project 1 (`zero7_top_m1`)*], [*Project 2 (`zero7_top_m2`)*], [*XC7S25 Capacity / Spec*],
  [Slice LUTs], [*762* (`5.22%`)], [*5,637* (`38.61%`)], [`14,600` LUTs],
  [Slice Registers (FF)], [*591* (`2.02%`)], [*1,791* (`6.13%`)], [`29,200` FFs],
  [Block RAM Tiles (36 Kb eq.)], [*9.5* (`21.11%`: `7`×36K + `5`×18K)], [*35.0* (`77.78%`: `33`×36K + `4`×18K)], [`45` BRAM36 (`1,620 Kb`)],
  [DSP48E1 Slices], [*8* (`10.00%`)], [*10* (`12.50%`)], [`80` DSP48E1],
  [WNS (Setup Slack @ 20 MHz)], [*+34.269 ns* (`0 / 2,090` fail)], [*+27.536 ns* (`0 / 5,275` fail)], [`> 0 ns` (MET)],
  [WHS (Hold Slack)], [*+0.024 ns* (`0 / 2,090` fail)], [*+0.045 ns* (`0 / 5,275` fail)], [`> 0 ns` (MET)],
  [WPWS (Pulse Width Slack)], [*+23.750 ns* (`0 / 635` fail)], [*+23.750 ns* (`0 / 1,858` fail)], [`> 0 ns` (MET)],
  [Achieved Fmax], [*63.57 MHz* (`3.18×` target)], [*44.52 MHz* (`2.23×` target)], [`≥ 20.00 MHz`],
  [Critical Path Delay / Levels], [`15.705 ns` (`19` levels)], [`21.717 ns` (`26` levels)], [`sys_clk_pin` (`50.0 ns`)],
  [Critical Path Endpoints], [`is_conv2_reg_rep` → `out_req_int8[2]`], [`prod2_reg[7][4]` → `out_wr_data22`], [Intra-clock path],
  [Total On-Chip Power], [*0.068 W* (`0.006` dyn + `0.062` stat)], [*0.081 W* (`0.017` dyn + `0.063` stat)], [Vivado `report_power`],
  [Energy per Inference], [*1.03 mJ* (`15.15 ms` @ 20 MHz)], [*0.82 mJ* (`10.13 ms` @ 20 MHz)], [`0.081 W × 10.13 ms`],
  [Vivado DRC / `[Synth 8-4445]`], [*0 Errors / 0 Missing `.mem`*], [*0 Errors / 0 Missing `.mem`*], [`zero7_top_m1/m2.bit`],
)
