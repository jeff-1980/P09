# Communications Engineering Submission Package — P09 (`v29.0`)

## 1. Mandatory Web Summary (36 words)

> Evaluating two years of German low-voltage feeder telemetry shows that fixed temporary meter budgets, capacity-reserve ratios, and post-installation alert calibration trade off reverse-flow capture, extreme-export protection, and false alarms non-monotonically, enabling auditable, topology-free monitoring decisions.

*(Word count: 36 words; matches Communications Engineering median 36 w, IQR 33–42 w.)*

---

## 2. Cover Letter

**To the Editors of *Communications Engineering*,**

I am pleased to submit the manuscript **"Quantifying Reverse-Flow Frequency, Extreme-Export, and False-Alarm Trade-Offs Under Fixed Meter Budgets in High-Photovoltaic Low-Voltage Grids"** for consideration as a Research Article in *Communications Engineering*.

### Why this study fits *Communications Engineering*
Rapid rooftop photovoltaic (PV) deployment is turning radial low-voltage (LV) distribution feeders into bidirectional circuits, yet most European distribution system operators (DSOs) lack permanent feeder-head telemetry and complete LV impedance models. Existing optimal meter-placement and hosting-capacity studies typically rely on detailed network topologies and evaluate continuous state-estimation error in isolation from portable-meter pool limits and post-installation alert fatigue.

Using two years of real 1-minute telemetry across 200 German LV feeders and 121 secondary substations (FeederBW v1.1; 209 million measurements, 194 residential circuits), this study establishes an auditable, topology-free operational benchmark linking **Stage-1 meter-free placement** and **Stage-2 weekly-batch post-installation alert scoring** under strict leave-substation-out isolation. Three concrete engineering findings emerge:

1. **Placement and post-installation scoring can be designed separately.** Holding the scorer fixed at 20 meters, complex residual gradient-boosted placement adds less than 1 percentage point in reverse-flow capture over zero-tree PV-density or two-term linear rules (30.47% vs. 29.59% and 29.56%), whereas installed-PV ranking trails by 7.71 percentage points yet better bounds bulk feeder export. Stage-2 residual scoring primarily governs descriptive 90th-percentile false-alarm tails rather than event capture.
2. **Meter budget and capacity-reserve ratio jointly govern non-monotonic strategy dominance.** Across budgets of 8–28 meters, pure linear placement dominates at 8 meters, a 75% capacity reserve outperforms pure capacity on all three metrics simultaneously at 16 meters (64.7 vs. 73.6 kW worst unmonitored P99 export, 20.22% vs. 15.60% capture, 228 vs. 266 non-event alert days), and 50% hybrids raise capture while matching or improving extreme-export coverage at 20–28 meters.
3. **Transparent operational and physical boundaries.** We quantify single-operator scope limits honestly—including that three-phase active power misses 30.4% of peak single-phase current hours, archived weather valid hours lack forecast issuance timestamps, and pooled matched-rate diagnostics reveal tail redistribution rather than uniformly lower total alert days—while demonstrating that the entire pipeline runs on a standard CPU workstation in seconds without GPU acceleration.

### Reproducibility & Declarations
The manuscript is accompanied by a standalone Supplementary Information document (`Supplementary_Information_v29.pdf`) and a frozen public MIT-licensed reproducibility package (`https://github.com/jeff-1980/P09/releases/tag/v29.0`) containing all 53 audited source CSVs, 15 notebooks, standalone Round-14 scripts, pinned environment lock (`matplotlib==3.11.2`), and a single-command verifier (`verify_all_v29.py`) achieving 100% SHA-256 parity across all 11 auto-generated LaTeX table fragments and 5 600-DPI figures.

This manuscript is original, has not been published elsewhere, and is not under consideration by any other journal. The author declares no competing interests.

Thank you for your time and consideration.

Sincerely,

**Yi Wang**  
College of Engineering, Lishui University  
Lishui 323000, Zhejiang, China  
Email: jefflsxy@lsu.edu.cn  
ORCID: 0009-0003-3433-4981
