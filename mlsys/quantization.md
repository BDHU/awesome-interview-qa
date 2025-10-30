# Quantization Interview Questions

## Part 1: Fundamentals

### 1. What is quantization and why do we need it?
**Answer:** Quantization converts high-precision floating-point numbers to lower-precision representations (typically INT8). Benefits:
- 4x smaller model size (INT8 vs FP32)
- Faster inference using integer arithmetic and specialized hardware (Tensor Cores)
- Lower memory bandwidth and power consumption
- Enables deployment on resource-constrained devices

### 2. Explain the quantization formula.
**Answer:**
Quantization: `q = clamp(round(r / scale) + zero_point, qmin, qmax)`

Dequantization: `r ≈ (q - zero_point) × scale`

Where:

r: real (float)

q: quantized (int)

scale: scaling factor (float) - determines step size between quantized values, calculated as `scale = (r_max - r_min) / (qmax - qmin)`

zero_point: offset (int) - allows asymmetric quantization by shifting the quantized range to align with the real value range. Calculated as `zero_point = qmin - round(r_min / scale)` to ensure r_min maps to qmin. Derivation: Starting from `q = round(r / scale) + zero_point`, we want `qmin = round(r_min / scale) + zero_point`, solving gives `zero_point = qmin - round(r_min / scale)`

[qmin, qmax]: quantization range (e.g., [-128, 127] for INT8)

**Rationale:**
The formula maps continuous real values to discrete integers efficiently:
- **`r / scale`**: Maps the real value range to the quantized range. The scale factor determines the granularity of quantization.
- **`round(...)`**: Converts to the nearest integer, minimizing quantization error by choosing the closest representable value.
- **`+ zero_point`**: Enables asymmetric quantization for ranges not centered at zero. The zero_point is calculated as `zero_point = qmin - round(r_min / scale)` to ensure r_min maps exactly to qmin.
  - **Example:** Range [−0.5, 2.0] → [0, 255]
    - scale = (2.0 - (-0.5)) / 255 ≈ 0.0098
    - Without offset: round(-0.5 / 0.0098) = -51
    - To map -0.5 to 0, we need: zero_point = 0 - (-51) = 51
    - Verification: q = round(-0.5 / 0.0098) + 51 = -51 + 51 = 0 ✓
    - Result: −0.5→0, 0.0→51, 2.0→255
  - This is crucial for neural networks where certain values like zero appear frequently (e.g., after ReLU).
- **`clamp(...)`**: Enforces valid range boundaries [qmin, qmax], preventing overflow/underflow from rounding operations.

This linear mapping allows fast quantization/dequantization using simple arithmetic operations that are hardware-friendly.

### 3. What's the difference between symmetric and asymmetric quantization?
**Answer:**

**Symmetric:** `zero_point = 0`, range is `[-α, α]`
- Scale: `scale = max(|r_max|, |r_min|) / 127`
- Simpler computation
- May waste representation for skewed distributions

**Asymmetric:** `zero_point` can be any value
- Scale: `scale = (r_max - r_min) / 255`
- Better utilizes range for non-centered data
- More complex arithmetic

### 4. What is per-tensor vs per-channel quantization?
**Answer:**

**Per-tensor:** Single scale/zero-point for entire tensor
- Faster, simpler
- Less accurate

**Per-channel:** Separate scale/zero-point per output channel
- Better accuracy by adapting to channel-specific ranges
- Standard for weight quantization
- Formula: `q[c] = round(r[c] / scale[c]) + zero_point[c]`

### 5. Post-Training Quantization (PTQ) vs Quantization-Aware Training (QAT)?
**Answer:**

**PTQ:** Quantize pre-trained model without retraining
- Fast deployment
- Requires calibration data
- May lose 1-3% accuracy

**QAT:** Insert fake quantization during training
- Model learns to be robust to quantization
- Better accuracy retention
- Requires training infrastructure

## Part 2: Implementation

### 6. Implement basic quantization in NumPy.
**Answer:**
```python
import numpy as np

def quantize(x, num_bits=8, symmetric=True):
    if symmetric:
        qmin, qmax = -(2**(num_bits-1)), 2**(num_bits-1) - 1
        scale = np.abs(x).max() / (2**(num_bits-1) - 1)
        zero_point = 0
    else:
        qmin, qmax = 0, 2**num_bits - 1
        scale = (x.max() - x.min()) / (qmax - qmin)
        zero_point = qmin - round(x.min() / scale)

    scale = max(scale, 1e-8)  # Avoid division by zero
    q = np.clip(np.round(x / scale) + zero_point, qmin, qmax)
    return q.astype(np.int8), scale, zero_point

def dequantize(q, scale, zero_point):
    return (q.astype(np.float32) - zero_point) * scale

# Example
x = np.array([[-0.5, 0.2], [1.3, -2.1]])
q, s, zp = quantize(x, symmetric=True)
x_dq = dequantize(q, s, zp)
print(f"Error: {np.abs(x - x_dq).mean():.6f}")
7. Implement per-channel weight quantization.
Answer:
def quantize_per_channel(weight, num_bits=8):
    """
    Args:
        weight: shape [out_channels, ...]
    Returns:
        Quantized weights, scales, zero_points
    """
    out_channels = weight.shape[0]
    qmin, qmax = -(2**(num_bits-1)), 2**(num_bits-1) - 1

    # Flatten per channel: [out_ch, -1]
    w_per_ch = weight.reshape(out_channels, -1)

    scales = np.zeros(out_channels)
    q_weight = np.zeros_like(weight, dtype=np.int8)

    for i in range(out_channels):
        ch_max = np.abs(w_per_ch[i]).max()
        scales[i] = ch_max / (2**(num_bits-1) - 1)

        if scales[i] > 0:
            q_weight[i] = np.clip(
                np.round(weight[i] / scales[i]),
                qmin, qmax
            ).astype(np.int8)

    return q_weight, scales

# Example: Conv2d weights [out_ch, in_ch, kH, kW]
w = np.random.randn(64, 32, 3, 3)
q_w, scales = quantize_per_channel(w)
print(f"Scales per channel: {scales.shape}")  # (64,)
8. How do you quantize matrix multiplication?
Answer: For C = A @ B:
def quantized_matmul(A_q, scale_A, zp_A, B_q, scale_B, zp_B):
    # Use INT32 accumulation to avoid overflow
    A_int32 = A_q.astype(np.int32) - zp_A
    B_int32 = B_q.astype(np.int32) - zp_B
    C_int32 = A_int32 @ B_int32

    # Rescale to output
    scale_out = scale_A * scale_B
    C_float = C_int32 * scale_out

    return C_float
```