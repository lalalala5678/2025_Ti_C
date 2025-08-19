#!/usr/bin/env python3
"""
pi_pmic_power.py
  get_pi_current_power()  ->  (current_A, power_W)

变更：
  • get_pi_current_power() 每次调用都会重新读取 params.txt 里的 p1，
    把 (p1 / 20 mA) 转为安培后加到测得电流。
  • 若 params.txt 缺失或格式不对，则偏置 = 0。
"""
import re, subprocess, pathlib

# ── 常量 ────────────────────────────────────────────────────────────
V_FALLBACK = 5.10                                     # 没读到 EXT5V 时用
LINE_RGX   = re.compile(r'\s*([A-Z0-9_]+)\s*(?:_| )?(current|volt)\(\d+\)=([0-9.]+)')
P1_RGX     = re.compile(r'p1\s*=\s*(\d+)', re.I)
PARAM_FILE = pathlib.Path('./scripts/task/params.txt').resolve()

# ── 核心函数 ────────────────────────────────────────────────────────
def get_pi_current_power() -> tuple[float, float]:
    """
    Returns
    -------
    (current_A_with_bias, power_W_with_bias)
    """
    # 1. 读取偏置
    try:
        p1_val = int(P1_RGX.search(PARAM_FILE.read_text()).group(1))
        i_bias = p1_val / 100        #  A， ÷10
    except Exception:
        i_bias = 0.0

    # 2. 读取 PMIC ADC
    try:
        raw = subprocess.check_output(['vcgencmd', 'pmic_read_adc'], text=True)
    except Exception:
        return 0.0, 0.0

    I, V = {}, {}
    for ln in raw.splitlines():
        m = LINE_RGX.match(ln)
        if not m:
            continue
        name, kind, val = m.groups()
        rail = name.rsplit('_', 1)[0]     # 去掉 _A / _V
        (I if kind == 'current' else V)[rail] = float(val)

    if not I:
        return 0.0, 0.0

    # 3. 计算
    p_core = sum(a * V.get(r, 0) for r, a in I.items())
    v_bus  = V.get('EXT5V', V_FALLBACK)
    i_raw  = p_core / v_bus if v_bus else 0.0
    i_adj  = i_raw + i_bias
    p_adj  = i_adj * v_bus
    return i_adj, p_adj


# ── 示例：循环打印 ─────────────────────────────────────────────────
if __name__ == '__main__':
    import time, statistics, collections
    WINDOW, INTERVAL = 10, 0.5
    buf = collections.deque(maxlen=WINDOW)
    try:
        while True:
            cur, pwr = get_pi_current_power()
            buf.append(cur)
            if len(buf) == WINDOW:
                mean = statistics.mean(buf)
                std  = statistics.stdev(buf)
                print(f'I≈{mean:.3f} A ±{std:.3f}  |  P≈{pwr:.2f} W',
                      end='\r')
            time.sleep(INTERVAL)
    except KeyboardInterrupt:
        print('\nStopped.')
