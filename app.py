# app.py
# Flask 后端：参数调节 + 任务执行 + 一键保存参数 + 摄像头页面
# 仅依赖 Flask（pip install "Flask>=3,<4"）

from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    send_from_directory,
)
import subprocess
import os
import pathlib
import time 
from pi_pmic_power import get_pi_current_power  

app = Flask(__name__)

# ----------- 全局可调参数 ----------- #
PARAMS = {"p1": 58, "p2": 370, "p3": 270, "p4": 44}
MAX_P_FILE = pathlib.Path(__file__).parent / "scripts" / "task" / "max_power.txt"   # [ADD]

def _read_max_power() -> float:                                                    # [ADD]
    try:
        return float(MAX_P_FILE.read_text().strip())
    except Exception:
        return 0.0

def _write_max_power(val: float):                                                  # [ADD]
    MAX_P_FILE.parent.mkdir(parents=True, exist_ok=True)
    MAX_P_FILE.write_text(f"{val:.2f}")


# ----------- 任务执行脚本 ----------- #
TASKS = {
    "number0": "bash ./scripts/number0.sh",
    "number1": "bash ./scripts/number1.sh",
    "number2": "bash ./scripts/number2.sh",
    "number3": "bash ./scripts/number3.sh",
    "number4": "bash ./scripts/number4.sh",
    "number5": "bash ./scripts/number5.sh",
    "number6": "bash ./scripts/number6.sh",
    "number7": "bash ./scripts/number7.sh",
    "number8": "bash ./scripts/number8.sh",
    "number9": "bash ./scripts/number9.sh",
    "normal_detect": "bash ./scripts/normal_detect.sh",
    "slope_detect": "bash ./scripts/slope_detect.sh",
    "Delete_all_calibration": "bash ./scripts/Delete_all_calibration.sh",
    "camera_test": "bash ./scripts/camera_test.sh",
    "Calibration_100": "bash ./scripts/Calibration_100.sh",
    "Calibration_120": "bash ./scripts/Calibration_120.sh",
    "Calibration_140": "bash ./scripts/Calibration_140.sh",
    "Calibration_160": "bash ./scripts/Calibration_160.sh",
    "Calibration_180": "bash ./scripts/Calibration_180.sh",
    "Calibration_200": "bash ./scripts/Calibration_200.sh",
    



}

# =============  页面路由  ============= #
@app.route("/")                                         #  ←  # [ADD]
def index_page():
    """主页：实时电流显示"""
    return render_template("current.html")              # 要新建 current.html


@app.route("/params")
def params_page():
    """参数调节界面"""
    return render_template("params.html")


@app.route("/tasks")
def tasks_page():
    """任务执行界面"""
    return render_template("tasks.html")


@app.route("/camera")
def camera_page():
    """摄像头快照界面"""
    # ② 把当前时间戳作为 cache_bust 变量传给模板
    return render_template("camera.html", cache_bust=int(time.time()))


# 让浏览器能直接请求 /scripts/task/cropped.jpg 等文件
@app.route("/scripts/task/<path:filename>")
def task_static(filename):
    """
    直接暴露 scripts/task/ 目录下的文件（只读）。
    这样 camera.html 里的 <img src="/scripts/task/cropped.jpg?...">
    就能拿到图片，而无需把图片移到 static/.
    """
    task_dir = pathlib.Path(__file__).parent / "scripts" / "task"
    # Flask 的 send_from_directory 会自动处理安全路径
    return send_from_directory(task_dir, filename)


# =============  参数 API  ============= #
@app.route("/api/params", methods=["GET"])
def get_params():
    return jsonify(PARAMS)


@app.route("/api/param/<name>", methods=["POST"])
def update_param(name):
    """body: {"delta": ±1}"""
    if name not in PARAMS:
        return jsonify({"error": "unknown param"}), 400
    data = request.get_json(force=True)
    delta = int(data.get("delta", 0))
    PARAMS[name] += delta
    return jsonify(PARAMS)




# ---------- 保存参数到 scripts/task/params.txt ---------- #
@app.route("/api/save", methods=["POST"])
def save_params():
    """
    把当前 PARAMS 写入 params.txt
    格式: p1=...,p2=...,p3=...,p4=...
    """
    txt_path = pathlib.Path(__file__).parent / "scripts" / "task" / "params.txt"
    txt_path.parent.mkdir(parents=True, exist_ok=True)

    line = ",".join(f"{k}={v}" for k, v in PARAMS.items())
    txt_path.write_text(line + "\n", encoding="utf-8")

    return "参数已保存到 scripts/task/params.txt"


# =============  新 API：实时电流 + 最大功率  ============= #
@app.route("/api/current", methods=["GET"])          # [MOD]（保留原路由）
def api_current():
    """
    返回 {"current": 0.432, "power": 2.18, "max_power": 2.95}
      * current 单位 A，保留 3 位小数
      * power   单位 W，保留 2 位小数
      * max_power 文件中存的历史最大功率
    """
    cur, pwr = get_pi_current_power()
    max_pwr  = _read_max_power()
    if pwr > max_pwr:                             # 若本次更大 → 覆写文件
        _write_max_power(pwr)
        max_pwr = pwr

    return jsonify(
        {
            "current":   round(cur, 3),
            "power":     round(pwr, 2),
            "max_power": round(max_pwr, 2),
        }
    )


# ---------------- 任务 API ---------------- #
@app.route("/api/run/<task>", methods=["POST"])
def run_task(task):
    """执行脚本并把结果返回前端"""
    cmd = TASKS.get(task)
    if not cmd:
        return jsonify({"error": "unknown task"}), 400

    result = subprocess.run(
        cmd,
        shell=True,  # 方便直接写 "./xxx.sh"
        text=True,
        cwd=os.path.dirname(__file__),  # 保证相对路径正确
        capture_output=True,
    )
    return jsonify(
        {
            "exit_code": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
        }
    )


# ---------------- 主入口 ---------------- #
if __name__ == "__main__":
    # 开发阶段直接跑；上线可用 gunicorn -w 2 -b 0.0.0.0:8000 app:app
    app.run(host="0.0.0.0", port=5000, debug=True)
