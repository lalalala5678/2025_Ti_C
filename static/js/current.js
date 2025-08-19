// static/js/current.js

function refreshCurrent() {
    fetch("/api/current")
        .then(r => r.json())
        .then(({ current, power, max_power }) => {
            document.getElementById("cur").textContent = current.toFixed(3);
            document.getElementById("pwr").textContent = power.toFixed(2);
            document.getElementById("max").textContent = max_power.toFixed(2);  // ← 新增
        })
        .catch(() => {
            ["cur", "pwr", "max"].forEach(id => {
                document.getElementById(id).textContent = "N/A";
            });
        });
}

refreshCurrent();               // 立即拉一次
setInterval(refreshCurrent, 5000);  // 之后每 5 秒刷新
