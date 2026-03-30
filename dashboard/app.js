/* ════════════════════════════════════════════════════
   Turbofan RUL Monitor — Dashboard Logic
   ════════════════════════════════════════════════════ */

Chart.defaults.color = '#4b5563';
Chart.defaults.borderColor = 'rgba(255,255,255,0.04)';
Chart.defaults.font.family = "'DM Sans', system-ui";
Chart.defaults.font.size = 11;
Chart.defaults.plugins.legend.labels.usePointStyle = true;
Chart.defaults.plugins.legend.labels.pointStyleWidth = 8;
Chart.defaults.plugins.tooltip.backgroundColor = 'rgba(12,15,22,0.95)';
Chart.defaults.plugins.tooltip.padding = 10;
Chart.defaults.plugins.tooltip.cornerRadius = 8;
Chart.defaults.plugins.tooltip.borderColor = 'rgba(255,255,255,0.08)';
Chart.defaults.plugins.tooltip.borderWidth = 1;
Chart.defaults.plugins.tooltip.titleFont = { weight: '600', size: 12 };

const C = {
    blue: '#3b82f6', cyan: '#22d3ee', emerald: '#34d399',
    amber: '#fbbf24', rose: '#fb7185', red: '#ef4444',
    green: '#22c55e', violet: '#a78bfa',
};

let DATA;
let chartBars, chartSensors;

// ═══════ BOOT ═══════
document.addEventListener('DOMContentLoaded', async () => {
    try {
        const r = await fetch('data.json');
        DATA = await r.json();
        init();
    } catch (e) {
        document.querySelector('.container').innerHTML = `
            <div style="text-align:center;padding:80px 20px;color:#4b5563">
                <h2 style="color:#e2e8f0;margin-bottom:8px">No data found</h2>
                <p>Run <code style="color:#3b82f6">python main.py dashboard</code></p>
            </div>`;
    }
});

function init() {
    renderMetrics();
    renderAlertBanner();
    renderFleetDonut();
    renderHealthGrid();
    renderCorrelationBars();
    populateSelectors();
    createScatterChart();
    createErrorChart();
    createBarChart();
    createSensorChart();
    renderArchConfig();
}

// ═══════ METRICS ═══════
function renderMetrics() {
    const m = DATA.metrics;

    animate('#m-rmse .metric-val', m.RMSE, 2);
    animate('#m-mae .metric-val', m.MAE, 2);
    animate('#m-r2 .metric-val', m.R2, 4);
    animate('#m-nasa .metric-val', m.NASA_Score, 0);

    // Progress bars (relative to "good" thresholds)
    setTimeout(() => {
        qs('#m-rmse .metric-fill').style.width = Math.min(100, (m.RMSE / 30) * 100) + '%';
        qs('#m-mae .metric-fill').style.width = Math.min(100, (m.MAE / 25) * 100) + '%';
        qs('#m-r2 .metric-fill').style.width = (m.R2 * 100) + '%';
        qs('#m-nasa .metric-fill').style.width = Math.min(100, (m.NASA_Score / 1000) * 100) + '%';
    }, 100);

    qs('#tag-engines').textContent = DATA.predictions.n_engines + ' Engines';
    qs('#tag-subset').textContent = DATA.config.subset;
}

function animate(sel, target, dec) {
    const el = qs(sel);
    const dur = 1000;
    const t0 = performance.now();
    (function step(now) {
        const p = Math.min((now - t0) / dur, 1);
        const ease = 1 - Math.pow(1 - p, 3);
        el.textContent = (target * ease).toFixed(dec);
        if (p < 1) requestAnimationFrame(step);
    })(t0);
}

// ═══════ ALERT BANNER ═══════
function renderAlertBanner() {
    const critical = DATA.engine_health.filter(e => e.status === 'critical');
    const banner = qs('#alert-banner');
    if (critical.length === 0) {
        banner.classList.add('hidden');
        return;
    }
    qs('#alert-count').textContent = critical.length;
    qs('#alert-engines').textContent =
        'Engines: ' + critical.map(e => '#' + e.id).join(', ');
}

// ═══════ FLEET DONUT ═══════
function renderFleetDonut() {
    const sc = DATA.status_counts;
    const total = DATA.predictions.n_engines;
    const healthy = (sc.healthy || 0) + (sc.monitor || 0);
    qs('#donut-healthy').textContent = Math.round((healthy / total) * 100) + '%';

    new Chart(qs('#chart-donut'), {
        type: 'doughnut',
        data: {
            labels: ['Healthy', 'Monitor', 'Warning', 'Critical'],
            datasets: [{
                data: [sc.healthy || 0, sc.monitor || 0, sc.warning || 0, sc.critical || 0],
                backgroundColor: [
                    'rgba(34,197,94,0.6)', 'rgba(59,130,246,0.6)',
                    'rgba(251,191,36,0.6)', 'rgba(239,68,68,0.7)'
                ],
                borderColor: 'transparent',
                borderWidth: 0,
                spacing: 2,
            }]
        },
        options: {
            responsive: true, maintainAspectRatio: false,
            cutout: '72%',
            plugins: {
                legend: { display: false },
                tooltip: {
                    callbacks: {
                        label: ctx => ` ${ctx.label}: ${ctx.parsed} engines`
                    }
                }
            }
        }
    });
}

// ═══════ HEALTH GRID ═══════
function renderHealthGrid() {
    const grid = qs('#health-grid');
    const tooltip = qs('#tooltip');

    DATA.engine_health.forEach(eng => {
        const cell = document.createElement('div');
        cell.className = `health-cell hc-${eng.status}`;
        cell.textContent = eng.id;

        cell.addEventListener('mouseenter', e => {
            tooltip.innerHTML = `
                <strong>Engine #${eng.id}</strong>
                <span class="tt-status tt-${eng.status}">${eng.status}</span><br>
                Predicted: <strong>${eng.predicted}</strong> cycles<br>
                Actual: <strong>${eng.actual}</strong> cycles<br>
                Error: <strong>${eng.error > 0 ? '+' : ''}${eng.error}</strong>`;
            tooltip.classList.add('visible');
        });

        cell.addEventListener('mousemove', e => {
            tooltip.style.left = (e.clientX + 14) + 'px';
            tooltip.style.top = (e.clientY - 10) + 'px';
        });

        cell.addEventListener('mouseleave', () => {
            tooltip.classList.remove('visible');
        });

        grid.appendChild(cell);
    });
}

// ═══════ CORRELATION BARS ═══════
function renderCorrelationBars() {
    const container = qs('#corr-bars');
    const corrs = DATA.correlations;

    // Sort by absolute correlation
    const sorted = Object.entries(corrs)
        .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));

    sorted.forEach(([sensor, val]) => {
        const row = document.createElement('div');
        row.className = 'corr-row';

        const absVal = Math.abs(val);
        const isNeg = val < 0;
        const color = isNeg ? C.rose : C.cyan;
        const width = (absVal * 100) + '%';

        // For negative: bar grows from right; positive: from left
        const fillStyle = isNeg
            ? `right:0;width:0;background:${color};`
            : `left:0;width:0;background:${color};`;

        row.innerHTML = `
            <span class="corr-label">${sensor}</span>
            <div class="corr-track">
                <div class="corr-fill" style="${fillStyle}"></div>
            </div>
            <span class="corr-val" style="color:${color}">${val > 0 ? '+' : ''}${val.toFixed(3)}</span>`;

        container.appendChild(row);

        // Animate
        setTimeout(() => {
            row.querySelector('.corr-fill').style.width = width;
        }, 200);
    });
}

// ═══════ SELECTORS ═══════
function populateSelectors() {
    const n = DATA.predictions.n_engines;

    ['bar-start', 'bar-end'].forEach(id => {
        const sel = qs('#' + id);
        for (let i = 1; i <= n; i++) sel.add(new Option(i, i));
    });
    qs('#bar-start').value = 1;
    qs('#bar-end').value = Math.min(25, n);
    qs('#bar-start').addEventListener('change', updateBars);
    qs('#bar-end').addEventListener('change', updateBars);

    const sensorSel = qs('#sensor-select');
    const keys = Object.keys(Object.values(DATA.sensor_data)[0].sensors);
    keys.forEach(s => sensorSel.add(new Option(s.toUpperCase(), s)));
    sensorSel.addEventListener('change', updateSensors);
}

// ═══════ SCATTER CHART ═══════
function createScatterChart() {
    const actual = DATA.predictions.actual;
    const predicted = DATA.predictions.predicted;
    const maxVal = Math.max(...actual, ...predicted) + 10;

    new Chart(qs('#chart-scatter'), {
        type: 'scatter',
        data: {
            datasets: [
                {
                    label: 'Predictions',
                    data: actual.map((a, i) => ({ x: a, y: predicted[i] })),
                    backgroundColor: DATA.engine_health.map(e => {
                        if (e.status === 'critical') return 'rgba(239,68,68,0.7)';
                        if (e.status === 'warning') return 'rgba(251,191,36,0.6)';
                        if (e.status === 'monitor') return 'rgba(59,130,246,0.5)';
                        return 'rgba(34,197,94,0.5)';
                    }),
                    borderColor: DATA.engine_health.map(e => {
                        if (e.status === 'critical') return C.red;
                        if (e.status === 'warning') return C.amber;
                        if (e.status === 'monitor') return C.blue;
                        return C.green;
                    }),
                    borderWidth: 1.5,
                    pointRadius: 6,
                    pointHoverRadius: 9,
                },
                {
                    label: 'Perfect',
                    data: [{ x: 0, y: 0 }, { x: maxVal, y: maxVal }],
                    type: 'line',
                    borderColor: 'rgba(255,255,255,0.15)',
                    borderDash: [6, 4],
                    borderWidth: 1.5,
                    pointRadius: 0,
                    fill: false,
                }
            ]
        },
        options: {
            responsive: true, maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    callbacks: {
                        label: ctx => {
                            if (ctx.datasetIndex === 0) {
                                const e = DATA.engine_health[ctx.dataIndex];
                                return [
                                    `Engine #${e.id} (${e.status})`,
                                    `Actual: ${e.actual}  Predicted: ${e.predicted}`,
                                    `Error: ${e.error > 0 ? '+' : ''}${e.error}`
                                ];
                            }
                            return '';
                        }
                    }
                }
            },
            scales: {
                x: { title: { display: true, text: 'Actual RUL' }, min: 0, max: maxVal },
                y: { title: { display: true, text: 'Predicted RUL' }, min: 0, max: maxVal }
            }
        }
    });
}

// ═══════ ERROR CHART ═══════
function createErrorChart() {
    const errors = DATA.predictions.errors;
    const bins = 20;
    const mn = Math.min(...errors), mx = Math.max(...errors);
    const w = (mx - mn) / bins;
    const counts = Array(bins).fill(0);
    const labels = [];

    for (let i = 0; i < bins; i++) labels.push((mn + i * w + w / 2).toFixed(0));
    errors.forEach(e => {
        const idx = Math.min(Math.floor((e - mn) / w), bins - 1);
        counts[idx]++;
    });

    new Chart(qs('#chart-errors'), {
        type: 'bar',
        data: {
            labels,
            datasets: [{
                data: counts,
                backgroundColor: labels.map(l => {
                    const v = parseFloat(l);
                    if (v < -5) return 'rgba(34,197,94,0.5)';
                    if (v > 10) return 'rgba(239,68,68,0.6)';
                    if (v > 0) return 'rgba(251,191,36,0.4)';
                    return 'rgba(59,130,246,0.4)';
                }),
                borderRadius: 3,
                borderSkipped: false,
            }]
        },
        options: {
            responsive: true, maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: { callbacks: { title: c => `Error: ${c[0].label} cycles`, label: c => `${c.parsed.y} engines` } }
            },
            scales: {
                x: { title: { display: true, text: 'Prediction Error (cycles)' }, grid: { display: false }, ticks: { maxTicksLimit: 8 } },
                y: { title: { display: true, text: 'Count' }, beginAtZero: true }
            }
        }
    });
}

// ═══════ BAR CHART ═══════
function createBarChart() {
    const s = 0, e = Math.min(25, DATA.predictions.n_engines);
    chartBars = new Chart(qs('#chart-bars'), {
        type: 'bar',
        data: {
            labels: range(s, e).map(i => 'E' + (i + 1)),
            datasets: [
                {
                    label: 'Actual',
                    data: DATA.predictions.actual.slice(s, e),
                    backgroundColor: 'rgba(59,130,246,0.5)',
                    borderColor: C.blue,
                    borderWidth: 1, borderRadius: 4,
                },
                {
                    label: 'Predicted',
                    data: DATA.predictions.predicted.slice(s, e),
                    backgroundColor: 'rgba(251,191,36,0.4)',
                    borderColor: C.amber,
                    borderWidth: 1, borderRadius: 4,
                }
            ]
        },
        options: {
            responsive: true, maintainAspectRatio: false,
            plugins: {
                tooltip: { callbacks: { title: c => 'Engine ' + c[0].label.replace('E', '') } }
            },
            scales: {
                x: { grid: { display: false } },
                y: { title: { display: true, text: 'RUL (cycles)' }, beginAtZero: true }
            }
        }
    });
}
function updateBars() {
    const s = parseInt(qs('#bar-start').value) - 1;
    const e = parseInt(qs('#bar-end').value);
    if (s >= e) return;
    chartBars.data.labels = range(s, e).map(i => 'E' + (i + 1));
    chartBars.data.datasets[0].data = DATA.predictions.actual.slice(s, e);
    chartBars.data.datasets[1].data = DATA.predictions.predicted.slice(s, e);
    chartBars.update('active');
}

// ═══════ SENSOR CHART ═══════
function createSensorChart() {
    const key = qs('#sensor-select').value || Object.keys(Object.values(DATA.sensor_data)[0].sensors)[0];
    const engines = Object.keys(DATA.sensor_data);
    const colors = [C.blue, C.cyan, C.emerald, C.amber, C.rose];

    const maxLen = Math.max(...engines.map(uid => DATA.sensor_data[uid].cycles.length));

    chartSensors = new Chart(qs('#chart-sensors'), {
        type: 'line',
        data: {
            labels: range(0, maxLen).map(i => i + 1),
            datasets: engines.map((uid, i) => ({
                label: 'Engine ' + uid,
                data: DATA.sensor_data[uid].sensors[key],
                borderColor: colors[i],
                backgroundColor: 'transparent',
                borderWidth: 1.6,
                pointRadius: 0,
                tension: 0.3,
            }))
        },
        options: {
            responsive: true, maintainAspectRatio: false,
            interaction: { mode: 'nearest', axis: 'x', intersect: false },
            plugins: { legend: { labels: { boxWidth: 10 } } },
            scales: {
                x: { title: { display: true, text: 'Cycle' }, grid: { display: false }, ticks: { maxTicksLimit: 10 } },
                y: { title: { display: true, text: key.toUpperCase() } }
            }
        }
    });
}
function updateSensors() {
    const key = qs('#sensor-select').value;
    Object.keys(DATA.sensor_data).forEach((uid, i) => {
        chartSensors.data.datasets[i].data = DATA.sensor_data[uid].sensors[key];
    });
    chartSensors.options.scales.y.title.text = key.toUpperCase();
    chartSensors.update('active');
}

// ═══════ ARCHITECTURE CONFIG ═══════
function renderArchConfig() {
    const c = DATA.config;
    qs('#a-data').textContent = c.sequence_length + ' × ' + c.n_features;
    qs('#a-lstm1').textContent = c.lstm_units[0] + ' units';
    qs('#a-lstm2').textContent = c.lstm_units[1] + ' units';
    qs('#a-drop').textContent = c.dropout_rate;
    qs('#a-clip').textContent = c.rul_clip;
}

// ═══════ UTILS ═══════
function qs(sel) { return document.querySelector(sel); }
function range(a, b) { return Array.from({ length: b - a }, (_, i) => a + i); }
