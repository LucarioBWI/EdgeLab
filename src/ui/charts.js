import { appState } from '../state/StateManager.js';

Chart.defaults.color = '#94a3b8';
Chart.defaults.font.family = 'Inter, sans-serif';

const colors = [
    '#3b82f6', '#ef4444', '#10b981', '#f59e0b', '#8b5cf6',
    '#ec4899', '#06b6d4', '#f97316', '#84cc16', '#6366f1'
];
const noiseColor = '#475569';

export const chartInstances = {};
export let lightboxChart = null;
export let elbowChartInstance = null;
export let kDistanceChartInstance = null;

function getColor(clusterId) {
    if (clusterId < 0) return noiseColor;
    return colors[clusterId % colors.length];
}

function hexToRGBA(hex, alpha) {
    let c;
    if(/^#([A-Fa-f0-9]{3}){1,2}$/.test(hex)){
        c= hex.substring(1).split('');
        if(c.length== 3){
            c= [c[0], c[0], c[1], c[1], c[2], c[2]];
        }
        c= '0x'+c.join('');
        return 'rgba('+[(c>>16)&255, (c>>8)&255, c&255].join(',')+','+alpha+')';
    }
    return hex; // fallback
}

export function renderScatterChart(canvasId, featureX, featureY, clusters, isGhost = false) {
    const ctx = document.getElementById(canvasId);
    if (!ctx) return;
    
    if (chartInstances[canvasId]) {
        chartInstances[canvasId].destroy();
    }

    const state = appState.getState();
    const rawData = state.rawData;
    const maxPoints = state.algorithmConfig?.params?.renderMax || 5000;
    const hideNoise = state.algorithmConfig?.params?.hideNoise || false;
    const datasets = [];
    let uniqueClusters = [...new Set(clusters)].sort((a, b) => a - b);
    if (hideNoise) {
        uniqueClusters = uniqueClusters.filter(id => id >= 0);
    }
    const step = Math.max(1, Math.ceil(rawData.length / maxPoints));

    uniqueClusters.forEach(clusterId => {
        const dataPoints = [];
        for (let i = 0; i < rawData.length; i += step) {
            if (clusters[i] === clusterId) {
                dataPoints.push({
                    x: rawData[i][featureX],
                    y: rawData[i][featureY],
                    _raw: rawData[i]
                });
            }
        }
        
        // Calculate opacity based on point density (more points = more transparent)
        const densityOpacity = Math.max(0.1, Math.min(0.8, 2000 / (maxPoints + 1)));
        const finalOpacity = clusterId < 0 ? 0.05 : (isGhost ? 0.3 : densityOpacity);
        const pointColor = hexToRGBA(getColor(clusterId), finalOpacity);

        datasets.push({
            label: clusterId < 0 ? 'Noise' : `Cluster ${clusterId}`,
            data: dataPoints,
            backgroundColor: pointColor,
            borderColor: isGhost ? 'transparent' : 'rgba(255,255,255,0.05)',
            borderWidth: 1,
            pointRadius: isGhost ? 2 : (maxPoints > 5000 ? 2 : 4),
            pointHoverRadius: isGhost ? 2 : 6
        });
    });

    const config = {
        type: 'scatter',
        data: { datasets },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    enabled: !isGhost,
                    backgroundColor: 'rgba(15, 23, 42, 0.9)',
                    titleColor: '#f8fafc',
                    bodyColor: '#cbd5e1',
                    borderColor: 'rgba(255,255,255,0.1)',
                    borderWidth: 1,
                    callbacks: {
                        label: (ctx) => {
                            const pt = ctx.raw;
                            return `${featureX}: ${pt.x}, ${featureY}: ${pt.y}`;
                        }
                    }
                }
            },
            scales: {
                x: {
                    title: { display: !isGhost, text: featureX, color: '#64748b' },
                    grid: { color: 'rgba(255,255,255,0.03)', drawBorder: false },
                    ticks: { display: !isGhost }
                },
                y: {
                    title: { display: !isGhost, text: featureY, color: '#64748b' },
                    grid: { color: 'rgba(255,255,255,0.03)', drawBorder: false },
                    ticks: { display: !isGhost }
                }
            }
        }
    };

    chartInstances[canvasId] = new Chart(ctx, config);
}

export function renderDistribution(clusters) {
    const ctx = document.getElementById('distChart');
    if (!ctx) return;

    if (chartInstances['distChart']) {
        chartInstances['distChart'].destroy();
    }

    const counts = {};
    clusters.forEach(c => counts[c] = (counts[c] || 0) + 1);

    const labels = [];
    const data = [];
    const bgColors = [];

    Object.keys(counts).sort((a, b) => a - b).forEach(cId => {
        const id = parseInt(cId);
        labels.push(id < 0 ? 'Noise' : `Cluster ${id}`);
        data.push(counts[id]);
        bgColors.push(getColor(id));
    });

    chartInstances['distChart'] = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels,
            datasets: [{
                data,
                backgroundColor: bgColors,
                borderWidth: 2,
                borderColor: '#0f172a'
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            cutout: '70%',
            plugins: {
                legend: { display: false }
            }
        }
    });
}

export function renderLegend(clusters) {
    const container = document.getElementById('legendContainer');
    if (!container) return;
    container.innerHTML = '';

    const counts = {};
    clusters.forEach(c => counts[c] = (counts[c] || 0) + 1);
    const total = clusters.length;

    Object.keys(counts).sort((a, b) => a - b).forEach(cId => {
        const id = parseInt(cId);
        const color = getColor(id);
        const pct = ((counts[id] / total) * 100).toFixed(1);
        const name = id < 0 ? 'Noise' : `Cluster ${id}`;

        const item = document.createElement('div');
        item.style.display = 'flex';
        item.style.alignItems = 'center';
        item.style.justifyContent = 'space-between';
        item.style.fontSize = '0.85rem';

        const left = document.createElement('div');
        left.style.display = 'flex';
        left.style.alignItems = 'center';
        left.style.gap = '8px';

        const dot = document.createElement('div');
        dot.style.width = '12px';
        dot.style.height = '12px';
        dot.style.borderRadius = '50%';
        dot.style.backgroundColor = color;

        const label = document.createElement('span');
        label.innerText = name;

        left.appendChild(dot);
        left.appendChild(label);

        const right = document.createElement('span');
        right.innerText = `${counts[id]} (${pct}%)`;
        right.style.color = 'var(--text-muted)';

        item.appendChild(left);
        item.appendChild(right);
        container.appendChild(item);
    });
}

export function renderLightboxChart() {
    const { allCombinations, lastClusters, lightboxContext, lightboxIndex } = appState.getState();
    const comboIdx = lightboxContext[lightboxIndex];
    if (comboIdx === undefined) return;

    const [f1, f2] = allCombinations[comboIdx];
    document.getElementById('lightboxTitle').innerText = `${f1} vs ${f2} (${lightboxIndex + 1} of ${lightboxContext.length})`;

    const ctx = document.getElementById('lightboxCanvas');
    if (!ctx) return;

    if (lightboxChart) {
        lightboxChart.destroy();
    }

    renderScatterChart('lightboxCanvas', f1, f2, lastClusters);
    lightboxChart = chartInstances['lightboxCanvas'];
}

export function setLightboxChart(chart) {
    lightboxChart = chart;
}

export function destroyAllCharts() {
    Object.keys(chartInstances).forEach(id => {
        if (chartInstances[id]) {
            chartInstances[id].destroy();
            delete chartInstances[id];
        }
    });
}

export function renderElbowChart(data, optimalK) {
    const ctx = document.getElementById('elbowCanvas');
    if (!ctx) return;
    
    if (elbowChartInstance) elbowChartInstance.destroy();

    const points = data.map(d => ({ x: d.x, y: d.y }));
    const pointColors = points.map(d => d.x === optimalK ? '#10b981' : '#3b82f6');
    const pointRadii = points.map(d => d.x === optimalK ? 8 : 4);

    elbowChartInstance = new Chart(ctx, {
        type: 'line',
        data: {
            datasets: [{
                label: 'WCSS',
                data: points,
                borderColor: '#3b82f6',
                backgroundColor: 'rgba(59, 130, 246, 0.1)',
                borderWidth: 2,
                pointBackgroundColor: pointColors,
                pointRadius: pointRadii,
                fill: true,
                tension: 0.2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { 
                    type: 'linear', 
                    title: { display: true, text: 'Number of Clusters (k)' },
                    ticks: { stepSize: 1 }
                },
                y: { title: { display: true, text: 'WCSS' } }
            },
            plugins: {
                legend: { display: false },
                tooltip: {
                    callbacks: {
                        label: (ctx) => `WCSS: ${ctx.raw.y.toFixed(2)}`
                    }
                }
            }
        }
    });
}

export function renderKDistanceChart(data, optimalEps) {
    const ctx = document.getElementById('kDistanceCanvas');
    if (!ctx) return;
    
    if (kDistanceChartInstance) kDistanceChartInstance.destroy();

    const points = data.map(d => ({ x: d.x, y: d.y }));
    
    // Find index of optimal Eps
    let optimalIdx = points.findIndex(p => p.y === optimalEps);
    
    const pointColors = points.map((_, i) => i === optimalIdx ? '#10b981' : '#3b82f6');
    const pointRadii = points.map((_, i) => i === optimalIdx ? 6 : 0);

    kDistanceChartInstance = new Chart(ctx, {
        type: 'line',
        data: {
            datasets: [{
                label: 'k-Distance',
                data: points,
                borderColor: '#3b82f6',
                borderWidth: 2,
                pointBackgroundColor: pointColors,
                pointRadius: pointRadii,
                fill: false,
                tension: 0.1
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { 
                    type: 'linear', 
                    title: { display: true, text: 'Points sorted by distance' },
                    display: false // hide x axis to look cleaner
                },
                y: { title: { display: true, text: 'k-Distance (ε)' } }
            },
            plugins: {
                legend: { display: false }
            }
        }
    });
}
