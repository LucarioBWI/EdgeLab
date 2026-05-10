import { appState } from '../state/StateManager.js';
import { 
    renderScatterChart, 
    destroyAllCharts, 
    renderDistribution, 
    renderLegend,
    renderLightboxChart,
    setLightboxChart,
    lightboxChart,
    chartInstances
} from './charts.js';

export const DOM = {
    dropZone: document.getElementById('dropZone'),
    fileInput: document.getElementById('fileInput'),
    uploadSection: document.getElementById('uploadSection'),
    configSection: document.getElementById('configSection'),
    dashboardSection: document.getElementById('dashboardSection'),
    runBtn: document.getElementById('runBtn'),
    
    // Config
    algoRadios: document.querySelectorAll('input[name="algorithm"]'),
    paramBlocks: document.querySelectorAll('.algo-params-block'),
    normalization: document.getElementById('normalization'),
    minIterations: document.getElementById('minIterations'),
    featureList: document.getElementById('featureList'),
    targetList: document.getElementById('targetList'),
    
    // Wrangling & Pyodide
    missingValuesHandling: document.getElementById('missingValuesHandling'),
    pcaComponents: document.getElementById('pcaComponents'),
    applyWrangleBtn: document.getElementById('applyWrangleBtn'),
    pyodideInitOverlay: document.getElementById('pyodideInitOverlay'),
    pyodideInitText: document.getElementById('pyodideInitText'),
    
    // K-Means
    kmeansK: document.getElementById('kmeans-k'),
    elbowBtn: document.getElementById('elbowBtn'),
    elbowModal: document.getElementById('elbowModal'),
    closeElbow: document.getElementById('closeElbow'),
    elbowProgressContainer: document.getElementById('elbowProgressContainer'),
    elbowChartContainer: document.getElementById('elbowChartContainer'),
    elbowRecommendation: document.getElementById('elbowRecommendation'),
    useOptimalKBtn: document.getElementById('useOptimalKBtn'),
    
    // DBSCAN
    dbscanEps: document.getElementById('dbscan-eps'),
    dbscanMinPts: document.getElementById('dbscan-minPts'),
    dbscanAdvisorBtn: document.getElementById('dbscanAdvisorBtn'),
    dbscanAdvisorStatus: document.getElementById('dbscanAdvisorStatus'),
    kDistancePanel: document.getElementById('kDistancePanel'),
    kDistanceToggle: document.getElementById('kDistanceToggle'),
    dbscanAdvisorNote: document.getElementById('dbscanAdvisorNote'),

    // Agglomerative
    aggloK: document.getElementById('agglo-k'),
    aggloLinkage: document.getElementById('agglo-linkage'),

    // Dashboard
    loadingOverlay: document.getElementById('loadingOverlay'),
    backToConfigBtn: document.getElementById('backToConfigBtn'),
    exportCsvBtn: document.getElementById('exportCsvBtn'),
    galleryModal: document.getElementById('galleryModal'),
    lightboxModal: document.getElementById('lightboxModal'),
    downsampleDisclaimer: document.getElementById('downsampleDisclaimer'),
    downsampleDisclaimerText: document.getElementById('downsampleDisclaimerText'),
    
    // Stats
    countStat: document.getElementById('countStat'),
    kStat: document.getElementById('kStat'),
    timeStat: document.getElementById('timeStat'),
    accuracyStat: document.getElementById('accuracyStat'),
    precisionStat: document.getElementById('precisionStat'),
    recallStat: document.getElementById('recallStat'),
    f1Stat: document.getElementById('f1Stat'),
    silhouetteStat: document.getElementById('silhouetteStat'),
    
    chartGrid: document.getElementById('chartGrid')
};

export function calculateMaxRows(totalRows, dimensions, timeBudgetMs, algorithm, useKnnUpfilling) {
    const C = {
        kmeans: 30,
        dbscan: 100, // Reduced from 300 so smaller budgets (3s) select fewer rows, making the slider responsive
        agglomerative: 25000,
        knn: 500
    };

    const getClusteringTime = (n, d, algo) => {
        switch (algo) {
            case 'kmeans': return (n * d) / C.kmeans;
            case 'dbscan': return (n * Math.log2(n + 2) * d) / C.dbscan;
            case 'agglomerative': return (Math.pow(n, 2) * d) / C.agglomerative;
            default: return (n * d) / C.kmeans; 
        }
    };

    const getKnnTime = (n_max, m_leftover, d) => {
        if (m_leftover <= 0) return 0;
        return (m_leftover * d * Math.log2(n_max + 2)) / C.knn;
    };

    let low = 100;
    let high = totalRows;
    let bestN = low;

    if (totalRows <= low) return totalRows;

    while (low <= high) {
        let mid = Math.floor((low + high) / 2);
        
        let clusteringTime = getClusteringTime(mid, dimensions, algorithm);
        let knnTime = useKnnUpfilling ? getKnnTime(mid, totalRows - mid, dimensions) : 0;
        let totalTime = clusteringTime + knnTime;

        if (totalTime <= timeBudgetMs) {
            bestN = mid;
            low = mid + 1;
        } else {
            high = mid - 1;
        }
    }

    if (!useKnnUpfilling) {
        bestN = Math.floor(bestN * 1.5);
    }

    // Hard limits to prevent Pyodide WebAssembly OOM (Out Of Memory) crashes
    // even if the time budget allows for more points.
    if (algorithm === 'dbscan') {
        bestN = Math.min(bestN, 20000); // Lowered to 20k to ensure stability
    } else if (algorithm === 'agglomerative') {
        bestN = Math.min(bestN, 20000);
    }

    return Math.max(100, Math.min(totalRows, bestN));
}

export function initUIController() {
    // Basic DOM Bindings
    DOM.dropZone.onclick = (e) => {
        if (e.target !== DOM.fileInput) DOM.fileInput.click();
    };
    DOM.dropZone.ondragover = (e) => { e.preventDefault(); DOM.dropZone.style.borderColor = 'var(--primary)'; };
    DOM.dropZone.ondragleave = () => { DOM.dropZone.style.borderColor = 'var(--glass-border)'; };
    DOM.dropZone.ondrop = (e) => {
        e.preventDefault();
        DOM.dropZone.style.borderColor = 'var(--glass-border)';
        handleFile(e.dataTransfer.files[0]);
    };
    DOM.fileInput.onchange = (e) => {
        handleFile(e.target.files[0]);
        e.target.value = '';
    };

    DOM.algoRadios.forEach(radio => {
        radio.addEventListener('change', (e) => {
            const selectedAlgo = e.target.value;
            DOM.paramBlocks.forEach(block => block.classList.add('hidden'));
            document.getElementById(`params-${selectedAlgo}`).classList.remove('hidden');

            const normHint = document.getElementById('normHint');
            if (selectedAlgo === 'agglomerative') {
                DOM.normalization.value = 'zscore';
            } else {
                DOM.normalization.value = 'minmax';
            }
            if (normHint) normHint.classList.remove('hidden');
            
            updateUnsampledHandlingUI(selectedAlgo);
            updateConfigState();
        });
    });

    [
        DOM.normalization, DOM.minIterations, DOM.kmeansK, 
        DOM.dbscanEps, DOM.dbscanMinPts, DOM.aggloK, DOM.aggloLinkage
    ].forEach(el => {
        if(el) el.addEventListener('change', updateConfigState);
    });

    DOM.backToConfigBtn.onclick = () => {
        DOM.dashboardSection.classList.add('hidden');
        DOM.configSection.classList.remove('hidden');
        destroyAllCharts();
        lucide.createIcons();
    };

    document.getElementById('closeGallery').onclick = () => {
        DOM.galleryModal.classList.add('hidden');
        document.getElementById('galleryGrid').innerHTML = '';
    };

    document.getElementById('closeLightbox').onclick = () => {
        DOM.lightboxModal.classList.add('hidden');
        if (lightboxChart) { lightboxChart.destroy(); setLightboxChart(null); }
    };

    document.getElementById('lightboxPrev').onclick = () => navigateLightbox(-1);
    document.getElementById('lightboxNext').onclick = () => navigateLightbox(1);

    if (DOM.kDistanceToggle) {
        DOM.kDistanceToggle.onclick = (e) => {
            e.preventDefault();
            const isHidden = DOM.kDistancePanel.classList.toggle('hidden');
            DOM.kDistanceToggle.textContent = isHidden ? '▶ Show chart' : '▼ Hide chart';
        };
    }

    // Performance Sliders & Live Estimation
    const computeSlider = document.getElementById('computeBudgetSlider');
    const computeVal = document.getElementById('computeBudgetVal');
    const renderSlider = document.getElementById('renderLimitSlider');
    const renderVal = document.getElementById('renderLimitVal');
    const estimationLabel = document.getElementById('dynamicEstimationLabel');

    function updateEstimation() {
        if (!estimationLabel) return;
        const state = appState.getState();
        const N = state.rawData ? state.rawData.length : 0;
        if (N === 0) return;
        
        const algo = document.querySelector('input[name="algorithm"]:checked').value;
        const budget = computeSlider ? parseInt(computeSlider.value) : 10;
        const renderMax = renderSlider ? parseInt(renderSlider.value) : 5000;
        
        const handlingSelect = document.getElementById('unsampledHandling');
        const unsampledHandling = handlingSelect ? handlingSelect.value : 'knn';

        let actualUseKnn = false;
        if (algo === 'kmeans') {
            actualUseKnn = false;
        } else if (algo === 'dbscan' || algo === 'agglomerative') {
            actualUseKnn = (unsampledHandling === 'knn');
        }
        const D = state.selectedFeatures ? state.selectedFeatures.length : 0;

        if (D < 2) {
            estimationLabel.innerHTML = `⚠️ Selected Features: ${D} | Please select at least 2 features`;
            return;
        }

        const budgetMs = budget * 1000;
        const estN = calculateMaxRows(N, D, budgetMs, algo, actualUseKnn);
        const displayed = Math.min(estN, renderMax);
        
        estimationLabel.innerHTML = `Selected Features: ${D} | Estimated Compute N: ~${estN.toLocaleString()} rows | Displaying: ${displayed.toLocaleString()} points`;
    }

    if (computeSlider) {
        computeSlider.addEventListener('input', (e) => {
            const val = parseInt(e.target.value);
            computeVal.textContent = val + 's';
            computeSlider.className = 'config-slider';
            if (val <= 15) {
                computeSlider.classList.add('slider-green');
                computeVal.style.color = '#10b981';
            } else if (val <= 30) {
                computeSlider.classList.add('slider-yellow');
                computeVal.style.color = '#f59e0b';
            } else if (val <= 45) {
                computeSlider.classList.add('slider-orange');
                computeVal.style.color = '#f97316';
            } else {
                computeSlider.classList.add('slider-red');
                computeVal.style.color = '#ef4444';
            }
            updateEstimation();
        });
    }

    if (renderSlider) {
        renderSlider.addEventListener('input', (e) => {
            const val = parseInt(e.target.value);
            renderVal.textContent = val >= 1000 ? (val/1000).toFixed(1) + 'K' : val;
            renderSlider.className = 'config-slider';
            if (val <= 5000) {
                renderSlider.classList.add('slider-green');
                renderVal.style.color = '#10b981';
            } else if (val <= 10000) {
                renderSlider.classList.add('slider-yellow');
                renderVal.style.color = '#f59e0b';
            } else if (val <= 15000) {
                renderSlider.classList.add('slider-orange');
                renderVal.style.color = '#f97316';
            } else {
                renderSlider.classList.add('slider-red');
                renderVal.style.color = '#ef4444';
            }
            updateEstimation();

            // Live update the chart if the dashboard is open
            if (!DOM.dashboardSection.classList.contains('hidden')) {
                const state = appState.getState();
                if (state.algorithmConfig && state.algorithmConfig.params) {
                    state.algorithmConfig.params.renderMax = val;
                }
                const selectedFeatures = state.selectedFeatures;
                if (selectedFeatures && selectedFeatures.length >= 2 && state.lastClusters) {
                    import('./charts.js').then(module => {
                        module.renderScatterChart('mainChart', selectedFeatures[0], selectedFeatures[1], state.lastClusters);
                    });
                }
            }
        });
    }

    const hideNoiseToggle = document.getElementById('hideNoiseToggle');
    if (hideNoiseToggle) {
        hideNoiseToggle.addEventListener('change', (e) => {
            const isHidden = e.target.checked;
            const state = appState.getState();
            if (state.algorithmConfig && state.algorithmConfig.params) {
                state.algorithmConfig.params.hideNoise = isHidden;
            }
            if (!DOM.dashboardSection.classList.contains('hidden') && state.selectedFeatures && state.lastClusters) {
                import('./charts.js').then(module => {
                    module.renderScatterChart('mainChart', state.selectedFeatures[0], state.selectedFeatures[1], state.lastClusters);
                });
            }
        });
    }

    const unsampledHandling = document.getElementById('unsampledHandling');
    if (unsampledHandling) {
        unsampledHandling.addEventListener('change', updateEstimation);
    }

    DOM.algoRadios.forEach(radio => {
        radio.addEventListener('change', updateEstimation);
    });
    
    const activeRadio = document.querySelector('input[name="algorithm"]:checked');
    if (activeRadio) {
        updateUnsampledHandlingUI(activeRadio.value);
    }

    // Initial update hooked to appState observer
    appState.subscribe(() => updateEstimation());
}

export function handleFile(file) {
    if (!file) return;
    Papa.parse(file, {
        header: true,
        dynamicTyping: true,
        skipEmptyLines: true,
        complete: (results) => {
            if (!results.data || results.data.length === 0) {
                alert("The CSV file is empty or could not be parsed.");
                return;
            }
            appState.setState({
                rawData: results.data,
                headers: results.meta.fields || Object.keys(results.data[0])
            });
            showConfig();
        },
        error: (err) => alert("Error parsing CSV: " + err.message)
    });
}

function showConfig() {
    DOM.uploadSection.classList.add('hidden');
    DOM.configSection.classList.remove('hidden');
    document.getElementById('resetBtn').classList.remove('hidden');

    const { headers, rawData } = appState.getState();
    DOM.featureList.innerHTML = '';
    DOM.targetList.innerHTML  = '';

    headers.forEach(header => {
        const isNumeric = typeof rawData[0][header] === 'number';
        if (isNumeric) DOM.featureList.appendChild(createColumnItem(header, 'feature'));
        DOM.targetList.appendChild(createColumnItem(header, 'target'));
    });

    renderPreview();
    lucide.createIcons();
}


function createColumnItem(name, type) {
    const div = document.createElement('div');
    div.className = 'column-item';
    div.innerHTML = `<span>${name}</span>`;

    div.onclick = () => {
        if (type === 'feature') {
            div.classList.toggle('selected');
            const currentFeatures = appState.getState().selectedFeatures;
            const newFeatures = div.classList.contains('selected')
                ? [...currentFeatures, name]
                : currentFeatures.filter(f => f !== name);
            appState.setState({ selectedFeatures: newFeatures });
        } else {
            document.querySelectorAll('#targetList .column-item').forEach(el => el.classList.remove('target'));
            const currentTarget = appState.getState().targetColumn;
            const newTarget = (currentTarget === name) ? null : name;
            appState.setState({ targetColumn: newTarget });
            if (newTarget) div.classList.add('target');
        }
        appState.updateCombinations();
    };
    return div;
}

function updateConfigState() {
    const algo = document.querySelector('input[name="algorithm"]:checked').value;
    
    const params = {};
    if (algo === 'kmeans') {
        params.k = parseInt(DOM.kmeansK.value);
    } else if (algo === 'dbscan') {
        params.epsilon = parseFloat(DOM.dbscanEps.value);
        params.minSamples = parseInt(DOM.dbscanMinPts.value);
    } else if (algo === 'agglomerative') {
        params.k = parseInt(DOM.aggloK.value);
        params.linkage = DOM.aggloLinkage.value;
    }

    appState.setState({
        algorithmConfig: {
            algorithm: algo,
            normalization: DOM.normalization.value,
            minIterations: parseInt(DOM.minIterations.value),
            params
        }
    });
}

export function renderPreview() {
    const table = document.getElementById('previewTable');
    table.innerHTML = '';
    const { rawData, headers } = appState.getState();
    const slice = rawData.slice(0, 100); // Increased from 5 to 100 to allow scrolling
    
    const trH = document.createElement('tr');
    headers.forEach(h => {
        const th = document.createElement('th');
        th.innerText = h;
        trH.appendChild(th);
    });
    table.appendChild(trH);
    
    slice.forEach(row => {
        const tr = document.createElement('tr');
        headers.forEach(h => {
            const td = document.createElement('td');
            td.innerText = row[h];
            tr.appendChild(td);
        });
        table.appendChild(tr);
    });
}

function navigateLightbox(dir) {
    const { lightboxIndex, lightboxContext } = appState.getState();
    const newIdx = lightboxIndex + dir;
    if (newIdx >= 0 && newIdx < lightboxContext.length) {
        appState.setState({ lightboxIndex: newIdx });
        renderLightboxChart();
    }
}

export function showDashboard(disclaimerMessage = null) {
    DOM.configSection.classList.add('hidden');
    DOM.dashboardSection.classList.remove('hidden');
    DOM.loadingOverlay.classList.add('hidden');

    // Downsampling disclaimer
    if (disclaimerMessage) {
        DOM.downsampleDisclaimer.classList.remove('hidden');
        DOM.downsampleDisclaimerText.innerText = disclaimerMessage;
    } else {
        DOM.downsampleDisclaimer.classList.add('hidden');
        DOM.downsampleDisclaimerText.innerText = '';
    }

    const state = appState.getState();
    
    DOM.countStat.innerText = state.rawData.length;
    DOM.kStat.innerText = new Set(state.lastClusters).size;
    DOM.timeStat.innerText = `${state.computeTimeMs}ms`;

    const m = state.metrics || {};
    setMetricValue('accuracyStat', m.accuracy);
    setMetricValue('precisionStat', m.precision);
    setMetricValue('recallStat', m.recall);
    setMetricValue('f1Stat', m.f1);
    setSilhouetteValue(m.silhouette);

    renderChartGrid(state.lastClusters, state.allCombinations);
    renderDistribution(state.lastClusters);
    renderLegend(state.lastClusters);
    lucide.createIcons();
}

function setMetricValue(elementId, val) {
    const el = document.getElementById(elementId);
    if (val === null || val === undefined) {
        el.innerText = 'N/A';
        el.className = 'stat-value';
        return;
    }
    el.innerText = `${val.toFixed(1)}%`;
    el.classList.remove('metric-good', 'metric-warn', 'metric-bad');
    if (val >= 80) el.classList.add('metric-good');
    else if (val >= 60) el.classList.add('metric-warn');
    else el.classList.add('metric-bad');
}

function setSilhouetteValue(val) {
    const el = DOM.silhouetteStat;
    if (val === null || val === undefined) {
        el.innerText = 'N/A';
        el.className = 'stat-value';
        return;
    }
    el.innerText = val.toFixed(3);
    el.classList.remove('metric-good', 'metric-warn', 'metric-bad');
    if (val > 0.5) el.classList.add('metric-good');
    else if (val >= 0.2) el.classList.add('metric-warn');
    else el.classList.add('metric-bad');
}

function renderChartGrid(clusters, allCombinations) {
    DOM.chartGrid.innerHTML = '';
    destroyAllCharts();

    const total = allCombinations.length;
    if (total === 0) return;

    const hasOverflow = total > 4;
    const visibleCount = hasOverflow ? 3 : Math.min(total, 4);

    for (let i = 0; i < visibleCount; i++) {
        const [f1, f2] = allCombinations[i];
        const cell = buildChartCell(`grid-chart-${i}`, `${f1} vs ${f2}`);
        DOM.chartGrid.appendChild(cell);
        
        cell.onclick = () => {
            appState.setState({ lightboxContext: [...Array(visibleCount).keys()], lightboxIndex: i });
            DOM.lightboxModal.classList.remove('hidden');
            renderLightboxChart();
            lucide.createIcons();
        };
        renderScatterChart(`grid-chart-${i}`, f1, f2, clusters);
    }

    if (hasOverflow) {
        const overflowCount = total - 3;
        const slot = buildOverflowSlot(overflowCount, clusters, allCombinations[3]);
        DOM.chartGrid.appendChild(slot);
    } else if (total === 4) {
        const [f1, f2] = allCombinations[3];
        const cell = buildChartCell(`grid-chart-3`, `${f1} vs ${f2}`);
        DOM.chartGrid.appendChild(cell);
        cell.onclick = () => {
            appState.setState({ lightboxContext: [0,1,2,3], lightboxIndex: 3 });
            DOM.lightboxModal.classList.remove('hidden');
            renderLightboxChart();
            lucide.createIcons();
        };
        renderScatterChart(`grid-chart-3`, f1, f2, clusters);
    }
}

function buildChartCell(canvasId, title, isGallery = false) {
    const cell = document.createElement('div');
    cell.className = isGallery ? 'gallery-cell' : 'chart-cell glass';

    const label = document.createElement('div');
    label.className = 'chart-cell-title';
    label.textContent = title;

    const canvas = document.createElement('canvas');
    canvas.id = canvasId;

    cell.appendChild(label);
    if (!isGallery) {
        const hint = document.createElement('div');
        hint.className = 'chart-expand-hint';
        hint.innerHTML = `<i data-lucide="expand"></i> Expand`;
        cell.appendChild(hint);
    }
    cell.appendChild(canvas);
    return cell;
}

function buildOverflowSlot(overflowCount, clusters, [f1, f2]) {
    const slot = document.createElement('div');
    slot.className = 'overflow-slot';

    const ghostWrap = document.createElement('div');
    ghostWrap.className = 'overflow-ghost';
    const ghostCanvas = document.createElement('canvas');
    ghostCanvas.id = 'ghost-chart-4';
    ghostWrap.appendChild(ghostCanvas);
    slot.appendChild(ghostWrap);

    const label = document.createElement('div');
    label.className = 'overflow-label';
    label.textContent = `+${overflowCount}`;
    slot.appendChild(label);

    slot.onclick = () => {
        DOM.galleryModal.classList.remove('hidden');
        renderGallery(clusters);
        lucide.createIcons();
    };

    setTimeout(() => renderScatterChart('ghost-chart-4', f1, f2, clusters, true), 50);
    return slot;
}

function renderGallery(clusters) {
    const grid = document.getElementById('galleryGrid');
    grid.innerHTML = '';
    const { allCombinations } = appState.getState();
    const overflowCombos = allCombinations.slice(3);

    overflowCombos.forEach(([f1, f2], idx) => {
        const comboIdx = idx + 3;
        const canvasId = `gallery-chart-${comboIdx}`;
        const cell = buildChartCell(canvasId, `${f1} vs ${f2}`, true);
        
        cell.onclick = () => {
            appState.setState({ 
                lightboxContext: overflowCombos.map((_, i) => i + 3), 
                lightboxIndex: idx 
            });
            DOM.lightboxModal.classList.remove('hidden');
            renderLightboxChart();
            lucide.createIcons();
        };
        
        grid.appendChild(cell);
        setTimeout(() => renderScatterChart(canvasId, f1, f2, clusters), 50);
    });
}

function updateUnsampledHandlingUI(algo) {
    const handlingSelect = document.getElementById('unsampledHandling');
    if (!handlingSelect) return;
    
    const optKnn = handlingSelect.querySelector('option[value="knn"]');
    const hideNoiseToggle = document.getElementById('hideNoiseToggle');
    
    if (algo === 'kmeans') {
        if (optKnn) optKnn.textContent = "Assign to nearest centroid (Centroid Assignment)";
        handlingSelect.value = "knn";
        handlingSelect.disabled = true;
        
        if (hideNoiseToggle) {
            hideNoiseToggle.checked = false;
            hideNoiseToggle.disabled = true;
            hideNoiseToggle.parentElement.classList.add('hidden');
        }
    } else {
        if (optKnn) optKnn.textContent = "Assign to nearest cluster (Fast KNN)";
        handlingSelect.disabled = false;
        
        if (hideNoiseToggle) {
            hideNoiseToggle.disabled = false;
            hideNoiseToggle.parentElement.classList.remove('hidden');
        }
    }
}
