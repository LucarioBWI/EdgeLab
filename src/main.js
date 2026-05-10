import { appState } from './state/StateManager.js';
import { WorkerPool } from './workers/WorkerPool.js';
import { Preprocessing } from './data/preprocessing.js';
import { Wrangling } from './data/wrangling.js';
import { DOM, initUIController, showDashboard, renderPreview, calculateMaxRows } from './ui/ui-controller.js';
import { renderElbowChart, renderKDistanceChart } from './ui/charts.js';

// Initialize Worker Pool
const pool = new WorkerPool(new URL('./workers/compute.worker.js', import.meta.url).href);

// Initialize UI Bindings
initUIController();

pool.onPyodideStatus = (type, statusText) => {
    if (type === 'STATUS') {
        DOM.runBtn.disabled = true;
        DOM.runBtn.innerHTML = '⏳ ' + statusText;
    } else if (type === 'READY') {
        DOM.runBtn.disabled = false;
        DOM.runBtn.innerHTML = '▶️ Run Analysis';
    } else if (type === 'ERROR') {
        DOM.runBtn.disabled = true;
        DOM.runBtn.innerHTML = '❌ Init Failed';
        console.error("Pyodide Init Error:", statusText);
        alert("Failed to initialize Python Environment: " + statusText);
    }
};
// Set initial state since Pyodide starts loading immediately
DOM.runBtn.disabled = true;
DOM.runBtn.innerHTML = '⏳ Loading Environment...';
// ─────────────────────────────────────────────────────────────────
// Event Listeners for Core Logic
// ─────────────────────────────────────────────────────────────────


// Main Clustering Run
DOM.runBtn.onclick = async () => {
    const state = appState.getState();
    const { rawData, selectedFeatures, targetColumn, algorithmConfig, allCombinations } = state;

    if (selectedFeatures.length < 2) {
        DOM.featureList.parentElement.querySelector('.inline-error').classList.remove('hidden');
        return;
    }
    DOM.featureList.parentElement.querySelector('.inline-error').classList.add('hidden');

    DOM.loadingOverlay.classList.remove('hidden');
    await new Promise(resolve => setTimeout(resolve, 50));
    
    // Prepare Data
    let features = Preprocessing.extractFeatures(rawData, selectedFeatures);
    features = Preprocessing.normalize(features, algorithmConfig.normalization);
    const labels = targetColumn ? Preprocessing.extractLabels(rawData, targetColumn) : null;

    const startTime = performance.now();

    try {
        let result;
        const N = rawData.length;
        const algo = algorithmConfig.algorithm;
        const budgetSlider = document.getElementById('computeBudgetSlider');
        const budget = budgetSlider ? parseInt(budgetSlider.value) : 10;
        const handlingSelect = document.getElementById('unsampledHandling');
        const unsampledHandling = handlingSelect ? handlingSelect.value : 'knn';
        const renderSlider = document.getElementById('renderLimitSlider');
        const renderMax = renderSlider ? parseInt(renderSlider.value) : 5000;
        
        // ─────────────────────────────────────────────────────────────
        // Dynamic Routing & Budgeting (Phase 2.1 Hotfix 2)
        // ─────────────────────────────────────────────────────────────
        const D = selectedFeatures.length; // Dimensionality
        const budgetMs = budget * 1000;    // Convert slider seconds to Ms
        
        let reservedUpfillTimeMs = 0;
        let postProcessingMethod = 'none';
        let actualUseKnn = false;
        
        if (algo === 'kmeans') {
            reservedUpfillTimeMs = 0;
            postProcessingMethod = 'centroid-assignment';
            actualUseKnn = false;
        } else if (algo === 'dbscan' || algo === 'agglomerative') {
            actualUseKnn = (unsampledHandling === 'knn');
            postProcessingMethod = actualUseKnn ? 'fast-knn' : 'none';
        }
        
        let n_max = calculateMaxRows(N, D, budgetMs, algo, actualUseKnn);

        // Attach dynamic params to config so workers and charts can use them
        algorithmConfig.params.n_max = n_max;
        algorithmConfig.params.unsampledHandling = postProcessingMethod;
        algorithmConfig.params.renderMax = renderMax;

        let disclaimerMessage = null;
        const stride = Math.max(1, Math.ceil(N / n_max));
        if (stride > 1) {
            const actualSampledSize = Math.ceil(N / stride);
            const hitRamLimit = (algo === 'dbscan' || algo === 'agglomerative') && n_max === 20000;
            if (hitRamLimit) {
                disclaimerMessage = `Data internally downsampled to ${actualSampledSize.toLocaleString()} points (stride: every ${stride}-th row) to meet 2GB Worker RAM Usage Limitation.`;
            } else {
                disclaimerMessage = `Data internally downsampled to ${actualSampledSize.toLocaleString()} points (stride: every ${stride}-th row) to meet ${budget}s compute budget.`;
            }
        }

        if (N <= 1000) {
            // Tier 1: Small dataset -> use JS workers (no changes needed)
            console.log(`[Tier 1] Small dataset (${N} rows). Using JS Web Workers.`);
            result = await pool.execute({
                type: 'CLUSTER',
                data: features,
                labels: labels,
                config: algorithmConfig
            });
        } else {
            // Tier 2+: Delegate to Pyodide which implements the dynamic strided sampling
            console.log(`[Tier 2+] Dataset (${N} rows). Using Pyodide. Dynamic n_max: ${n_max}.`);
            result = await runPyodideClustering(features, labels, algorithmConfig, N);
        }

        const computeTimeMs = Math.round(performance.now() - startTime);

        appState.setState({
            lastClusters: result.clusters,
            metrics: result.metrics,
            computeTimeMs
        });

        showDashboard(disclaimerMessage);

    } catch (err) {
        alert("Clustering failed: " + err.message);
        DOM.loadingOverlay.classList.add('hidden');
    }
};

// ─────────────────────────────────────────────────────────────────
// Helper: Run clustering via Pyodide + compute metrics
// ─────────────────────────────────────────────────────────────────
async function runPyodideClustering(features, labels, algorithmConfig, sampleSize) {
    let result;
    try {
        result = await pool.executePyodide({
            type: 'CLUSTER_PYTHON',
            payload: {
                algorithm: algorithmConfig.algorithm,
                data: features,
                params: algorithmConfig.params
            }
        });
    } catch (pyErr) {
        throw new Error(
            `Pyodide clustering failed: ${pyErr.message}. ` +
            `Please wait for the Python runtime to finish loading and try again.`
        );
    }

    // Compute metrics via compute worker.
    // Sample for postMessage efficiency — silhouette already samples to 500.
    const labelsArr = result.clusters;
    const METRICS_CAP = 2000;
    let metricsData = features;
    let metricsLabels = labels;
    let metricsClusterLabels = labelsArr;
    
    if (sampleSize > METRICS_CAP) {
        const stride = sampleSize / METRICS_CAP;
        metricsData = [];
        metricsLabels = labels ? [] : null;
        metricsClusterLabels = [];
        for (let i = 0; i < METRICS_CAP; i++) {
            const idx = Math.floor(i * stride);
            metricsData.push(features[idx]);
            if (labels) metricsLabels.push(labels[idx]);
            metricsClusterLabels.push(labelsArr[idx]);
        }
    }
    
    const metricsRes = await pool.execute({
        type: 'CLUSTER',
        data: metricsData,
        labels: metricsLabels,
        config: { ...algorithmConfig, precomputedLabels: metricsClusterLabels }
    });
    result.metrics = metricsRes.metrics;
    return result;
}

// ─────────────────────────────────────────────────────────────────
// Helper: Stratified strided sampling to preserve distribution
// ─────────────────────────────────────────────────────────────────
function stratifiedSample(features, labels, targetSize) {
    if (features.length <= targetSize) {
        return { sampledFeatures: features, sampledLabels: labels };
    }

    // Use deterministic strided sampling to preserve data distribution
    // (every N/targetSize-th row) rather than random sampling which
    // could miss sparse regions of the feature space.
    const stride = features.length / targetSize;
    const sampledFeatures = [];
    const sampledLabels = labels ? [] : null;

    for (let i = 0; i < targetSize; i++) {
        const idx = Math.floor(i * stride);
        sampledFeatures.push(features[idx]);
        if (labels) sampledLabels.push(labels[idx]);
    }

    return { sampledFeatures, sampledLabels };
}

// Elbow Method (K-Means)
DOM.elbowBtn.onclick = async (e) => {
    e.preventDefault();
    const state = appState.getState();
    const { rawData, selectedFeatures, algorithmConfig } = state;
    
    if (selectedFeatures.length < 2) {
        alert("Select at least 2 features first.");
        return;
    }

    DOM.elbowModal.classList.remove('hidden');
    DOM.elbowProgressContainer.classList.remove('hidden');
    DOM.elbowChartContainer.classList.add('hidden');

    let features = Preprocessing.extractFeatures(rawData, selectedFeatures);
    features = Preprocessing.normalize(features, algorithmConfig.normalization);

    try {
        const result = await pool.execute({
            type: 'OPTIMIZE_K',
            data: features,
            config: { maxK: 10, minIterations: 10 }
        });

        DOM.elbowProgressContainer.classList.add('hidden');
        DOM.elbowChartContainer.classList.remove('hidden');
        
        const { elbowData, optimalK } = result;
        const bestK = elbowData[optimalK] ? elbowData[optimalK].x : 3;
        
        DOM.elbowRecommendation.innerText = `Recommended k: ${bestK}`;
        renderElbowChart(elbowData, bestK);
        
        DOM.useOptimalKBtn.onclick = () => {
            DOM.kmeansK.value = bestK;
            DOM.kmeansK.dispatchEvent(new Event('change')); // trigger state update
            DOM.elbowModal.classList.add('hidden');
        };

    } catch (err) {
        alert("Elbow Method failed: " + err.message);
        DOM.elbowModal.classList.add('hidden');
    }
};

DOM.closeElbow.onclick = () => DOM.elbowModal.classList.add('hidden');

// DBSCAN Advisor
DOM.dbscanAdvisorBtn.onclick = async (e) => {
    e.preventDefault();
    const state = appState.getState();
    const { rawData, selectedFeatures, algorithmConfig } = state;
    
    if (selectedFeatures.length < 2) {
        alert("Select at least 2 features first.");
        return;
    }

    DOM.dbscanAdvisorStatus.innerText = "Analyzing point density...";
    DOM.dbscanAdvisorBtn.disabled = true;

    let features = Preprocessing.extractFeatures(rawData, selectedFeatures);
    features = Preprocessing.normalize(features, algorithmConfig.normalization);

    try {
        const result = await pool.execute({
            type: 'OPTIMIZE_DBSCAN',
            data: features
        });

        const { chartData, optimalEps, minPts } = result;

        // Auto-fill inputs
        DOM.dbscanEps.value = optimalEps.toFixed(3);
        DOM.dbscanMinPts.value = minPts;
        DOM.dbscanEps.dispatchEvent(new Event('change'));

        // UI Feedback
        DOM.dbscanAdvisorNote.classList.remove('hidden');
        DOM.dbscanAdvisorStatus.innerText = "";
        DOM.kDistancePanel.classList.remove('hidden');
        DOM.kDistanceToggle.textContent = '▼ Hide chart';
        
        renderKDistanceChart(chartData, optimalEps);

    } catch (err) {
        DOM.dbscanAdvisorStatus.innerText = "Error: " + err.message;
    } finally {
        DOM.dbscanAdvisorBtn.disabled = false;
    }
};

// Reset 
document.getElementById('resetBtn').onclick = () => {
    location.reload();
};

// CSV Export
DOM.exportCsvBtn.onclick = () => {
    const state = appState.getState();
    if (!state.lastClusters || state.lastClusters.length === 0) return;

    const rows = state.rawData.map((row, i) => ({
        ...row,
        cluster_label: state.lastClusters[i]
    }));

    const csv = Papa.unparse(rows);
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    
    const a = document.createElement('a');
    const timestamp = new Date().toISOString().replace(/[:.]/g, '-');
    a.href = url;
    a.download = `edgelab_export_${timestamp}.csv`;
    a.click();
    
    URL.revokeObjectURL(url);
};

// Data Wrangling
DOM.applyWrangleBtn.onclick = async (e) => {
    e.preventDefault();
    DOM.loadingOverlay.classList.remove('hidden');
    await new Promise(resolve => setTimeout(resolve, 50));
    
    try {
        const missingMethod = DOM.missingValuesHandling.value;
        const pcaVal = DOM.pcaComponents.value;
        
        if (missingMethod !== 'none') {
            await Wrangling.handleMissingValues(pool, missingMethod);
        }
        
        if (pcaVal !== 'none') {
            await Wrangling.applyPCA(pool, pcaVal);
            
            // UI refresh to show new PC columns
            const state = appState.getState();
            DOM.featureList.innerHTML = '';
            DOM.targetList.innerHTML = '';
            
            state.headers.forEach(header => {
                const isNumeric = typeof state.rawData[0][header] === 'number';
                
                const divF = document.createElement('div');
                divF.className = 'column-item ' + (state.selectedFeatures.includes(header) ? 'selected' : '');
                divF.innerHTML = `<span>${header}</span>`;
                divF.onclick = () => {
                    divF.classList.toggle('selected');
                    const currentFeatures = appState.getState().selectedFeatures;
                    const newFeatures = divF.classList.contains('selected')
                        ? [...currentFeatures, header]
                        : currentFeatures.filter(f => f !== header);
                    appState.setState({ selectedFeatures: newFeatures });
                    appState.updateCombinations();
                };
                if (isNumeric) DOM.featureList.appendChild(divF);
                
                const divT = document.createElement('div');
                divT.className = 'column-item';
                divT.innerHTML = `<span>${header}</span>`;
                divT.onclick = () => {
                    document.querySelectorAll('#targetList .column-item').forEach(el => el.classList.remove('target'));
                    const currentTarget = appState.getState().targetColumn;
                    const newTarget = (currentTarget === header) ? null : header;
                    appState.setState({ targetColumn: newTarget });
                    if (newTarget) divT.classList.add('target');
                };
                DOM.targetList.appendChild(divT);
            });
        }
        
        renderPreview();
    } catch (err) {
        alert("Wrangling error: " + err.message);
    } finally {
        DOM.loadingOverlay.classList.add('hidden');
    }
};
