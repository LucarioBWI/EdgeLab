import kmeans from 'https://cdn.jsdelivr.net/npm/ml-kmeans@4.2.1/+esm';
import { DBSCAN } from 'https://cdn.jsdelivr.net/npm/density-clustering@1.3.0/+esm';
import * as hclust from 'https://cdn.jsdelivr.net/npm/ml-hclust@3.1.0/+esm';
import { Metrics } from '../data/metrics.js';

/**
 * Universal Compute Worker
 * Handles Clustering, Metrics evaluation, and Parameter Optimization.
 */
self.onmessage = async (e) => {
    const { taskId, type, data, config, labels } = e.data;
    
    try {
        let result;
        
        switch (type) {
            case 'CLUSTER':
                if (config.precomputedLabels) {
                    result = { clusters: config.precomputedLabels, iterations: 1 };
                } else {
                    result = runClustering(data, config);
                }
                
                // If it's a clustering run, immediately compute metrics off-thread
                const classificationMetrics = labels ? Metrics.calculateClassificationMetrics(result.clusters, labels) : null;
                const silhouette = Metrics.silhouetteScore(data, result.clusters);
                
                result.metrics = {
                    ...classificationMetrics,
                    silhouette
                };
                break;
                
            case 'OPTIMIZE_K':
                result = runElbowMethod(data, config.maxK || 10, config.minIterations);
                break;
                
            case 'OPTIMIZE_DBSCAN':
                result = runDbscanAdvisor(data);
                break;
                
            default:
                throw new Error(`Unknown task type: ${type}`);
        }
        
        self.postMessage({ taskId, ...result });
    } catch (error) {
        self.postMessage({ taskId, error: error.message });
    }
};

// ─────────────────────────────────────────────────────────────────
// Clustering Strategies
// ─────────────────────────────────────────────────────────────────

function runClustering(data, config) {
    switch (config.algorithm) {
        case 'kmeans':
            return runKMeans(data, config);
        case 'dbscan':
            return runDBSCAN(data, config);
        case 'agglomerative':
            return runAgglomerative(data, config);
        default:
            throw new Error(`Unsupported algorithm: ${config.algorithm}`);
    }
}

function runKMeans(data, config) {
    const { k } = config.params;
    const maxIterations = config.minIterations;
    
    // Fallback if import failed
    if (typeof kmeans === 'undefined') throw new Error('ml-kmeans library not loaded.');
    
    const result = kmeans(data, k, { maxIterations: Math.max(100, maxIterations) });
    return {
        clusters: result.clusters,
        iterations: result.iterations || maxIterations
    };
}

function runDBSCAN(data, config) {
    const { epsilon, minSamples } = config.params;
    
    if (typeof DBSCAN === 'undefined') throw new Error('density-clustering library not loaded.');
    
    // Guard: JS workers only handle Tier 1 (N ≤ 1000).
    // Larger datasets are routed to Pyodide/scikit-learn by main.js.
    if (data.length > 1000) {
        throw new Error('Dataset too large for JS DBSCAN (' + data.length + ' rows). Use Pyodide path.');
    }
    
    const dbscan = new DBSCAN();
    const clusterIndices = dbscan.run(data, epsilon, minSamples);
    
    const clusters = new Array(data.length).fill(-1); // -1 is Noise
    
    for (let c = 0; c < clusterIndices.length; c++) {
        for (let i = 0; i < clusterIndices[c].length; i++) {
            clusters[clusterIndices[c][i]] = c;
        }
    }
    
    // Map noise to the highest cluster ID + 1 for easier UI coloring
    let maxId = clusterIndices.length - 1;
    if (clusters.includes(-1)) {
        maxId++;
        for (let i = 0; i < clusters.length; i++) {
            if (clusters[i] === -1) clusters[i] = maxId;
        }
    }

    return { clusters, iterations: config.minIterations };
}

function runAgglomerative(data, config) {
    const { k, linkage } = config.params;

    const hasNaN = data.some(row => row.some(v => !isFinite(v)));
    if (hasNaN) {
        throw new Error('Data contains NaN or Infinity. Check for features with zero variance.');
    }
    
    if (typeof hclust === 'undefined') throw new Error('ml-hclust library not loaded.');
    
    // Guard: JS workers only handle Tier 1 (N ≤ 1000).
    // Larger datasets are routed to Pyodide/scikit-learn by main.js.
    if (data.length > 1000) {
        throw new Error('Dataset too large for JS Agglomerative (' + data.length + ' rows). Use Pyodide path.');
    }
    
    const options = {
        method: linkage === 'ward' ? 'ward' : linkage
    };
    
    const tree = hclust.agnes(data, options);
    const grouped = tree.group(k);
    const clusterNodes = grouped.children;

    const labels = new Array(data.length).fill(-1);
    clusterNodes.forEach((cluster, clusterIndex) => {
        const pointIndices = cluster.indices(); 
        pointIndices.forEach(pointIndex => {
            labels[pointIndex] = clusterIndex;
        });
    });

    return { clusters: labels, iterations: config.minIterations };
}

// ─────────────────────────────────────────────────────────────────
// Advisors
// ─────────────────────────────────────────────────────────────────

function runElbowMethod(data, maxK, minIter) {
    const wcssData = [];
    const limit = Math.min(maxK, data.length - 1);
    
    for (let k = 1; k <= limit; k++) {
        const result = kmeans(data, k, { maxIterations: Math.max(100, minIter) });
        
        let wcss = 0;
        const centroids = result.centroids.map(c => c.centroid);
        const clusters = result.clusters;
        
        for (let i = 0; i < data.length; i++) {
            const centroid = centroids[clusters[i]];
            let distSq = 0;
            for (let j = 0; j < data[i].length; j++) {
                distSq += Math.pow(data[i][j] - centroid[j], 2);
            }
            wcss += distSq;
        }
        wcssData.push({ x: k, y: wcss });
    }
    
    return { elbowData: wcssData, optimalK: calculateKneedle(wcssData) };
}

function runDbscanAdvisor(data) {
    // k-Distance Graph implementation
    const minPts = data[0].length * 2; 
    const k = minPts; 

    // Sample data for the O(n²) k-distance computation on large datasets.
    // Without sampling, datasets > ~2000 rows will freeze the worker.
    const MAX_ADVISOR_SAMPLES = 2000;
    let sampleData = data;
    if (data.length > MAX_ADVISOR_SAMPLES) {
        // Deterministic strided sampling to preserve data distribution
        const stride = data.length / MAX_ADVISOR_SAMPLES;
        sampleData = [];
        for (let i = 0; i < MAX_ADVISOR_SAMPLES; i++) {
            sampleData.push(data[Math.floor(i * stride)]);
        }
    }

    const kDistances = [];
    const n = sampleData.length;

    for (let i = 0; i < n; i++) {
        const dists = [];
        for (let j = 0; j < n; j++) {
            if (i === j) continue;
            let distSq = 0;
            for (let d = 0; d < sampleData[i].length; d++) {
                distSq += Math.pow(sampleData[i][d] - sampleData[j][d], 2);
            }
            dists.push(Math.sqrt(distSq));
        }
        dists.sort((a, b) => a - b);
        kDistances.push(dists[Math.min(k - 1, dists.length - 1)]);
    }

    kDistances.sort((a, b) => b - a); // Descending for kneedle
    const chartData = kDistances.map((d, i) => ({ x: i, y: d }));
    
    const optimalIdx = calculateKneedle(chartData);
    const optimalEps = chartData[optimalIdx] ? chartData[optimalIdx].y : 0.5;

    return { chartData, optimalEps, minPts };
}

function calculateKneedle(dataPoints) {
    if (dataPoints.length < 3) return 0;
    
    const p1 = dataPoints[0];
    const p2 = dataPoints[dataPoints.length - 1];
    
    let maxDistance = -1;
    let elbowIndex = 0;
    
    // Distance from point to line formed by p1 and p2
    const numerator = Math.abs(p2.y - p1.y);
    const denominator = Math.sqrt(Math.pow(p2.y - p1.y, 2) + Math.pow(p2.x - p1.x, 2));

    for (let i = 0; i < dataPoints.length; i++) {
        const p0 = dataPoints[i];
        const dist = Math.abs((p2.x - p1.x) * (p1.y - p0.y) - (p1.x - p0.x) * (p2.y - p1.y)) / denominator;
        
        if (dist > maxDistance) {
            maxDistance = dist;
            elbowIndex = i;
        }
    }
    return elbowIndex;
}
