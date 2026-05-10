/**
 * Metrics calculations for clustering evaluation.
 * Designed to run inside Web Workers to avoid blocking the main thread.
 */
export class Metrics {
    static calculateClassificationMetrics(predictedClusters, actualLabels) {
        if (!actualLabels || actualLabels.length === 0) return null;

        // Force conversion to standard Number. Pyodide sometimes returns BigInt or Float64 arrays for numpy int64.
        const normalizedClusters = Array.from(predictedClusters).map(Number);

        let maxClusterId = -Infinity;
        for (let i = 0; i < normalizedClusters.length; i++) {
            if (normalizedClusters[i] > maxClusterId) {
                maxClusterId = normalizedClusters[i];
            }
        }
        
        const k = maxClusterId + 1;
        const uniqueLabels = [...new Set(actualLabels)];
        
        const clusterToLabelMap = new Array(k).fill(null);
        
        // Majority voting to assign an actual label to each cluster
        for (let i = 0; i < k; i++) {
            if (i < 0) continue; // Skip noise
            
            const labelsInCluster = actualLabels.filter((_, idx) => normalizedClusters[idx] === i);
            if (labelsInCluster.length === 0) continue;
            
            // Use Map to preserve exact data type of the label (String vs Number)
            const counts = new Map();
            labelsInCluster.forEach(l => counts.set(l, (counts.get(l) || 0) + 1));
            
            let majorityLabel = null;
            let maxCount = -1;
            for (const [labelStr, count] of counts.entries()) {
                if (count > maxCount) {
                    maxCount = count;
                    majorityLabel = labelStr;
                }
            }
            clusterToLabelMap[i] = majorityLabel;
        }

        const predictedLabels = normalizedClusters.map(c => c >= 0 ? clusterToLabelMap[c] : null);

        let totalHits = 0;
        let validPoints = 0;

        let totalPrecision = 0;
        let totalRecall = 0;
        let totalF1 = 0;
        const classCount = uniqueLabels.length;

        for (const label of uniqueLabels) {
            let tp = 0, fp = 0, fn = 0;
            
            for (let i = 0; i < actualLabels.length; i++) {
                const actual = actualLabels[i];
                const pred = predictedLabels[i];

                if (label === uniqueLabels[0]) {
                    if (pred !== null) {
                        validPoints++;
                        if (pred === actual) totalHits++;
                    }
                }

                if (actual === label && pred === label) tp++;
                else if (pred === label && actual !== label) fp++;
                else if (actual === label && pred !== label) fn++;
            }

            const precision = (tp + fp) === 0 ? 0 : tp / (tp + fp);
            const recall = (tp + fn) === 0 ? 0 : tp / (tp + fn);
            const f1 = (precision + recall) === 0 ? 0 : 2 * (precision * recall) / (precision + recall);

            totalPrecision += precision;
            totalRecall += recall;
            totalF1 += f1;
        }

        const accuracy = validPoints > 0 ? (totalHits / validPoints) * 100 : 0;
        const precision = (totalPrecision / classCount) * 100;
        const recall = (totalRecall / classCount) * 100;
        const f1 = (totalF1 / classCount) * 100;

        return { accuracy, precision, recall, f1 };
    }

    static silhouetteScore(data, labels) {
        if (!data || data.length === 0 || !labels || labels.length === 0) return null;
        
        let sampleData = data;
        let sampleLabels = Array.from(labels).map(Number); // Guard against BigInt

        // Sample if > 1000 points to keep computation time reasonable O(N^2)
        if (data.length > 1000) {
            const indices = Array.from({ length: data.length }, (_, i) => i);
            const sampledIndices = indices.sort(() => 0.5 - Math.random()).slice(0, 500);
            sampleData = sampledIndices.map(i => data[i]);
            sampleLabels = sampledIndices.map(i => sampleLabels[i]);
        }

        const n = sampleData.length;
        const uniqueLabels = [...new Set(sampleLabels)].filter(l => l >= 0); // Ignore noise (-1)
        
        if (uniqueLabels.length < 2) return null;

        let totalScore = 0;
        let validPoints = 0;

        for (let i = 0; i < n; i++) {
            const cluster = sampleLabels[i];
            if (cluster < 0) continue; 
            
            let a = 0;
            let aCount = 0;
            const bDists = {};
            uniqueLabels.forEach(l => bDists[l] = { sum: 0, count: 0 });

            for (let j = 0; j < n; j++) {
                if (i === j) continue;
                const otherCluster = sampleLabels[j];
                if (otherCluster < 0) continue;

                // Squared Euclidean distance for speed, then sqrt
                let distSq = 0;
                for (let d = 0; d < sampleData[i].length; d++) {
                    distSq += Math.pow(sampleData[i][d] - sampleData[j][d], 2);
                }
                const dist = Math.sqrt(distSq);

                if (cluster === otherCluster) {
                    a += dist;
                    aCount++;
                } else {
                    bDists[otherCluster].sum += dist;
                    bDists[otherCluster].count++;
                }
            }

            if (aCount === 0) {
                totalScore += 0;
                validPoints++;
                continue;
            }

            a /= aCount;
            
            let b = Infinity;
            for (const l of uniqueLabels) {
                if (l !== cluster && bDists[l].count > 0) {
                    const avgDist = bDists[l].sum / bDists[l].count;
                    if (avgDist < b) b = avgDist;
                }
            }

            if (b === Infinity) b = 0;

            const s = (b - a) / Math.max(a, b);
            totalScore += s;
            validPoints++;
        }

        return validPoints > 0 ? totalScore / validPoints : null;
    }
}
