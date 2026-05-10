/**
 * Data Preprocessing Pipeline.
 * Handles normalization and standardization of features.
 */
export class Preprocessing {
    /**
     * Extracts only the selected feature columns from the raw dataset.
     * @param {Array<Object>} rawData 
     * @param {Array<string>} selectedFeatures 
     * @returns {Array<Array<number>>} 2D Array of numeric features
     */
    static extractFeatures(rawData, selectedFeatures) {
        return rawData.map(row => 
            selectedFeatures.map(f => {
                const val = parseFloat(row[f]);
                return isNaN(val) ? 0 : val;
            })
        );
    }

    /**
     * Extracts target labels if selected.
     * @param {Array<Object>} rawData 
     * @param {string|null} targetColumn 
     * @returns {Array<any>|null} Array of labels or null
     */
    static extractLabels(rawData, targetColumn) {
        if (!targetColumn) return null;
        return rawData.map(row => row[targetColumn]);
    }

    /**
     * Normalizes the feature matrix.
     * @param {Array<Array<number>>} featureMatrix 
     * @param {string} method 'none', 'minmax', or 'zscore'
     * @returns {Array<Array<number>>}
     */
    static normalize(featureMatrix, method) {
        if (!featureMatrix || featureMatrix.length === 0) return featureMatrix;
        if (method === 'none') return featureMatrix;

        const numFeatures = featureMatrix[0].length;
        const numSamples = featureMatrix.length;

        if (method === 'minmax') {
            const mins = new Array(numFeatures).fill(Infinity);
            const maxs = new Array(numFeatures).fill(-Infinity);

            for (let i = 0; i < numSamples; i++) {
                for (let j = 0; j < numFeatures; j++) {
                    if (featureMatrix[i][j] < mins[j]) mins[j] = featureMatrix[i][j];
                    if (featureMatrix[i][j] > maxs[j]) maxs[j] = featureMatrix[i][j];
                }
            }

            return featureMatrix.map(row => 
                row.map((val, j) => {
                    const range = maxs[j] - mins[j];
                    return range === 0 ? 0 : (val - mins[j]) / range;
                })
            );
        }

        if (method === 'zscore') {
            const means = new Array(numFeatures).fill(0);
            for (let i = 0; i < numSamples; i++) {
                for (let j = 0; j < numFeatures; j++) {
                    means[j] += featureMatrix[i][j];
                }
            }
            for (let j = 0; j < numFeatures; j++) {
                means[j] /= numSamples;
            }

            const stdDevs = new Array(numFeatures).fill(0);
            for (let i = 0; i < numSamples; i++) {
                for (let j = 0; j < numFeatures; j++) {
                    stdDevs[j] += Math.pow(featureMatrix[i][j] - means[j], 2);
                }
            }
            for (let j = 0; j < numFeatures; j++) {
                stdDevs[j] = Math.sqrt(stdDevs[j] / numSamples);
            }

            return featureMatrix.map(row => 
                row.map((val, j) => {
                    return stdDevs[j] === 0 ? 0 : (val - means[j]) / stdDevs[j];
                })
            );
        }

        return featureMatrix;
    }
}
