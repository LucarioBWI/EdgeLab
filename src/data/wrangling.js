import { appState } from '../state/StateManager.js';

export class Wrangling {
    /**
     * Sends the current rawData to Pyodide for missing value handling.
     */
    static async handleMissingValues(pool, method) {
        if (method === 'none') return;
        
        const state = appState.getState();
        const { rawData, selectedFeatures } = state;

        if (selectedFeatures.length === 0) {
            throw new Error("Select features before applying wrangling.");
        }

        const result = await pool.executePyodide({
            type: 'WRANGLE',
            payload: {
                data: rawData,
                features: selectedFeatures,
                method: method
            }
        });

        if (result && result.length) {
            appState.setState({ rawData: result });
        }
    }

    /**
     * Sends the current rawData to Pyodide to apply PCA dimensionality reduction.
     */
    static async applyPCA(pool, nComponents) {
        if (nComponents === 'none') return;
        
        const state = appState.getState();
        const { rawData, selectedFeatures } = state;
        const n = parseInt(nComponents);

        if (selectedFeatures.length < n) {
            throw new Error(`You selected ${selectedFeatures.length} features, but PCA requires at least ${n} features to reduce to ${n} components.`);
        }

        // We only extract the selected features for PCA
        const dataForPca = rawData.map(row => {
            let obj = {};
            selectedFeatures.forEach(f => obj[f] = row[f]);
            return obj;
        });

        const result = await pool.executePyodide({
            type: 'PCA',
            payload: {
                data: dataForPca,
                n_components: n
            }
        });

        if (result && result.length) {
            const newRawData = rawData.map((row, i) => {
                const newRow = { ...row };
                // Optionally remove the old selectedFeatures to save space
                selectedFeatures.forEach(f => delete newRow[f]);
                return { ...newRow, ...result[i] };
            });
            
            const newHeaders = Object.keys(newRawData[0]);
            const newPcs = Object.keys(result[0]);
            
            appState.setState({ 
                rawData: newRawData,
                headers: newHeaders,
                selectedFeatures: newPcs
            });
            appState.updateCombinations();
        }
    }
}
