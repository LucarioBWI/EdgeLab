/**
 * StateManager implements a robust Publish/Subscribe (Observer) pattern
 * for handling application state across the EdgeLab ecosystem.
 */
export class StateManager {
    constructor() {
        this.state = {
            // Data Pipeline
            rawData: [],
            headers: [],
            selectedFeatures: [],
            targetColumn: null,
            allCombinations: [],
            
            // Clustering Config
            algorithmConfig: {
                algorithm: 'kmeans',
                normalization: 'minmax',
                minIterations: 10,
                params: {
                    k: 3,
                    epsilon: 0.3,
                    minSamples: 3,
                    linkage: 'ward'
                }
            },
            
            // Results & UI
            lastClusters: [],
            metrics: null,
            computeTimeMs: 0,
            lightboxContext: [],
            lightboxIndex: 0
        };

        this.listeners = [];
    }

    /**
     * Subscribe to state changes.
     * @param {Function} listener - Callback function receiving the new state and changed keys.
     * @returns {Function} Unsubscribe function.
     */
    subscribe(listener) {
        this.listeners.push(listener);
        return () => {
            this.listeners = this.listeners.filter(l => l !== listener);
        };
    }

    /**
     * Update the state and notify listeners.
     * @param {Object} partialState - The state properties to update.
     */
    setState(partialState) {
        const changedKeys = Object.keys(partialState).filter(
            key => this.state[key] !== partialState[key]
        );

        if (changedKeys.length === 0) return;

        // Merge deep objects like algorithmConfig carefully, or shallow merge top-level
        if (partialState.algorithmConfig && this.state.algorithmConfig) {
            this.state.algorithmConfig = {
                ...this.state.algorithmConfig,
                ...partialState.algorithmConfig,
                params: {
                    ...this.state.algorithmConfig.params,
                    ...(partialState.algorithmConfig.params || {})
                }
            };
            changedKeys.push('algorithmConfig');
            delete partialState.algorithmConfig; // handled
        }

        this.state = { ...this.state, ...partialState };

        this.notify(changedKeys);
    }

    /**
     * Notify all subscribers about state changes.
     * @param {Array<string>} changedKeys - List of updated state keys.
     */
    notify(changedKeys) {
        for (const listener of this.listeners) {
            listener(this.state, changedKeys);
        }
    }

    /**
     * Get a read-only snapshot of the current state.
     */
    getState() {
        return Object.freeze({ ...this.state });
    }

    /**
     * Helper to compute all 2D combinations of selected features.
     */
    updateCombinations() {
        const features = this.state.selectedFeatures;
        const result = [];
        const helper = (start, combo) => {
            if (combo.length === 2) { result.push([...combo]); return; }
            for (let i = start; i < features.length; i++) {
                combo.push(features[i]);
                helper(i + 1, combo);
                combo.pop();
            }
        };
        helper(0, []);
        this.setState({ allCombinations: result });
    }
}

// Export a singleton instance for global use
export const appState = new StateManager();
